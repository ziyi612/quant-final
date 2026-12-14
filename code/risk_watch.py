"""Guarded 每日收盘后的持仓体检，运行 python code/risk_watch.py。

每次调仓重置参考限额。每天用真实成交后股数与收盘价，分别按信号日冻结的
历史和刚更新的历史，重算 63、252 天波动率及最差 5% 日平均损失。两者使用
相同的当日股票和基金权重，排除尚未投用的分红和利息。第二天核对原成交诊断。
只对超出当期某一限额 1 基点以上的日子计数，阈值与 joint.Budget.measure 相同。
限额随选股和仓位变化，不等于最大可亏损额。预警没有交易权限。

卖出压力假设今后每个交易日仍有今天的价格、交易状态和 20 日平均成交额。
按原委托的涨幅上界和参与率反推可提交股数。余额以交易净值为分母，只包括股票，
未考虑未来跌停、恢复交易或订单排队，不是必然卖不掉的数额。股票最小五分位
以最近一次调仓时合格池的总市值分组，池外旧股延续原分类。small_fraction 汇总实际市值，
与主研究一致。small_fraction_equal_nav 先将每一天的交易净值归一化再汇总。

summary 和 review 属于事后诊断。警报在收盘后可见，最快下一交易日收盘成交。
尾部覆盖只计两天前已报警且中间一天有临时交易机会的情况，不能用来生成当日信号。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import balanced
import balanced_study as study
import disclosures
import funds
import guarded
import joint
import net_portfolio as net
import resilience_inputs as ri
import rotation
import unified
from adaptive import trade_limits
from market_data import REFORM, auction_bands


METRICS = ("vol63", "es63", "vol252", "es252")
BASIS_POINT = 1.e-4


def overhang(weight, status, capacity, upper, capital, participation, nav):
    """按当前可下单数量估算一、三、五天后的剩余市值占比。"""
    if (not weight.shape == status.shape == capacity.shape == upper.shape or weight.ndim != 1
            or not np.isin(status, [0, 1, 3]).all() or not np.isfinite([capital, participation, nav]).all()
            or not np.isfinite([weight, upper, capacity]).all() or min(capital, participation, nav) <= 0.
            or participation > 1. or (upper < 1.).any() or (capacity < 0).any()
            or (weight < 0).any() or weight.sum() > 1.+1e-9):
        raise ValueError("Invalid liquidation stress")
    limit = trade_limits(capacity.astype(float)*100., capital, participation)
    sell = np.where(status > 0, limit/(upper*nav), 0.)
    return np.maximum(weight[None, :]-np.array([1., 3., 5.])[:, None]*sell, 0.).sum(axis=1)


def assess(weights, frozen, refreshed, bound, small):
    """两套行情按相同权重对比。尾部组别贡献可以为负。"""
    if (weights.ndim != 1 or len(weights) < 2 or frozen.shape != (252, len(weights))
            or refreshed.shape != frozen.shape or bound.shape != (4,) or small.shape != weights.shape
            or small.dtype != bool or small[-2:].any() or not np.isfinite(bound).all()
            or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1.+1e-9):
        raise ValueError("Invalid daily risk snapshot")
    path = refreshed@weights
    old, now = joint.risk(frozen@weights), joint.risk(path)
    tail = np.argsort(path, kind="stable")[:int(np.ceil(.05*len(path)))]
    contribution = -refreshed[tail].mean(axis=0)*weights
    if abs(contribution.sum()-now[-1]) > 1.e-10:
        raise ArithmeticError("Daily expected shortfall does not reconcile")
    return dict(**dict(zip(METRICS, now, strict=True)),
                **dict(zip(("bound_"+k for k in METRICS), bound, strict=True)),
                frozen_excess=float((old-bound).max()), live_excess=float((now-bound).max()),
                small_es252=contribution[small].sum(), equity_es252=contribution[:-2].sum(),
                gold_es252=contribution[-2], bond_es252=contribution[-1])


class Positions(guarded.Guard):
    """独立留存已成交份额，事后可重算任意一天。"""

    def append(self, units):
        if not self.units:
            self.shares = []
        self.shares.append(units)
        super().append(units)

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        self.shares.append(final[0].copy())


def inspect(prepared, inputs, positions, path, orders, capital, severe):
    """逐收盘处理，同一个交易时点的输出仅用当时及更早的信息。"""
    (b, regular, mid, _, _), series = prepared
    numbers = b.dates.get_indexer(path.index)
    signals = {s.index: s for s in regular+mid}
    if (len(numbers) == 0 or (np.diff(numbers) != 1).any() or numbers[0] < 253
            or len(positions.shares) != len(numbers)+1 or not b.dates.equals(series.dates)
            or inputs.capacity.shape != inputs.status.shape
            or inputs.status.shape != (len(b.dates), len(b.codes)-2)):
        raise ValueError("Mismatched position history")
    broad = auction_bands(b.codes[:-2])
    upper = tuple(np.where(broad[3], 1.3, np.where(wide, 1.2, 1.1)) for wide in broad[:2])
    size = np.full(len(b.codes), -1)
    records = []
    for offset, i in enumerate(numbers):
        if offset+2 in positions.tickets:
            start, idx, bound = positions.tickets[offset+2]
            if i != start+1:
                raise ArithmeticError("Wrong risk reset date")
            frozen = joint.trailing(b.marks[:start+1], series, idx)
            groups = balanced.buckets(signals[start])
            size = np.where(groups < 0, size, groups)
        elif not offset:
            raise ArithmeticError("Missing opening order")
        units = positions.shares[offset+1]
        value = units[idx]*b.marks[i, idx]
        nav = value.sum()+path.cash.iat[offset]
        if (not np.isfinite(nav) or nav <= 0. or (units < 0.).any()
                or abs(value[:-2].sum()-path.stock.iat[offset]) > 1.e-9
                or abs(value[-2]-path.gold.iat[offset])+abs(value[-1]-path.bond.iat[offset]) > 1.e-9):
            raise ArithmeticError("Daily position valuation mismatch")
        w = value/nav
        refreshed = joint.trailing(b.marks[:i+1], series, idx)
        risk = assess(w, frozen, refreshed, bound, size[idx] == 0)
        if hasattr(positions, "revalue"):
            updated = positions.revalue(start, refreshed)
            now = np.array([risk[k] for k in METRICS])
            risk["relative_excess"] = float((now-np.maximum(bound, updated)).max())
        stock = idx[:-2]
        residual = overhang(w[:-2], inputs.status[i, stock], inputs.capacity[i, stock],
                            upper[int(b.dates[i] >= REFORM)][stock], capital, .025 if severe else .05, nav)
        records.append(dict(date=b.dates[i], signal=b.dates[start], age=i-start,
                            stock_value=value[:-2].sum(), small_value=value[size[idx] == 0].sum(),
                            two_value=value[np.isin(size[idx], (0, 1))].sum(),
                            equity=w[:-2].sum(), small=w[size[idx] == 0].sum(), gold=w[-2], bond=w[-1],
                            unavailable=w[:-2][inputs.status[i, stock] == 0].sum(),
                            left1=residual[0], left3=residual[1], left5=residual[2], **risk))
    out = pd.DataFrame(records).set_index("date")
    done = out[out.age == 2]
    if not pd.DatetimeIndex(done.index).equals(pd.DatetimeIndex(orders.completion)):
        raise ArithmeticError("Incomplete settlement history")
    np.testing.assert_allclose(done.frozen_excess, orders.post_trade_excess, atol=1.e-10, rtol=0.)
    out["alert"] = out.live_excess > BASIS_POINT
    out["frozen_alert"] = out.frozen_excess > BASIS_POINT
    return out


def review(daily, wealth):
    """仅供回测结束后评估，按 T 收盘发现、T+1 收盘执行、T+2 首次完整生效。"""
    if (not daily.index.equals(wealth.index) or not daily.index.is_unique or not daily.index.is_monotonic_increasing
            or not daily.age.diff().loc[daily.age.ne(1)].eq(1).all() or daily.age.le(0).any()
            or (daily.age.eq(1) & daily.age.shift().eq(1)).any()
            or len(wealth) < 3 or not (np.isfinite(wealth) & (wealth > 0.)).all()
            or daily.age.iat[0] != 1):
        raise ValueError("Invalid review period")
    returns = wealth/wealth.shift(fill_value=1.)-1.
    eligible = daily.age > 2
    prior = (eligible.shift(1, fill_value=False) & daily.alert.shift(2, fill_value=False))
    result = pd.DataFrame(dict(net=returns, could_act=eligible.shift(1, fill_value=False), prior_alert=prior))
    k = int(np.ceil(.05*len(returns)))
    result["tail"] = False
    result.loc[returns.nsmallest(k, keep="first").index, "tail"] = True
    between = daily.age >= 2
    alert = daily.alert & between
    new = alert & ~daily.frozen_alert
    if (not np.isfinite(daily[["stock_value", "small_value"]]).all().all()
            or daily.small_value.lt(0.).any() or (daily.small_value > daily.stock_value+1.e-10).any()):
        raise ValueError("Inconsistent daily market value")
    summary = dict(days=len(daily), completed=int((daily.age == 2).sum()),
                   settlement_alerts=int(((daily.age == 2) & daily.frozen_alert).sum()),
                   settled_days=int(between.sum()), alerts=int(alert.sum()), refreshed_only=int(new.sum()),
                   peak_excess=daily.live_excess[between].max(), between_alert_days=int((alert & eligible).sum()),
                   opportunity_days=int(result.could_act.sum()), exposure_days=int(prior.sum()),
                   tail_days=k, possible_tail_days=int((result["tail"] & result.could_act).sum()),
                   warned_tail_days=int((result["tail"] & prior).sum()), positive_days=int((prior & (returns > 0)).sum()),
                   equity=daily.equity.mean(), small_fraction=daily.small_value.sum()/max(daily.stock_value.sum(), 1.e-12),
                   small_fraction_equal_nav=daily.small.sum()/max(daily.equity.sum(), 1.e-12),
                   gold=daily.gold.mean(), small_es=daily.small_es252.mean(), es252=daily.es252.mean(),
                   avg_left1=daily.left1.mean(), peak_left1=daily.left1.max(), peak_left5=daily.left5.max())
    return result, summary


def run_case(panel, table, group, inputs, profiles, series, job, rates):
    label, start, end, capital, fee, severe = job
    state = study.consensus(panel, profiles, start)
    prepared = funds.append(panel, series)
    b, _, _, fs, _ = prepared[0]
    tracking = Positions(prepared[1], fs, table, capital, fee, True, severe)
    path, orders = rotation.account(prepared, group, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=tracking, buy_policy=tracking.reserve)
    tracking.measure(b.marks, path, orders)
    daily = inspect(prepared, inputs, tracking, path, orders, capital, severe)
    result, stats = review(daily, path.nav+path.interest)
    key = dict(sample=label, capital=capital, cost_bps=fee, severe=severe)
    stats = dict(**key, **stats, **study.ledger.describe(path, capital))
    return daily.reset_index().assign(**key), result.reset_index().assign(**key), stats


def cases(sample):
    periods = {"crisis": ("crisis",), "archive": ("early", "archive"),
               "regular": ("development", "course", "frozen", "review"),
               "jitter": ("jitter_frozen",)}
    for job in study.jobs(sample, rule="matched"):
        if job[0] in periods[sample] and (not job[5] or job[0] == "frozen"):
            yield job


def books(data, *, selection=False):
    """按同一日历和输入复验原持仓与风险响应。"""
    plans, series, reports = study.base.cash_plans(data), funds.read(data), disclosures.read(data)
    history = []
    for sample in ("crisis", "archive", "regular", "jitter"):
        entries = ri.load(data, sample)
        panel, group = ri.panel(entries, sample)
        profiles = [e[1:] for e in entries]
        del entries
        panel = unified.global_scores(panel)
        inputs = ri.read(data, sample, panel, reports)
        if sample != "jitter":
            history.append(study.bd.calibration(panel) if selection else net.historical(panel))
        choices = None
        if selection:
            costs = study.cost_basis.read(data, sample, panel)
            choices = study.peers.observations(panel, inputs, costs)
        if sample == "crisis":
            b, main, mid, fs, prices = panel
            ix = [j for j, s in enumerate(main) if b.dates[s.execute_index] >= pd.Timestamp("2008-02-01")]
            panel = b, [main[j] for j in ix], [mid[j] for j in ix], fs, prices
        pool, table = net.prepare(panel, pd.concat(history, ignore_index=True))
        for job in cases(sample):
            rates = plans if sample == "regular" and job[1] >= "2018" else None
            yield (pool, table, group, inputs, profiles), series, rates, job, choices
        del pool, panel, profiles, inputs


def run(data, output):
    daily, review_rows, summary = [], [], []
    for book, series, plans, job, _ in books(data):
        obs, audit, stats = run_case(*book, series, job, plans[0] if plans else None)
        daily.append(obs)
        review_rows.append(audit)
        summary.append(stats)
        print(*job, stats["alerts"], stats["warned_tail_days"], flush=True)
    tables = dict(daily=pd.concat(daily, ignore_index=True), review=pd.concat(review_rows, ignore_index=True),
                  summary=pd.DataFrame(summary))
    study.base.save(tables, output)
    return tables


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base/"data")
    parser.add_argument("--output", type=Path, default=base/"results_risk_watch")
    opts = parser.parse_args()
    run(opts.data, opts.output)
