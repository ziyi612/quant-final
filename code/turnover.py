"""把调仓省下的费用与改变持仓带来的损益分开。项目根目录运行 python code/turnover.py。

四套规则分别是原策略 original，成交能力补位 reserve，最少换手 low_turnover，
配对减单 guarded。后两种各自用当前持仓重建 reserve 计划，保留主名单和备选名单各自的预算。
guarded 仅当旧股评分不低于待买股、历史波动率不高于待买股时才等额撤减这对委托。
matched_pairs 记录一次调仓抵消的买卖对数。拒单、价格变动和现金预留会改变实际结果。

turnover_comparison.csv 分开给出从 2005 年和 2018 年开始的连续账户。
turnover_effects.csv 比较同一时段的两种规则。market_exposure 按日初股票仓位差乘以
上月合格股票的当日等权回报计算。relative_exposure 表示多承担的仓位乘以两种持股组合
平均超额回报。composition 是两组股票组合收益差乘以平均股票仓位，包含选股和权重差异。
second_open 与 fees 分别统计第二次买入当日损益和交易费。各项按对数收益差连接，
合计得到 measure 指示的年化或累计收益差。等波动率结果仅作事后比较，现金收益设为零。
turnover_orders.csv 记录两种减单规则当时可避免的计划换手。该差额不等同于实际成交差。
turnover_launches.csv 和 turnover_summary.csv 使用 18 个三年建仓窗口，窗口相互重叠。
规则是看到前期效果后追加的探索，未使用未见过的样本。未计产品费及额外冲击成本。
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import research as r
from capacity import SEGMENTS, segment_dates, summarize
from cohorts import CAPITAL, YEARS, prepare, replay_period
from history import COSTS, FIRST, MARKETS
from market_data import describe
from robustness import CANDIDATE

RULES = ("original", "reserve", "low_turnover", "guarded")
PAIRS = (("original", "reserve"), ("reserve", "low_turnover"), ("reserve", "guarded"),
         ("low_turnover", "guarded"), ("original", "guarded"))
PARTS = ("market_exposure", "relative_exposure", "composition", "second_open", "fees")


def market_returns(inputs):
    """按上次信号日合格名单建立事后归因基准。持仓股票退出当日计入损失，次日才移除。"""
    pieces = []
    for b, signals, _, _ in inputs:
        for j, signal in enumerate(signals):
            start = signal.execute_index
            stop = signals[j+1].execute_index if j+1 < len(signals) else len(b.dates)
            ids = np.flatnonzero(signal.eligible)
            dates = b.dates[start-1:stop]
            alive = ~(b.out[ids][None, :] <= dates.to_numpy()[:, None])
            mark = np.where(alive, b.marks[start-1:stop, ids], 0.)
            count = alive[:-1].sum(axis=1)
            if (signal.index != start-1 or signal.date != dates[0] or (count == 0).any()
                    or (mark[:-1][alive[:-1]] <= 0).any()):
                raise ValueError("Undefined equal-weight attribution universe")
            delta = np.divide(np.diff(mark, axis=0), mark[:-1], out=np.zeros_like(mark[:-1]), where=alive[:-1])
            pieces.append(pd.Series(delta.sum(axis=1)/count, index=dates[1:]))
    series = pd.concat(pieces)
    if series.index.has_duplicates or not series.index.is_monotonic_increasing or not np.isfinite(series).all():
        raise ValueError("Invalid or repeated attribution dates")
    return series


def split_daily(a, b, market):
    """对称分解每日收益差。单边全现金时沿用另一边的股票回报，避免将空仓解释为选股。"""
    dates = pd.DatetimeIndex(a.date)
    if (not dates.equals(pd.DatetimeIndex(b.date)) or not dates.equals(market.index)
            or dates.has_duplicates or not dates.is_monotonic_increasing or not len(dates)
            or not np.isfinite(market).all()):
        raise ValueError("Cannot compare different trading dates")

    def sleeve(d):
        wealth = d.prior.to_numpy()
        amount = wealth-d.cash_before.to_numpy()
        pnl = d.close_before_trades.to_numpy()-wealth
        if (not np.isfinite([wealth, amount, pnl]).all() or (wealth <= 0).any()
                or (amount < -1e-10).any() or (d.cash_before < -1e-10).any()
                or (np.abs(pnl[amount == 0]) > 1e-10).any()):
            raise ValueError("Invalid opening holdings")
        stock = np.divide(pnl, amount, out=np.zeros_like(pnl, dtype=float), where=amount > 0)
        return amount/wealth, stock, d.intraday.to_numpy()/wealth, d.trading_cost.to_numpy()/wealth

    wa, ra, oa, fa = sleeve(a)
    wb, rb, ob, fb = sleeve(b)
    ra = np.where(wa > 0, ra, rb)
    rb = np.where(wb > 0, rb, ra)
    active = wb-wa
    bench = market.to_numpy()
    parts = np.column_stack([active*bench, active*((ra+rb)/2-bench), (rb-ra)*(wa+wb)/2,
                             ob-oa, fa-fb])
    np.testing.assert_allclose(parts.sum(axis=1), b.return_net.to_numpy()-a.return_net.to_numpy(),
                               atol=1e-10, rtol=0)
    return parts


def link_difference(a, b, parts, power):
    """用稳定的对数差商连接。每日收益或全期收益相等时都取连续极限。"""
    if (a.shape != b.shape or a.ndim != 1 or not len(a) or parts.ndim != 2 or len(parts) != len(a)
            or not np.isfinite([a, b]).all() or not np.isfinite(parts).all()
            or min(a.min(), b.min()) <= -1 or not np.isfinite(power) or power <= 0):
        raise ValueError("Invalid return series or linking exponent")
    delta = b-a
    np.testing.assert_allclose(parts.sum(axis=1), delta, atol=1e-10, rtol=0)
    log_delta = np.log1p(delta/(1+a))
    factor = np.divide(log_delta, delta, out=1./(1+a), where=delta != 0)
    shift = power*log_delta.sum()
    base = np.exp(power*np.log1p(a).sum())
    scale = base*power*(np.expm1(shift)/shift if shift != 0 else 1.)
    result = (factor @ parts)*scale
    expected = np.prod(1+b)**power-np.prod(1+a)**power
    if not np.isfinite(result).all() or abs(result.sum()-expected) > 1e-9*max(1., abs(expected)):
        raise ArithmeticError("Linked active contributions differ from the compound return gap")
    return result


def effects(a, b, market, annual, short=False):
    days = pd.DatetimeIndex(a.date)
    bench = market.reindex(days)
    parts = split_daily(a, b, bench)
    x, y = a.return_net.to_numpy(), b.return_net.to_numpy()
    power = 1. if short else annual/len(x)
    values = link_difference(x, y, parts, power)
    original, revised = (np.prod(1+z)**power-1 for z in (x, y))
    result = dict(zip(PARTS, values), start=days[0], end=days[-1], observations=len(x),
                  measure="total_return" if short else "annualized_return",
                  baseline_return=original, revised_return=revised, difference=revised-original)
    # 同波动率对照不加杠杆。按日固定比例持有股票策略及零收益现金，不另计再平衡费用。
    vx, vy = x.std(ddof=1), y.std(ddof=1)
    common = min(vx, vy)
    variance = bench.var(ddof=1)
    if common <= 0 or variance <= 0 or not np.isfinite([vx, vy, variance]).all():
        raise ValueError("Zero variance in matched comparison")
    for label, z, scale in (("baseline", x, common/vx), ("revised", y, common/vy)):
        result[label+"_scale"] = scale
        result[label+"_matched"] = np.prod(1+scale*z)**power-1
        result[label+"_beta"] = np.cov(z, bench.to_numpy(), ddof=1)[0, 1]/variance
    result["matched_difference"] = result["revised_matched"]-result["baseline_matched"]
    return result


def check_plan(t, policy):
    """实际成交可偏离目标。这里只核对同一持仓、同一信号下的下单计划。"""
    if policy not in ("low_turnover", "guarded"):
        return
    cols = ["reserve_plan_turnover", "minimum_plan_turnover", "plan_turnover",
            "saved_plan_turnover", "score_change", "weighted_vol_change", "matched_pairs"]
    if (not np.isfinite(t[cols]).all().all() or (t[cols[:4]] < -1e-10).any().any()
            or (t.plan_turnover < t.minimum_plan_turnover-1e-10).any()
            or (t.plan_turnover > t.reserve_plan_turnover+1e-10).any()):
        raise ArithmeticError("Order cancellation does not respect its turnover bounds")
    np.testing.assert_allclose(t.saved_plan_turnover, t.reserve_plan_turnover-t.plan_turnover, atol=1e-10, rtol=0)
    if (t.matched_pairs < 0).any() or ((t.matched_pairs % 1) != 0).any():
        raise ValueError("Invalid number of cancellation pairs")
    if policy == "low_turnover":
        np.testing.assert_allclose(t.matched_pairs, 0., rtol=0, atol=0)
        np.testing.assert_allclose(t.minimum_plan_turnover, t.plan_turnover, atol=1e-10, rtol=0)
    elif ((t.score_change < -1e-10).any() or (t.weighted_vol_change > 1e-10).any()
          or ((t.matched_pairs == 0) & (t.saved_plan_turnover > 1e-10)).any()):
        raise ArithmeticError("Guarded plan lost score or increased its weighted volatility")


def simulate(inputs, spec, start, end):
    paths, logs = {}, {}
    for policy in RULES:
        d, t = replay_period(inputs, spec, policy, start, end)
        check_plan(t, policy)
        paths[policy], logs[policy] = d, t
    return paths, logs


def compare_window(paths, logs, bench, cfg, sample, keys):
    rows, pairs = [], []
    short = sample in ("bridge", "recent")
    for policy in RULES:
        d, t = paths[policy], logs[policy]
        stats = summarize(d, t, cfg, sample)
        rows.append(dict(keys, sample=sample, policy=policy, **stats))
    for before, after in PAIRS:
        base, new = paths[before], paths[after]
        diff = effects(base, new, bench, cfg["annual_trading_days"], short)
        pairs.append(dict(keys, sample=sample, baseline=before, revised=after, **diff,
                          mean_turnover_change=logs[after].turnover.mean()-logs[before].turnover.mean(),
                          mean_holdings_change=new.holdings.mean()-base.holdings.mean(),
                          fee_rate_sum_change=(new.trading_cost/new.prior).sum()-(base.trading_cost/base.prior).sum()))
    return rows, pairs


def continuous(inputs, bench, market, base, fee):
    rows, results, orders = [], [], []
    spec = dict(base, cost_bps=fee)
    cfg = dict(r.DEFAULT_CONFIG, initial_capital_rmb=spec["initial_capital"])
    for origin, start in (("history", FIRST), ("course", "2018-01-01")):
        keys = dict(market=market, cost_bps=fee, origin=origin)
        paths, logs = simulate(inputs, spec, start, str(inputs[-1][0].dates[-1].date()))
        for policy in ("low_turnover", "guarded"):
            orders.append(logs[policy].assign(**keys, policy=policy))
        periods = segment_dates(paths["original"].date)
        months = segment_dates(logs["original"].date)
        for sample in (*SEGMENTS[origin], "through_2025"):
            if sample == "through_2025" and origin == "course":
                continue
            days = periods != "recent" if sample == "through_2025" else periods == sample
            keep = months != "recent" if sample == "through_2025" else months == sample
            subset, pairs = compare_window({k: v[days] for k, v in paths.items()},
                                           {k: v[keep] for k, v in logs.items()}, bench, cfg, sample, keys)
            rows.extend(subset)
            results.extend(pairs)
    return pd.DataFrame(rows), pd.DataFrame(results), pd.concat(orders, ignore_index=True)


def launches(inputs, bench, market, base, fee):
    rows = []
    for year, capital in product(YEARS, CAPITAL):
        spec = dict(base, cost_bps=fee, initial_capital=capital)
        cfg = dict(r.DEFAULT_CONFIG, initial_capital_rmb=capital)
        keys = dict(market=market, capital_rmb=capital, cost_bps=fee, year=year)
        paths, trades = simulate(inputs, spec, f"{year}-01-01", f"{year+2}-12-31")
        accounts, pairs = compare_window(paths, trades, bench, cfg, "launch", keys)
        lookup = {row["policy"]: row for row in accounts}
        for item in pairs:
            old, new = (lookup[item[key]] for key in ("baseline", "revised"))
            if (old["rebalances"] != 36 or new["rebalances"] != 36
                    or old["starting_assets_rmb"] != capital or new["starting_assets_rmb"] != capital):
                raise ValueError("Cohort must begin in cash and include exactly 36 rebalances")
            for label in ("max_drawdown", "sharpe_rf0", "mean_abs_gap", "mean_turnover",
                          "mean_stock_weight", "annualized_volatility"):
                item[label+"_change"] = new[label]-old[label]
            rows.append(item)
    return pd.DataFrame(rows)


def launch_summary(frame):
    keys = ["market", "capital_rmb", "cost_bps", "baseline", "revised"]
    rows = []
    for k, group in frame.groupby(keys):
        if sorted(group.year) != list(YEARS):
            raise ValueError("Incomplete or repeated launch years")
        for first in (2006, 2009):
            sample = group[group.year >= first]
            stats = dict(zip(keys, k), first_launch=first, pairs=len(sample))
            for label, field, sign in (("less_turnover", "mean_turnover_change", -1),
                                       ("lower_fees", "fee_rate_sum_change", -1),
                                       ("higher_return", "difference", 1),
                                       ("higher_matched_return", "matched_difference", 1),
                                       ("smaller_drawdown", "max_drawdown_change", 1),
                                       ("higher_sharpe", "sharpe_rf0_change", 1),
                                       ("smaller_gap", "mean_abs_gap_change", -1)):
                stats[label] = int((sign*sample[field] > 1e-9).sum())
                stats["median_"+field] = sample[field].median()
            rows.append(stats)
    return pd.DataFrame(rows)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    r.write_json(output/"turnover.json", {"passed": False})
    base = next(s for s in r.make_specs(r.DEFAULT_CONFIG) if s["strategy"] == CANDIDATE)
    records = []
    for market in MARKETS:
        inputs = tuple(prepare(data, market, followup=True))
        bench = market_returns(inputs)
        for fee in COSTS:
            records.append((*continuous(inputs, bench, market, base, fee),
                            launches(inputs, bench, market, base, fee)))
            print(f"Completed {market} at {fee} bps with four policies.", flush=True)
        del inputs
    history, comparison, orders, cohorts = (pd.concat(items, ignore_index=True) for items in zip(*records))
    summary = launch_summary(cohorts)
    if (len(cohorts) != len(YEARS)*len(CAPITAL)*len(MARKETS)*len(COSTS)*len(PAIRS)
            or history.duplicated(["market", "origin", "cost_bps", "sample", "policy"]).any()):
        raise ValueError("Incomplete or duplicated turnover study")
    for label, table in (("comparison", history), ("effects", comparison), ("orders", orders),
                         ("launches", cohorts), ("summary", summary)):
        r.save_csv(table, output/f"turnover_{label}.csv")
    r.write_json(output/"turnover.json", {
        "passed": True, "policies": list(RULES), "strategy": CANDIDATE, "starting_years": list(YEARS),
        "sources": [describe(Path(__file__).with_name(k+".py")) for k in ("turnover", "capacity", "cohorts")],
        "inputs": [describe(data/f"{k}.npz") for k in ("market", "history", "transfer", "auctions", "forward", "followup")],
        "accounts": len(YEARS)*len(CAPITAL)*len(MARKETS)*len(COSTS)*len(RULES),
        "paired_windows": len(cohorts), "orders": len(orders), "effects": len(comparison),
        "scope": "Retrospective. Overlapping launch windows, no extra impact or product fees.",
        "benchmark": "Daily equal weight within prior eligible stocks. Explanatory only.",
        "risk": "Weighted trailing stock volatility is a signal-date bound, not realized portfolio risk.",
        "matching": "Post-hoc constant cash dilution of the more volatile daily return series. No leverage."})
    print(f"See {(output/'turnover_summary.csv').resolve()}")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=project/"results_turnover")
    args = parser.parse_args()
    study(project/"data", args.output_dir)
