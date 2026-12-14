"""把未来需要卖出的总持仓纳入今天的股票优化。运行 python code/exit_budget.py。

沿用 Guarded 的股票排序、收益校准、选股只数、资金、费用、交易方式和原始风险参照。
不另学参数。day 对总持仓应用原来一天的流动性上限。week 使用信号日之前（含
当日）一年中可交易起点之后连续五天的逐日可卖股数，允许至多 5% 情形不能完全退出。
exit_budget 取两种限额中较低的一项。停牌、跌停、均额缺失、不能卖掉的旧仓均保留其不利后果。
最初的 all_week、all_starts 分别对应 week 和 exit_budget，计入所有窗口起点。发现
历史停牌后连续多日缺少 20 日均额，产生了大量现实中无法新买的起点，再追加条件估计。
只用起点当天可见的交易状态和历史均额筛选，之后任一天无法卖出仍然计入。
上限对本次发单生效；无法按计划出售时，实际持仓仍有可能超过上限。

逐日估计采用上一收盘已知的 20 日均额、报价上限及原资金参与率。按窗口起点估值把
分日可卖股数换回资产占比。不假定将来会重现这些价格与深度。目标缩减的部分优先在
同一份名单内重新分配；若仍有剩余，不借此提高两只基金的初始额度。上下限变化后
股票优化重算，股基联合风险和两轮成交保护仍用旧股票参照作为上限依据。

每个账户按真实模拟成交重新结算。在两轮成交后另用接下来五天的实际行情模拟清仓，
不把这项事后诊断反馈给账户。保持初始持仓，不因之后的例行换仓改变清仓试验。
effects.csv 将两组实际股票损益差拆成仓位和持股构成差。分别报告年化对数差、原账户
最大回撤区间的对数差、原账户最差 5% 日子的日均差。两组取相同日期，不能将峰谷区间内
的差值当作两账户最大回撤之差。分解是账面归因，不是新的交易策略或因果证明。
没有按已知危机日期切换规则。所有样本是探索性复验，风险上限不保证未来成交和回撤。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import auction_bands, REFORM
import balanced_study as study
import funds
import net_portfolio as net
import research
import risk_watch as watch
import rotation


METHODS = ("guarded", "day", "all_week", "all_starts", "week", "exit_budget")


def sellable(prior, close, status, capacity, bands, after, participation):
    """按前收盘已知均额下单，在当日收盘检验能否卖出。金额按人民币计算。"""
    ratio = np.divide(close, prior, out=np.zeros_like(prior), where=prior > 0.)
    wide = np.where(after, bands[1], bands[0])
    special = (status == 3) & ~(after & bands[2])
    cfg = research.DEFAULT_CONFIG
    limit = np.where(bands[3], .298, np.where(wide, cfg["star_limit_proxy"],
                     np.where(special, cfg["st_limit_proxy"], cfg["mainboard_limit_proxy"])))
    upper = np.where(bands[3], 1.3, np.where(wide, 1.2, 1.1))
    sale = (status > 0) & (ratio > 1.-limit) & (ratio <= upper) & (prior > 0.)
    cash = capacity.astype(float)*100_000.*participation
    return np.divide(cash, upper*prior, out=np.zeros_like(cash), where=sale)


def windows(marks, status, capacity, bands, dates, participation):
    """第 t 行为在 t 收盘后开始出售，未来 5 天合计可卖出的 t 日市值（元）。"""
    if (marks.ndim != 2 or len(marks) < 6 or marks.shape != status.shape or marks.shape != capacity.shape
            or len(dates) != len(marks) or len(bands) != 4 or any(v.shape != marks.shape[1:] for v in bands)
            or not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans
            or not 0. < participation <= 1. or not np.isfinite(marks).all() or (marks < 0.).any()
            or not np.isin(status, [0, 1, 3]).all() or not np.isfinite(capacity).all() or (capacity < 0.).any()):
        raise ValueError("Unaligned liquidation history")
    units = sellable(marks[:-1], marks[1:], status[1:], capacity[:-1], bands,
                     (dates[1:] >= REFORM)[:, None], participation)
    amount = np.lib.stride_tricks.sliding_window_view(units, 5, axis=0).sum(axis=2)*marks[:-5]
    if (amount < 0.).any() or not np.isfinite(amount).all():
        raise ArithmeticError("Invalid simulated sale capacity")
    return amount


def stress(marks, status, capacity, bands, dates, participation, *, conditional=True):
    if len(marks) != 253:
        raise ValueError("Need known history ending at the signal close")
    paths = windows(marks, status, capacity, bands, dates, participation)
    if not conditional:
        k = int(np.floor(.05*len(paths)))
        return np.partition(paths, k, axis=0)[k]
    # 一列对应一只股票。只用起点收盘时能观察到的信息。没有可比历史则不新增。
    available = (capacity[:-5] > 0.) & (status[:-5] == 1) & (marks[:-5] > 0.)
    count = available.sum(axis=0)
    rank = count//20
    sorted_paths = np.sort(np.where(available, paths, np.inf), axis=0)
    return np.where(count > 0, sorted_paths[rank, np.arange(len(rank))], 0.)


class Equity(net.Policy):
    """原有成交限额仍管当天股数，新增约束管期望持有的总金额。"""

    def __init__(self, forecasts, table, capital, fee, inputs, codes, dates, severe, method):
        super().__init__(forecasts, table, study.u.count(capital), fee/10000.)
        if (method not in METHODS[1:] or inputs.capacity.shape != (len(dates), len(codes)-2)
                or inputs.capacity.shape != inputs.status.shape):
            raise ValueError("Invalid liquidation policy or stock history")
        self.inputs, self.dates = inputs, dates
        self.bands = auction_bands(codes[:-2])
        self.participation = .025 if severe else .05
        self.capital, self.method = capital, method
        self.diagnostics = []

    def weekly(self, s, history, idx):
        known = slice(s.index-252, s.index+1)
        return stress(history[known, idx], self.inputs.status[known, idx], self.inputs.capacity[known, idx],
                      tuple(v[idx] for v in self.bands), self.dates[known], self.participation,
                      conditional=not self.method.startswith("all_"))

    def upper_bounds(self, signal, idx, target, stranded, lo, hi):
        if self.limit is None:
            return hi
        return np.maximum(lo, np.minimum(hi, self.limit))

    def __call__(self, s, history, units, cash, target, limits, upper):
        self.limit = None
        baseline = super().__call__(s, history, units, cash, target, limits, upper)
        anchor = self.reference
        i = s.index
        if i < 252 or len(history) != i+1 or self.dates[i] != s.date or target[-2:].any():
            raise ValueError("Unexpected liquidation signal")
        idx = np.flatnonzero(target > 0.)
        values = history[-1]*units
        nav = cash+values.sum()
        frozen = np.maximum(values-limits/upper, 0.)/nav
        self.room = max(0., 1.-np.maximum(baseline[:-2], frozen[:-2]).sum())
        day = limits[idx]/upper[idx]/nav
        known = slice(i-252, i+1)
        available = (self.inputs.capacity[known, idx][:-5] > 0) & (self.inputs.status[known, idx][:-5] == 1)
        week = self.weekly(s, history, idx)/(nav*self.capital)
        self.limit = day if self.method == "day" else (
            week if self.method in ("week", "all_week") else np.minimum(day, week))
        allowed = np.maximum(self.limit, frozen[idx])
        clipped = np.maximum(baseline[idx]-allowed, 0.)
        planned = baseline
        if clipped.max() > 1.e-12:
            self.audit.pop()
            planned = super().__call__(s, history, units, cash, target, limits, upper)
            self.reference = anchor
        old = np.maximum(baseline, frozen)
        new = np.maximum(planned, frozen)
        residual = np.maximum(new[idx]-allowed, 0.)
        if residual.max() > 1.e-10 or new.sum() > old.sum()+1.e-9:
            raise ArithmeticError("Reallocation raised budget or violated exit constraint")
        self.diagnostics.append(dict(signal_date=s.date, trimmed=clipped.sum(), affected=int((clipped > 1.e-12).sum()),
                                     released=np.maximum(baseline-planned, 0.).sum(),
                                     redistributed=np.maximum(planned-baseline, 0.).sum(), before=old.sum(),
                                     after=new.sum(), unavoidable=np.maximum(frozen[idx]-self.limit, 0.).sum(),
                                     day_limited=int((day < week).sum()), week_limited=int((week <= day).sum()),
                                     available_starts=int(available.sum()), possible_starts=int(available.size),
                                     zero_limit=int((self.limit == 0.).sum()), excess=residual.max()))
        return planned


class Ledger(watch.Positions):
    def __init__(self, prepared, table, inputs, capital, fee, severe, method, pending, *, equity=None):
        (b, _, _, fs, _), series = prepared
        super().__init__(series, fs, table, capital, fee, True, severe)
        if equity is not None:
            if method != "exit_budget" or not isinstance(equity, Equity):
                raise ValueError("Incompatible liquidation policy")
            self.equity = equity
        elif method != "guarded":
            self.equity = Equity(fs, table, capital, fee, inputs, b.codes, b.dates, severe, method)
        self.tracker = pending
        self.method = method

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        self.opening_gain = daily.set_index("date").intraday

    def defensive_limits(self, room):
        if self.method != "guarded":
            room = min(room, self.equity.room)
        return super().defensive_limits(room)

    def __call__(self, s, history, units, cash, target, limits, upper):
        goal = super().__call__(s, history, units, cash, target, limits, upper)
        if self.tracker is not None:
            self.tracker.set_goal(s.index, units, cash, history[-1], goal)
        return goal


def account(prepared, table, inputs, group, state, job, rates, method, *, auction=None, tracker=None, equity=None):
    _, start, end, capital, fee, severe = job
    ledger = Ledger(prepared, table, inputs, capital, fee, severe, method, tracker, equity=equity)
    d, t = rotation.account(prepared, group, state, start, end, capital, fee, severe, rates,
                            model="net", joint=ledger, buy_policy=ledger.reserve, between=tracker, auction=auction)
    b = prepared[0][0]
    ledger.measure(b.marks, d, t)
    obs = watch.inspect(prepared, inputs, ledger, d, t, capital, severe)
    if (d.cash.min() < -1.e-10 or (t.risk_excess > 1.e-10).any() or d.index[-1].year > 2025
            or t.max_participation.max() > (.025 if severe else .05)+1.e-10):
        raise ArithmeticError("Unfunded order or breached risk")
    d["small"] = obs.small_value
    return d, t, ledger, obs


def ex_post(b, inputs, ledger, daily, capital, severe):
    """后续价格只在全部交易结算后读取。清仓压力按原成交额模型逐日更新。"""
    bands = auction_bands(b.codes[:-2])
    residuals = []
    for slot in ledger.tickets:
        date = daily.index[slot-1]
        if slot+5 > len(daily):
            continue
        i = b.dates.get_loc(date)
        shares = ledger.shares[slot][:-2]
        idx = np.flatnonzero(shares)
        window = slice(i, i+6)
        holdings = shares[idx]*b.marks[i, idx]
        wealth = daily.cash.iat[slot-1]+daily.stock.iat[slot-1]+daily.gold.iat[slot-1]+daily.bond.iat[slot-1]
        possible = windows(b.marks[window, idx], inputs.status[window, idx], inputs.capacity[window, idx],
                           tuple(a[idx] for a in bands), b.dates[window], .025 if severe else .05)[0]/capital
        residuals.append(dict(date=date, equity=holdings.sum()/wealth,
                              remaining=np.maximum(holdings-possible, 0.).sum()/wealth))
    result = pd.DataFrame(residuals)
    if result.empty or (result.remaining > result.equity+1.e-10).any() or result.date.duplicated().any():
        raise ArithmeticError("Insufficient liquidation observations")
    return result


def legs(b, ledger, d):
    """成交全部结束后，用逐日期初股数重建股票持有损益，开盘补买收益另列。"""
    ix = b.dates.get_indexer(d.index)
    if ix[0] <= 0 or not (np.diff(ix) == 1).all() or len(ledger.shares) != len(d)+1:
        raise ArithmeticError("Missing opening positions")
    stock = []
    for i, units in zip(ix, ledger.shares[:-1], strict=True):
        closed = b.out[:-2] <= b.dates[i].to_datetime64()
        last = np.where(closed, 0., b.marks[i, :-2])
        stock.append(units[:-2]@(last-b.marks[i-1, :-2]))
    etfs = np.asarray(ledger.units)*(ledger.series.price[ix]-ledger.series.price[ix-1])
    equity = d.nav+d.interest
    prior = equity.shift(fill_value=1.)
    pnl = pd.DataFrame(dict(holding=stock, gold=etfs[:, 0], bond=etfs[:, 1], income=d.entitlement,
                            opening=ledger.opening_gain, cost=-d.trading_cost,
                            repo=d.interest.diff().fillna(d.interest.iat[0])), index=d.index)
    np.testing.assert_allclose(pnl.sum(axis=1), equity-prior, atol=1.e-10, rtol=0.)
    return pnl.div(prior, axis=0).assign(weight=d.stock.shift(fill_value=0.)/prior, net=equity/prior-1.)


def effects(base, trial):
    """股票损益差以两组平均权重和平均单位收益对称分解。只有一组持股时归到仓位。"""
    if not base.index.equals(trial.index) or not base.index.is_unique or not len(base):
        raise ValueError("Inconsistent return dates")
    a, b = base.weight.clip(lower=0.), trial.weight.clip(lower=0.)
    left = base.holding/a.where(a > 1.e-10)
    right = trial.holding/b.where(b > 1.e-10)
    r = left.fillna(right).fillna(0.)
    s = right.fillna(left).fillna(0.)
    diff = (trial-base)[["gold", "bond", "income", "opening", "cost", "repo"]].copy()
    diff["exposure"] = (b-a)*(s+r)/2.
    diff["composition"] = (b+a)*(s-r)/2.
    change = (trial.net-base.net).to_numpy()
    np.testing.assert_allclose(diff.sum(axis=1), change, rtol=0., atol=1.e-10)
    # 通过 log1p 避免两个相近对数相减的消差。两边日收益相同时取导数。
    denominator = 1.+base.net.to_numpy()
    growth = np.log1p(change/denominator)
    factor = np.divide(growth, change, where=change != 0., out=1./denominator)
    log = diff.mul(factor, axis=0)
    original = np.r_[1., (1.+base.net.to_numpy()).cumprod()]
    low = int(np.argmin(original/np.maximum.accumulate(original)))
    high = int(np.argmax(original[:low+1]))
    k = int(np.ceil(.05*len(base)))
    tail = np.argsort(base.net.to_numpy(), kind="stable")[:k]
    rows = []
    for name, sub, scale, expected in (
            ("annual_log", log, 252./len(log), growth.sum()),
            ("original_drawdown_log", log.iloc[high:low], 1., growth[high:low].sum()),
            ("original_tail_mean", diff.iloc[tail], 1./k, change[tail].sum())):
        row = sub.sum()*scale
        if not np.isfinite(row).all() or abs(row.sum()-expected*scale) > 1.e-8:
            raise ArithmeticError("Failed to decompose account difference")
        rows.append(dict(measure=name, days=len(sub), total=row.sum(), **row.to_dict()))
    return pd.DataFrame(rows)


def compare(book, series, plans, job):
    panel, table, group, inputs, profiles = book
    sample, start, _, capital, fee, severe = job
    state = study.consensus(panel, profiles, start)
    prepared = funds.append(panel, series)
    key = dict(sample=sample, capital=capital, cost_bps=fee, severe=severe)
    rows, schedules, histories, stress_cases, pairs, attribution = [], [], [], [], [], []
    for method in METHODS:
        d, t, ledger, obs = account(prepared, table, inputs, group, state, job, plans[0] if plans else None, method)
        exits = ex_post(prepared[0][0], inputs, ledger, d, capital, severe)
        components = legs(prepared[0][0], ledger, d)
        if method == "guarded":
            baseline = d
            original = components
            dates = exits.date
        else:
            audit = pd.DataFrame(ledger.equity.diagnostics)
            if not audit.signal_date.equals(t.signal_date) or not dates.equals(exits.date):
                raise ArithmeticError("Inconsistent signal or liquidation calendar")
            attribution.append(effects(original, components).assign(**key, rule=method))
            schedules.append(audit.assign(**key, rule=method))
            pairs.append(dict(**key, rule=method, **study.base.compare(baseline, d, capital)))
        rows.append(dict(**key, rule=method, **study.ledger.describe(d, capital),
                         small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
                         alerts=int((obs.alert & obs.age.ge(2)).sum()), left1=obs.left1.mean(),
                         left5=obs.left5.mean(), peak_left5=obs.left5.max(), realized5=exits.remaining.mean(),
                         peak_realized5=exits.remaining.max(), realized_cases=len(exits)))
        stress_cases.append(exits.assign(**key, rule=method))
        histories.append(d.join(obs[["age", "live_excess", "left1", "left5"]]).reset_index().assign(**key, rule=method))
    return dict(accounts=pd.DataFrame(rows), scheduled=pd.concat(schedules), daily=pd.concat(histories),
                liquidation=pd.concat(stress_cases), comparisons=pd.DataFrame(pairs), effects=pd.concat(attribution))


def finish(parts, output):
    tables = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
    keys = ["sample", "capital", "cost_bps", "severe", "rule"]
    cases = [(j[0], *j[3:]) for s in ("crisis", "archive", "regular", "jitter") for j in watch.cases(s)]
    for k, t in tables.items():
        extra = ["date"] if k in ("daily", "liquidation") else ["signal_date"] if k == "scheduled" else []
        if k == "effects":
            extra = ["measure"]
            if len(t) != 3*len(cases)*(len(METHODS)-1):
                raise ArithmeticError("Incomplete attribution")
        arms = METHODS[1:] if k in ("scheduled", "comparisons", "effects") else METHODS
        if (t.duplicated(keys+extra).any() or sorted(t[keys].drop_duplicates().itertuples(index=False, name=None))
                != sorted((*case, rule) for case in cases for rule in arms)):
            raise ArithmeticError("Incomplete exit comparison")
    x = tables["scheduled"]
    if (x.excess.gt(1.e-10).any() or (x.after > x.before+1.e-9).any()
            or (x.redistributed > x.released+1.e-9).any() or (x.trimmed > x.released+1.e-9).any()):
        raise ArithmeticError("Unexpected risk allowance")
    study.base.save(tables, output)
    print(tables["accounts"].to_string(index=False))
    return tables


def run(data, output):
    parts = []
    for book, series, plans, job, _ in watch.books(data):
        parts.append(compare(book, series, plans, job))
        print(*job, flush=True)
    return finish(parts, output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_exit_budget")
    opts = parser.parse_args()
    run(opts.data, opts.output)
