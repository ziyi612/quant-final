"""部分成交的风险预算。在项目根目录运行 python code/fill_risk.py。

沿用 18% 年化波动预算和 63、252 个交易日窗口。对比原策略、按历史波动率缩放、
按正负收益分开预算并复核补买，以及按可能成交范围复核两次买单。原策略和逐段剔除
策略分别从同样的资金和日历开始。设计时已看过各段表现，所有结果均为历史探索。

对每个历史交易日，先算出保留仓位的中心化损益。买入数量未知时，最差端点为只成交
负收益股票，另一端点为只成交正收益股票。逐日取绝对值较大者，平方求和后开方。
各日允许不同的成交组合，所得上界覆盖任一固定的部分成交组合，也可能偏保守。
两段历史窗口都须达标。最小和最大持仓随缩放系数线性变化，风险约束对应凸集。
卖出只按信号日额度估算，未成交的卖单、隔夜价格变化与历史之外的行情会使实仓超出预算。
首日收盘后按已成交的实际仓位复核补买。按最高委托价预留交易费。补买只能缩量，不垫资。
若首尾两种方案均超限，执行仅卖出的保守方案。未据此排除中间可能存在的可行解。

fill_comparison.csv 列示原账户及三种风险方案。history 从 2005 年 2 月连续运行到 2025 年底，
course 从 2018 年空仓开始并延续至 2026 年 6 月 2 日，cash 从 2026 年空仓开始。
同一账户的不同区间可能重叠。gap 相对同选股、同起点、同费率原组合。matched_gap 将波动
较高的一方与零收益现金按事后确定的比例混合，只用于解释，未计混合成本。2026 年不年化。
fill_daily.csv 为日账。fill_orders.csv 列示两次委托的缩量比例和预算，planned_bound 与
second_projected_bound 是各方法自己的上界。original 和 volatility 的上界仅作旁观记录。
filled_volatility 统一按第二日收盘实仓在原信号窗口重估，over_budget 是超过 18% 的次数。
交接时只对带入旧仓缺失的窗口前缀按两库首个重合价换基，列明股票数与补值数。成交与选股
只读原行情。收益已扣交易费，未计产品费或额外冲击。日线与次日开盘不能还原成交排队。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import history as h
import persistence as p
import persistence_forward as pf
import research as r
import risk
from continuity import handoff, metrics
from followup import END
from market_data import describe
from settlement import replay
from turnover import effects, market_returns

POLICIES = ("original", "volatility", "recheck", "interval")
ARMS = (p.CANDIDATE, "both")
WINDOWS = (r.DEFAULT_CONFIG["volatility_window"], r.DEFAULT_CONFIG["history_window"])
ANNUAL = r.DEFAULT_CONFIG["annual_trading_days"]
LIMIT = r.DEFAULT_CONFIG["annual_risk_budget"]
KEYS = ["market", "origin", "arm", "cost_bps", "policy"]


def centered_returns(prices, windows=WINDOWS, annual=ANNUAL):
    if (prices.ndim != 2 or not np.isfinite(prices).all() or (prices <= 0).any() or annual <= 0
            or not windows or min(windows) < 2 or len(prices) <= max(windows)):
        raise ValueError("Incomplete trailing return panel")
    x = prices[1:]/prices[:-1]-1
    return tuple((x[-w:]-x[-w:].mean(axis=0))*np.sqrt(annual/(w-1)) for w in windows)


def volatility(samples, weights):
    return max(float(np.linalg.norm(x @ weights)) for x in samples)


def fill_limit(samples, base, keep, buys, gross, budget, fee0=0., slope=0.):
    """缩放 a 时，持仓范围为 [base+a*keep, base+a*(keep+buys)]，费用占净值的上限为 fee0+a*slope。"""
    if (base.ndim != 1 or not samples
            or any(x.ndim != 2 or x.shape[1] != len(base) or not len(x)
                   or not np.isfinite(x).all() for x in samples)
            or any(z.shape != base.shape or not np.isfinite(z).all() or (z < 0).any() for z in (base, keep, buys))
            or not np.isfinite([gross, budget, fee0, slope]).all() or not 0 <= gross <= 1+1e-10
            or budget <= 0 or min(fee0, fee0+slope) < -1e-12 or max(fee0, fee0+slope) >= 1):
        raise ValueError("Invalid holdings, risk panel or fees")
    lines = []
    for x in samples:
        fixed, known = x @ base, x @ keep
        lines.append((fixed, known+np.minimum(x, 0.) @ buys, known+np.maximum(x, 0.) @ buys))
    start, increment = base.sum(), keep.sum()+buys.sum()

    def estimate(a):
        net = 1.-fee0-a*slope
        upper = max(np.linalg.norm(np.maximum(np.abs(b+a*lo), np.abs(b+a*hi))) for b, lo, hi in lines)
        return float(upper/net), float((start+a*increment)/net)

    def allowed(a):
        bound, weight = estimate(a)
        return bound <= budget+1e-12 and weight <= gross+1e-12

    # 即使基点超限，完整委托也可能因分散风险而可行。中间段不作全局不可行断言。
    if allowed(1.):
        return 1., True, *estimate(1.)
    if not allowed(0.):
        return 0., False, *estimate(0.)
    lo, hi = 0., 1.
    for _ in range(40):
        mid = (lo+hi)/2
        if allowed(mid):
            lo = mid
        else:
            hi = mid
    return lo, True, *estimate(lo)


class Interval:
    """对可卖出的旧仓和可能部分成交的买单分别建模。"""
    def __init__(self, fee):
        if not 0 <= fee < 1:
            raise ValueError("Invalid transaction cost")
        self.fee = fee
        self.log = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        if len(history) != signal.index+1:
            raise ValueError("Price history must stop at the signal")
        use = (target > 0) | (units > 0)
        marks = history[-max(WINDOWS)-1:, use]
        samples = centered_returns(marks)
        value = units[use]*marks[-1]
        wealth = value.sum()+cash
        current, capacity = value/wealth, limits[use]/(upper[use]*wealth)
        floor = np.maximum(current-capacity, 0.)
        full = np.clip(target[use], floor, current+capacity)
        keep = np.minimum(current, full)-floor
        buys = np.maximum(full-current, 0.)
        gross = target.sum()
        fee0 = self.fee*(upper[use] @ (current-floor))
        slope = self.fee*(upper[use] @ (buys-keep))
        scale, feasible, bound, weight = fill_limit(samples, floor, keep, buys, gross, LIMIT, fee0, slope)
        goal = full if scale == 1 else floor+scale*(keep+buys)
        if ((goal < floor-1e-12).any() or (goal > current+capacity+1e-12).any()
                or goal.sum() > 1+1e-10 or (not feasible and (goal > current+1e-12).any())):
            raise ArithmeticError("Invalid participation or reduced buy")
        result = np.zeros_like(target)
        result[use] = goal
        self.log.append(dict(signal_date=signal.date, scale=scale, feasible=int(feasible),
                             planned_bound=bound, planned_weight=weight, gross_budget=gross))
        self.pending = use, samples, gross
        return result

    def after_close(self, units, mark, cash, order, fee):
        use, samples, gross = self.pending
        if (self.fee != fee or ((~use) & ((units > 0) | (order.units > 0))).any()):
            raise ValueError("A second order changed the universe or costs")
        held = units[use]*mark[use]
        wealth = held.sum()+cash
        request = order.units[use]*order.ceiling[use]/wealth
        if (not np.isfinite(wealth) or wealth <= 0 or cash < -1e-12
                or abs(order.reserve-(1+fee)*request.sum()*wealth) > 1e-9
                or order.reserve > cash+1e-10):
            raise ValueError("Unfunded second order")
        scale, feasible, bound, weight = fill_limit(
            samples, held/wealth, np.zeros_like(held), request, gross, LIMIT, slope=fee*request.sum())
        self.log[-1].update(second_scale=scale, second_feasible=int(feasible),
                            pending_weight=request.sum(), second_projected_bound=bound,
                            second_projected_weight=weight)
        return replace(order, units=order.units*scale, reserve=order.reserve*scale)


def inputs(data, market):
    if market != "chinext":
        b, adv, prices = h.load(data/"history.npz", market)
        cfg = dict(r.DEFAULT_CONFIG, backtest_start=h.FIRST, backtest_end=h.LAST)
        ss = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]
        yield b, ss, prices, *p.signals_for(b, ss)[:2]
    b, ss, prices = pf.prepare(data, market)
    yield b, ss, prices, *p.signals_for(b, ss)[:2]


class AfterFills:
    """结算器于每日开头回传份额。只保存每个补买日收盘后的份额。"""
    def __init__(self, ss):
        self.day = ss[0].execute_index
        self.required = {s.execute_index+2 for s in ss}
        self.units = {}

    def append(self, units):
        if self.day in self.required:
            self.units[self.day] = units
        self.day += 1


def bridge_risk(old, new, end, units):
    """仅修复交接时旧仓窗口的前导缺失。按首个已知重叠价格换基，绝不改动原始行情。"""
    n = max(WINDOWS)+1
    start = end+1-n
    if (start < 0 or not np.array_equal(old.dates[-n:], new.dates[start:end+1])
            or units.shape != (len(new.codes),) or (units < 0).any() or not np.isfinite(units).all()):
        raise ValueError("Invalid history overlap or inventory")
    view = new.marks[start:end+1]
    ids = np.flatnonzero((units > 0) & (view <= 0).any(axis=0))
    if not len(ids):
        return new.marks, 0, 0
    loc = pd.Index(old.codes).get_indexer(new.codes[ids])
    if (loc < 0).any():
        raise ValueError("Missing security in risk history")
    result, fills = new.marks.copy(), 0
    for j, k in zip(ids, loc):
        known = np.flatnonzero(view[:, j] > 0)
        if not len(known) or (view[known[0]:, j] <= 0).any() or not np.isfinite(view[:, j]).all():
            raise ValueError("Only leading gaps can be bridged")
        q = known[0]
        prior = old.marks[-n:, k][:q+1]
        if not np.isfinite(prior).all() or (prior <= 0).any():
            raise ValueError("Unpriced risk history")
        result[start:start+q, j] = prior[:q]*(view[q, j]/prior[q])
        fills += q
    return result, len(ids), fills


def post_fill(b, ss, recorder, state, daily, marks):
    values = []
    for s in ss:
        i = s.execute_index+1
        q = state[0] if b.dates[i] == daily.date.iat[-1] else recorder.units[i+1]
        use = q > 0
        samples = centered_returns(marks[s.index-max(WINDOWS):s.index+1, use])
        value = b.marks[i, use]*q[use]
        nav = daily.nav.iat[i-ss[0].execute_index]
        values.append((volatility(samples, value/nav), value.sum()/nav))
    return np.asarray(values).T


def segment(source, start, end, arm, fee, policy, initial=None, former=None):
    b, signals, prices, forecasts, budgets = source
    ss = [s for s in signals if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    spec, _ = p.choice(arm, fee, budgets)
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end)
    rule = Interval(fee/10000) if policy == "interval" else risk.Budget(policy, cfg)
    marks, names, gaps = ((b.marks, 0, 0) if former is None
                          else bridge_risk(former, b, ss[0].index, initial[0]))

    def target(signal, history, *args):
        return rule(signal, marks[:len(history)], *args)

    target.after_close = rule.after_close
    collector = AfterFills(ss)
    daily, orders, state = replay(b, ss, forecasts, spec, cfg, prices, "next_open", initial,
                                  target_rule=target, opening_positions=collector)
    first = np.flatnonzero(~daily.date.dt.to_period("M").duplicated())
    h.check_funding(daily, orders, first, fee, daily.prior.iat[0], daily.cash_before.iat[0])
    log = pd.DataFrame(rule.log)
    if (not orders.signal_date.equals(log.signal_date) or not np.array_equal(orders.date, daily.date.iloc[first])
            or not np.array_equal(orders.completion, daily.date.iloc[first+1])
            or not np.array_equal(orders.signal_date.iloc[1:], daily.date.iloc[first[1:]-1])
            or (orders.max_participation > cfg["capacity_participation"]+1e-10).any()):
        raise ValueError("Invalid risk or auction calendar")
    observed, stock = post_fill(b, ss, collector, state, daily, marks)
    close = daily.iloc[first+1]
    np.testing.assert_allclose(stock, 1-close.cash/close.nav, atol=1e-10, rtol=0)
    if policy == "interval":
        for flag, prefix in (("feasible", "planned"), ("second_feasible", "second_projected")):
            good = log[flag].eq(1)
            if ((log.loc[good, prefix+"_bound"] > LIMIT+1e-10).any()
                    or (log.loc[good, prefix+"_weight"] > log.loc[good, "gross_budget"]+1e-10).any()):
                raise ArithmeticError("Risk certificate contradicts budget")
    # 两种上界的定义不同。统一用实际成交组合在相同信号日窗口的普通历史波动率比较。
    fields = ["scale", "feasible", "gross_budget", "planned_weight", "planned_bound", "second_scale",
              "second_feasible", "pending_weight", "second_projected_weight", "second_projected_bound"]
    t = pd.concat([orders, log[fields]], axis=1)
    t["filled_stock_weight"], t["filled_volatility"] = stock, observed
    t["bridged_names"], t["bridged_prices"] = 0, 0
    t.loc[t.index[0], ["bridged_names", "bridged_prices"]] = [names, gaps]
    return daily, t, state


def pathway(panels, origin, arm, fee, policy):
    current = panels[-1]
    if origin == "history":
        previous = panels[0]
        old, prior, (units, cash) = segment(previous, h.FIRST, h.LAST, arm, fee, policy)
        b, ss = current[:2]
        initial = handoff(previous[0], b, ss[0].index, units)[0], cash
        d, t, _ = segment(current, p.START, "2025-12-31", arm, fee, policy, initial, former=previous[0])
        np.testing.assert_allclose([old.nav.iat[-1], old.cash.iat[-1]], [d.prior.iat[0], d.cash_before.iat[0]],
                                   atol=1e-10, rtol=1e-12)
        return pd.concat([old, d], ignore_index=True), pd.concat([prior, t], ignore_index=True)
    start = p.PERIODS["course"][0] if origin == "course" else pf.START
    return segment(current, start, END, arm, fee, policy)[:2]


def sections(origin):
    if origin == "history":
        return (("archive", h.FIRST, "2014-12-31"), ("through_2025", h.FIRST, "2025-12-31"),
                ("course", "2018-01-01", "2025-12-31"))
    recent = ("recent", pf.START, END)
    return (("course", *p.PERIODS["course"]), recent) if origin == "course" else (recent,)


def market_study(data, market):
    panels = tuple(inputs(data, market))
    bench = market_returns([(b, ss, scores, op) for b, ss, op, scores, _ in panels])
    origins = ("course", "cash") if market == "chinext" else ("history", "course", "cash")
    results, audit, ledger = [], [], []
    for origin, arm, fee in product(origins, ARMS, COSTS):
        for policy in POLICIES:
            key = dict(market=market, origin=origin, arm=arm, cost_bps=fee, policy=policy)
            daily, t = pathway(panels, origin, arm, fee, policy)
            if policy == "original":
                reference = daily
            for sample, start, end in sections(origin):
                rows = daily.date.between(start, end)
                d, trades = daily[rows], t[t.date.between(start, end)]
                earlier = reference[reference.date.between(start, end)]
                short = sample == "recent"
                z = metrics(d, trades, r.DEFAULT_CONFIG, short)
                diff = effects(earlier, d, bench, ANNUAL, short)
                if short:
                    for label in ("annualized_return", "annualized_volatility", "sharpe_rf0"):
                        z.pop(label)
                results.append(dict(key, sample=sample, **z, measure=diff["measure"],
                                    gap=diff["difference"], matched_gap=diff["matched_difference"],
                                    first_failed=int((trades.feasible == 0).sum()),
                                    second_failed=int((trades.second_feasible == 0).sum()),
                                    over_budget=int((trades.filled_volatility > LIMIT+1e-9).sum()),
                                    first_reductions=int((trades.scale < 1-1e-9).sum()),
                                    second_reductions=int(((trades.second_scale < 1-1e-9) &
                                                           (trades.pending_weight > 1e-10)).sum()),
                                    mean_filled_volatility=trades.filled_volatility.mean(),
                                    peak_filled_volatility=trades.filled_volatility.max()))
            audit.append(t.assign(**key))
            ledger.append(daily.assign(**key))
    return pd.DataFrame(results), pd.concat(audit, ignore_index=True), pd.concat(ledger, ignore_index=True)


def check(results, orders, daily):
    """逐账户从现金和成交记录重算，跨库不停表；再按各统计区间复核收益差和回撤。"""
    expected = {(m, origin, arm, fee, policy)
                for m, origin, arm, fee, policy in product(p.MARKETS, ("history", "course", "cash"),
                                                           ARMS, COSTS, POLICIES)
                if not (m == "chinext" and origin == "history")}
    sample_keys = {(*k, label) for k in expected for label, _, _ in sections(k[1])}
    stats = results.set_index(KEYS+["sample"])
    ledgers = dict(tuple(daily.groupby(KEYS)))
    trades = dict(tuple(orders.groupby(KEYS)))
    if (set(ledgers) != expected or set(trades) != expected or not stats.index.is_unique
            or set(stats.index) != sample_keys):
        raise ValueError("Missing or duplicate account")
    annual_fields = ["annualized_return", "annualized_volatility", "sharpe_rf0"]
    if not results[annual_fields].isna().eq(results["sample"].eq("recent"), axis=0).all().all():
        raise ValueError("Annualization must be confined to long samples")
    for frame in (daily, orders, results.drop(columns=annual_fields), results[results["sample"] != "recent"]):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Nonfinite report field")
    sizes = {"history": 5081, "course": 2039, "cash": 97}
    calendars = {}
    for key, d in ledgers.items():
        _, origin, _, fee, _ = key
        t = trades[key]
        days = pd.DatetimeIndex(d.date)
        first = np.flatnonzero(~days.to_period("M").duplicated())
        if (not days.is_monotonic_increasing or not days.is_unique or len(days) != sizes[origin]
                or not days.equals(calendars.setdefault(origin, days))
                or not np.array_equal(days[first], t.date) or not np.array_equal(days[first+1], t.completion)
                or not np.array_equal(days[first[1:]-1], t.signal_date.iloc[1:])
                or (t.filled_volatility < 0).any()
                or ((t.bridged_prices > 0) & (t.signal_date != pd.Timestamp(h.LAST))).any()):
            raise ValueError("Inconsistent dates or risk measurements")
        h.check_funding(d, t, first, fee, 1., 1.)
        for sample, start, end in sections(origin):
            row = stats.loc[(*key, sample)]
            base = stats.loc[(*key[:-1], "original", sample)]
            sub, events = d[d.date.between(start, end)], t[t.date.between(start, end)]
            if (row.start != sub.date.iat[0] or row.end != sub.date.iat[-1]
                    or row.observations != len(sub) or row.rebalances != len(events)
                    or row.measure != ("total_return" if sample == "recent" else "annualized_return")):
                raise ValueError("Misaligned comparison window")
            nav = np.r_[sub.prior.iat[0], sub.nav]
            gain = np.prod(1+sub.return_net)
            power = 1. if sample == "recent" else ANNUAL/len(sub)
            np.testing.assert_allclose(
                [row.total_return, row.max_drawdown, row.gap, row.mean_filled_volatility,
                 row.peak_filled_volatility, row.over_budget, row[row.measure]],
                [nav[-1]/nav[0]-1, (nav/np.maximum.accumulate(nav)-1).min(),
                 gain**power-1-base[row.measure], events.filled_volatility.mean(),
                 events.filled_volatility.max(), (events.filled_volatility > LIMIT+1e-9).sum(),
                 gain**power-1], rtol=1e-10, atol=1e-10)
    return len(expected)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"fill_check.json"
    r.write_json(manifest, {"passed": False})
    batches = []
    for market in p.MARKETS:
        batches.append(market_study(data, market))
        print(f"Replayed two portfolios and four risk rules on {market}.", flush=True)
    results, orders, daily = (pd.concat(group, ignore_index=True) for group in zip(*batches))
    count = check(results, orders, daily)
    for label, frame in (("comparison", results), ("orders", orders), ("daily", daily)):
        r.save_csv(frame, output/f"fill_{label}.csv")
    r.write_json(manifest, {
        "passed": True, "accounts": count, "segments": len(results), "daily_rows": len(daily),
        "rebalances": len(orders), "windows": WINDOWS, "annual_budget": LIMIT, "policies": POLICIES,
        "scope": "Historical diagnostics. All periods previously observed. No guarantee on future risk.",
        "inputs": [describe(data/name) for name in (*pf.INPUTS, "history.npz")],
        "sources": [describe(path) for path in sorted(Path(__file__).parent.glob("*.py"))]})
    focus = results[(results.cost_bps == BPS) & (results.arm == p.CANDIDATE)
                    & ((results["sample"] == "through_2025") |
                       ((results.origin == "course") & (results["sample"] == "course")))]
    cols = ["market", "origin", "policy", "annualized_return", "annualized_volatility",
            "max_drawdown", "over_budget", "rebalances"]
    print(focus[cols].round(4).to_string(index=False))
    print(f"See {(output/'fill_comparison.csv').resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output-dir", type=Path, default=root/"results_fill_risk")
    study(root/"data", parser.parse_args().output_dir)
