"""长短期市场广度与仓位。项目根目录运行 python run.py --regime。

以 7fc283a 的 tilt + dual 为基准。三种策略保留相同的选股、留仓、波动率加权和成交规则。
B 取已有的双广度仓位，t = 2B−1。f 取全体合格股和最小市值五分之一当中较低的短期上涨比例。
主方案逐股用最近 21 个交易日的对数收益，每次剔除一天，所有删法均上涨计一票，
均下跌计零票，其他计半票。raw 直接看同一区间的涨跌，为短期信号的对照。

中长期强时，短期转弱会使仓位从满仓向半仓收缩。中长期弱时，短期反弹时多留现金，
普跌后允许有限回补。两条规则的权重取 t 和 1−t，目标区间为 25% 至 100%。
该设计是在研究过多个选股、调仓与风险方案后选择的。既有时期都用于过研究，
2011 至 2015 年创业板在规则固定后单独回放，仍与其他市场共享行情周期。
日线、复权份额、涨跌停与次日竞价近似实盘，无法还原订单排队、实际冲击或保证成交。

overview.csv 的差异为 confirmed 相对原策略。回撤为负数，尾部损失为最差 5% 日均损失。
accounts.csv 列出各账户，单边交易费已扣，管理和托管费另列。短测到 2026 年 6 月 2 日，
现金新开与延续持仓分别计算，不年化。signals.csv 是各期可用的信号与仓位，orders.csv 是月账。
launches.csv 同时列出所有三年建仓起点、较近起点及按起始年份模三分组的非重叠窗口。
stress.csv 分别改变股票池、资金、冲击、补单时点、参与率和信号期限。场景之间共享行情。
execution.csv 对照按已知旧仓和目标限制首笔买入与补买。现金约束在看过实仓偏差后追加，
仅在单边 15 个基点下另行检验，未替换主比较。目标仓位与受阻交易后的实仓可能大幅不同。
omissions.csv 对课程期已结算的月收益删除指定月份或年份，不重置仓位，仅用于归因。
intervals.csv 按三个市场的相同月份做分块重抽样。区间不涵盖筛选本方案时尝试的其他策略。
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import early_chinext as ec
import generalization as g
import persistence as p
import persistence_forward as pf
import research as r
import stability as st
from capacity import check_bounds, run_window
from capacity_stress import check_costs
from cohorts import replay_period
from followup import END
from history import COSTS
from market_data import describe

RULES = ("dual", "raw", "confirmed")
ARMS = tuple(("tilt", k) for k in RULES)
WINDOW = 21
EXTRA = {("chinext", fee, "archive", 2011): 60 for fee in COSTS}


def exposure(budget, fast):
    """从同一个 B 取趋势权重。强势时跟随短期方向，弱势时只允许有限的逆向调整。"""
    if not (.5 <= budget <= 1. and 0. <= fast <= 1.):
        raise ValueError("Invalid participation or long-term exposure")
    trend = 2*budget-1
    strong = min(1., .5+fast)
    weak = max(.25, .75-fast)
    return trend*strong+(1-trend)*weak


def short_votes(prices, size):
    if (prices.ndim != 2 or prices.shape[0] < 3 or not prices.shape[1]
            or size.shape != (prices.shape[1],) or not np.isfinite(prices).all()
            or not np.isfinite(size).all() or (prices <= 0).any() or (size <= 0).any()):
        raise ValueError("Missing or invalid signal data")
    daily = np.log(prices[1:]/prices[:-1])
    small = np.array_split(np.argsort(size, kind="stable"), 5)[0]
    raw = np.sign(prices[-1]-prices[0])
    checked = np.sign(p.confirmed_sum(daily))
    values = {}
    for name, signs in (("raw", raw), ("confirmed", checked)):
        values[name+"_all"] = (1+signs.mean())/2
        values[name+"_small"] = (1+signs[small].mean())/2
    values["uncertain"] = (checked == 0).mean()
    return values


def augment(b, ss, stats, window=WINDOW):
    if not 2 <= window <= 252 or len(ss) != len(stats):
        raise ValueError("Incorrect lookback or signal count")
    rows = []
    for s, day, budget in zip(ss, stats.signal_date, stats.dual, strict=True):
        if s.date != day or b.dates[s.index] != day or s.index < window:
            raise ValueError("Short and long signals must end on the same date")
        mv = b.frames["total_mv"].iloc[s.index].to_numpy()[s.eligible]
        votes = short_votes(b.marks[s.index-window:s.index+1, s.eligible], mv)
        for name in RULES[1:]:
            votes[name] = exposure(budget, min(votes[name+"_all"], votes[name+"_small"]))
        rows.append(votes)
    fields = ["signal_date", "eligible", "small", "broad", "narrow", "dual", "tilt"]
    return pd.concat([stats[fields].reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def inputs(data, market, early=False):
    if early:
        if market != "chinext":
            raise ValueError("Unexpected early market")
        b, ss, prices = ec.early_inputs(data)
        forecasts, stats = st.signals(b, ss)
        return ((b, ss, forecasts, prices),), augment(b, ss, stats)
    panels, stats = st.setup(data, market)
    frames = [augment(b, ss, stats.loc[stats.signal_date.isin([s.date for s in ss])]) for b, ss, _, _ in panels]
    return panels, pd.concat(frames, ignore_index=True)


def settings(rule, fee):
    if rule not in RULES:
        raise ValueError("Unknown breadth rule")
    spec, policy = st.settings(st.PRIMARY, fee)
    if rule != "dual":
        spec["risk_budget"] = "regime"
    return spec, policy


def compare(key, records):
    before, a = records["dual"]
    after, b = records["confirmed"]
    field = before["measure"]
    return dict(key, start=before["start"], end=before["end"], measure=field,
                baseline=before[field], raw=records["raw"][0][field], candidate=after[field],
                net_change=after[field]-before[field], matched_change=g.matched(a, b, field == "total_return"),
                baseline_drawdown=before["max_drawdown"], candidate_drawdown=after["max_drawdown"],
                drawdown_change=after["max_drawdown"]-before["max_drawdown"],
                tail_change=after["worst_5pct_loss"]-before["worst_5pct_loss"],
                turnover_change=after["mean_turnover"]-before["mean_turnover"],
                cost_rate_change=after["sum_daily_cost_rates"]-before["sum_daily_cost_rates"])


def market_study(panels, stats, market, early=False):
    overview, accounts, orders = [], [], []
    dated = stats.set_index("signal_date", verify_integrity=True)
    schedules = [("archive", ec.FIRST, ec.LAST)] if early else g.schedules(market)
    for (label, start, end), fee in product(schedules, COSTS):
        periods = ((label, start, end),)
        if label == "course":
            periods = (("course", *p.PERIODS["course"]), ("carry", pf.START, END))
        records = {name: {} for name, _, _ in periods}
        for rule in RULES:
            spec, policy = settings(rule, fee)
            daily, events = replay_period(panels, spec, policy, start, end, exposure_by_date=dated[rule].to_dict())
            for name, a, z in periods:
                key = dict(market=market, cost_bps=fee, sample=name, start_year=int(a[:4]))
                d = daily[daily.date.between(a, z)]
                t = events[events.date.between(a, z)]
                row = st.account(d, t, name in ("carry", "cash"))
                records[name][rule] = row, d.set_index("date").return_net
                tags = dict(key, score="tilt", exposure=rule)
                accounts.append(dict(tags, **row))
                orders.append(g.monthly(d, t, fee).assign(**tags))
        for name, a, _ in periods:
            key = dict(market=market, cost_bps=fee, sample=name, start_year=int(a[:4]))
            overview.append(compare(key, records[name]))
    return pd.DataFrame(overview), pd.DataFrame(accounts), pd.concat(orders, ignore_index=True)


# 分别改变一个条件，另以 tight 同时施加交易限制。未用压力测试结果选择参数。
SCENARIOS = ("reference", "half_0", "half_1", "short_10", "short_42", "small_capacity", "large_fund",
             "impact_half", "impact_one", "next_close", "no_second", "tight")


def stress(panels, stats, market):
    b, all_signals, forecasts, prices = panels[-1]
    start, end = p.PERIODS["course"]
    ss = [s for s in all_signals if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    calendar = b.dates[(b.dates >= start) & (b.dates <= end)]
    if len(ss) != 96 or len(calendar) != 1942:
        raise ValueError("Incorrect course calendar")
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end)
    sides = st.split_codes(b.codes)
    rows = []
    for scenario in SCENARIOS:
        subset, scores, quotes = ss, forecasts, prices
        selected = stats.loc[stats.signal_date.isin([s.date for s in ss])]
        if scenario.startswith("half_"):
            subset = []
            for s in ss:
                use = s.eligible & (sides == int(scenario[-1]))
                subset.append(replace(s, eligible=use, z=r.preprocess(s.raw, use, cfg)))
            scores, selected = st.signals(b, subset)
        window = int(scenario.split("_")[1]) if scenario.startswith("short_") else WINDOW
        if subset is not ss or window != WINDOW:
            selected = augment(b, subset, selected, window)
        if scenario == "no_second":
            quotes = {day: (np.full_like(rel, np.nan), flags) for day, (rel, flags) in prices.items()}
        mode = "next_close" if scenario in ("next_close", "tight") else "next_open"
        kappa = {"impact_half": .5, "impact_one": 1., "tight": 1.}.get(scenario, 0.)
        capital = cfg["initial_capital_rmb"]*(3 if scenario in ("large_fund", "tight") else 1)
        participation = cfg["capacity_participation"]*(.5 if scenario in ("small_capacity", "tight") else 1.)
        fee = 50 if scenario == "tight" else cfg["one_way_cost_bps"]
        local = dict(cfg, initial_capital_rmb=capital, capacity_participation=participation)
        for rule in ("dual", "confirmed"):
            spec, policy = settings(rule, fee)
            by = selected.set_index("signal_date", verify_integrity=True)[rule]
            spec.update(initial_capital=capital, impact_coefficient=kappa,
                        confirmed_exposure={s.index: by.at[s.date] for s in subset})
            d, t, _ = run_window(b, subset, scores, quotes, spec, local, policy, mode=mode)
            check_bounds(t, policy, local)
            amount, impact = check_costs(d, fee, kappa)
            np.testing.assert_allclose(amount, (t.first_buys+t.first_sales+t.second_buys).sum(), atol=1e-10, rtol=0)
            if (not pd.DatetimeIndex(d.date).equals(calendar) or not np.array_equal(t.signal_date, selected.signal_date)
                    or (scenario == "no_second" and t.second_buys.ne(0).any())):
                raise ValueError("Incorrect execution or misaligned stress path")
            result = st.metrics(d, t, local, False)
            rows.append(dict(market=market, scenario=scenario, rule=rule, window=window,
                             second_session="unfilled" if scenario == "no_second" else mode,
                             capital_rmb=capital, impact_coefficient=kappa, cost_bps=fee,
                             participation_limit=participation, impact_rmb=impact*capital,
                             mean_eligible=selected.eligible.mean(), worst_5pct_loss=st.loss_tail(d.return_net),
                             **result))
    return pd.DataFrame(rows)


def launches(overview, accounts):
    """各项同时改善的窗口数。计数不解释为独立试验的胜率。"""
    source = overview.loc[overview["sample"] == "launch"].copy()
    sharpe = accounts.loc[accounts["sample"] == "launch"].pivot(
        index=g.KEYS, columns="exposure", values="sharpe_rf0")
    source = source.join((sharpe.confirmed-sharpe.dual).rename("sharpe_change"), on=g.KEYS, validate="one_to_one")
    rows = []
    directions = dict(st.DIRECTIONS, sharpe_change=1)
    for (market, fee), group in source.groupby(["market", "cost_bps"]):
        for phase in ("all", "since_2018", "0", "1", "2"):
            if phase == "all":
                z = group
            elif phase == "since_2018":
                z = group[group.start_year >= 2018]
            else:
                z = group[group.start_year % 3 == int(phase)]
                if (np.diff(sorted(z.start_year)) < 3).any():
                    raise ValueError("Overlapping start years within phase")
            if z.empty or not np.isfinite(z[list(directions)]).all().all():
                raise ValueError("Missing launches or risk statistics")
            row = dict(market=market, cost_bps=fee, phase=phase, windows=len(z))
            wins = {}
            for label, direction in directions.items():
                wins[label] = z[label]*direction > 1e-10
                row[label+"_wins"] = int(wins[label].sum())
                row[label+"_median"] = z[label].median()
                row[label+"_worst"] = z[label].min() if direction > 0 else z[label].max()
            joint = wins["net_change"] & wins["drawdown_change"] & wins["turnover_change"]
            row["net_drawdown_turnover_wins"] = int(joint.sum())
            row["also_tail_wins"] = int((joint & wins["tail_change"]).sum())
            row["all_seven_wins"] = int(np.logical_and.reduce(list(wins.values())).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def omissions(orders):
    """不删除账户状态。两次冲击在原始策略中已是跨市场主要损失来源。"""
    rows = []
    for (market, fee), t in orders[orders["sample"] == "course"].groupby(["market", "cost_bps"]):
        q = t.pivot(index="date", columns="exposure", values="net_return")
        days = t.groupby("date").days.first().reindex(q.index)
        if (len(q) != 96 or not q.index.to_period("M").equals(pd.period_range("2018-01", "2025-12", freq="M"))
                or not t.groupby("date").days.nunique().eq(1).all() or q.isna().any().any()):
            raise ValueError("Incomplete matched course returns")
        omit = {str(y): q.index.year == y for y in range(2018, 2026)}
        omit["two_shocks"] = q.index.to_period("M").isin(pd.PeriodIndex(["2022-04", "2024-01"], freq="M"))
        for label, mask in omit.items():
            years = days.loc[~mask].sum()/g.ANNUAL
            perf = np.expm1(np.log1p(q.loc[~mask]).sum(axis=0)/years)
            rows.append(dict(market=market, cost_bps=fee, omitted=label, months=int((~mask).sum()),
                             baseline=perf.dual, candidate=perf.confirmed, change=perf.confirmed-perf.dual))
    return pd.DataFrame(rows)


def fill_summary(daily, events, short):
    """按每月第二次撮合后的实仓核对目标偏差，现金账户和续持账户分开。"""
    result = st.account(daily, events, short)
    gap = events.realized-events.desired
    worst = gap.idxmax()
    return dict(result, mean_absolute_gap=gap.abs().mean(), mean_excess=gap.clip(lower=0).mean(),
                worst_gap=gap.loc[worst], worst_completion=events.loc[worst, "completion"],
                target_at_worst=events.loc[worst, "desired"], actual_at_worst=events.loc[worst, "realized"])


def execution_check(panels, stats, market, early):
    """旧仓挤占现金的压力对照。独立重放全部长段，三年窗口不重复。"""
    runs = [("archive", ec.FIRST, ec.LAST)] if early else g.schedules(market)
    rows = []
    for name, start, end in runs:
        if name == "launch":
            continue
        sections = [(name, start, end)]
        if name == "course":
            sections = [("course", *p.PERIODS["course"]), ("carry", pf.START, END)]
        for rule in ("dual", "confirmed"):
            spec, policy = settings(rule, 15)
            spec["cash_headroom"] = True
            weights = stats.set_index("signal_date", verify_integrity=True)[rule].to_dict()
            d, t = replay_period(panels, spec, policy, start, end, exposure_by_date=weights)
            for label, first, last in sections:
                days = d[d.date.between(first, last)]
                orders = t[t.date.between(first, last)]
                result = fill_summary(days, orders, label in ("carry", "cash"))
                rows.append(dict(market=market, sample=label, exposure=rule, **result))
    return pd.DataFrame(rows)


def compare_execution(capped, accounts, orders):
    keys = ["market", "sample", "exposure"]
    select = (accounts.cost_bps == 15) & (accounts["sample"] != "launch") & (accounts.exposure != "raw")
    base = accounts[select].set_index(keys, verify_integrity=True).sort_index()
    new = capped.set_index(keys, verify_integrity=True).sort_index()
    cols = ["start", "end", "observations", "rebalances", "measure"]
    if not base.index.equals(new.index) or not base[cols].equals(new[cols]):
        raise ValueError("Unpaired cash limits")
    selected = orders[(orders.cost_bps == 15) & (orders["sample"] != "launch") & (orders.exposure != "raw")].copy()
    selected["gap"] = selected.realized-selected.desired
    excess = selected.groupby(keys).gap
    base["mean_absolute_gap"] = excess.agg(lambda x: x.abs().mean())
    base["mean_excess"] = excess.agg(lambda x: x.clip(lower=0).mean())
    base["worst_gap"] = excess.max()
    worst = selected.loc[excess.idxmax()].set_index(keys)
    base["worst_completion"] = worst.completion
    base["target_at_worst"], base["actual_at_worst"] = worst.desired, worst.realized
    for x in (base, new):
        x["net"] = x.annualized_return.fillna(x.total_return)
        np.testing.assert_allclose(x.worst_gap, x.actual_at_worst-x.target_at_worst, atol=1e-10, rtol=0)
    fields = ["net", "max_drawdown", "mean_turnover", "mean_absolute_gap", "mean_excess", "worst_gap",
              "worst_completion", "target_at_worst", "actual_at_worst"]
    result = base[cols].join(base[fields].add_prefix("standard_")).join(new[fields].add_prefix("capped_"))
    if result.isna().any().any() or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Incomplete execution diagnostics")
    return result.reset_index()


def validate(overview, accounts, orders, diagnostics, stress_table):
    summary, full = g.validate_accounts(overview, accounts, orders, ARMS, extra_samples=EXTRA)
    for key, z in summary.iterrows():
        a, b, c = [full.loc[(*key, *arm)] for arm in ARMS]
        np.testing.assert_allclose([z.baseline, z.raw, z.candidate, z.net_change, z.drawdown_change,
                                    z.turnover_change, z.tail_change, z.cost_rate_change],
                                   [a[z.measure], b[z.measure], c[z.measure], c[z.measure]-a[z.measure],
                                    c.max_drawdown-a.max_drawdown, c.mean_turnover-a.mean_turnover,
                                    c.worst_5pct_loss-a.worst_5pct_loss,
                                    c.sum_daily_cost_rates-a.sum_daily_cost_rates], rtol=0, atol=1e-10)
        if key[2] == "archive" and (a.start != pd.Timestamp("2011-01-04") or a.end != pd.Timestamp(ec.LAST)):
            raise ValueError("Incorrect early ChiNext period")
    states = diagnostics.set_index(["market", "signal_date"], verify_integrity=True)
    if (len(states) != 699 or not np.isfinite(states).all().all() or not states.dual.between(.5, 1).all()
            or not states.uncertain.between(0, 1).all()):
        raise ValueError("Missing or inconsistent signal states")
    np.testing.assert_allclose(states.dual, np.clip(2*np.minimum(states.broad, states.narrow), .5, 1.), atol=1e-10)
    np.testing.assert_allclose(states.tilt, 2*states.dual-1, atol=1e-10)
    for rule in RULES:
        if rule != "dual":
            fast = states[[rule+"_all", rule+"_small"]].min(axis=1)
            expected = [exposure(b, f) for b, f in zip(states.dual, fast)]
            np.testing.assert_allclose(states[rule], expected, atol=1e-10, rtol=0)
        trades = orders[orders.exposure == rule]
        lookup = pd.MultiIndex.from_frame(trades[["market", "signal_date"]])
        limits = states[rule].reindex(lookup).to_numpy()
        cap = r.DEFAULT_CONFIG["inverse_volatility_weight_cap"]
        if not np.isfinite(limits).all():
            raise ValueError("Missing dated budget")
        np.testing.assert_allclose(trades.desired, limits*np.minimum(1., trades.selected*cap), atol=1e-9, rtol=0)
    scenarios = stress_table.set_index(["market", "scenario", "rule"], verify_integrity=True)
    if (set(scenarios.index) != set(product(p.MARKETS, SCENARIOS, ("dual", "confirmed")))
            or not np.isfinite(scenarios.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete stress study")
    fields = ["annualized_return", "sharpe_rf0", "max_drawdown", "mean_turnover", "worst_5pct_loss"]
    for market, rule in product(p.MARKETS, ("dual", "confirmed")):
        base = full.loc[(market, 15, "course", 2018, "tilt", rule)]
        halves = [scenarios.loc[(market, part, rule)].mean_eligible for part in ("half_0", "half_1")]
        np.testing.assert_allclose(sum(halves), scenarios.loc[(market, "reference", rule)].mean_eligible)
        for case in (("reference", "short_10", "short_42") if rule == "dual" else ("reference",)):
            x = scenarios.loc[(market, case, rule)]
            np.testing.assert_allclose(base[fields].to_numpy(float), x[fields].to_numpy(float), atol=1e-10, rtol=0)


def intervals(orders):
    """每次用相同日期块抽取三市场、两费率、两条差值。"""
    course = orders.loc[orders["sample"] == "course"]
    table = course.pivot(index="date", columns=["market", "cost_bps", "exposure"], values="net_return")
    if len(table) != 96 or not course.groupby("date").days.nunique().eq(1).all():
        raise ValueError("Need synchronized course months")
    keys, values = [], []
    for m, fee, rule in product(p.MARKETS, COSTS, RULES[1:]):
        keys.append(dict(market=m, cost_bps=fee, exposure=rule))
        values.append(np.log1p(table[m, fee, rule])-np.log1p(table[m, fee, "dual"]))
    days = course.groupby("date").days.first().reindex(table.index).to_numpy()
    matrix = np.column_stack(values)
    frames = [p.synchronized_intervals(matrix, days, n) for n in (3, 6, 12)]
    return pd.concat([pd.concat([pd.DataFrame(keys), f], axis=1) for f in frames], ignore_index=True)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"regime.json"
    r.write_json(manifest, {"passed": False})
    batches, scenarios, limits = [], [], []
    for market, early in [(m, False) for m in p.MARKETS] + [("chinext", True)]:
        panels, stats = inputs(data, market, early)
        frames = market_study(panels, stats, market, early)
        batches.append((*frames, stats.assign(market=market)))
        limits.append(execution_check(panels, stats, market, early))
        if not early:
            scenarios.append(stress(panels, stats, market))
        print(f"Completed {market} ({'archive' if early else 'regular'}).", flush=True)
        del panels
    overview, accounts, orders, diagnostics = (pd.concat(x, ignore_index=True) for x in zip(*batches))
    stressed = pd.concat(scenarios, ignore_index=True)
    validate(overview, accounts, orders, diagnostics, stressed)
    summary = launches(overview, accounts)
    execution = compare_execution(pd.concat(limits, ignore_index=True), accounts, orders)
    blocks = intervals(orders)
    omitted = omissions(orders)
    for name, frame in (("overview", overview), ("accounts", accounts), ("orders", orders),
                        ("signals", diagnostics), ("stress", stressed), ("launches", summary),
                        ("intervals", blocks), ("omissions", omitted), ("execution", execution)):
        r.save_csv(frame, output/f"{name}.csv")
    code = Path(__file__).resolve().parent
    r.write_json(manifest, {
        "passed": True, "baseline_revision": "7fc283aba0a9943643321dbf52d05b9ff952f4de",
        "baseline": "tilt + dual", "candidate": "tilt + confirmed short participation", "short_days": WINDOW,
        "account_segments": len(accounts), "rebalances": len(orders), "stress_accounts": len(stressed),
        "execution_pairs": len(execution),
        "scope": "Historical research only. Archive is new to this comparison. Overlapping launch windows.",
        "capital_rmb": r.DEFAULT_CONFIG["initial_capital_rmb"], "fees_bps_per_side": COSTS,
        "inputs": [describe(data/name) for name in (*pf.INPUTS, "history.npz", "chinext_early.npz")],
        "sources": [describe(path) for path in [code.parent/"run.py", *sorted(code.glob("*.py"))]]})
    active = overview[(overview.cost_bps == 15) & (overview["sample"] != "launch")]
    fields = ["market", "sample", "measure", "baseline", "candidate", "drawdown_change", "tail_change"]
    print(active[fields].round(4).to_string(index=False))
    print(f"After trading costs, before product fees. See {(output/'overview.csv').resolve()}")
