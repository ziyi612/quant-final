"""在原长短期广度策略上增加盘中抛压与振幅稳定性。项目根目录运行 python run.py --pressure。

基准来自 a2e7cf6 的 confirmed，另列此前的 dual，所有账户沿用相同股池与成交约束。
开发仅使用已研究的 2005 至 2025 年行情。比较过逾百个变体，涉及日内收益、成交、
估值、残差、因子组合、择股强度、留仓和仓位。结果存在研究筛选偏差。
固定弱项排名、选股强度、仓位和验证规则后，再看错开调仓、三年重开和外部市场。
月中采用新抽取的信号日截面和成交价，日收益与课程期重叠。沪市含科创板。
外部股票池缺少完整估值，只检验新增因子。所有检验排除 2026 年。不会自动替换原策略。

第一轮 pressure 的固定规则对应 pressure.py 中的 overlay 与 exposure。模型沿用 100 只目标、
2% 权重上限、1.5 倍留仓、每笔成交 5 基点及初始一亿元。selection 只改打分，
cash_only 只改仓位。第二轮 retention 用交易容量控制附加分及留仓，在第一轮后才开发。
第二轮使用既有月末样本开发，预先固定规则再提取结果，以早期每月第 5 个交易日作为新检验。
对第二轮，后期月中已知，不再视为首次检验。第三轮 vote 每月仅用三个影子账户已结算的收益更新选股和仓位。
每个独立账户从等权开始，合并打分后用本账户实际持仓和现金交易。首个交易日方案单独核验。
其余检验在前两轮已经看过，三轮共用的外部价格因子检验只算一组证据。

comparisons 为候选对各参照，收益和回撤差为正代表改善，尾部损失、换手及成本差为负代表改善。
monthly 是按自然月统计的账户收益，错日账户交易发生在月内，首月为残月。intervals 采用同一组
滚动月块，给出年化对数收益差的 95% 区间，未校正探索过的模型。omissions 删除已实现收益，
后续账户状态不重置。stress 有拆池、实仓限制、延迟成交、额外冲击及三亿元的组合情景。
probes 只检查新增因子，严格连续交易条件在早期沪深覆盖极低，gaps 为事后容许停牌的诊断。
核查月初样本时发现课程数据中的沪市 ST 标记在 2015–2020 年缺失。此处已统一用同期日线补齐，
原命令保留历史口径。沪市基准与当初数字可有差别。validation.json 各关条件见 gates，运行成功并不表示升版。
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import early_chinext as ec
import firstday
import sh_status
import generalization as g
import history as h
import midmonth
import persistence as p
import pressure
import regime as rg
import research as r
import stability as st
from capacity import check_bounds, run_window
from capacity_stress import check_costs
from cohorts import replay_period
from market_data import describe

CUTOFF = pd.Timestamp("2025-12-31")
CANDIDATES = ("pressure", "retention", "vote")
ARMS = ("dual", "confirmed", *CANDIDATES)
EXTRA = ("selection", "cash_only")
FILES = ("history", "market", "auctions", "chinext", "transfer", "chinext_early", "pressure",
         "midmonth", "monthly_probes", "fifth", "firstday", "sh_status")


def schedule(data, market, kind):
    if kind in ("first", "early_first"):
        name = "archive" if kind == "early_first" else market
        yield name+"_first", firstday.inputs(data, market, early=kind == "early_first")
    elif kind == "mid":
        yield market, midmonth.inputs(data, market)
    elif kind == "fifth":
        yield market+"_fifth", midmonth.inputs(data, market, early=True)
    elif kind == "archive":
        if market != "chinext":
            raise ValueError("Unknown archive")
        yield "archive", ec.early_inputs(data)
    elif kind == "regular":
        if market in h.MARKETS:
            old, adv, quotes = h.load(data/"history.npz", market)
            cfg = dict(r.DEFAULT_CONFIG, backtest_start=h.FIRST, backtest_end=h.LAST)
            signals = [s for s in r.build_signals(old, cfg, adv20=adv) if s.execute_index is not None]
            yield market+"_past", (old, signals, quotes)
        (b, ss, _, quotes), _, _ = p.setup(data, market)
        yield market, (b, ss, {day: v for day, v in quotes.items() if day <= CUTOFF})
    else:
        raise ValueError("Unknown research calendar")


def signals(b, ss, x):
    if (b.dates[-1] > CUTOFF or x.shape != (len(ss), 2, len(b.codes))
            or any(s.execute_index != s.index+1 for s in ss)):
        raise ValueError("Expected a closed development calendar")
    fs, stats = st.signals(b, ss)
    q = rg.augment(b, ss, stats)
    q["pressure"] = q.confirmed.map(pressure.exposure)
    q["feature_count"] = [np.isfinite(u[:, s.eligible]).all(0).sum() for s, u in zip(ss, x, strict=True)]
    for s, u in zip(ss, x, strict=True):
        f = fs[s.index].scores
        f["pressure"] = pressure.overlay(u, s.eligible, f["tilt"])
    return fs, q


def setup(data, market, kind):
    panels, records = [], []
    for name, (b, ss, px) in schedule(data, market, kind):
        if market == "sh" and name in ("sh", "sh_first"):
            b, ss, px = sh_status.correct(data, b, ss, px)
        if max(px) > CUTOFF or any(b.dates[s.execute_index+1] not in px for s in ss):
            raise ValueError("Incorrect auction calendar")
        x = pressure.read(data, name, b, ss)
        fs, q = signals(b, ss, x)
        panels.append((b, ss, fs, px))
        records.append(q)
    return tuple(panels), pd.concat(records, ignore_index=True).set_index("signal_date", verify_integrity=True)


def settings(rule, fee, q):
    if rule not in ARMS+EXTRA:
        raise ValueError("Unregistered comparison")
    model = "pressure" if rule in ("pressure", "selection") else "tilt"
    exposure = {"selection": "confirmed", "cash_only": "pressure"}.get(rule, rule)
    spec, policy = rg.settings("dual" if rule == "dual" else "confirmed", fee)
    spec.update(model=model)
    if rule in ("retention", "vote"):
        spec.update(model="pressure", capacity_blend=True)
        exposure = "confirmed"
    return spec, policy, q[exposure].to_dict()


def attach_votes(spec, results, dates):
    spec["shadow_weights"] = pressure.votes(dates, {k: results[k][1] for k in pressure.SHADOWS})
    return pd.DataFrame.from_dict(spec["shadow_weights"], orient="index", columns=pressure.SHADOWS)


def pairs(results, key):
    for name in CANDIDATES:
        yield from compare_one(results, key, name)


def compare_one(results, key, name, references=("confirmed", "dual")):
    a, x = results[name]
    for ref in references:
        b, y = results[ref]
        if (a["start"] != b["start"] or a["end"] != b["end"] or a["observations"] != b["observations"]):
            raise ValueError("Unmatched comparison")
        row = dict(key, strategy=name, reference=ref, start=a["start"], end=a["end"],
                   matched_change=g.matched(y, x, False))
        for col, field in (("net", "annualized_return"), ("sharpe", "sharpe_rf0"), ("tail", "worst_5pct_loss"),
                           ("drawdown", "max_drawdown"), ("turnover", "mean_turnover"),
                           ("cost", "sum_daily_cost_rates"), ("volatility", "annualized_volatility")):
            row[col+"_before"], row[col+"_after"] = b[field], a[field]
            row[col+"_change"] = a[field]-b[field]
        yield row


def periods(market, kind):
    if kind == "first":
        yield kind, *p.PERIODS["earlier"]
    elif kind == "early_first":
        yield kind, ec.FIRST, ec.LAST
    elif kind == "archive":
        yield "archive", ec.FIRST, ec.LAST
    elif kind == "mid":
        yield "mid", midmonth.FIRST, midmonth.LAST
    elif kind == "fifth":
        yield "fifth", midmonth.EARLY_FIRST, midmonth.EARLY_LAST
    else:
        for sample, start, end in g.schedules(market):
            if sample != "cash":
                yield sample, start, min(end, str(CUTOFF.date()))
        if market in h.MARKETS:
            yield "past", h.FIRST, h.LAST


def study_pool(data, market, kind):
    panels, q = setup(data, market, kind)
    accounts, comparisons, monthly, weights = [], [], [], []
    for (sample, first, last), fee in product(periods(market, kind), COSTS):
        key = dict(market=market, sample=sample, start_year=int(first[:4]), cost_bps=fee)
        rules = ARMS+EXTRA if sample in ("course", "mid") else ARMS
        results = {}
        signals_used = None
        for rule in rules:
            spec, policy, dates = settings(rule, fee, q)
            if rule == "vote":
                w = attach_votes(spec, results, signals_used)
                weights.append(w.rename_axis("signal_date").reset_index().assign(**key))
            if kind in ("first", "early_first"):
                d, t = firstday.replay(*panels[0], spec, policy, dates, early=kind == "early_first")
            elif kind in ("fifth", "mid"):
                d, t = midmonth.replay(*panels[0], spec, policy, dates, early=kind == "fifth")
            else:
                d, t = replay_period(panels, spec, policy, first, last, exposure_by_date=dates)
            if signals_used is None:
                signals_used = pd.DatetimeIndex(t.signal_date)
            elif not signals_used.equals(pd.DatetimeIndex(t.signal_date)):
                raise ValueError("Different signal calendars")
            row = st.account(d, t, False)
            if kind in ("fifth", "mid", "first", "early_first"):
                groups = d.groupby(d.date.dt.to_period("M"))
                row["positive_month_share"] = (groups.nav.last() > groups.prior.first()).iloc[1:].mean()
            results[rule] = row, d.set_index("date").return_net
            accounts.append(dict(key, rule=rule, **row))
            if sample in ("course", "mid", "archive", "earlier", "past", "fifth", "first", "early_first"):
                groups = d.groupby(d.date.dt.to_period("M"))
                z = t[["signal_date", "date", "completion", "desired", "realized", "turnover",
                       "first_buys", "first_sales", "second_buys", "max_participation"]].copy()
                if not pd.DatetimeIndex(z.date).to_period("M").equals(groups.size().index):
                    raise ValueError("Every calendar month requires one order")
                z["net_return"] = (groups.nav.last()/groups.prior.first()-1).to_numpy()
                z["days"] = groups.size().to_numpy()
                z["month"] = groups.size().index.to_timestamp().to_numpy()
                np.testing.assert_allclose((1+z.net_return).prod(), 1+row["total_return"], rtol=1e-10)
                monthly.append(z.assign(**key, rule=rule))
        comparisons.extend(pairs(results, key))
    tests = stress(data, market, panels[-1], q) if kind == "regular" else pd.DataFrame()
    return dict(accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(comparisons),
                monthly=pd.concat(monthly, ignore_index=True), stress=tests,
                weights=pd.concat(weights, ignore_index=True), signals=q.reset_index().assign(market=market, calendar=kind))

def stress(data, market, panel, q):
    b, ss, forecasts, prices = panel
    start, end = p.PERIODS["course"]
    active = [s for s in ss if start <= str(b.dates[s.execute_index].date()) <= end]
    x = pressure.read(data, market, b, active)
    sides = st.split_codes(b.codes)
    for_scenario = []
    for scenario in ("half_0", "half_1", "headroom", "delayed", "impact", "tight"):
        subset, scores, stats = active, forecasts, q
        if scenario.startswith("half_"):
            subset = []
            for s in active:
                mask = s.eligible & (sides == int(scenario[-1]))
                subset.append(replace(s, eligible=mask, z=r.preprocess(s.raw, mask, r.DEFAULT_CONFIG)))
            scores, z = signals(b, subset, x)
            stats = z.set_index("signal_date", verify_integrity=True)
        tight = scenario == "tight"
        cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end)
        if tight:
            cfg.update(initial_capital_rmb=300_000_000, capacity_participation=.025)
        impact = float(tight or scenario == "impact")
        mode = "next_close" if tight or scenario == "delayed" else "next_open"
        fee = BPS
        account = {}
        for rule in ARMS:
            spec, policy, by = settings(rule, fee, stats)
            if rule == "vote":
                attach_votes(spec, account, [s.date for s in subset])
            spec.update(initial_capital=cfg["initial_capital_rmb"], impact_coefficient=impact,
                        confirmed_exposure={s.index: by[s.date] for s in subset}, cash_headroom=scenario == "headroom")
            d, t, _ = run_window(b, subset, scores, prices, spec, cfg, policy, mode=mode)
            check_bounds(t, policy, cfg)
            check_costs(d, fee, impact)
            if len(d) != 1942 or len(t) != 96 or not np.array_equal(t.signal_date, [s.date for s in subset]):
                raise ValueError("Unexpected stress dates")
            row = st.metrics(d, t, cfg, False)
            row["worst_5pct_loss"] = st.loss_tail(d.return_net)
            account[rule] = row, d.set_index("date").return_net
        for_scenario.extend(pairs(account, dict(market=market, scenario=scenario, cost_bps=fee)))
    return pd.DataFrame(for_scenario)


def uncertainty(months):
    """只重抽样同期月份，避免把三个市场当作独立样本。"""
    intervals, removed = [], []
    for calendar in ("course", "mid", "fifth"):
        z = months[months["sample"] == calendar]
        grid = z.pivot(index="month", columns=["market", "cost_bps", "rule"], values="net_return")
        sizes = z.groupby("month").days
        n = 131 if calendar == "fifth" else 96
        if len(grid) != n or not sizes.nunique().eq(1).all() or grid.isna().any().any():
            raise ValueError("Incomplete paired periods")
        days = sizes.first().reindex(grid.index).to_numpy()
        keys, effects = [], []
        omit = {str(y): grid.index.year == y for y in grid.index.year.unique()}
        if calendar != "fifth":
            omit["two_shocks"] = grid.index.to_period("M").isin(pd.PeriodIndex(["2022-04", "2024-01"], freq="M"))
        for m, fee, trial in product(sorted(z.market.unique()), COSTS, CANDIDATES):
            key = dict(market=m, cost_bps=fee, sample=calendar, strategy=trial)
            before = np.log1p(grid[m, fee, "confirmed"].to_numpy())
            after = np.log1p(grid[m, fee, trial].to_numpy())
            effects.append(after-before)
            keys.append(key)
            for label, mask in omit.items():
                if not mask.any():
                    raise ValueError("Omission outside calendar")
                scale = g.ANNUAL/days[~mask].sum()
                a, b = np.expm1([before[~mask].sum()*scale, after[~mask].sum()*scale])
                removed.append(dict(key, omitted=label, before=a, after=b, change=b-a))
        for block in (3, 6, 12):
            q = p.synchronized_intervals(np.column_stack(effects), days, block)
            intervals.append(pd.concat([pd.DataFrame(keys), q], axis=1))
    return pd.concat(intervals, ignore_index=True), pd.DataFrame(removed)


def launches(comparisons):
    rows = []
    for tags, group in comparisons[comparisons["sample"] == "launch"].groupby(
            ["strategy", "reference", "cost_bps"]):
        for name in ("all", "0", "1", "2", "since_2018"):
            if name == "all":
                z = group
            elif name == "since_2018":
                z = group[group.start_year >= 2018]
            else:
                z = group[group.start_year % 3 == int(name)]
            if len(z) != {"all": 43, "since_2018": 18, "0": 14, "1": 15, "2": 14}[name]:
                raise ValueError("Unexpected cohort count")
            row = dict(strategy=tags[0], reference=tags[1], cost_bps=tags[2], phase=name, windows=len(z))
            for col in ("net", "matched", "drawdown", "sharpe", "tail", "turnover", "volatility", "cost"):
                direction = -1 if col in ("tail", "cost", "turnover", "volatility") else 1
                dif = z[col+"_change"]
                row[col+"_wins"] = (dif*direction > 1e-10).sum()
                row[col+"_median"] = dif.median()
            row["joint_wins"] = ((z.net_change > 0) & (z.drawdown_change >= 0) & (z.tail_change <= 0)).sum()
            rows.append(row)
    return pd.DataFrame(rows)


def gates(results, cohorts, probes):
    """固定验收条件。严格口径样本过短时不得将追加的宽松检验换入。"""
    z = results[(results.reference == "confirmed") & (results.cost_bps == BPS)]
    launch = cohorts[(cohorts.reference == "confirmed") & (cohorts.phase == "all")]
    external = probes.loc[~probes.gaps & probes.cost_bps.eq(BPS)].groupby("market")
    means = external[["delta", "delta_zero"]].mean()
    if set(means.index) != {"us", "early_sh", "early_sz", "bj"}:
        raise ValueError("Missing independent market")
    evidence = ((means.delta > 0) & (means.delta_zero >= 0)).sum()
    decisions = {"external_pools_improved": int(evidence),
                 "strict_probe_periods": external.size().to_dict()}
    for name in CANDIDATES:
        r0 = z[z.strategy.eq(name)]
        course, mid, extra = [r0[r0["sample"] == s] for s in ("course", "mid", "fifth")]
        group = launch[launch.strategy.eq(name)]
        if (len(course), len(mid), len(extra), len(group)) != (3, 3, 2, len(COSTS)):
            raise ValueError("Missing required comparisons")
        starts = group[group.cost_bps.eq(BPS)].iloc[0]
        criteria = dict(course=bool(((course.net_change > 0) & (course.drawdown_change >= 0)
                                     & (course.tail_change <= 0)).all()),
                        launches=bool(starts.net_wins >= 22 and starts.drawdown_median >= 0
                                      and starts.tail_median <= 0 and (group.net_median > 0).all()),
                        mid=bool((mid.net_change > 0).sum() >= 2 and mid.drawdown_change.mean() >= 0
                                 and mid.tail_change.mean() <= 0),
                        external=bool(evidence >= 3))
        if name == "retention":
            criteria["early_shift"] = bool(extra.net_change.mean() > 0 and extra.drawdown_change.mean() >= 0
                                           and extra.tail_change.mean() <= 0 and extra.turnover_change.mean() < 0)
        if name == "vote":
            fresh = results[(results.strategy == name) & (results.reference == "confirmed")
                            & results["sample"].isin(["first", "early_first"])]
            primary = fresh[fresh.cost_bps.eq(BPS)]
            if len(primary) != 4 or len(fresh) != 4*len(COSTS):
                raise ValueError("Missing first-session results")
            criteria["first_session"] = bool((primary.net_change > 0).sum() >= 3
                                               and primary.drawdown_change.mean() >= 0
                                               and primary.tail_change.mean() <= 0
                                               and (fresh.groupby("cost_bps").net_change.median() > 0).all())
        decisions[name] = dict(criteria, accepted=all(criteria.values()))
    return decisions


def run_one(params):
    data, market, kind = params
    result = study_pool(data, market, kind)
    print("Completed", market, kind, flush=True)
    return result


def study(data, output):
    """离线生成固定费率和四种日历下的对照与诊断。"""
    from concurrent.futures import ProcessPoolExecutor
    from price_probes import check

    tasks = [(data, m, "regular") for m in p.MARKETS]
    tasks += [(data, m, "mid") for m in p.MARKETS]
    tasks += [(data, m, "fifth") for m in h.MARKETS]
    tasks.append((data, "chinext", "archive"))
    tasks.extend((data, m, "first") for m in p.MARKETS)
    tasks.append((data, "chinext", "early_first"))
    # 三个进程分别处理各股票池，不依赖任务完成顺序汇总。
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run_one, tasks))
    tables = {k: pd.concat([x[k] for x in rows if not x[k].empty], ignore_index=True) for k in rows[0]}
    tables["probes"] = check(data/"monthly_probes.npz")
    tables["intervals"], tables["omissions"] = uncertainty(tables["monthly"])
    tables["launches"] = launches(tables["comparisons"])
    checks = gates(tables["comparisons"], tables["launches"], tables["probes"])
    demarcation = ["market", "sample", "start_year", "cost_bps"]
    accounts = tables["accounts"]
    if (accounts.duplicated(demarcation+["rule"]).any() or accounts.end.max() > CUTOFF
            or not accounts.groupby(demarcation).rule.apply(lambda rules: set(ARMS).issubset(rules)).all()
            or int(tables["signals"].feature_count.min()) < 1):
        raise ValueError("Incomplete comparison")
    for name, df in tables.items():
        if df.empty or df.isna().any().any() or not np.isfinite(df.select_dtypes("number")).all().all():
            raise ValueError(f"Invalid {name} table")
    output.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        r.save_csv(df, output/(name+".csv"))
    meta = dict(baseline_revision="a2e7cf66f6ee30beb317cb72c144774b7b39e768",
                calendar_cutoff=str(CUTOFF.date()), capital_rmb=r.DEFAULT_CONFIG["initial_capital_rmb"],
                validations=checks, table_rows={name: len(df) for name, df in tables.items()},
                rebalances=int(accounts.rebalances.sum()),
                inputs=[describe(data/(name+".npz")) for name in FILES],
                scope="Research only. Overlapping dates. Independent markets test the added factor only.")
    r.write_json(output/"validation.json", meta)
    compare = tables["comparisons"]
    mask = compare["sample"].isin(["course", "mid", "fifth", "first", "early_first"]) & compare.cost_bps.eq(BPS)
    view = compare.loc[mask & compare.reference.eq("confirmed"),
                       ["market", "sample", "strategy", "net_before", "net_after",
                        "drawdown_change", "tail_change", "turnover_change"]]
    print(view.round(5).to_string(index=False))
    print("Research gates", checks)
    print("After trading costs, before management fees.", output)
