"""一个资金账户，共用每月两套实际报价。月内仓位目标明显改变时才追加交易。

在已有月末、月中检验上追加研究，2018 年以前的月中日期在固定规则后才补取。月末固定发单，
两次决策在容量修正前的仓位建议相差至少 25 个百分点，月中才重新选股调仓。以同样触发器
比较 retention 与 ordered。每次两笔订单共享 5% ADV，无法保证实际成交。

项目根目录运行 python run.py --intramonth。monthly 为原版 retention，trigger 为给它增加月中触发，
ordered_monthly 为前轮 ordered，候选 ordered_trigger 为同时采用两项改变。
raise_only 和 cut_only 是看到开发结果后追加的单向拆解，不作为独立候选。
所有账户共用风险警示和成交口径。月中只有完整信号后才能成交，原仓和到账现金连续结转。
月末比较见 --breadth。这里的 tight 同时使用三亿元、2.5% ADV、延迟补单和平方根冲击，
仍采用两套日历共同具备的涨跌停代理，未使用只覆盖月末的分位价格遮罩。
换手为按自然月平均。回撤为负，尾部损失为正。收益对照计入交易成本，产品费另列。
2018–25 月末和月中皆已研究，早期股价与旧回测重合，各三年起点也重叠。海外仅测仓位，
无完整估值和成交状态。半月和月度篮子按目标仓位预留双边费用，不可视作实盘。
omissions 在已实现收益序列上做删减，不重置后续持仓。intervals 同步重采样连续月块，
覆盖表内比较，未校正此前策略探索。未通过验收的结果也完整保留。
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS, RATE

import breadth
import pressure_study as ps
import early_mid
import extra_mid
import sh_recent
from continuity import handoff
from breadth_attribution import decompose


ARMS = ("monthly", "trigger", "ordered_monthly", "ordered_trigger")
EXTRA = ("raise_only", "cut_only")
REFERENCES = ARMS[:3]
TRIAL = ARMS[-1]


def combine(active, alternative, start, end):
    """输入固定，两套信号由各自的收盘资料生成。只同步成交所需开关，绝不填补估值。"""
    b, ss, fs, px = active
    other, mid, extra, second = alternative
    ss = [s for s in ss if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    if (len(ss) != len(mid) or not np.array_equal(b.codes, other.codes)
            or not b.dates.equals(other.dates) or not np.array_equal(b.marks, other.marks)
            or not np.array_equal(b.out, other.out, equal_nan=True)):
        raise ValueError("Cannot merge unrelated market panels")
    ix = np.array([s.execute_index for a, m in zip(ss, mid, strict=True) for s in (a, m)])
    if ((np.diff(ix) < 2).any() or ix[-1]+1 >= len(b.dates)
            or not np.array_equal(b.dates[ix[::2]].to_period("M"), b.dates[ix[1::2]].to_period("M"))):
        raise ValueError("Conflicting execution sessions")
    frames = b.frames.copy()
    for key in ("vol", "is_st"):
        v = frames[key].copy()
        v.iloc[ix[1::2]] = other.frames[key].iloc[ix[1::2]].to_numpy()
        frames[key] = v
    b = replace(b, frames=frames)
    quotes = {}
    for n, day in enumerate(b.dates[ix+1]):
        quotes[day] = (px if n % 2 == 0 else second)[day]
    forecasts = {s.index: fs[s.index] for s in ss}
    forecasts.update({s.index: extra[s.index] for s in mid})
    return b, ss, mid, forecasts, quotes


def routine(regular, mid, by, direction=0):
    """参考已经确定的首次目标，追加交易不能依据后续成交。"""
    if direction not in (-1, 0, 1):
        raise ValueError("Invalid trigger direction")
    picks = []
    for a, b in zip(regular, mid, strict=True):
        if b.index < a.index+2 or b.date <= a.date:
            raise ValueError("Overlapping trade")
        picks.append(a)
        gap = by[b.date]-by[a.date]
        if abs(gap) >= .25 and direction*gap >= 0:
            picks.append(b)
    return picks


def setup(data, market):
    regular, q = breadth.setup(data, market, "regular")
    panels, stats = [], [q]
    for panel in regular:
        early = panel[0].dates[-1] == pd.Timestamp(ps.h.LAST)
        if early:
            b, ss, px, x = early_mid.inputs(data, market)
        else:
            b, ss, px, x = extra_mid.combined(data, market)
            if market == "sh":
                b, ss, px = sh_recent.correct(data, b, ss, px)
        fs, rows = ps.signals(b, ss, x)
        added = breadth.augment(b, ss, rows).set_index("signal_date", verify_integrity=True)
        stats.append(added)
        start, end = b.dates[panel[1][0].execute_index], b.dates[-1]
        panels.append(combine(panel, (b, ss, fs, px), start, end))
    return panels, pd.concat(stats, verify_integrity=True).sort_index()


def replay(panels, stats, arm, fee, start, end, *, severe=False, trace=None):
    if arm not in ARMS+EXTRA:
        raise ValueError("Invalid model")
    spec, policy, by = breadth.settings("ordered" if arm.startswith("ordered") or arm in EXTRA else "retention", fee, stats)
    orders, ledgers, previous, state = [], [], None, None
    for b, regular, mid, fs, px in panels:
        pairs = [(a, m) for a, m in zip(regular, mid, strict=True)
                 if pd.Timestamp(start) <= b.dates[a.execute_index] <= pd.Timestamp(end)]
        if not pairs:
            continue
        main, additional = zip(*pairs, strict=True)
        direction = {"raise_only": 1, "cut_only": -1}.get(arm, 0)
        ss = list(main) if arm in ("monthly", "ordered_monthly") else routine(main, additional, by, direction)
        if previous is not None:
            qty, cash = state
            state = handoff(previous, b, ss[0].index, qty)[0], cash
        cfg = dict(ps.r.DEFAULT_CONFIG, backtest_start=str(b.dates[ss[0].execute_index].date()),
                   backtest_end=min(end, str(b.dates[-1].date())))
        spec.update(confirmed_exposure={s.index: by[s.date] for s in ss})
        if severe:
            cfg.update(initial_capital_rmb=300_000_000, capacity_participation=.025)
            spec.update(initial_capital=300_000_000, impact_coefficient=1.)
        d, t, state = ps.run_window(b, ss, fs, px, spec, cfg, policy, state, trace=trace,
                                  mode="next_close" if severe else "next_open")
        ps.check_bounds(t, policy, cfg)
        if not np.array_equal(t.signal_date, [s.date for s in ss]):
            raise ValueError("Shifted order dates")
        t["mid"] = ~t.signal_date.isin([s.date for s in main])
        t["proposal"] = t.signal_date.map(by)
        previous = b
        orders.append(t)
        ledgers.append(d)
    d, t = [pd.concat(a, ignore_index=True) for a in (ledgers, orders)]
    first = pd.DatetimeIndex(d.date).get_indexer(t.date)
    months = pd.period_range(start, end, freq="M")
    opening = d.date[~d.date.dt.to_period("M").duplicated()]
    if (not d.date.is_monotonic_increasing or d.date.duplicated().any()
            or not pd.DatetimeIndex(opening).to_period("M").equals(months)
            or not np.array_equal(opening, t.loc[~t.mid, "date"]) or first[0] != 0
            or (np.diff(first) < 2).any() or not np.array_equal(t.completion, d.date.iloc[first+1])
            or not np.array_equal(t.signal_date.iloc[1:], d.date.iloc[first[1:]-1])):
        raise ValueError("Shifted additional trade or incomplete account")
    if severe:
        ps.check_costs(d, fee, 1.)
    else:
        ps.h.check_funding(d, t, first, fee, 1., 1.)
    row = ps.st.account(d, t, False, cfg=cfg)
    row.update(mean_turnover=t.turnover.sum()/len(months), additional_trades=int(t.mid.sum()))
    return row, d, t


def pool(args):
    data, market = args
    panels, stats = setup(data, market)
    accounts, changes, visits, daily, factors, tracking = [], [], [], [], [], []
    trials = list(product(ps.periods(market, "regular"), COSTS))
    trials.append((("tight", *ps.p.PERIODS["course"]), BPS))
    for (sample, start, end), fee in trials:
        key = dict(market=market, sample=sample, start_year=int(start[:4]), cost_bps=fee)
        outcomes = {}
        for arm in ARMS+(EXTRA if sample not in ("launch", "tight") else ()):
            trace = [] if sample == "course" and fee == BPS else None
            row, d, t = replay(panels, stats, arm, fee, start, end, severe=sample == "tight", trace=trace)
            if trace is not None:
                b, regular, mid, fs, px = panels[-1]
                signals = {s.date: s for s in regular+mid}
                panel = (b, [signals[day] for day in t.signal_date], fs, px)
                parts, risk = decompose(panel, d, trace, arm)
                factors.append(parts.assign(market=market, cost_bps=fee))
                tracking.append(dict(risk, market=market, cost_bps=fee))
                del trace
            outcomes[arm] = row, d.set_index("date").return_net
            accounts.append(dict(key, rule=arm, **row))
            if sample in ("course", "earlier", "past", "tight"):
                visits.append(t.assign(**key, rule=arm))
                daily.append(d[["date", "nav", "return_net", "prior", "trading_cost", "cash"]].assign(**key, rule=arm))
        changes.extend(ps.compare_one(outcomes, key, TRIAL, REFERENCES))
    print("Completed intramonth", market, flush=True)
    return dict(contributions=pd.concat(factors, ignore_index=True), tracking=pd.DataFrame(tracking),
                accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(changes),
                orders=pd.concat(visits, ignore_index=True), daily=pd.concat(daily, ignore_index=True),
                signals=stats.reset_index().assign(market=market))


def criteria(results, launches, probes):
    """2018–2025 是开发期。其他账户用于验证，失败也按同一指标输出。"""
    tests = {}
    strict = probes[~probes.gaps & probes.cost_bps.eq(BPS)]
    for ref in REFERENCES:
        z = results[results.reference.eq(ref)]
        cold = strict[strict.reference.eq(ref)]
        if len(cold) != 5 or cold.market.nunique() != 5 or cold.periods.min() < 60:
            raise ValueError("Incomplete international verification")
        beat = (cold.mean_change > 0) & (cold.zero_change >= 0) & (cold.tail_change <= 0)
        tests[ref+"_overseas"] = bool(beat.sum() >= 3)
        for fee in COSTS:
            subset = z[z.cost_bps.eq(fee)]
            warm = subset[subset["sample"].eq("course")]
            old = subset[subset["sample"].isin(["earlier", "past"])]
            a = launches[(launches.reference == ref) & (launches.cost_bps == fee) & launches.phase.eq("all")]
            if (len(warm), len(old), len(a)) != (3, 5, 1) or a.windows.iat[0] != 43:
                raise ValueError("Missing mandatory comparisons")
            t = a.iloc[0]
            tag = f"{ref}_{fee}"
            tests[tag+"_course"] = bool(((warm.net_change > 0) & (warm.sharpe_change > 0)
                                         & (warm.drawdown_change >= 0) & (warm.tail_change <= 0)).all())
            tests[tag+"_history"] = bool((old.net_change > 0).sum() >= 3 and old.drawdown_change.mean() >= 0
                                          and old.tail_change.mean() <= 0 and old.sharpe_change.median() > 0)
            tests[tag+"_cohorts"] = bool(t.net_wins >= 22 and t.sharpe_wins >= 22 and t.drawdown_median >= 0
                                          and t.matched_median > 0 and t.tail_median <= 0)
        tight = z[z["sample"].eq("tight")]
        tests[ref+"_tight"] = bool(len(tight) == 3 and tight.net_change.median() > 0
                                    and tight.drawdown_change.median() >= 0 and tight.tail_change.median() <= 0)
    return dict(accepted=all(tests.values()), criteria=tests)


def probe_returns(monthly, left, right, arm, fee):
    """仓位模块的配对检验。每个独立篮子按目标仓位预留双边万五费用。月中未触发时保留原篮子。"""
    if arm not in ARMS:
        raise ValueError("Unknown sizing rule")
    col = "ordered" if arm.startswith("ordered") else "base"
    a = left[col].to_numpy()
    b = right[col].to_numpy()
    changed = (right.can_trade.to_numpy() & (np.abs(b-a) >= .25) & (arm in ("trigger", TRIAL)))
    if fee != BPS:
        raise ValueError(f"Trading cost is fixed at {BPS} bps per fill")
    rate = 2*RATE
    output = []
    for field in ("ret", "ret_zero"):
        full = a*(monthly[field].to_numpy()-rate)
        first = a*(left[field].to_numpy()-rate)
        second = b*(right[field].to_numpy()-rate)
        # 这是分段等权篮子的诊断，没有中国账户的两阶段结算、涨跌停或容量限制。
        output.append(np.where(changed, (1+first)*(1+second)-1, full))
    return *output, int(changed.sum())


def external(data):
    import global_check
    import extra_global
    import half_month

    months = pd.concat([global_check.read(data), extra_global.read(data)], ignore_index=True)
    halves = half_month.read(data, complete=True)
    halves["ordered"] = [breadth.budgets(x.base, x.week, x.month, x.quarter, x.v21, x.v63)["ordered"]
                         for x in halves.itertuples()]
    rows = []
    for (market, gaps), whole in months.groupby(["market", "gaps"]):
        x = halves[(halves.market == market) & (halves.gaps == gaps)]
        first, second = x.iloc[::2], x.iloc[1::2]
        for field in ("date", "entry", "count", "base", "week", "month", "quarter", "v21", "v63"):
            if not np.array_equal(first[field], whole[field]):
                raise ValueError("Mismatched first decision")
        if not np.array_equal(whole.exit, second.exit):
            raise ValueError("Mismatched basket exit")
        for fee in COSTS:
            candidate, zero, count = probe_returns(whole, first, second, TRIAL, fee)
            for ref in REFERENCES:
                old, old_zero, n = probe_returns(whole, first, second, ref, fee)
                rows.append(dict(market=market, gaps=gaps, cost_bps=fee, periods=len(whole), reference=ref,
                                 start=whole.entry.min(), end=whole.exit.max(), adjusted=count, adjusted_reference=n,
                                 mean_before=old.mean(), mean_after=candidate.mean(), mean_change=(candidate-old).mean(),
                                 zero_change=(zero-old_zero).mean(), tail_change=ps.st.loss_tail(candidate)-ps.st.loss_tail(old)))
    return pd.DataFrame(rows)


def diagnostics(daily, *, trial=TRIAL, references=REFERENCES):
    intervals, omissions = [], []
    daily = daily[daily.rule.isin((*references, trial))]
    for sample in ("course", "earlier", "past"):
        block = daily[daily["sample"] == sample]
        dates = block.date.dt.to_period("M")
        logs = np.log1p(block.return_net)
        frame = logs.groupby([dates, block.market, block.cost_bps, block.rule]).sum().unstack(["market", "cost_bps", "rule"])
        days = block.groupby(dates).date.nunique().reindex(frame.index).to_numpy()
        if frame.isna().any().any() or days.sum()*len(frame.columns) != len(block):
            raise ValueError("Incomplete monthly returns")
        indices, gaps = [], []
        for m, fee, ref in product(sorted(block.market.unique()), COSTS, references):
            before, after = (frame[m, fee, k].to_numpy() for k in (ref, trial))
            key = dict(market=m, cost_bps=fee, reference=ref, sample=sample)
            indices.append(key)
            gaps.append(after-before)
            masks = {str(y): frame.index.year != y for y in frame.index.year.unique()}
            masks["best_two_months"] = ~np.isin(np.arange(len(frame)), np.argsort(after-before)[-2:])
            for name, mask in masks.items():
                a, b = np.expm1(np.array([before[mask].sum(), after[mask].sum()])*ps.g.ANNUAL/days[mask].sum())
                omissions.append(dict(key, omitted=name, before=a, after=b, change=b-a))
        for n in (3, 6, 12):
            data = ps.p.synchronized_intervals(np.column_stack(gaps), days, n)
            intervals.append(pd.concat([pd.DataFrame(indices), data], axis=1))
    return pd.concat(intervals, ignore_index=True), pd.DataFrame(omissions)


def study(data, output):
    from concurrent.futures import ProcessPoolExecutor
    from breadth_study import save
    from market_data import describe

    with ProcessPoolExecutor(max_workers=3) as executor:
        groups = list(executor.map(pool, [(data, m) for m in ps.p.MARKETS]))
    tables = {k: pd.concat([g[k] for g in groups], ignore_index=True) for k in groups[0]}
    controls = tables["accounts"]
    keys = ["market", "sample", "start_year", "cost_bps"]
    expected = {(m, sample, int(first[:4]), fee) for m in ps.p.MARKETS
                for sample, first, _ in ps.periods(m, "regular") for fee in COSTS}
    expected.update((m, "tight", 2018, BPS) for m in ps.p.MARKETS)
    def valid_rules(part):
        expected_rules = ARMS if part["sample"].iat[0] in ("launch", "tight") else ARMS+EXTRA
        return set(part.rule) == set(expected_rules)

    if (set(controls.groupby(keys).groups) != expected or controls.duplicated(keys+["rule"]).any()
            or not all(valid_rules(group) for _, group in controls.groupby(keys))
            or controls.end.max() > ps.CUTOFF or tables["signals"].signal_date.max() > ps.CUTOFF):
        raise ValueError("Incomplete intramonth accounts")
    tables["launches"] = ps.launches(tables["comparisons"])
    tables["probes"] = external(data)
    tables["intervals"], tables["omissions"] = diagnostics(tables["daily"])
    decision = criteria(tables["comparisons"], tables["launches"], tables["probes"])
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "global_check", "extra_global", "half_month")
    ps.r.write_json(output/"validation.json",
                    dict(checks=decision, candidate=TRIAL, reference_revision="c9ff8308bfedc5012be0b704403c309e18d66abc",
                         threshold=.25, rebalances=int(controls.rebalances.sum()), rows={k: len(v) for k, v in tables.items()},
                         inputs=[describe(data/(f+".npz")) for f in files], cutoff=str(ps.CUTOFF.date())))
    cols = ["market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover"]
    print(controls.loc[controls["sample"].eq("course") & controls.cost_bps.eq(BPS), cols].round(5).to_string(index=False))
    print("Research gates", decision, output)
