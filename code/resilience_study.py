"""python run.py --resilience

研究版。开发期为 2011 至 2019 年，2020 至 2021、2022 至 2025 年分开复验。
开发中筛过 135 个信号与对照列、74 项市场统计和 102 组方案记录（含重复和基准）。
复验期价格在本仓库的旧研究中已经使用。第八交易日信号没有用来选方案，价格路径仍有重叠。
信号日收盘后决定，下次收盘撮合。常规换股余单在再下一交易日补买。
新增风险单只交易一次，实际仓位受现金、成交限额、价格限制和停牌影响。
三张报表均披露后才用扣非利润变化。原库可能有事后修订。日线无法还原排队成交或手数。
旧账户沿用原期限的逆回购。新账户后续可能需要现金，只做隔夜，另列共同不计息结果。
所有账户各自从空仓启动。窗口重叠，置信区间未校正策略搜索，不代表实盘效果。
"""
from __future__ import annotations

from trading_cost import BPS, check_costs

import numpy as np
import pandas as pd

import breadth
import disclosures
import intramonth
import pressure
import repo_cash
import repo_inputs
import research
import resilience as rs
import resilience_inputs as ri
import settlement
import unified as u
import unified_study as us
from breadth_study import save

CALENDARS = ("regular", "eighth", "fourth", "archive", "crisis")


def overnight(daily, orders, extra, rates, capital):
    """换股、补单和风险单在开盘前已知。即使未成交也不能在这些日期借出现金。"""
    days, quotes, periods = rates
    blocked = set(orders.date) | set(orders.completion) | {row["date"] for row in extra}
    if any(k != 0 or release != j+1 for j, k, release, *_ in periods):
        raise ValueError("Daily stock orders require overnight cash")
    usable = [row for row in periods if days[row[0]] not in blocked and days[row[2]] <= daily.index[-1]]
    book, _ = repo_cash.sweep(daily, days, quotes, usable, capital)
    np.testing.assert_array_equal(book.date, daily.index)
    return (book.nav-book.base_nav).to_numpy()


def account(panel, group, state, inputs, risk, start, end, capital, fee, severe, rates=None,
            *, original_ranking=False, daily_control=True):
    b, main, mid, fs, px = panel
    spec, _, by = breadth.settings("ordered", fee, state)
    counts = []

    def select(score, eligible, held, n, buffer):
        z = score if original_ranking else score+.125*held
        chosen = u.quota(z, eligible, held, n, buffer, group=group)
        counts.append(np.bincount(group[chosen], minlength=len(u.MARKETS)))
        return chosen

    if not capital > 0 or fee < 0 or not np.isfinite([capital, fee]).all():
        raise ValueError("Invalid capital or fee")
    spec.update(selector=select, holdings=u.count(capital), initial_capital=capital, capacity_blend=original_ranking)
    if severe:
        spec["impact_coefficient"] = 1.
    ix = [j for j, s in enumerate(main) if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    if not ix or pd.Timestamp(end) > b.dates[-1]:
        raise ValueError("Empty or incomplete account interval")
    events = [main[j] for j in ix]
    schedule = intramonth.routine(events, [mid[j] for j in ix], by) if mid else events
    spec["confirmed_exposure"] = {
        s.index: by[s.date] if original_ranking else pressure.exposure(by[s.date]) for s in schedule}
    cfg = dict(research.DEFAULT_CONFIG, initial_capital_rmb=capital, capacity_participation=.025 if severe else .05,
               approximate_price_limit_filter=True, backtest_start=str(b.dates[schedule[0].execute_index].date()),
               backtest_end=end)
    cap = cfg["inverse_volatility_weight_cap"]
    ctrl = rs.Controller(inputs, risk, cap) if daily_control else None
    daily, orders, _ = settlement.replay(b, schedule, fs, spec, cfg, px,
                                          "next_close" if severe else "next_open", overlay=ctrl)
    d = daily.set_index("date")
    path = d[["nav", "cash", "bought", "sold", "trading_cost"]].copy()
    extra = ctrl.log if ctrl else []
    path["interest"] = 0. if rates is None else overnight(d, orders, extra, rates, capital)
    if ((np.asarray(counts) > spec["holdings"]//2).any() or
            not np.array_equal(np.sum(counts, axis=1), orders.selected) or
            not np.array_equal(orders.signal_date, [s.date for s in schedule])):
        raise ArithmeticError("Inconsistent scheduled trades")
    orders[list(u.MARKETS)] = np.array(counts)
    orders["mid"] = ~orders.signal_date.isin([s.date for s in events])
    orders["proposal"] = orders.signal_date.map(by)
    if ctrl:
        info = pd.DataFrame(ctrl.regular)
        if (not info.signal_date.equals(orders.signal_date) or (info.max_weight > cap+1e-10).any()
                or (orders.target > info.ceiling+1e-10).any()):
            raise ArithmeticError("Scheduled order above risk limit")
        orders = pd.concat([orders, info.drop(columns="signal_date")], axis=1)
    for row in extra:
        j = row.pop("index")
        row.update(signal_date=b.dates[j], ceiling=risk.at[j, "ceiling"], floor=risk.at[j, "floor"])
        if row["date"] != b.dates[j+1] or row["date"] in set(orders.date) | set(orders.completion):
            raise ArithmeticError("Incorrect unscheduled order date")
    actions = pd.DataFrame(extra)
    if ((orders.max_participation > cfg["capacity_participation"]+1e-10).any() or
            (len(actions) and (actions.max_participation > cfg["capacity_participation"]+1e-10).any())):
        raise ArithmeticError("Excess market participation")
    return path, orders, actions


def scenarios(sample, *, trial="resilience"):
    """窗口以首次实际交易日所在月份开始。每次都从原始本金重新建仓。"""
    if sample == "regular":
        yield "course", "2018-01-01", "2025-12-31"
        yield "bridge", "2020-01-01", "2021-12-31"
        if trial in ("crossfit", "net", "joint", "guarded"):
            yield "frozen", "2020-01-01", "2025-12-31"
        yield "review", "2022-01-01", "2025-12-31"
        yield "development", "2016-02-01", "2019-12-31"
        for year in range(2018, 2024):
            yield "rolling", f"{year}-01-01", f"{year+2}-12-31"
    elif sample == "archive":
        yield sample, "2011-01-01", "2015-12-31"
    elif sample == "crisis":
        yield sample, "2005-02-01", "2010-12-31"
    elif sample == "late":
        yield sample, "2016-02-01", "2025-12-31"
        yield "late_review", "2022-01-01", "2025-12-31"
    elif sample == "fourth":
        yield sample, "2016-02-01", "2021-12-31"
    elif sample == "eighth":
        yield sample, "2016-02-01", "2025-12-31"
        yield "eighth_review", "2022-01-01", "2025-12-31"
    else:
        raise ValueError("Unknown sample")


def cases(label):
    yield 100_000_000, BPS, False
    if label in ("course", "bridge", "review", "development", "archive", "frozen"):
        yield 300_000_000, BPS, True


def cash_plans(data):
    days, quotes = repo_inputs.read(data)
    return [(days, quotes, repo_cash.plans(days, quotes["open"], overnight=x)) for x in (False, True)]


def compare(a, b, capital):
    one, two = us.metrics(a, capital), us.metrics(b, capital)
    cashless = us.contrast(us.metrics(a.assign(interest=0.), capital), us.metrics(b.assign(interest=0.), capital),
                           a.nav, b.nav)
    diffs = us.contrast(one, two, a.nav+a.interest, b.nav+b.interest)
    return dict(**diffs, stock_only_joint=cashless["joint"], stock_only_sharpe_change=cashless["sharpe_rf0_change"],
                stock_only_drawdown_change=cashless["max_drawdown_change"],
                stock_only_tail_change=cashless["worst_5pct_loss_change"])



def references(entries, states, base, common, group, start, end, capital, fee, severe, old_rates):
    parts = [us.account(entry[0], q, capital/len(entries), fee, start, end, severe, old_rates)[0]
             for entry, q in zip(entries, states, strict=True)]
    if not all(x.index.equals(parts[0].index) for x in parts):
        raise ValueError("Misaligned separate accounts")
    separate = sum(parts)/len(parts)
    original, _ = us.account(base, common, capital, fee, start, end, severe, old_rates, group)
    return separate, original


def controlled(data, sample, entries, reports, plans):
    markets = ri.markets(sample)
    pooled, group = ri.panel(entries, sample)
    base = u.global_scores(pooled)
    inputs = ri.read(data, sample, base, reports)
    full = rs.rescore(base, inputs.features)
    risk = rs.risk_path(base[0], base[1])
    days = base[0].dates
    accounts, comparisons, daily, scheduled, extra, attribution = [], [], [], [], [], []
    for label, start, end in scenarios(sample):
        states = [u.state(e, start) for e in entries]
        common = u.consensus(base, states, cautious=True, markets=markets)
        old_rates, rates = plans if sample == "regular" and start >= "2018" else (None, None)
        for capital, fee, severe in cases(label):
            key = dict(sample=label, start=start, end=end, cost_bps=fee, capital=capital,
                       severe=severe, repo=rates is not None)
            separate, original = references(entries, states, base, common, group, start, end, capital, fee,
                                             severe, old_rates)
            args = (group, common, inputs, risk, start, end, capital, fee, severe, rates)
            trial, orders, actions = account(full, *args)
            for rule, path in [("separate", separate), ("unified", original), ("resilience", trial)]:
                accounts.append(dict(**key, rule=rule, **us.metrics(path, capital)))
                daily.append(path.reset_index().assign(**key, rule=rule))
                if rule != "resilience":
                    comparisons.append(dict(**key, reference=rule, **compare(path, trial, capital)))
            scheduled.append(orders.assign(**key))
            if not actions.empty:
                extra.append(actions.assign(**key))
            if label in ("course", "review", "bridge", "eighth") and not severe:
                # 不据此改选。每个拆解都走自己的资金与仓位路径。
                omit = rs.rescore(base, inputs.features, profit=False)
                for name, scheme, options in [
                        ("no_daily", full, {"daily_control": False}),
                        ("no_selection", base, {"original_ranking": True}),
                        ("no_profit", omit, {})]:
                    path, _, _ = account(scheme, *args, **options)
                    attribution.append(dict(**key, rule=name, **us.metrics(path, capital)))
        print("resilience", label, start, end, flush=True)
    tables = dict(accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(comparisons),
                  daily=pd.concat(daily, ignore_index=True), scheduled=pd.concat(scheduled, ignore_index=True),
                  coverage=inputs.coverage.assign(calendar=sample),
                  risk=risk.assign(date=days[risk.index], calendar=sample).reset_index(drop=True))
    if extra:
        tables["interventions"] = pd.concat(extra, ignore_index=True)
    if attribution:
        tables["ablation"] = pd.DataFrame(attribution)
    return tables


def validation(tables, *, trial="resilience"):
    if trial not in ("resilience", "rotation", "crossfit", "net", "joint", "guarded"):
        raise ValueError("Unknown study")
    calendars = CALENDARS if trial == "resilience" else CALENDARS+("late",)
    if trial in ("crossfit", "net", "joint", "guarded"):
        calendars = tuple(k for k in calendars if k != "crisis")
    rows = tables["comparisons"]
    accounts = tables["accounts"]
    check_costs(tables["daily"])
    checks = rows[rows.reference == "unified"].copy()
    expected = [(label, start, end, cap, fee, stress)
                for sample in calendars for label, start, end in scenarios(sample, trial=trial)
                for cap, fee, stress in cases(label)]
    keys = ["sample", "start", "end", "capital", "cost_bps", "severe"]

    def complete(table):
        if sorted(table[keys].itertuples(index=False, name=None)) != sorted(expected):
            raise ValueError("Incomplete or duplicate scenarios")

    if set(rows.reference) != {"unified", "separate"} or set(accounts.rule) != {"unified", "separate", trial}:
        raise ValueError("Missing account comparisons")
    for _, subset in rows.groupby("reference"):
        complete(subset)
    for _, subset in accounts.groupby("rule"):
        complete(subset)
    tape = tables["coverage"]
    if trial == "resilience":
        decisions = tables["risk"].date
    elif trial in ("net", "joint", "guarded"):
        decisions = tables["scheduled"].signal_date
    else:
        decisions = tables["forecasts" if trial == "crossfit" else "style"].signal_date
    if trial not in ("net", "joint", "guarded") and not tape.minimum_lag_days[tape.reports > 0].gt(0).all():
        raise ValueError("Disclosure used before publication")
    if (not tape.signal_date.dt.year.le(2025).all() or not tables["daily"].date.dt.year.le(2025).all()
            or not decisions.dt.year.le(2025).all()):
        raise ValueError("Price or disclosure cutoff violated")
    dates = {name: set(group.signal_date) for name, group in tape.groupby("calendar")}
    overlap = len(dates["regular"] & dates["eighth"])
    main = checks[checks["sample"].isin(["course", "review", "bridge", "frozen"])]
    additional = ["crisis", "eighth", "eighth_review", "late", "late_review"]
    if trial in ("crossfit", "net", "joint", "guarded"):
        additional.append("fourth")
    outside = checks[checks["sample"].isin(additional)]
    gains = (checks.annualized_return_change > 0) & (checks.sharpe_rf0_change > 0)
    rolling = checks[checks["sample"].eq("rolling")].assign(gain=gains)
    by_fee = rolling.groupby("cost_bps").gain.sum()
    qualify = bool(main.joint.all() and outside.joint.all() and (by_fee >= 4).all())
    primary = main[main["sample"].isin(["course", "review", "frozen"]) & ~main.severe]
    strong = bool((primary.annualized_return_change >= .03).all() and (primary.sharpe_rf0_change >= .2).all()
                  and (primary.block6_low > 0).all())
    return dict(research_only=True, strategy=trial, cutoff="2025-12-31", development="2011-2019", prior_prices_seen=True,
                independent_samples=False, financial_revision_risk=True, tested_settings=len(expected),
                eighth_signals=len(dates["eighth"]), eighth_overlapping_regular=overlap,
                risk_and_return_wins=int(checks.joint.sum()), return_and_sharpe_wins=int(gains.sum()),
                main_joint=int(main.joint.sum()), main_cases=len(main), external_joint=int(outside.joint.sum()),
                external_cases=len(outside), rolling_wins={str(k): int(v) for k, v in by_fee.items()},
                risk_and_return_pass=qualify, large_effect_and_uncertainty_pass=strong,
                promote=qualify and strong)


def finish(parts, output, *, trial="resilience"):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    result = validation(tables, trial=trial)
    save(tables, output)
    research.write_json(output/"validation.json", result)
    print(trial, result, flush=True)


def study(data, output):
    plans = cash_plans(data)
    reports = disclosures.read(data)
    parts = []
    for sample in CALENDARS:
        parts.append(controlled(data, sample, ri.load(data, sample), reports, plans))
    finish(parts, output)
