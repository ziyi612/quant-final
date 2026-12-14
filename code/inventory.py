"""在共用撮合规则下对照持仓预算和下单方向。输出研究结果，不覆盖默认策略。

inventory 采用两项调整。size_only 仅调选股后的资金分配，orders_only 仅调委托。
表中金额按初始资金归一化，账户汇总另列本币金额。projected 仅按首日委托价上界估算，
realized 是补单日收盘后实际股票仓位。高于单股目标的旧仓可能因额度、停牌或涨跌而留存。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import breadth
import intramonth as im
import neighbors as ng
import pressure_study as ps
from continuity import handoff
from settlement import replay
from stock_budget import Budget

TRIAL = "inventory"
REFERENCES = ("monthly", "neighbors_monthly", "neighbors")
ARMS = (*REFERENCES, TRIAL)
EXTRA = ("size_only", "orders_only")
MARKETS = ps.p.MARKETS


def account(panels, q, arm, fee, start, end, *, severe=False, foreign=False, strict=False,
            shifted=False, buy_policy=None, capital=None, selector=None, holdings=None, weight_cap=None):
    """每组都重新建仓。交接仅换算份额，先前的持仓和现金完整保留。"""
    if (arm not in ARMS+EXTRA or fee not in COSTS or (severe and (foreign or shifted))
            or (strict and not foreign) or (shifted and foreign)):
        raise ValueError("Unknown or incompatible settings")
    base = "retention" if arm == "monthly" else "ordered"
    if foreign:
        # 海外实验只定义 ordered 仓位。复用相同的选股规格和缓冲区。
        if base != "ordered":
            raise ValueError("Foreign test has no fundamental baseline")
        q = q.assign(confirmed=q.ordered)
    spec, _, by = breadth.settings(base, fee, q)
    if capital is None:
        capital = 10_000_000_000 if foreign else 300_000_000 if severe else 100_000_000
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Invalid account capital")
    if holdings is not None:
        if not isinstance(holdings, int) or holdings < 1:
            raise ValueError("Invalid target count")
        spec["holdings"] = holdings
    if selector is not None:
        spec["selector"] = selector
    participation = .01 if strict else .025 if severe else .05
    spec["initial_capital"] = capital
    if severe:
        spec["impact_coefficient"] = 1.
    ledger, tickets, previous, state = [], [], None, None
    for b, regular, mid, fs, px in panels:
        indices = [j for j, s in enumerate(regular) if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
        if not indices:
            continue
        main = [regular[j] for j in indices]
        if shifted or arm in ("monthly", "neighbors_monthly"):
            ss = main
        else:
            ss = im.routine(main, [mid[j] for j in indices], by)
        actions = {s.index: 0 for s in main}
        for j, s in enumerate(ss):
            if s.index not in actions:
                actions[s.index] = int(np.sign(by[s.date]-by[ss[j-1].date]))
        if previous is not None:
            if previous.dates[-1] != b.dates[ss[0].index]:
                raise ValueError("Broken handoff")
            state = handoff(previous, b, ss[0].index, state[0])[0], state[1]
        cfg = dict(ps.r.DEFAULT_CONFIG, initial_capital_rmb=capital, capacity_participation=participation,
                   approximate_price_limit_filter=not foreign,
                   backtest_start=str(b.dates[ss[0].execute_index].date()),
                   backtest_end=min(str(b.dates[-1].date()), end))
        if weight_cap is not None:
            if not 0 < weight_cap <= cfg["inverse_volatility_weight_cap"]:
                raise ValueError("Alternative weight cap may only tighten risk")
            cfg["inverse_volatility_weight_cap"] = weight_cap
        spec["confirmed_exposure"] = {s.index: by[s.date] for s in ss}
        budget = Budget(actions, cfg["inverse_volatility_weight_cap"], use_weights=arm in (TRIAL, "size_only"),
                        use_plan=arm in (TRIAL, "orders_only"))
        mode = "next_close" if foreign or severe else "next_open"
        d, t, state = replay(b, ss, fs, spec, cfg, px, mode, state, target_rule=budget, buy_policy=buy_policy)
        audit = pd.DataFrame(budget.log)
        if (not audit.signal_date.equals(t.signal_date) or not np.array_equal(t.signal_date, [s.date for s in ss])
                or not np.array_equal(t.date, [b.dates[s.index+1] for s in ss])
                or not np.array_equal(t.completion, [b.dates[s.index+2] for s in ss])):
            raise ValueError("Misaligned signals or settlements")
        t = pd.concat([t, audit.drop(columns="signal_date")], axis=1)
        t["proposal"] = t.signal_date.map(by)
        t["mid"] = t.action.ne(0)
        t["realized"] = (1-d.cash/d.nav).to_numpy()[pd.DatetimeIndex(d.date).get_indexer(t.completion)]
        t["excess"] = (t.realized-t.desired).clip(lower=0.)
        if budget.use_plan:
            # 把零头误差同有方向的交易区分，月中绝不同时旋转持仓。
            buy, sell = t.first_buys+t.second_buys, t.first_sales
            if ((buy[t.action.eq(-1)] > 1e-9).any() or (sell[t.action.eq(1)] > 1e-9).any()
                    or (t.target > 1+1e-9).any()):
                raise ArithmeticError("Unexpected opposite-side order")
        previous = b
        ledger.append(d)
        tickets.append(t)
    d, t = (pd.concat(v, ignore_index=True) for v in (ledger, tickets))
    dates = pd.DatetimeIndex(d.date)
    ix = dates.get_indexer(t.date)
    months = pd.period_range(start, end, freq="M")
    regular_dates = pd.DatetimeIndex(t.date[~t.mid])
    if (dates.has_duplicates or not dates.is_monotonic_increasing or dates[-1] > ps.CUTOFF
            or not regular_dates.to_period("M").equals(months) or ix[0] != 0 or (np.diff(ix) < 2).any()
            or not np.array_equal(t.completion, dates[ix+1])
            or not np.array_equal(t.signal_date.iloc[1:], dates[ix[1:]-1])
            or not (t.signal_date < t.date).all() or (t.max_participation > participation+1e-9).any()
            or (not shifted and not regular_dates.equals(dates[~dates.to_period("M").duplicated()]))):
        raise ValueError("Invalid account chronology or liquidity")
    if severe:
        ps.check_costs(d, fee, 1.)
    else:
        ps.h.check_funding(d, t, ix, fee, 1., 1.)
    result = ps.st.account(d, t, False, cfg=cfg)
    result.update(mean_turnover=t.turnover.sum()/len(months), additional_reviews=int(t.mid.sum()),
                  mid_trades=int((t.mid & t.turnover.gt(1e-10)).sum()), mean_excess=t.excess.mean(),
                  worst_excess=t.excess.max(), large_excess=int(t.excess.gt(.1).sum()))
    if shifted:
        month = d.groupby(d.date.dt.to_period("M"))
        result["positive_month_share"] = (month.nav.last() > month.prior.first()).iloc[1:].mean()
    if foreign:
        pos = previous.dates.get_loc(dates[-1])
        stale = previous.frames["vol"].iloc[pos].to_numpy() <= 0
        residual = state[0][stale] @ previous.marks[pos, stale]
        result.update(terminal_stale=residual/d.nav.iat[-1],
                      annual_zero=(d.nav.iat[-1]-residual)**(252/len(d))-1)
        for k in ("starting_assets", "ending_assets", "trading_cost"):
            result[k+"_krw"] = result.pop(k+"_rmb")
        result.pop("after_product_fees")
    return result, d, t


def run_cases(items):
    accounts, changes, orders, days = [], [], [], []
    for base, enriched, q, key, start, end, controls, rules, flags in items:
        results = {}
        for arm in rules:
            using = base if arm == "monthly" else enriched
            row, d, t = account(using, q, arm, key["cost_bps"], start, end, **flags)
            results[arm] = row, d.set_index("date").return_net
            accounts.append(dict(**key, rule=arm, **row))
            if key["sample"] not in ("history", "launch"):
                orders.append(t.assign(rule=arm, **key))
                cols = ["date", "prior", "nav", "cash_before", "cash", "bought", "sold", "trading_cost", "return_net"]
                days.append(d[cols].assign(rule=arm, **key))
        changes.extend(ps.compare_one(results, key, TRIAL, controls))
    return dict(accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(changes),
                orders=pd.concat(orders, ignore_index=True), daily=pd.concat(days, ignore_index=True))


def domestic(data, market):
    base, q = im.setup(data, market)
    enriched, _ = ng.enrich(base, q)
    hist = None
    for sample, start, end, fee in ng.samples(market):
        if sample == "archive" and hist is None:
            hist, past = ng.archived(data)
            extra, _ = ng.enrich(hist, past)
        a, b, stats = (hist, extra, past) if sample == "archive" else (base, enriched, q)
        key = dict(market=market, sample=sample, start_year=int(start[:4]), cost_bps=fee)
        rules = ARMS if sample in ("launch", "history", "tight") else ARMS+EXTRA
        yield a, b, stats, key, start, end, REFERENCES, rules, dict(severe=sample == "tight")


def outside(data, market):
    if market == "kr":
        from korea_panel import prepare
        for strict in (False, True):
            b, main, mid, fs, px, q = prepare(data, strict)
            panel = [(b, main, mid, fs, px)]
            for start, fee in product(("2008-04-01", "2009-01-01"), COSTS):
                key = dict(market=market, sample="strict" if strict else "regular",
                           start_year=int(start[:4]), cost_bps=fee)
                yield panel, panel, q, key, start, "2017-05-31", ("neighbors",), ("neighbors", TRIAL, *EXTRA), dict(
                    foreign=True, strict=strict)
    else:
        import tenth
        b, ss, px, x = tenth.inputs(data, market)
        fs, rows = ps.signals(b, ss, x)
        q = breadth.augment(b, ss, rows).set_index("signal_date", verify_integrity=True)
        base = [(b, ss, [], fs, px)]
        # 每期只有一次决策。直接逐个主信号添加近邻评分。
        from dataclasses import replace
        from links import overlay
        added = {}
        for s in ss:
            ids = np.flatnonzero(s.eligible)
            increment = np.zeros(len(b.codes))
            increment[ids] = overlay(b.marks[s.index-252:s.index+1, ids])/4
            original = fs[s.index]
            scores = dict(original.scores)
            for model in ("tilt", "pressure"):
                scores[model] = scores[model]+increment
            added[s.index] = replace(original, scores=scores)
        panel = [(b, ss, [], added, px)]
        for fee in COSTS:
            key = dict(market=market, sample="tenth", start_year=2005, cost_bps=fee)
            yield base, panel, q, key, tenth.FIRST, tenth.LAST, ("neighbors", "monthly"), (
                "monthly", "neighbors", TRIAL, *EXTRA), dict(shifted=True)


def group(args):
    data, market, test = args
    result = run_cases((outside if test else domestic)(data, market))
    print("Completed", market, "additional data" if test else "main accounts", flush=True)
    return result


def decide(tables):
    """所有分组均保留，按固定标准逐一对照。"""
    tests = {}
    main = {(m, name, int(start[:4]), fee): (REFERENCES, ARMS if name in ("launch", "history", "tight")
                                             else ARMS+EXTRA)
            for m in MARKETS for name, start, _, fee in ng.samples(m)}
    shifted = {(m, "tenth", 2005, fee):
               (("neighbors", "monthly"), ("monthly", "neighbors", TRIAL, *EXTRA))
               for m, fee in product(("sh", "sz"), COSTS)}
    korea = {("kr", s, y, fee): (("neighbors",), ("neighbors", TRIAL, *EXTRA))
             for s, y, fee in product(("regular", "strict"), (2008, 2009), COSTS)}
    keys = ["market", "sample", "start_year", "cost_bps"]
    for prefix, expected in (("", main), ("tenth_", shifted), ("korea_", korea)):
        for i, (name, field) in enumerate((("comparisons", "reference"), ("accounts", "rule"))):
            x = tables[prefix+name]
            actual = set(x[keys+[field]].itertuples(index=False, name=None))
            if (len(actual) != len(x) or actual != {(*k, r) for k, v in expected.items() for r in v[i]}
                    or not (x.start.dt.year == x.start_year).all() or not (x.end <= ps.CUTOFF).all()
                    or not (x.start < x.end).all() or (i == 0 and not x.strategy.eq(TRIAL).all())):
                raise ValueError("Missing, duplicate or invalid accounts: "+prefix+name)

    changes = tables["comparisons"]
    launches = ps.launches(changes)
    for ref in REFERENCES:
        x = changes[changes.reference.eq(ref)]
        risk = x.drawdown_change.ge(0) & x.tail_change.le(0)
        for name in ("course", "tight", "history", "earlier", "past", "archive"):
            if name in ("course", "tight"):
                win = risk & x.net_change.gt(0) & x.sharpe_change.gt(0)
            else:
                win = risk & x.net_change.ge(0) & x.sharpe_change.ge(0)
            tests[ref+"_"+name] = bool(win[x["sample"].eq(name)].all())
        cohorts = launches[launches.phase.eq("all") & launches.reference.eq(ref)]
        if len(cohorts) != len(COSTS) or set(cohorts.cost_bps) != set(COSTS) or not cohorts.windows.eq(43).all():
            raise ValueError("Missing walk-forward windows")
        tests[ref+"_cohorts"] = bool((cohorts.joint_wins.ge(22) & cohorts.matched_median.gt(0)).all())
        if ref == "neighbors":
            tests["turnover"] = bool(cohorts.turnover_median.le(0).all())

    z = tables["tenth_comparisons"]
    z = z[z.reference.eq("neighbors")]
    tests["tenth"] = bool((z.net_change.gt(0) & z.drawdown_change.ge(0) & z.tail_change.le(0)).all())
    k = tables["korea_comparisons"].set_index(keys)
    zero = tables["korea_accounts"].pivot(index=keys, columns="rule", values="annual_zero")
    passed = (k.net_change.gt(0) & k.sharpe_change.ge(0) & k.drawdown_change.ge(0) & k.tail_change.le(0)
              & (zero[TRIAL]-zero.neighbors).gt(0))
    for year in (2008, 2009):
        tests[f"korea_{year}"] = bool(passed.xs(year, level="start_year").all())
    return dict(criteria=tests, accepted=all(tests.values()))


def study(data, output):
    from breadth_study import save
    from market_data import describe

    jobs = [(data, m, False) for m in MARKETS]+[(data, m, True) for m in ("sh", "sz", "kr")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(group, jobs))
    tables = {}
    for prefix, rows in (("", results[:-3]), ("tenth_", results[-3:-1]), ("korea_", results[-1:])):
        for name in rows[0]:
            tables[prefix+name] = pd.concat([x[name] for x in rows], ignore_index=True)
    tables["launches"] = ps.launches(tables["comparisons"])
    tables["intervals"], tables["omissions"] = im.diagnostics(tables["daily"], trial=TRIAL, references=REFERENCES)
    decision = decide(tables)
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "chinext_early", "gem_mid", "tenth", "korea")
    ps.r.write_json(output/"validation.json", dict(
        checks=decision, candidate=TRIAL, reference_revision="716b198f09a17bcbd6723d17c599cf01b27d4592",
        cutoff=str(ps.CUTOFF.date()), inputs=[describe(data/(f+".npz")) for f in files],
        development="2018-2025, 5 bp. Prior historical results already inspected. No 2026 orders.",
        shifting="Tenth trading day replaces month-end. No second signal. Same stocks and overlapping dates.",
        korea="Price-only proxy, possible survivor bias and breaks in adjusted prices. No A-share filters. "
              "Both sides subject to the shared 1.10 price ceiling. Zero valuation only at terminal missing trades.",
        rows={k: len(t) for k, t in tables.items()}))
    x = tables["accounts"]
    cols = ["market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover"]
    print(x.loc[x["sample"].eq("course") & x.cost_bps.eq(BPS), cols].round(5).to_string(index=False))
    print("Research gates", decision, output)
