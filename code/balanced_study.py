"""python run.py --balanced 或 python run.py --cushion

两项独立研究均与 --guarded 对照，未通过升级标准，原策略保留。先比较量价、财务、
规模等排序组合与不同仓位触发、回补方式。开发比较截至 2019 年并跳过 2015 年。
新收益斜率校准剔除跨入或跨出 2015 年的持有期，原基准照旧。交易决策不设年份开关。
后续信号仍可使用当时已经发生的行情。没有使用 2026 年的收益。
旧回撤区间已知，第二套方法还知道第一套在复验期的换手和收益问题。这些数据
不能再当独立样本。滚动、错日、费率、分组等案例会重叠。区间没有校正策略搜索。

small_fraction 为最小市值组每日市值合计除以股票每日市值合计，two_fraction 合并
最小的两组。breaches 仅指两日例行撮合完成后的历史风险偏离。static 关闭市场信号，
balanced 仍会纠正较大的仓位漂移，cushion 只保留例行换仓。extra 计委托批次，含拒单。
分组账户按可选股票重新划分规模组，市场广度和原始分数保留全市场信息。

两种账户使用相同的起始资金、费率和冲击情景。旧账户沿用原逆回购期限，新账户
有额外委托，只允许隔夜。另列不计逆回购的结果。分红不再投资。权益价格为日线，
未还原整手和排队。不同金价是异期美元月度收益合成的压力路径，非实际基金净值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import alternate_inputs
import balanced as bd
import crossfit
import disclosures
import funds
import gold_scenarios as gold
import guarded
import joint
import net_portfolio as net
import new_listings
import ownership
import resilience_inputs as ri
import resilience_study as base
import rotation
import rotation_study as ledger
import unified as u


class Reference(guarded.Guard):
    """仅为原账户记账，加入与新版口径一致的每日市值组别。"""
    record = bd.Controller.record
    groups = None

    def __call__(self, s, *args):
        result = super().__call__(s, *args)
        size = bd.buckets(s)
        if self.groups is None:
            self.positions = []
            self.first = s.index
            self.groups = size
        else:
            self.groups = np.where(size < 0, self.groups, size)
        return result

    def append(self, units):
        if self.groups is not None:
            self.record(units, self.first+len(self.units))
        super().append(units)

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        self.record(final[0], self.first+len(daily))


def original(prepared, table, group, state, start, end, capital, fee, severe, rates, enabled):
    (b, _, _, fs, _), series = prepared
    ref = Reference(series, fs, table, capital, fee, enabled, severe)
    ref.marks = b.marks
    path, orders = rotation.account(prepared, group, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=ref, buy_policy=ref.reserve)
    ref.measure(b.marks, path, orders)
    values = np.asarray(ref.positions)
    np.testing.assert_allclose(values.sum(axis=1), path.stock, atol=1e-10, rtol=0)
    path["small"] = values[:, 1]
    path["small_two"] = values[:, 1:3].sum(axis=1)
    return path, orders, pd.DataFrame()


def jobs(sample):
    for label, start, end in base.scenarios(sample, trial="guarded"):
        for capital, fee, severe in base.cases(label):
            yield label, start, end, capital, fee, severe
    if sample == "archive":
        yield "early", "2011-01-01", "2014-12-31", 100_000_000, 15, False
    if sample == "regular":
        for cap, fee, severe in base.cases("frozen"):
            for name in ("no_gold", "no_etf", "alternate", "delayed", "static"):
                yield name, "2020-01-01", "2025-12-31", cap, fee, severe
            yield "listings", "2022-01-01", "2025-12-31", cap, fee, severe
            if not severe:
                for g in range(crossfit.N_GROUPS):
                    yield "group"+str(g), "2020-01-01", "2025-12-31", cap, fee, severe


def consensus(panel, profiles, start):
    b, main = panel[:2]
    first = next(s.date for s in main if b.dates[s.execute_index] >= pd.Timestamp(start))
    states = [q.loc[first:].assign(ordered=ownership.budgets(q, raw, first).ownership) for q, raw in profiles]
    return u.consensus(panel, states, cautious=True)


def run(book, job, series, plans, seen, *, paths=True, rule_name="balanced"):
    if rule_name not in ("balanced", "cushion"):
        raise ValueError("Invalid comparison")
    selected, table, ref, old_table, group, inputs, profiles, tape = book
    name, start, end, capital, fee, severe = job
    state = consensus(selected, profiles, start)
    if name == "listings":
        members = new_listings.admission(selected[0], seen)
        selected, ref = (new_listings.constrain(p, members) for p in (selected, ref))
    if name.startswith("group"):
        selected, ref = (crossfit.restrict(p, int(name[-1])) for p in (selected, ref))
    if name == "static":
        tape = tape.assign(limit=1., floor=0., static=True)
    enabled = {"no_gold": (False, True), "no_etf": (False, False)}.get(name, True)
    params = group, state, start, end, capital, fee, severe
    key = dict(sample=name, start=start, end=end, capital=capital, cost_bps=fee, severe=severe)
    result, days, wealth = [], [], []
    for k, (rule, p) in enumerate([("guarded", ref), (rule_name, selected)]):
        wide, quotes = funds.append(p, series)
        if name == "delayed":
            wide = joint.delayed(wide)
        pool = wide, quotes
        rates = None if plans is None else plans[k]
        if k == 0:
            d, t, e = original(pool, old_table, *params, rates, enabled)
        else:
            d, t, e = bd.account(pool, table, inputs, tape, *params, rates, enabled=enabled,
                                 cushion=rule_name == "cushion")
        del wide, pool
        cap = .025 if severe else .05
        calendar = selected[0].dates
        last = calendar[calendar.searchsorted(pd.Timestamp(end), side="right")-1]
        if (d.index[-1] != last or d.index.max().year > 2025 or (t.risk_excess > 1e-10).any()
                or (t.max_participation > cap+1e-10).any() or not (t.signal_date < t.date).all()
                or not (t.date < t.completion).all() or d.cash.min() < -1e-10
                or (d.small < -1e-10).any() or (d.small_two > d.stock+1e-10).any()
                or (name in ("no_gold", "no_etf") and d.gold.max() > 1.e-10)
                or (name == "no_etf" and d.bond.max() > 1.e-10)
                or (name == "delayed" and t.first_buys.max() > 1.e-10)):
            raise ArithmeticError("Market, schedule, or cash error")
        fraction = .6 if rule_name == "cushion" else .5
        if k and ((t.small_names > u.count(capital)*fraction).any() or (t.gold > .10+1e-10).any()
                  or (t.small_target > fraction*t.budget+1e-9).any()):
            raise ArithmeticError("Concentration constraints broken")
        total = d.nav+d.interest
        result.append(dict(**key, rule=rule, **ledger.describe(d, capital),
                           small_fraction=d.small.sum()/max(d.stock.sum(), 1e-12),
                           two_fraction=d.small_two.sum()/max(d.stock.sum(), 1e-12),
                           small_weight=(d.small/total).mean(), regular=len(t), extra=len(e),
                           breaches=int(t.drift_above_one_bp.sum())))
        wealth.append(d)
        days.append(d.drop(columns=["limit", "unknown"], errors="ignore").reset_index().assign(**key, rule=rule))
    comparison = dict(**key, **base.compare(*wealth, capital))
    tables = dict(accounts=pd.DataFrame(result), comparisons=pd.DataFrame([comparison]))
    if paths:
        tables["daily"] = pd.concat(days, ignore_index=True)
        tables["scheduled"] = t.assign(**key)
        if len(e):
            tables["extra"] = e.assign(**key)
    return tables


def gold_row(tables, history, year, rule):
    accounts = tables["accounts"].set_index("rule")
    step = (year-gold.STARTS[0])*12
    old, candidate = accounts.loc["guarded"], accounts.loc[rule]
    comparison = tables["comparisons"].iloc[0]
    return dict(rule=rule, first=year, last=year+5, gold_growth=np.expm1(history[step:step+72].sum()/6),
                baseline=old.annualized_return, annualized_return=candidate.annualized_return,
                max_drawdown=candidate.max_drawdown, sharpe_rf0=candidate.sharpe_rf0,
                gain=comparison.annualized_return_change, joint=comparison.joint)


def summarize(daily):
    """按原账本的每日收益剔除压力年，保留原持仓的延续。另给出独立重开账户比较。"""
    rows = []
    for name in ("archive", "course", "frozen", "review"):
        block = daily[daily["sample"].eq(name) & daily.cost_bps.eq(15)]
        for rule, part in block.groupby("rule"):
            wealth = (part.nav+part.interest).to_numpy()
            returns = wealth/np.r_[1., wealth[:-1]]-1
            for year in ["without_stress", *part.date.dt.year.unique()]:
                mask = (~part.date.dt.year.isin([2015, 2024]) if year == "without_stress"
                        else part.date.dt.year == year)
                r = returns[mask]
                perf = base.research.performance(r, r)
                rows.append(dict(sample=name, rule=rule, year=str(year), days=len(r),
                                 **{k: perf[k] for k in ("annualized_return", "sharpe_rf0", "total_return",
                                                         "max_drawdown", "daily_cvar95_loss")}))
    return pd.DataFrame(rows)


def prepare(panel, group, inputs, profiles, old, history):
    scores = bd.score(panel, inputs)
    selected, table = net.prepare(scores, pd.concat(history, ignore_index=True))
    ref, old_table = net.prepare(panel, pd.concat(old, ignore_index=True))
    return selected, table, ref, old_table, group, inputs, profiles, bd.market_inputs(panel)


def finish(parts, history, stress, output):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    tables["history"] = pd.concat(history, ignore_index=True)
    tables["annual"] = summarize(tables["daily"])
    tables["gold_stress"] = pd.DataFrame(stress)
    tables["comparisons"] = tables["comparisons"].rename(columns=lambda k: k.replace("stock_only", "without_repo"))
    check = validate(tables)
    base.save(tables, output)
    base.research.write_json(output/"validation.json", check)
    print(check, flush=True)
    return check


CALENDARS = ("archive", "regular", "fourth", "eighth", "late")


def validate(tables):
    """研究门槛取回撤相对下降至少四分之一，收益和风险改善还须通过多组复验。"""
    a, c, h = (tables[k] for k in ("accounts", "comparisons", "history"))
    cols = ["sample", "start", "end", "capital", "cost_bps", "severe"]
    wanted = sorted(job for sample in CALENDARS for job in jobs(sample))
    if (sorted(c[cols].itertuples(index=False, name=None)) != wanted or len(a) != len(wanted)*2
            or a.duplicated(cols+["rule"]).any() or h.date.duplicated().any()
            or not h.date.lt(h.maturity).all() or not h.maturity.lt(net.FREEZE).all()
            or ((h.date.dt.year <= 2015) & (h.maturity.dt.year >= 2015)).any()):
        raise ArithmeticError("Incomplete comparisons or invalid calibration")
    if len(set(a.rule)-{"guarded"}) != 1:
        raise ValueError("Expected one candidate")
    candidate = (set(a.rule)-{"guarded"}).pop()
    daily = tables["daily"]
    if daily.duplicated(cols+["rule", "date"]).any():
        raise ArithmeticError("Duplicate day in account")
    for _, d in daily.groupby(cols+["rule"]):
        cash = np.r_[1., d.cash.to_numpy()[:-1]]-d.bought+d.sold-d.trading_cost
        total = d.stock+d.cash+d.gold+d.bond+d.entitlement.cumsum()
        if (not d.date.is_monotonic_increasing or not np.allclose(d.cash, cash, rtol=0, atol=1e-10)
                or not np.allclose(d.nav, total, rtol=0, atol=1e-10)):
            raise ArithmeticError("Cash or holdings failed reconciliation")
    for name in ("guarded", candidate):
        if sorted(a.loc[a.rule.eq(name), cols].itertuples(index=False, name=None)) != wanted:
            raise ArithmeticError("Missing matching account")
    gs = tables["gold_stress"]
    if sorted(gs["first"]) != list(gold.STARTS) or not gs.rule.eq(candidate).all():
        raise ValueError("Incomplete gold test")
    matched = c[c["sample"].eq("frozen") & c.cost_bps.eq(15)].iloc[0]
    original = a[a["sample"].eq("frozen") & a.cost_bps.eq(15)].set_index("rule")
    cuts = original.loc[candidate].max_drawdown >= .75*original.loc["guarded"].max_drawdown
    shifted = c[c["sample"].isin(["eighth_review", "late_review", "listings", "group0", "group1", "group2"])]
    rolling = c[c["sample"].eq("rolling")]
    cohort = c[c["sample"].isin(["course", "frozen", "review"])]
    reliable = matched.block6_low >= 0 and cohort.joint.all() and shifted.joint.all() and rolling.joint.all()
    return dict(rule=candidate, pairs=len(c), training_months=len(h), prior_research_seen=True,
                live_test=False, last_label=str(h.maturity.max().date()), pressure_year_excluded=True,
                review_joint=int(cohort.joint.sum()), review_cases=len(cohort),
                rolling_joint=int(rolling.joint.sum()), rolling_cases=len(rolling),
                shifted_joint=int(shifted.joint.sum()), shifted_cases=len(shifted),
                gold_joint=int(gs.joint.sum()), gold_cases=len(gs),
                drawdown_cut_at_least_quarter=bool(cuts), promote=bool(cuts and reliable and gs.joint.mean() >= .5))


def study(data, output, *, rule="balanced"):
    if rule not in ("balanced", "cushion"):
        raise ValueError("Unknown study")
    old, history, parts, stress, seen = [], [], [], [], set()
    gold_log = gold.read(data)
    plans, series, reports = base.cash_plans(data), funds.read(data), disclosures.read(data)
    for sample in ("crisis", *CALENDARS):
        entries = ri.load(data, sample)
        panel, group = ri.panel(entries, sample)
        profiles = [e[1:] for e in entries]
        del entries
        panel = u.global_scores(panel)
        inputs = ri.read(data, sample, panel, reports)
        if sample in ("crisis", "archive", "regular"):
            old.append(net.historical(panel))
            history.append(bd.calibration(bd.score(panel, inputs)))
            seen.update(new_listings.previously_seen(panel))
        if sample == "crisis":
            continue
        book = prepare(panel, group, inputs, profiles, old, history)
        for job in jobs(sample):
            name, start = job[:2]
            rates = plans if sample == "regular" and start >= "2018" else None
            alt = alternate_inputs.read(data) if name == "alternate" else series
            parts.append(run(book, job, alt, rates, seen, rule_name=rule))
            print(rule, sample, *job, flush=True)
        if sample == "regular":
            for year in gold.STARTS:
                job = "gold", "2020-01-01", "2025-12-31", 100_000_000, 15, False
                pool = gold.substitute(series, gold_log, year)
                tables = run(book, job, pool, plans, seen, paths=False, rule_name=rule)
                stress.append(gold_row(tables, gold_log, year, rule))
                print("Gold stress", year, flush=True)
        del book, panel, inputs, profiles
    return finish(parts, history, stress, output)
