"""python run.py --balanced、--cushion、--diversified、--matched、--reallocate、--earnings、--invariant、--losses、--swaps、--elastic 或 --marginal

另支持 python code/expiry_study.py CACHE --fetch。十二个候选方案均与 --guarded 对照，未通过升级标准时保留原策略。先比较量价、财务、
规模等排序组合与不同仓位触发、回补方式。开发比较截至 2019 年并跳过 2015 年。
新收益斜率校准剔除跨入或跨出 2015 年的持有期，原基准照旧。交易决策不设年份开关。
后续信号仍可使用当时已经发生的行情。没有使用 2026 年的收益。
旧回撤区间已知，后续研究也知道此前方案复验期的换手和收益问题。这些数据
不能再当独立样本。滚动、错日、资金规模、分组等案例会重叠。区间没有校正策略搜索。

small_fraction 为最小市值组每日市值合计除以股票每日市值合计，two_fraction 合并
最小的两组。breaches 仅指两日例行撮合完成后的历史风险偏离。static 关闭市场信号，
balanced 仍会纠正较大的仓位漂移，cushion 与 diversified 只保留例行换仓。extra 计委托批次，含拒单。
diversified 加入第六交易日错日验证、去掉波动上限、去掉新增评分、恢复基金等额配置、
强制市值分组限额的独立复验。早期 2008 年 2 月起仅有沪深主板，使用当时已结算的标签。
另将 2020 至 2023 年单独开立账户，检验剔除两个压力年后能否稳定降低回撤。
分组账户按可选股票重新划分规模组，市场广度和原始分数保留全市场信息。

两种账户使用相同的起始资金、费率和冲击情景。旧账户沿用原逆回购期限，新账户
若有额外委托，只允许隔夜。matched 和 reallocate 沿用旧期限。两者都对本账户选股，
每期保留原评分在同一持仓下选出的各层只数，不保证金额占比不变。matched 在
下单前用相对回撤降低总仓位。reallocate 改为在股票内分配风险，参考已披露的
单季利润变化，另外报告不加季报、不调权和保留原风险上限的复验。jitter 用年月
散列固定每月信号日。另列不计逆回购的结果。分红不再投资。权益价格为日线，
未还原整手和排队。不同金价是异期美元月度收益合成的压力路径，非实际基金净值。

earnings 将披露后的经营变化剔除已知风格和原评分影响后加入净收益预期，未完成的
卖单逐日检查。关闭跨日订单时沿用旧逆回购期限。真实成交量压力另见 execution_study.py。
invariant 按历史市场涨跌和小盘相对涨跌的四种环境估计最保守的增量预测。
训练用的涨跌结果不能用于判断当前环境。分别和不加预测、全部月份合并估计对照。
losses 在观察分层选股的结果后，另用原账户每期批准的历史损失曲线限制候选仓位。
swaps 对每期已批准的新买单做等金额替换，同时保持计划换手、板块和规模分层。
marginal 也沿用完整的原校准。依据真实旧仓和可成交上限比较入选与退出的预计净差，
另设 fractional_only、binary_only 两个分解对照。其规则在已看过执行研究后制定。
elastic 沿用原策略的全部历史斜率（包含 2015 年），不拟合新系数。只在可卖量不足时
按当时资产规模启用候补名额。fixed_slots 仅限制库存。两组均沿用原逆回购期限。
该追加研究已知此前方法的 2026 年复验表现，交易决策和拟合均不读取 2026 年数据。
"""
from __future__ import annotations

from trading_cost import BPS, check_costs

import numpy as np
import pandas as pd

import alternate_inputs
import balanced as bd
import cost_basis
import crossfit
import disclosures
import diversified as dv
import earnings
import expiry_study as expiry
import funds
import gold_scenarios as gold
import guarded
import invariant
import joint
import losses
import matched as peers
import net_portfolio as net
import new_listings
import ownership
import portfolio_attribution as attribution
import reallocate as ra
import resilience_inputs as ri
import resilience_study as base
import rotation
import rotation_study as ledger
import swaps
import unified as u
from working_orders import Sales


SUBSTITUTION = ("matched", "reallocate", "losses", "swaps")
UNCHANGED_HISTORY = ("elastic", "marginal")
SHIFTED = (*SUBSTITUTION, "expiry", "earnings", "invariant", *UNCHANGED_HISTORY)
EXTENDED = ("diversified", *SHIFTED)
RULES = ("balanced", "cushion", *EXTENDED)


class Reference(attribution.Trace, guarded.Guard):
    """共用原成交保护和每日分组记账。仅候选账户可启用相对回撤限额。"""
    record = bd.Controller.record
    groups = None
    limit_drawdown = False
    capture = None
    sales = None
    benchmark = None
    exchange = None
    recording = False
    inventory_cap = False
    ranking = None

    def select(self, score, eligible, held, n, group):
        if self.ranking is not None:
            return self.ranking.select(score, eligible, held, n, group)
        return super().select(score, eligible, held, n, group)

    def defensive_limits(self, room):
        if self.inventory_cap:
            room = min(room, self.equity.room)
        return super().defensive_limits(room)

    def __call__(self, s, history, units, cash, target, limits, upper):
        if self.limit_drawdown:
            target, audit = peers.limit(s, history, target)
        result = super().__call__(s, history, units, cash, target, limits, upper)
        if self.exchange is not None:
            result = self.exchange.apply(self, s, history, units, result, limits, upper)
        if self.benchmark is not None:
            result = self.benchmark.apply(self, s, result, limits, upper, record=self.recording)
        if self.limit_drawdown:
            self.rows[-1].update(audit)
        if self.sales is not None:
            self.sales.set_goal(s.index, units, cash, history[-1], result)
            if hasattr(self.sales, "budget"):
                self.sales.budget(self.tickets[len(self.units)+1], history, self.series)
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
        if self.capture is not None:
            self.capture(final[0].copy())


def original(prepared, table, group, state, start, end, capital, fee, severe, rates, enabled, *,
             explain=False, substitute=None, limit_drawdown=False, reallocate=False, tighter=True, capture=None,
             auction=None, sales=None, benchmark=None, recording=False, exchange=None, inventory=None, ranking=None,
             on_openings=None):
    (b, _, _, fs, _), series = prepared
    ref = Reference(series, fs, table, capital, fee, enabled, severe)
    ref.marks = b.marks
    ref.ranking = ranking
    if inventory is not None:
        if reallocate:
            raise ValueError("Conflicting stock policies")
        ref.inventory_cap = True
        ref.equity = inventory
    ref.limit_drawdown = limit_drawdown
    ref.capture = capture
    ref.sales = sales
    ref.exchange = exchange
    ref.benchmark, ref.recording = benchmark, recording
    if reallocate:
        ref.equity = ra.Policy(fs, table, u.count(capital), fee/10000, tighter=tighter)
    if explain or on_openings is not None:
        ref.record_opening(prepared[0])
    path, orders = rotation.account(prepared, group, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=ref, buy_policy=ref.reserve, substitute=substitute,
                                    auction=auction, between=sales)
    if substitute is not None or exchange is not None:
        if substitute is not None and exchange is not None:
            raise ValueError("Incompatible sources of substitution")
        audit = pd.DataFrame(substitute.audit if exchange is None else exchange.audit)
        if not audit.signal_date.equals(orders.signal_date):
            raise ArithmeticError("Substitution calendar mismatch")
        orders = pd.concat([orders, audit.drop(columns="signal_date")], axis=1)
    if reallocate:
        audit = pd.DataFrame(ref.equity.moves)
        if not audit.signal_date.equals(orders.signal_date):
            raise ArithmeticError("Misaligned stock reallocations")
        orders = pd.concat([orders, audit.drop(columns="signal_date")], axis=1)
    if inventory is not None:
        audit = pd.DataFrame(inventory.diagnostics)
        if not audit.signal_date.equals(orders.signal_date):
            raise ArithmeticError("Inventory calendar mismatch")
        orders = pd.concat([orders, audit.drop(columns="signal_date").add_prefix("inventory_")], axis=1)
    if ranking is not None:
        diagnostic = pd.DataFrame(ranking.records)
        if ranking.pending is not None or not diagnostic.signal_date.equals(orders.signal_date):
            raise ArithmeticError("Marginal ranking calendar mismatch")
        orders = pd.concat([orders, diagnostic.drop(columns="signal_date").add_prefix("ranking_")], axis=1)
    ref.measure(b.marks, path, orders)
    values = np.asarray(ref.positions)
    np.testing.assert_allclose(values.sum(axis=1), path.stock, atol=1e-10, rtol=0)
    path["small"] = values[:, 1]
    path["small_two"] = values[:, 1:3].sum(axis=1)
    if on_openings is not None:
        on_openings(path, np.asarray(ref.opening))
    if explain:
        path.attrs["attribution"] = ref.attribute(path)
    extra = pd.DataFrame() if sales is None else sales.audit(b.dates, orders, severe)
    return path, orders, extra


def jobs(sample, *, rule="balanced"):
    if sample == "crisis" and rule in EXTENDED:
        for cap, fee, severe in base.cases("crisis"):
            yield "crisis", "2008-02-01", "2010-12-31", cap, fee, severe
        return
    if sample == "jitter" and rule in SHIFTED:
        for name, start in (("jitter", "2016-02-01"), ("jitter_frozen", "2020-01-01"),
                            ("jitter_review", "2022-01-01")):
            for cap, fee, severe in base.cases(name):
                yield name, start, "2025-12-31", cap, fee, severe
        return
    if sample == "sixth" and rule in EXTENDED:
        for name, start in (("sixth", "2016-02-01"), ("sixth_review", "2022-01-01")):
            for cap, fee, severe in base.cases(name):
                yield name, start, "2025-12-31", cap, fee, severe
        return
    for label, start, end in base.scenarios(sample, trial="guarded"):
        for capital, fee, severe in base.cases(label):
            yield label, start, end, capital, fee, severe
    if sample == "archive":
        yield "early", "2011-01-01", "2014-12-31", 100_000_000, BPS, False
    if sample == "regular":
        for cap, fee, severe in base.cases("frozen"):
            common = ("no_gold", "no_etf", "alternate", "delayed")
            for name in (common if rule in (*SUBSTITUTION, "earnings", "invariant", *UNCHANGED_HISTORY) else common+("static",)):
                yield name, "2020-01-01", "2025-12-31", cap, fee, severe
            yield "listings", "2022-01-01", "2025-12-31", cap, fee, severe
            if rule in EXTENDED:
                yield "prior", "2020-01-01", "2023-12-31", cap, fee, severe
                if rule == "marginal":
                    checks = ("fractional_only", "binary_only")
                elif rule == "elastic":
                    checks = ("fixed_slots",)
                elif rule == "swaps":
                    checks = ("calibration_only", "four_limits", "no_basis")
                elif rule == "losses":
                    checks = ("selection_only", "four_limits", "no_substitution")
                elif rule == "invariant":
                    checks = ("calibration_only", "pooled")
                elif rule == "earnings":
                    checks = ("no_growth", "no_queue", "no_projection", "half_strength", "double_strength")
                elif rule == "expiry":
                    checks = expiry.CONTROLS
                elif rule == "diversified":
                    checks = ("no_ceiling", "old_scores", "equal_funds", "capped")
                else:
                    checks = ("no_basis", "unsplit", "ten_bins", "forty_bins", "calibration_only")
                    if rule == "matched":
                        checks += ("no_relative_limit", "no_substitution")
                    else:
                        checks += ("no_quarter", "no_reallocation", "no_substitution", "old_bound")
                for name in checks:
                    yield name, "2020-01-01", "2025-12-31", cap, fee, severe
            if not severe:
                for g in range(crossfit.N_GROUPS):
                    yield "group"+str(g), "2020-01-01", "2025-12-31", cap, fee, severe


def consensus(panel, profiles, start):
    b, main = panel[:2]
    first = next(s.date for s in main if b.dates[s.execute_index] >= pd.Timestamp(start))
    states = [q.loc[first:].assign(ordered=ownership.budgets(q, raw, first).ownership) for q, raw in profiles]
    return u.consensus(panel, states, cautious=True, markets=u.MARKETS[:len(states)])


def run(book, job, series, plans, seen, *, paths=True, rule_name="balanced"):
    if rule_name not in RULES:
        raise ValueError("Invalid comparison")
    selected, table, ref, old_table, group, inputs, profiles, tape = book
    name, start, end, capital, fee, severe = job
    state = consensus(selected, profiles, start)
    if rule_name == "invariant" and name in ("calibration_only", "pooled"):
        selected = tape["base" if name == "calibration_only" else "pooled"]
    if rule_name == "earnings":
        if name == "no_growth":
            selected = tape["base"]
        elif name in ("no_projection", "half_strength", "double_strength"):
            selected, _ = earnings.augment(tape["base"], group, tape["reports"], project=name != "no_projection",
                                            strength={"half_strength": .25, "double_strength": 1.}.get(name, .5))
    if name == "old_scores":
        selected, table = ref, old_table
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
    result, days, wealth, effects = [], [], [], []
    benchmark = (losses.Benchmark(four=name == "four_limits")
                 if rule_name == "losses" and name != "selection_only" else None)
    explain = (rule_name in EXTENDED and paths and not severe and name in
               ("crisis", "early", "archive", "development", "course", "frozen", "review", "prior", "sixth_review",
                "jitter", "jitter_frozen", "jitter_review"))
    for k, (rule, p) in enumerate([("guarded", ref), (rule_name, selected)]):
        wide, quotes = funds.append(p, series)
        if name == "delayed":
            wide = joint.delayed(wide)
        pool = wide, quotes
        unchanged = rule_name in (*SUBSTITUTION, "invariant", *UNCHANGED_HISTORY) or name == "no_queue"
        rates = None if plans is None else plans[0 if unchanged else k]
        if k == 0:
            d, t, e = original(pool, old_table, *params, rates, enabled, explain=explain,
                               benchmark=benchmark, recording=benchmark is not None)
        elif rule_name == "marginal":
            import marginal
            mode = name if name in marginal.MODES else "marginal"
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain, ranking=marginal.Ranking(mode))
        elif rule_name == "elastic":
            from elastic import Equity
            inventory = Equity(wide[3], table, capital, fee, inputs, wide[0].codes, wide[0].dates, severe,
                               group, expand=name != "fixed_slots")
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain, inventory=inventory)
        elif rule_name == "invariant":
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain)
        elif rule_name == "earnings":
            queue = None if name == "no_queue" else Sales(inputs, getattr(wide[0], "restrict_auction", None))
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain, sales=queue)
        elif rule_name == "swaps":
            exchange = None if name == "calibration_only" else swaps.Exchange(
                tape, group, include_cost=name != "no_basis", four=name == "four_limits")
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain, exchange=exchange)
        elif rule_name in SUBSTITUTION:
            signal = tape
            if rule_name == "reallocate":
                signal = tape.base if name == "no_quarter" else tape.updated
            picker = None if name in ("calibration_only", "no_substitution") else peers.Selector(
                signal, fee, p[0].codes, bins={"ten_bins": 10, "forty_bins": 40}.get(name, 20),
                split=name != "unsplit", include_cost=name != "no_basis")
            limit = rule_name == "matched" and name not in ("no_relative_limit", "calibration_only")
            move = rule_name == "reallocate" and name not in ("no_reallocation", "calibration_only")
            d, t, e = original(pool, table, *params, rates, enabled, explain=explain, substitute=picker,
                               limit_drawdown=limit, reallocate=move, tighter=name != "old_bound",
                               benchmark=benchmark)
            if benchmark is not None:
                benchmark.complete()
        elif rule_name == "expiry":
            d, t, e = expiry.account(pool, table, inputs, tape, *params, rates, enabled=enabled,
                                     explain=explain, mode=name)
        elif rule_name == "diversified":
            d, t, e = dv.account(pool, table, inputs, tape, *params, rates, enabled=enabled,
                                 risk=name != "no_ceiling", equal_funds=name == "equal_funds",
                                 capped=name == "capped", explain=explain)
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
        fraction = .5 if rule_name == "balanced" else .6
        if explain:
            legs = d.attrs.pop("attribution")
            effects.append(attribution.summary(legs).assign(**key, rule=rule))
        if k and name == "capped" and ((t.pair_names > u.count(capital)*.8).any()
                or (t.pair_target > .8*t.budget+1e-9).any()):
            raise ArithmeticError("Combined size target exceeded")
        if k and ((t.gold > (.25 if rule_name in EXTENDED else .10)+1e-10).any()
                  or (t.bond > .25+1e-10).any()):
            raise ArithmeticError("Fund target exceeded")
        if k and (rule_name in ("balanced", "cushion") or name == "capped") and (
                (t.small_names > u.count(capital)*fraction).any()
                or (t.small_target > fraction*t.budget+1e-9).any()):
            raise ArithmeticError("Concentration constraints broken")
        total = d.nav+d.interest
        result.append(dict(**key, rule=rule, **ledger.describe(d, capital),
                           small_fraction=d.small.sum()/max(d.stock.sum(), 1e-12),
                           two_fraction=d.small_two.sum()/max(d.stock.sum(), 1e-12),
                           small_weight=(d.small/total).mean(), regular=len(t), extra=len(e),
                           breaches=int(t.drift_above_one_bp.sum())))
        wealth.append(d)
        path = d.drop(columns=["limit", "normal", "braking", "unknown"], errors="ignore")
        days.append(path.reset_index().assign(**key, rule=rule))
    comparison = dict(**key, **base.compare(*wealth, capital))
    tables = dict(accounts=pd.DataFrame(result), comparisons=pd.DataFrame([comparison]))
    if paths:
        if effects:
            tables["attribution"] = pd.concat(effects, ignore_index=True)
        tables["daily"] = pd.concat(days, ignore_index=True)
        tables["scheduled"] = t.assign(**key)
        if rule_name == "invariant" and name not in ("calibration_only", "pooled"):
            fit = tape["fit"].set_index("signal_date").loc[t.signal_date].reset_index()
            tables["coefficients"] = fit.assign(**key)
        if rule_name == "earnings" and name != "no_growth":
            coverage = tape["coverage"].set_index("signal_date").loc[t.signal_date].reset_index()
            tables["coverage"] = coverage.assign(**key)
        if rule_name == "earnings" and queue is not None and queue.checks:
            pending = pd.DataFrame(queue.checks)
            tables["pending"] = pending.assign(date=calendar[pending["index"]],
                                                signal_date=calendar[pending.signal], **key)
        if rule_name == "reallocate" and name not in ("calibration_only", "no_quarter", "no_substitution"):
            coverage = tape.coverage.set_index("signal_date").loc[t.signal_date].reset_index()
            tables["report_coverage"] = coverage.assign(**key)
        if rule_name in ("diversified", "expiry") and "normal" in d:
            tables["risk_path"] = d[["normal", "limit", "braking", "unknown"]].reset_index().assign(**key)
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
    for name in ("crisis", "archive", "course", "frozen", "prior", "review", "sixth_review",
                 "jitter", "jitter_frozen", "jitter_review"):
        block = daily[daily["sample"].eq(name) & ~daily.severe]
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


def prepare(panel, group, inputs, profiles, old, history, *, rule="balanced", scores=None, early=False,
            costs=None, reports=None, external=None, moments=None):
    if rule in ("earnings", "invariant", *UNCHANGED_HISTORY):
        scores = panel
    elif rule == "expiry":
        tape = expiry.align(panel[0].dates, external)
        scores = panel
    elif rule == "reallocate":
        tape = ra.observations(panel, inputs, costs, reports)
        scores = panel
    elif rule in ("matched", "losses", "swaps"):
        tape = peers.observations(panel, inputs, costs)
        scores = panel
    else:
        model = dv if rule == "diversified" else bd
        tape = model.market_inputs(panel)
        if scores is None:
            scores = bd.score(panel, inputs)
    if early:
        # 起点需有至少两年已结算的月度标签。市场波动仍用已知的早期历史预热。
        def ready(p):
            b, main, mid, fs, prices = p
            ix = [j for j, s in enumerate(main) if b.dates[s.execute_index] >= pd.Timestamp("2008-02-01")]
            return b, [main[j] for j in ix], [mid[j] for j in ix], fs, prices
        scores, panel = ready(scores), ready(panel)
    ref, old_table = net.prepare(panel, pd.concat(old, ignore_index=True))
    if rule in UNCHANGED_HISTORY:
        return ref, old_table, ref, old_table, group, inputs, profiles, None
    selected, table = net.prepare(scores, pd.concat(history, ignore_index=True))
    if rule == "invariant":
        pooled, _ = invariant.augment(selected, group, moments, reports, pooled=True)
        tape = dict(base=selected, pooled=pooled)
        selected, tape["fit"] = invariant.augment(selected, group, moments, reports)
    if rule == "earnings":
        base_panel = selected
        selected, coverage = earnings.augment(base_panel, group, reports)
        tape = dict(base=base_panel, coverage=coverage, reports=reports)
    return selected, table, ref, old_table, group, inputs, profiles, tape


def split_diagnostics(part):
    """每种诊断只包含实际启用该模块的账户，任何应有记录的缺失仍交由 save 拒绝。"""
    if "scheduled" not in part:
        return part
    orders = part["scheduled"]
    result = dict(part)
    keys = ["sample", "start", "end", "capital", "cost_bps", "severe", "signal_date"]
    for name, fields in (
        ("exchanges", swaps.FIELDS),
        ("loss_curve", ["common_scale", "constraints", "excess_before", "excess_after",
                        "locked_above_reference", "binding_rank"]),
        ("transfers", ["shift", "planned_return_change", "planned_turnover_change", "sd63_change",
                       "es63_change", "sd252_change", "es252_change", "loss63_change", "loss252_change"]),
        ("substitutions", ["substituted", "tie_break", "occupied_groups", "original_volatility",
                           "selected_volatility", "original_information", "selected_information"]),
        ("relative_risk", ["proposed", "relative_scale", "portfolio_loss63", "portfolio_loss252",
                           "market_loss63", "market_loss252"]),
    ):
        if set(fields) & set(orders):
            result[name] = orders[keys+fields]
            orders = orders.drop(columns=fields)
    result["scheduled"] = orders
    return result


def finish(parts, history, stress, output):
    parts = [split_diagnostics(p) for p in parts]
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


def calendars(rule):
    if rule in SHIFTED:
        return "crisis", *CALENDARS, "sixth", "jitter"
    return ("crisis", *CALENDARS, "sixth") if rule == "diversified" else CALENDARS


def validate(tables):
    """研究门槛取回撤相对下降至少四分之一，收益和风险改善还须通过多组复验。"""
    a, c, h = (tables[k] for k in ("accounts", "comparisons", "history"))
    cols = ["sample", "start", "end", "capital", "cost_bps", "severe"]
    if len(set(a.rule)-{"guarded"}) != 1:
        raise ValueError("Expected one candidate")
    candidate = (set(a.rule)-{"guarded"}).pop()
    wanted = sorted(job for sample in calendars(candidate) for job in jobs(sample, rule=candidate))
    if (sorted(c[cols].itertuples(index=False, name=None)) != wanted or len(a) != len(wanted)*2
            or a.duplicated(cols+["rule"]).any() or h.date.duplicated().any()
            or not h.date.lt(h.maturity).all() or not h.maturity.lt(net.FREEZE).all()
            or (candidate not in UNCHANGED_HISTORY and ((h.date.dt.year <= 2015) & (h.maturity.dt.year >= 2015)).any())):
        raise ArithmeticError("Incomplete comparisons or invalid calibration")
    daily = tables["daily"]
    check_costs(daily)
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
    matched = c[c["sample"].eq("frozen") & ~c.severe].iloc[0]
    original = a[a["sample"].eq("frozen") & ~a.severe].set_index("rule")
    cuts = original.loc[candidate].max_drawdown >= .75*original.loc["guarded"].max_drawdown
    shifted = c[c["sample"].isin(["eighth_review", "sixth_review", "late_review", "listings",
                                    "group0", "group1", "group2", "jitter", "jitter_frozen", "jitter_review"])]
    rolling = c[c["sample"].eq("rolling")]
    cohort = c[c["sample"].isin(["course", "frozen", "review", "prior"])]
    if candidate == "earnings":
        q = tables["pending"]
        if (q.duplicated(cols+["date"]).any() or not q.signal_date.lt(q.date).all()
                or (q.pending > q.equity+1.e-10).any() or (q.tradable > q.pending+1.e-10).any()
                or tables["extra"].bought.ne(0.).any() or tables["coverage"].observed.gt(tables["coverage"].eligible).any()):
            raise ArithmeticError("Inconsistent outstanding orders or earnings coverage")
    if candidate == "invariant":
        q = tables["coefficients"]
        weights = q[[f"mass_{k}" for k in range(4)]]
        if (q.duplicated(cols+["signal_date"]).any() or not q.last_label.lt(q.boundary).all()
                or not q.boundary.le(q.signal_date).all() or not q.boundary.le(net.FREEZE).all()
                or not q[[f"months_{k}" for k in range(4)]].sum(axis=1).eq(q.months).all()
                or (weights < 0.).any().any() or not np.allclose(weights.sum(axis=1), 1., atol=1.e-10, rtol=0.)
                or (q.worst < 0.).any() or (q.gap < -1.e-12).any()):
            raise ArithmeticError("Invalid robust forecasts or calendar")
    if candidate == "marginal":
        x = tables["scheduled"]
        if ((x.ranking_changed_names > x.selected).any() or (x.ranking_expected_gain < -1.e-10).any()
                or (x.ranking_slot <= 0.).any() or (x.ranking_achievable_after > x.selected+1.e-8).any()
                or (x.ranking_achievable_before > x.selected+1.e-8).any()):
            raise ArithmeticError("Invalid selection gains or roster")
    if candidate == "elastic":
        inventory = tables["scheduled"]
        if ((inventory.inventory_initial_slots+inventory.inventory_extra_names > inventory.inventory_slots).any()
                or (inventory.inventory_slots > 300).any() or (inventory.inventory_largest > .02+1.e-10).any()
                or (inventory.inventory_routed > inventory.inventory_missing+1.e-10).any()
                or (inventory.inventory_final_budget > inventory.inventory_before+1.e-9).any()
                or inventory.loc[inventory["sample"].eq("fixed_slots"), "inventory_routed"].ne(0.).any()):
            raise ArithmeticError("Invalid capital or extra roster")
    if candidate == "swaps":
        swaps.validate(tables, cols)
    if candidate == "losses":
        q = tables["loss_curve"]
        tracked = tables["scheduled"]
        expected = tracked.loc[tracked["sample"] != "selection_only", cols+["signal_date"]].reset_index(drop=True)
        if (not expected.equals(q[cols+["signal_date"]].reset_index(drop=True))
                or not q.common_scale.between(0., 1.).all() or q.excess_after.gt(1.e-10).any()
                or not q.constraints.eq(np.where(q["sample"].eq("four_limits"), 4, 319)).all()
                or (q.binding_rank >= q.constraints).any() or (q.locked_above_reference < 0.).any()):
            raise ArithmeticError("Missing or misaligned loss curves")
    if candidate == "reallocate":
        ra.validate(tables, cols)
    reliable = matched.block6_low >= 0 and cohort.joint.all() and shifted.joint.all() and rolling.joint.all()
    return dict(rule=candidate, pairs=len(c), training_months=len(h), prior_research_seen=True,
                live_test=False, last_label=str(h.maturity.max().date()), pressure_year_excluded=candidate not in UNCHANGED_HISTORY,
                review_joint=int(cohort.joint.sum()), review_cases=len(cohort),
                rolling_joint=int(rolling.joint.sum()), rolling_cases=len(rolling),
                shifted_joint=int(shifted.joint.sum()), shifted_cases=len(shifted),
                gold_joint=int(gs.joint.sum()), gold_cases=len(gs),
                drawdown_cut_at_least_quarter=bool(cuts), promote=bool(cuts and reliable and gs.joint.mean() >= .5))


def study(data, output, *, rule="balanced", external=None):
    if rule not in RULES or (rule == "expiry") != (external is not None):
        raise ValueError("Unknown study")
    old, history, parts, stress, seen = [], [], [], [], set()
    gold_log = gold.read(data)
    plans, series, reports = base.cash_plans(data), funds.read(data), disclosures.read(data)
    growth = earnings.read(data) if rule in ("earnings", "invariant") else None
    moments = []
    for sample in dict.fromkeys(("crisis", *calendars(rule))):
        entries = ri.load(data, sample)
        panel, group = ri.panel(entries, sample)
        profiles = [e[1:] for e in entries]
        del entries
        panel = u.global_scores(panel)
        inputs = ri.read(data, sample, panel, reports)
        costs = cost_basis.read(data, sample, panel) if rule in (*SUBSTITUTION, "diversified") else None
        if rule in SHIFTED:
            scores = panel
        elif rule == "diversified":
            scores = dv.score(panel, inputs, costs)
        else:
            scores = bd.score(panel, inputs)
        if sample in ("crisis", "archive", "regular"):
            old.append(net.historical(panel))
            history.append(bd.calibration(scores))
            if rule == "invariant":
                moments.extend(invariant.historical(panel, group, growth))
            seen.update(new_listings.previously_seen(panel))
        if sample == "crisis" and rule not in EXTENDED:
            continue
        book = prepare(panel, group, inputs, profiles, old, history, rule=rule, scores=scores,
                       early=sample == "crisis", costs=costs,
                       reports=growth if growth is not None else reports, external=external, moments=moments)
        for job in jobs(sample, rule=rule):
            name, start = job[:2]
            rates = plans if sample == "regular" and start >= "2018" else None
            alt = alternate_inputs.read(data) if name == "alternate" else series
            parts.append(run(book, job, alt, rates, seen, rule_name=rule))
            print(rule, sample, *job, flush=True)
        if sample == "regular":
            for year in gold.STARTS:
                job = "gold", "2020-01-01", "2025-12-31", 100_000_000, BPS, False
                pool = gold.substitute(series, gold_log, year)
                tables = run(book, job, pool, plans, seen, paths=False, rule_name=rule)
                stress.append(gold_row(tables, gold_log, year, rule))
                print("Gold stress", year, flush=True)
        del book, panel, inputs, profiles, scores, costs
    return finish(parts, old if rule in UNCHANGED_HISTORY else history, stress, output)
