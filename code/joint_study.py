"""python run.py --joint，统一计算股票、黄金和国债目标及调仓后的风险偏差。

另可运行 python run.py --guarded，按历史连续两日涨跌情景和首日卖单落空情景收缩买单。
此功能在发现原交易风险偏差后增加，见 guarded.py，未用复验期收益选择保护参数。
遵循 net 的股票名单、历史校准、可交易限额及风险约束，再将股票与防御基金置于
同一风险上限。策略设计时已知旧研究和本轮其他候选结果，包含事后组合选择风险。
所有真实账户截至 2025 年，开发 2011—2019 年，2005—2010 仅作早期校准。
没有根据 2026 年或世界银行金价压力测试的结果调参。历史版本与本轮的年份均有重叠。

accounts 与 comparisons 给出每次从空仓开始的结果；restricted 为证券代码分组的
受限账户；controls 为不配黄金、更换两只基金、完全不配基金和买单推迟的独立交易。
gold_stress 在 38 条金价路径上固定按每笔成交万分之五收费，原股票行情和交易约束保持不变。
对原账户的改善以年化升高、夏普升高、最大回撤幅度及最差 5% 日均损失均不升高衡量。
配对区间按连续 6 个月重抽样，未校正历次探索。分组、资金规模和重叠日期不代表独立样本。
scheduled.risk_excess 是调整目标的历史风险超限量，post_trade_excess 按补单成交后的
实际组合和同一段价格历史计算，正值表示越过至少一道历史风险上限。
真实风险仍受停牌、成交不足、价格变化和费用影响。日线不能确定排队或整手交易。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import alternate_inputs
import crossfit
import funds
import gold_scenarios as gold
import joint
import guarded
import net_portfolio as net
import net_study
import resilience_inputs as ri
import resilience_study as base
import rotation_study as ledger
import unified as u
import unified_study as us


def scenarios(data, selected, table, group, state, rates, series, bases, years=gold.STARTS, *, account=joint.account):
    """独立重建每套账本。压力标记不进入股票预测或任何历史校准。"""
    history = gold.read(data)
    start, end, capital = "2020-01-01", "2025-12-31", 100_000_000
    rows = []
    for year in years:
        shocked = gold.substitute(series, history, year)
        pool = funds.append(selected, shocked)
        for fee in COSTS:
            original, stock = bases[fee]
            args = group, state, start, end, capital, fee, False, rates
            path, orders = account(pool, table, *args)
            stats = ledger.describe(path, capital)
            diff = base.compare(original, path, capital)
            same = us.metrics(stock, capital)
            i = (year-gold.STARTS[0])*12
            rows.append(dict(first=year, last=year+5, cost_bps=fee,
                             gold_path_growth=np.expm1(history[i:i+72].sum()/6),
                             return_vs_stock=stats["annualized_return"]-same["annualized_return"],
                             sharpe_vs_stock=stats["sharpe_rf0"]-same["sharpe_rf0"],
                             post_trade_breaches=int(orders.drift_above_one_bp.sum()),
                             **stats, **{k: diff[k] for k in ("annualized_return_change", "sharpe_rf0_change",
                                                             "max_drawdown_change", "worst_5pct_loss_change",
                                                             "risk_ok", "joint")}))
        del pool
        if (year-gold.STARTS[0]) % 5 == 0:
            print("Gold stress", year, flush=True)
    return pd.DataFrame(rows)


def freeze_cases(result, sample, original, selected, table, prepared, group, state, rates, data, series, years, *, account=joint.account):
    """按全期账户比较持仓板块、基金贡献和成交压力。所有扩展账户独立结算。"""
    groups, controls = [], []
    comparison = {}
    start, end = "2020-01-01", "2025-12-31"
    alternative = funds.append(selected, alternate_inputs.read(data))
    for capital, fee, severe in base.cases("frozen"):
        key = dict(sample=sample, start=start, end=end, capital=capital, cost_bps=fee, severe=severe)
        args = group, state, start, end, capital, fee, severe, rates
        block = result["daily"]
        old = block[block["sample"].eq("frozen") & block.rule.eq("unified") & block.cost_bps.eq(fee)
                    & block.severe.eq(severe)].set_index("date")
        if not len(old):
            raise ValueError("Missing matching start date")
        stock, _ = net.account(selected, table, *args)
        paths = {"stock": stock, "alternate": account(alternative, table, *args)[0],
                 "no_gold": account(prepared, table, *args, enabled=(False, True))[0]}
        for rule, path in paths.items():
            controls.append(dict(**key, rule=rule, **ledger.describe(path, capital),
                                 **base.compare(old, path, capital)))
        if severe:
            ref, ref_orders = us.account(joint.delayed(original), state, capital, fee, start, end, True, rates, group)
            path, tickets = account((joint.delayed(prepared[0]), prepared[1]), table, *args)
            if (ref.loc[ref_orders.date, "bought"] > 1e-10).any() or (tickets.first_buys > 1e-10).any():
                raise ArithmeticError("First-close purchase in delayed execution test")
            controls.append(dict(**key, rule="delayed", **ledger.describe(path, capital),
                                 **base.compare(ref, path, capital)))
            continue
        comparison[fee] = old, stock
        for n in range(crossfit.N_GROUPS):
            ref = crossfit.restrict(original, n)
            trial = crossfit.restrict(prepared[0], n), prepared[1]
            old_group, _ = us.account(ref, state, capital, fee, start, end, False, rates, group)
            new, _ = account(trial, table, *args)
            groups.append(dict(**key, group=n, **base.compare(old_group, new, capital)))
    del alternative
    result.update(restricted=pd.DataFrame(groups), controls=pd.DataFrame(controls))
    if years:
        result["gold_stress"] = scenarios(data, selected, table, group, state, rates, series, comparison, years, account=account)


def evaluate(data, sample, entries, history, plans, series, *, years=gold.STARTS, trial="joint"):
    account = {"joint": joint.account, "guarded": guarded.account}[trial]
    panel, group = ri.panel(entries, sample)
    original = u.global_scores(panel)
    if sample in ("crisis", "archive", "regular"):
        history.append(net.historical(original))
    if sample == "crisis":
        return None
    selected, table = net.prepare(original, pd.concat(history, ignore_index=True))

    def run(prepared, *args):
        return account(prepared, table, *args)

    result, checks, prepared = ledger.accounts(trial, entries, sample, group, original, selected, table,
                                               plans, series, make_account=run)
    ablation = []
    for key, args in checks:
        stock, _ = net.account(selected, table, *args)
        ablation.append(dict(**key, rule="stock", **us.metrics(stock, key["capital"])))
        if key["sample"] == "frozen":
            freeze_cases(result, key["sample"], original, selected, table, prepared, group, args[1], args[-1],
                         data, series, years, account=account)
    if ablation:
        result["ablation"] = pd.DataFrame(ablation)
    return result


def stress_checks(frame):
    labels = [(year, fee) for year in gold.STARTS for fee in COSTS]
    if (sorted(zip(frame["first"], frame.cost_bps)) != labels or not frame["last"].eq(frame["first"]+5).all()
            or not np.isfinite(frame.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete gold substitution schedule")
    summary = {}
    for fee, x in frame.groupby("cost_bps"):
        gain = (x.annualized_return_change > 0) & (x.sharpe_rf0_change > 0)
        risk = (x.max_drawdown_change >= -1e-10) & (x.worst_5pct_loss_change <= 1e-10)
        if not x.joint.eq(gain & risk).all():
            raise ValueError("Incorrect gold test indicator")
        summary[str(fee)] = dict(paths=len(x), gain=int(gain.sum()), joint=int(x.joint.sum()),
                                 passed=bool(gain.mean() >= .75 and x.joint.mean() >= .5))
    return summary


def audit(tables, *, trial="joint"):
    result = base.validation(tables, trial=trial)
    ledger.check_positions(tables, trial)
    orders, labels, coverage = tables["scheduled"], tables["history"], tables["coverage"]
    if (not labels.maturity.lt(net.FREEZE).all() or not labels.date.lt(labels.maturity).all()
            or not labels.date.is_unique or not labels.date.is_monotonic_increasing
            or not coverage.last_label.lt(coverage.cutoff).all()
            or not coverage.cutoff.le(coverage.signal_date).all() or not coverage.cutoff.le(net.FREEZE).all()):
        raise ValueError("Improper training labels")
    if ((orders.risk_excess > 1.e-10).any() or not orders.scale.between(0., 1.).all()
            or not orders.locked.between(0., 1.+1.e-10).all()
            or (orders.max_participation > np.where(orders.severe, .025, .05)+1.e-10).any()):
        raise ArithmeticError("Invalid investment limits")
    if trial == "guarded":
        if (not orders[["guard", "first_scale", "second_scale"]].apply(lambda v: v.between(0., 1.)).all().all()
                or not orders.locked_shocks.between(0, 251).all() or not orders.first_shocks.between(0, 252).all()
                or not orders[["postponed", "cancelled"]].ge(0.).all().all()):
            raise ValueError("Invalid execution reserves")
        result.update(postponed_orders=int(orders.postponed.gt(1e-10).sum()),
                      reduced_second_orders=int(orders.cancelled.gt(1e-10).sum()))
    g = tables["restricted"]
    if sorted(zip(g.group, g.cost_bps)) != [(n, k) for n in range(crossfit.N_GROUPS) for k in COSTS]:
        raise ValueError("Missing security partitions")
    controls = tables["controls"]
    needed = [(r, k, s) for r in ("stock", "alternate", "no_gold") for _, k, s in base.cases("frozen")]
    if sorted(zip(controls.rule, controls.cost_bps, controls.severe)) != sorted(needed+[("delayed", BPS, True)]):
        raise ValueError("Missing settlement sensitivity")
    stress = stress_checks(tables["gold_stress"])
    robust = all(v["passed"] for v in stress.values())
    result.update(group_cases=len(g), group_joint=int(g.joint.sum()), stress=stress,
                  promote=result["promote"] and robust and bool(g.joint.all()),
                  last_label=str(labels.maturity.max().date()), orders=len(orders),
                  post_trade_drift_above_one_bp=int(orders.drift_above_one_bp.sum()),
                  prior_research_seen=True, crisis_used_for_training=True, synthetic_gold_history=True)
    return result


def finish(parts, history, output, *, trial="joint"):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    tables["history"] = pd.concat(history, ignore_index=True)
    for name in ("restricted", "controls"):
        tables[name] = tables[name].rename(columns=lambda k: k.replace("stock_only", "without_repo"))
    checks = audit(tables, trial=trial)
    base.save(tables, output)
    base.research.write_json(output/"validation.json", checks)
    print(trial, checks, flush=True)


def study(data, output, *, trial="joint"):
    plans, series = base.cash_plans(data), funds.read(data)
    parts, history = [], []
    for sample in net_study.ORDER:
        result = evaluate(data, sample, ri.load(data, sample), history, plans, series, trial=trial)
        if result:
            parts.append(result)
    finish(parts, history, output, trial=trial)
