"""python run.py --rotation

独立选股、动态规模暴露及防御资产共用账户。只在 2011—2019 年比较选股结构，
开发中另比较过不同的规模倾斜、成交压力、风格判断、市场风险上限及基金分配方式。
第一项逐日调仓实验的失败保留在 --resilience。第二项规则锁定前已看过原复验期，
新增每月十五日后第三个交易日的检验仍会复用相同股价，不能当作新的独立年份。
约束及统计检验沿用 resilience_study，且将新增日历纳入判断。所有三年窗口分别
从空仓开始，期间相互重叠。半年分块重抽样不校正开发过程中的多次尝试。

季报存在后续修订的可能。个股停牌、复权、退市、开盘与涨跌停处理沿用原程序，
不保证实际成交或整数手可行。三亿元压力组将成交参与率减半、补单推迟并计入冲击。
只有按原日历建仓且起点位于 2018 年及以后的账户使用相同期限计划的逆回购。
交易净值另加应收或已收红利，分红不作为买单资金。ETF 目标约束不保证事后流动性。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import disclosures
import funds
import resilience_inputs as ri
import resilience_study as study_base
import rotation
import unified as u
import unified_study as us


def describe(path, capital):
    values = us.metrics(path, capital)
    wealth = path.nav+path.interest
    equity = path.stock if "stock" in path else path.nav-path.cash
    values["equity_weight"] = (equity/wealth).mean()
    for name in ("gold", "bond"):
        values[name+"_weight"] = (path[name]/wealth).mean() if name in path else 0.
    values["average_exposure"] = sum(values[name+"_weight"] for name in ("equity", "gold", "bond"))
    values["trading_cost_rmb"] = values.pop("stock_cost_rmb")
    values["without_repo_annualized"] = values.pop("stock_only_annualized")
    return values


def evaluate(data, sample, entries, reports, plans, series):
    pooled, group = ri.panel(entries, sample)
    base = u.global_scores(pooled)
    inputs = ri.read(data, sample, pooled, reports)
    selected, indicator = rotation.signals(pooled, inputs)
    result, checks, prepared = accounts("rotation", entries, sample, group, base, selected, inputs, plans, series)
    result["style"] = indicator.assign(calendar=sample)
    decomposition = []
    # 每次只拆去一个决策环节。旧账户及所有拆解仍独立结算现金和历史持仓。
    for name, option in [("no_funds", {}), ("constant_size", {"constant": True}),
                         ("price_only", {"financial": False}), ("no_pressure", {"flow": False})]:
        if not checks:
            break
        alt = prepared if not option else funds.append(rotation.signals(pooled, inputs, **option)[0], series)
        for key, args in checks:
            path, _ = rotation.account(alt, *args, defensive=name != "no_funds")
            decomposition.append(dict(**key, rule=name, **describe(path, key["capital"])))
        del alt
    if decomposition:
        result["ablation"] = pd.DataFrame(decomposition)
    return result


def accounts(name, entries, sample, group, base, selected, inputs, plans, series, *, make_account=None):
    prepared = funds.append(selected, series)
    accounts, comparisons, daily, orders, balances = [], [], [], [], []
    checks = []
    for label, start, end in study_base.scenarios(sample, trial=name):
        states = [u.state(e, start) for e in entries]
        common = u.consensus(base, states, cautious=True, markets=ri.markets(sample))
        rates = plans[0] if sample == "regular" and start >= "2018" else None
        for capital, fee, severe in study_base.cases(label):
            key = dict(sample=label, start=start, end=end, cost_bps=fee, capital=capital,
                       severe=severe, repo=rates is not None)
            separate, original = study_base.references(entries, states, base, common, group, start, end, capital,
                                                       fee, severe, rates)
            args = group, common, start, end, capital, fee, severe, rates
            if make_account is None:
                trial, tickets = rotation.account(prepared, *args, model=name)
            else:
                trial, tickets = make_account(prepared, *args)
            for rule, path in [("separate", separate), ("unified", original), (name, trial)]:
                accounts.append(dict(**key, rule=rule, **describe(path, capital)))
                fields = ["nav", "cash", "bought", "sold", "trading_cost", "interest"]
                daily.append(path[fields].reset_index().assign(**key, rule=rule))
                if rule != name:
                    change = study_base.compare(path, trial, capital)
                    change = {k.replace("stock_only", "without_repo"): v for k, v in change.items()}
                    comparisons.append(dict(**key, reference=rule, **change))
            positions = trial[["stock", "gold", "bond", "entitlement", "receivable", "uninvested_income"]]
            balances.append(positions.reset_index().assign(**key))
            orders.append(tickets.assign(**key))
            if label in ("course", "bridge", "review", "eighth", "late", "frozen") and not severe:
                checks.append((key, args))
        print(name, label, start, end, flush=True)
    coverage = inputs.coverage if make_account is None else inputs
    result = dict(accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(comparisons),
                  daily=pd.concat(daily, ignore_index=True), positions=pd.concat(balances, ignore_index=True),
                  scheduled=pd.concat(orders, ignore_index=True),
                  coverage=coverage.assign(calendar=sample))
    return result, checks, prepared


def check_positions(tables, name):
    orders, daily, positions = tables["scheduled"], tables["daily"], tables["positions"]
    if (not orders[["gold", "bond", "room"]].ge(0).all().all()
            or (orders.gold+orders.bond > orders.room+1e-10).any()
            or (orders.gold > orders.gold_exit+1e-10).any() or (orders.bond > orders.bond_exit+1e-10).any()
            or (orders[["gold", "bond"]] > .25+1e-10).any().any()):
        raise ArithmeticError("Fund or style bounds violated")
    keys = ["sample", "start", "end", "cost_bps", "severe", "capital", "date"]
    trial = daily[daily.rule.eq(name)].reset_index(drop=True)
    if not trial[keys].equals(positions[keys]):
        raise ArithmeticError("Misaligned subaccounts")
    value = positions[["stock", "gold", "bond", "receivable", "uninvested_income"]].sum(axis=1)
    np.testing.assert_allclose(trial.nav, trial.cash+value, rtol=0, atol=1e-9)


def audit(tables):
    result = study_base.validation(tables, trial="rotation")
    check_positions(tables, "rotation")
    if not tables["style"].loading.between(0., 2.).all():
        raise ArithmeticError("Style outside allowed range")
    coverage = tables["coverage"]
    late = set(coverage[coverage.calendar == "late"].signal_date)
    previous = set(coverage[coverage.calendar.isin(["regular", "fourth", "eighth"])].signal_date)
    result.update(late_signals=len(late), late_overlap_with_regular_fourth_eighth=len(late & previous),
                  new_price_history=False, first_experiment_review_seen=True, transfer_included=False)
    return result


def finish(parts, output):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    checks = audit(tables)
    study_base.save(tables, output)
    study_base.research.write_json(output/"validation.json", checks)
    print("Rotation review", checks, flush=True)


def study(data, output):
    plans = study_base.cash_plans(data)
    reports, series = disclosures.read(data), funds.read(data)
    parts = []
    for sample in study_base.CALENDARS+("late",):
        parts.append(evaluate(data, sample, ri.load(data, sample), reports, plans, series))
    finish(parts, output)
