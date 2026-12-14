"""运行 python run.py --net，对比只持有股票和现金的成本与风险约束组合。

保留三市统一账户使用的压力评分和共同仓位建议。每年按以前已到期的月度收益
估算评分对应的收益，2019 年后不再学习。没有 ETF 或树模型。买入成交仍需真实可用
的账户现金，实际成交后可偏离目标。估计卖不掉的份额也占用仓位预算。不能以调仓
时的历史约束推断将来的风险一定更低。大额压力情景包含延期成交与冲击，选股时只扣
固定的万分之五交易费。分组结果使用全市场的历史评分斜率，分组证券参与过历史估计。

2005 至 2010 年用于早期校准，2011 至 2019 年开发，2020 至 2025 年复验。
旧研究已看过这些市场路径。三年重开、资金规模和错日结果不独立，区间未作多次探索校正。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trading_cost import COSTS

import crossfit
import net_portfolio as net
import resilience_inputs as ri
import resilience_study as common
import unified as u
import unified_study as us

ORDER = ("crisis", "archive", "regular", "fourth", "eighth", "late")


def restrict(base, selected, table, group, state, key, rates):
    rows = []
    capital, fee = key["capital"], key["cost_bps"]
    start, end = key["start"], key["end"]
    for g in range(crossfit.N_GROUPS):
        ref = crossfit.restrict(base, g)
        trial = crossfit.restrict(selected, g)
        old, _ = us.account(ref, state, capital, fee, start, end, False, rates, group)
        new, _ = net.account(trial, table, group, state, start, end, capital, fee, False, rates)
        rows.append(dict(**key, group=g, **common.compare(old, new, capital)))
    return rows


def evaluate(sample, entries, history, rates):
    panel, group = ri.panel(entries, sample)
    base = u.global_scores(panel)
    if sample in ("crisis", "archive", "regular"):
        history.append(net.historical(base))
    if sample == "crisis":
        return None
    selected, table = net.prepare(base, pd.concat(history, ignore_index=True))
    comparisons, accounts, daily, tickets, ablation, groups = [], [], [], [], [], []
    for label, start, end in common.scenarios(sample, trial="net"):
        states = [u.state(e, start) for e in entries]
        state = u.consensus(base, states, cautious=True)
        cash = rates if sample == "regular" and start >= "2018" else None
        for capital, fee, severe in common.cases(label):
            key = dict(sample=label, start=start, end=end, capital=capital, cost_bps=fee,
                       severe=severe, repo=cash is not None)
            separate, old = common.references(entries, states, base, state, group, start, end, capital,
                                              fee, severe, cash)
            args = selected, table, group, state, start, end, capital, fee, severe, cash
            new, orders = net.account(*args)
            for rule, path in (("separate", separate), ("unified", old), ("net", new)):
                accounts.append(dict(**key, rule=rule, **us.metrics(path, capital)))
                daily.append(path.reset_index().assign(**key, rule=rule))
                if rule != "net":
                    comparisons.append(dict(**key, reference=rule, **common.compare(path, new, capital)))
            tickets.append(orders.assign(**key))
            if label in ("course", "review", "bridge", "frozen", "development", "archive"):
                plain, _ = net.account(*args, optimize=False)
                ablation.append(dict(**key, rule="selection", **us.metrics(plain, capital)))
            if label == "frozen" and not severe:
                groups.extend(restrict(base, selected, table, group, state, key, cash))
        print("net", label, start, end, flush=True)
    result = dict(comparisons=pd.DataFrame(comparisons), accounts=pd.DataFrame(accounts),
                  scheduled=pd.concat(tickets, ignore_index=True), daily=pd.concat(daily, ignore_index=True),
                  coverage=table.assign(calendar=sample))
    if groups:
        result["restricted"] = pd.DataFrame(groups)
    if ablation:
        result["ablation"] = pd.DataFrame(ablation)
    return result


def audit(tables):
    result = common.validation(tables, trial="net")
    orders, labels, coverage = tables["scheduled"], tables["history"], tables["coverage"]
    if (not labels.maturity.lt(net.FREEZE).all() or not labels.date.lt(labels.maturity).all()
            or not labels.date.is_unique or not labels.date.is_monotonic_increasing
            or not coverage.last_label.lt(coverage.cutoff).all()
            or not coverage.cutoff.le(coverage.signal_date).all() or not coverage.cutoff.le(net.FREEZE).all()):
        raise ValueError("Labels from beyond the last permitted session")
    if ((orders.target_cap > .02+1.e-10).any() or (orders.daily_risk_excess > 1.1e-9).any()
            or (orders.optimum_gap < 0).any() or (orders.expected_net_gain < -1.e-12).any()
            or (orders.planned > orders.exposure+1.e-9).any()
            or (orders.max_participation > np.where(orders.severe, .025, .05)+1.e-10).any()):
        raise ArithmeticError("Invalid net trading portfolio")
    groups = tables["restricted"]
    if sorted(zip(groups.group, groups.cost_bps)) != [(g, k) for g in range(crossfit.N_GROUPS) for k in COSTS]:
        raise ValueError("Missing stock partitions")
    result.update(group_cases=len(groups), group_joint=int(groups.joint.sum()),
                  promote=result["promote"] and bool(groups.joint.all()),
                  last_label=str(labels.maturity.max().date()), maximum_gap=float(orders.optimum_gap.max()),
                  orders=len(orders), gap_above_one_basis_point=int(orders.optimum_gap.gt(.0001).sum()),
                  prior_results_seen=True, crisis_used_for_training=True, stock_and_cash_only=True)
    return result


def finish(parts, history, output):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    tables["history"] = pd.concat(history, ignore_index=True)
    checks = audit(tables)
    common.save(tables, output)
    common.research.write_json(output/"validation.json", checks)
    print("Net", checks, flush=True)


def study(data, output):
    rates = common.cash_plans(data)[0]
    parts, history = [], []
    for sample in ORDER:
        result = evaluate(sample, ri.load(data, sample), history, rates)
        if result:
            parts.append(result)
    finish(parts, history, output)
