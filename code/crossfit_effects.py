"""按三项决策重放所有八种组合，分离资金执行、学习排序、黄金和国债的影响。

基金被禁用时，相应份额以现金保留，不加给另一个品种。每组从空仓独立交易，
再对六种加入顺序求平均。年化对数收益贡献可以相加。这里不把它当作因果效应。
单项关闭及更换基金是结果已知后的诊断，不用于选择候选或决定是否升版。
"""
from __future__ import annotations

from itertools import permutations, product

import numpy as np
import pandas as pd

from trading_cost import BPS

import alternate_inputs
import funds
import paired_months
import rotation
import rotation_study as ledger
import unified_study as us

LEGS = ("learning", "gold", "bond")
COMBINATIONS = tuple(product((False, True), repeat=3))


def shapley(values):
    if set(values) != set(COMBINATIONS) or not np.isfinite(list(values.values())).all():
        raise ValueError("All eight account results are required")
    delta = np.zeros(3)
    for order in permutations(range(3)):
        active = [False]*3
        for i in order:
            before = values[tuple(active)]
            active[i] = True
            delta[i] += (values[tuple(active)]-before)/6.
    if abs(delta.sum()-values[(True,)*3]+values[(False,)*3]) > 1e-10:
        raise ArithmeticError("Inconsistent return attribution")
    return dict(zip(LEGS, delta, strict=True))


def replay(data, base, selected, prepared, checks):
    accounts, effects, intervals = [], [], []
    alternate = funds.append(selected, alternate_inputs.read(data))
    for key, args in checks:
        if key["sample"] not in ("course", "bridge", "review", "frozen"):
            continue
        group, state, start, end, capital, fee, severe, rates = args
        if severe or fee != BPS:
            raise ValueError("Unexpected attribution fee")
        ref, _ = us.account(base, state, capital, fee, start, end, severe, rates, group)
        wealth = ref.nav+ref.interest
        values, paths = {}, {}
        for flags in COMBINATIONS:
            learned, gold, bond = flags
            rule = "crossfit" if learned else "prior"
            path, _ = rotation.account(prepared, *args, model=rule, defensive=(gold, bond))
            if (not path.index.equals(wealth.index) or (not gold and (path.gold != 0).any())
                    or (not bond and (path.bond != 0).any())):
                raise ArithmeticError("Unexpected instrument or calendar")
            paths[flags] = path.nav+path.interest
            values[flags] = np.log(paths[flags].iloc[-1])*252/len(path)
            accounts.append(dict(**key, **dict(zip(LEGS, flags, strict=True)), alternate=False,
                                 **ledger.describe(path, capital)))
        other, _ = rotation.account(alternate, *args, model="crossfit")
        accounts.append(dict(**key, learning=True, gold=True, bond=True, alternate=True,
                             **ledger.describe(other, capital)))
        components = shapley(values)
        change = np.log(wealth.iloc[-1])*252/len(wealth)
        baseline = values[(False,)*3]-change
        total = values[(True,)*3]-change
        if abs(total-sum(components.values())-baseline) > 1e-10:
            raise ArithmeticError("Attribution does not reconcile")
        effects.append(dict(**key, stock_policy=baseline, **components, total=total))
        for tag, one, two in [
            ("alternate_vs_unified", wealth, other.nav+other.interest),
            ("no_funds_vs_unified", wealth, paths[True, False, False]),
            ("learning_with_funds", paths[False, True, True], paths[True, True, True]),
            ("funds_on_learned", paths[True, False, False], paths[True, True, True]),
            ("no_gold_vs_unified", wealth, paths[True, False, True]),
        ]:
            intervals.append(dict(**key, contrast=tag, **paired_months.compare(one, two)))
    return dict(factorial=pd.DataFrame(accounts), contributions=pd.DataFrame(effects),
                marginal=pd.DataFrame(intervals))


def check(tables, reference):
    """逐账户检查归因与主试验净值。"""
    decomposition = tables["contributions"].set_index("sample")
    if not decomposition.index.is_unique or set(decomposition.index) != {"course", "bridge", "review", "frozen"}:
        raise ValueError("Missing attribution window")
    subset = reference[reference["sample"].isin(decomposition.index)].set_index("sample")
    if not subset.index.is_unique:
        raise ValueError("Duplicate reference sample")
    np.testing.assert_allclose(subset.loc[decomposition.index, "annual_log_gap"], decomposition.total, atol=1e-10, rtol=0)
    np.testing.assert_allclose(decomposition[["stock_policy", *LEGS]].sum(axis=1), decomposition.total, atol=1e-10, rtol=0)
    cells = tables["factorial"]
    if set(cells["sample"]) != set(decomposition.index):
        raise ValueError("Wrong attribution cases")
    planned = [x+(False,) for x in COMBINATIONS]+[(True,)*4]
    for _, part in cells.groupby("sample"):
        if sorted(part[[*LEGS, "alternate"]].itertuples(index=False, name=None)) != planned:
            raise ValueError("Incomplete or duplicate factorial experiment")
