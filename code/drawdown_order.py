"""独立检查回撤改善对行情顺序的依赖。先复算十个候选和 risk_response 的两种模式。

python code/drawdown_order.py 读取默认结果目录，亦可用 --root 指定另一父目录。
每条曲线均为 2020 至 2025 年同一资金和费用场景下的日净收益，原交易成本、分红
和利息已计入。整年共有 720 种顺序，季度和半年各抽 2 万种。所有账户使用同一排列。
每段内的日收益顺序不变，所有日期恰用一次，所以全期复利、波动、夏普和最差 5%
日均损失不变，变化只可能来自路径。另对原始路径逐一移除各个自然年并重新计算指标。

没有在重新排列的市场上重新下单。此处的频率不是未来胜率或显著性检验。
不能代替新样本或成交复验，也不参与选策略。回撤按负数记录，改善量越大越好。
"""
from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

import family_review as family
from breadth_study import save


RESPONSES = ("overnight", "uniform", "project", "relative")
SELECTION = ("selection", *("selection_"+name for name in RESPONSES))
RULES = (*family.CANDIDATES, *RESPONSES, *SELECTION)


def schedules(count, *, seed=53):
    if count == 6:
        return np.asarray(list(permutations(range(count))))
    if count not in (12, 24):
        raise ValueError("Expected annual, semiannual or quarterly blocks")
    return np.random.default_rng(seed).permuted(np.tile(np.arange(count), (family.REPS, 1)), axis=1)


def blocks(changes, labels):
    """每组保留累计对数收益、相对期初的峰谷、组内最大对数回撤。"""
    if (changes.ndim != 2 or not changes.shape[1] or not np.isfinite(changes).all()
            or labels.shape != (len(changes),) or not len(labels) or labels[0] != 0
            or not np.issubdtype(labels.dtype, np.integer) or not np.isin(np.diff(labels), [0, 1]).all()):
        raise ValueError("Incomplete or unordered returns")
    rows = []
    for k in range(int(labels[-1])+1):
        path = np.vstack([np.zeros(changes.shape[1]), changes[labels == k].cumsum(0)])
        rows.append((path[-1], path.max(0), path.min(0), (path-np.maximum.accumulate(path, axis=0)).min(0)))
    return np.array(rows)


def drawdowns(summary, order):
    """每段中同时考虑段内峰值、此前最高点到本段谷底的回撤。按时间滚动保留水下深度。"""
    if (summary.ndim != 3 or summary.shape[1] != 4 or order.ndim != 2 or not len(order)
            or not np.issubdtype(order.dtype, np.integer) or not np.isfinite(summary).all()
            or order.shape[1] != len(summary) or (np.sort(order, axis=1) != np.arange(len(summary))).any()):
        raise ValueError("Each block must occur once per path")
    depth = np.zeros((len(order), summary.shape[-1]))
    worst = depth.copy()
    for column in order.T:
        total, peak, low, inside = summary[column].transpose(1, 0, 2)
        worst = np.minimum(worst, np.minimum(inside, depth+low))
        depth = total+np.minimum(depth, -peak)
    return np.expm1(worst)


def scenarios(changes, dates, months):
    reference = pd.period_range("2020-01", "2025-12", freq="M")
    calendar = dates.to_period("M")
    if (not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans
            or not calendar.unique().equals(reference) or months not in (3, 6, 12)):
        raise ValueError("Need six consecutive calendar years")
    table = blocks(changes, reference.get_indexer(calendar)//months)
    order = schedules(len(table))
    actual = drawdowns(table, np.arange(len(table))[None, :])[0]
    simulated = drawdowns(table, order)
    return actual, simulated


def curves(paths, fee, severe):
    values = []
    dates = None
    for name in RULES:
        extra = name in RESPONSES or name in SELECTION
        control = paths["risk_response" if extra else name]
        source = paths["selection_response"] if name in SELECTION else control
        old = family.wealth(control, "original" if extra else "guarded", "frozen", fee, severe)
        arm = family.wealth(source, name, "frozen", fee, severe)
        if name == "selection":
            prior = family.wealth(paths["no_relative"], "matched", "frozen", fee, severe)
            pd.testing.assert_index_equal(prior.index, arm.index)
            np.testing.assert_allclose(arm.to_numpy(), prior.to_numpy(), rtol=0., atol=2.e-9)
        if dates is None:
            dates = old.index
            values.append(old.to_numpy())
        if not dates.equals(old.index) or not dates.equals(arm.index):
            raise ArithmeticError("Misaligned paired dates")
        np.testing.assert_allclose(values[0], old, rtol=0., atol=2.e-9)
        values.append(arm.to_numpy())
    return dates, np.diff(np.log(np.column_stack(values)), axis=0, prepend=0.)


def review(paths):
    results, omissions = [], []
    for fee, severe in family.COSTS:
        dates, changes = curves(paths, fee, severe)
        key = dict(cost_bps=fee, severe=severe)
        realized = np.exp(changes.cumsum(0))
        direct = np.array([family.statistics(v)["max_drawdown"] for v in realized.T])
        for months in (3, 6, 12):
            actual, values = scenarios(changes, dates, months)
            np.testing.assert_allclose(actual, direct, atol=1.e-11, rtol=0.)
            for j, rule in enumerate(RULES, start=1):
                delta = values[:, j]-values[:, 0]
                lo, mid, hi = np.quantile(delta, [.05, .5, .95])
                results.append(dict(**key, rule=rule, months=months, paths=len(delta), reference=actual[0],
                                    observed=actual[j], change=actual[j]-actual[0], p05=lo, median=mid, p95=hi,
                                    smaller_share=float((delta > 1.e-12).mean()),
                                    quarter_cut_share=float((values[:, j] >= .75*values[:, 0]-1.e-12).mean())))
        for year in dates.year.unique():
            w = np.exp(changes[dates.year != year].cumsum(0))
            base = family.statistics(w[:, 0])
            for j, rule in enumerate(RULES, start=1):
                current = family.statistics(w[:, j])
                row = {k+"_change": current[k]-base[k] for k in family.METRICS}
                omissions.append(dict(**key, rule=rule, omitted=year, **row))
    return dict(order=pd.DataFrame(results), omissions=pd.DataFrame(omissions))


def run(root, output):
    paths = {}
    for name in (*family.CANDIDATES, "risk_response", "selection_response"):
        frame = pd.read_csv(root/("results_"+name)/"daily.csv", parse_dates=["date"])
        paths[name] = frame.loc[frame["sample"] == "frozen"]
        if name == "matched":
            paths["no_relative"] = frame.loc[frame["sample"] == "no_relative_limit"].assign(sample="frozen")
    tables = review(paths)
    save(tables, output)
    print(tables["order"].query("severe == False").to_string(index=False))
    return tables


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=base)
    parser.add_argument("--output", type=Path, default=base/"results_drawdown_order")
    args = parser.parse_args()
    run(args.root, args.output)
