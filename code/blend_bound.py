"""只检验已经结算的净值能否通过一次性组合同时保持收益、缩小回撤。

先分别生成 family_review.CANDIDATES 中十个研究的 daily.csv，再从项目根目录运行
python code/blend_bound.py。对每个时期与资金规模分别计算，所有账户均用相应日期段的
独立起始资金净值。另加无息现金。允许看完整段历史后选择非负初始比例，期间不能转钱。
按净值比例合成不重算订单或市场容量，不等同于分账户实际下单，不能用来选未来权重。

记 V_t 是当天各账户净值向量，初始 V_0 全为 1。回撤幅度上限 D 要求每一对 s<t
均有 ((1-D)V_s - V_t)·w <= 0。暂时只取部分时段，在线性规划解上找最严重的超限，
将这对日期加入约束再求解。迭代不修改交易，也不重排行情。设 A 为已加约束行。
对任意非负 u，V_end·w <= (V_end - u·A)·w <= max(V_end - u·A)。用这条不等式独立
核验期末净值上界。即使漏掉某个时段，上界仍然有效。certificates.csv 记录对应乘子。
再将 D 二分，找保持原期末财富时所需回撤的下界，按非负幅度报告。这里还未要求
夏普和最差 5% 日均损失改善。只约束这些固定曲线的一次性组合，不适用于其他策略。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import family_review as review


def worst(path):
    if (path.ndim != 1 or len(path) < 2 or not np.isfinite(path).all() or (path <= 0.).any()):
        raise ValueError("Invalid wealth history")
    ratio = path/np.maximum.accumulate(path)
    trough = int(np.argmin(ratio))
    peak = int(np.argmax(path[:trough+1]))
    return peak, trough, float(1.-ratio[trough])


def maximum(paths, loss):
    """在指定回撤限制下求最大期末净值，最后一列必须包含无息现金。"""
    if (paths.ndim != 2 or min(paths.shape) < 2 or not np.isfinite(paths).all() or (paths <= 0.).any()
            or not (paths[0] == 1.).all() or not (paths[:, -1] == 1.).all() or not 0. <= loss < 1.):
        raise ValueError("Invalid prices or drawdown cap")
    final = paths[-1]
    constraints, periods = [], []
    while True:
        out = linprog(-final, A_ub=np.array(constraints) if constraints else None,
                      b_ub=np.zeros(len(constraints)) if constraints else None,
                      A_eq=np.ones((1, len(final))), b_eq=[1.], bounds=(0., 1.), method="highs",
                      options={"primal_feasibility_tolerance": 1.e-10, "dual_feasibility_tolerance": 1.e-10})
        if not out.success or not np.isfinite(out.x).all():
            raise ArithmeticError("Portfolio relaxation failed")
        w = np.maximum(0., out.x)
        w /= w.sum()
        s, t, dd = worst(paths@w)
        if dd <= loss+2.e-9:
            break
        if (s, t) in periods:
            raise ArithmeticError("Duplicate violated constraint")
        constraints.append((1.-loss)*paths[s]-paths[t])
        periods.append((s, t))
    u = np.maximum(-out.ineqlin.marginals, 0.)
    plane = final-u@np.asarray(constraints).reshape(-1, len(final))
    upper = float(plane.max())
    if (not np.isfinite(plane).all() or not np.isfinite(u).all()
            or abs(upper-final@w) > 1.e-7*max(upper, 1.)):
        raise ArithmeticError("Portfolio upper bound not certified")
    certificate = [(s, t, float(a)) for (s, t), a in zip(periods, u, strict=True) if a > 0.]
    return upper, float(final@w), dd, certificate


def bound(paths):
    """第一列为原策略，另加末列现金。即使事后指定权重也要满足同一组限制。"""
    before = worst(paths[:, 0])[2]
    terminal = paths[-1, 0]
    target = .75*before
    upper, achieved, realized, certificate = maximum(paths, target)
    lower, high = 0., before
    lower_certificate = []
    margin = 1.e-8*max(1., terminal)
    while high-lower > 1.e-7:
        d = .5*(lower+high)
        cap, _, _, witness = maximum(paths, d)
        if cap < terminal-margin:
            lower, lower_certificate = d, witness
        else:
            high = d
    power = 252./(len(paths)-1)
    stats = dict(days=len(paths)-1, baseline_terminal=terminal, baseline_cagr=terminal**power-1.,
                 baseline_loss=before, target_loss=target, terminal_upper=upper,
                 cagr_upper=upper**power-1., terminal_check=achieved, loss_check=realized,
                 loss_lower=lower, incompatible=upper < terminal-margin)
    return stats, {"target_loss": certificate, "loss_lower": lower_certificate}


def cases(root):
    needed = ["date", "sample", "rule", "cost_bps", "severe", "capital", "cash", "trading_cost", "nav", "interest"]
    groups = {}
    for name in review.CANDIDATES:
        d = pd.read_csv(root/("results_"+name)/"daily.csv", usecols=needed, parse_dates=["date"])
        d = d[d["sample"].isin(review.PERIODS) & d.rule.isin(("guarded", name))]
        for period in review.PERIODS:
            for fee, severe in review.COSTS:
                series = groups.setdefault((period, fee, severe), {})
                base = review.wealth(d, "guarded", period, fee, severe)
                candidate = review.wealth(d, name, period, fee, severe)
                first = series.setdefault("guarded", base)
                if not base.index.equals(candidate.index) or not base.index.equals(first.index):
                    raise ValueError("Cannot blend different calendars")
                np.testing.assert_allclose(base, first, rtol=0., atol=2.e-9)
                series[name] = candidate
    for key, group in groups.items():
        frame = pd.DataFrame(group).assign(cash=1.)
        if not frame.index.is_monotonic_increasing or list(frame.columns) != ["guarded", *review.CANDIDATES, "cash"]:
            raise ValueError("Unaligned histories")
        yield key, frame.index, np.vstack([np.ones(frame.shape[1]), frame.to_numpy()])


def run(root, output):
    rows, proof = [], []
    for (sample, fee, severe), dates, paths in cases(root):
        metrics, evidence = bound(paths)
        key = dict(sample=sample, cost_bps=fee, severe=severe)
        rows.append(dict(**key, **metrics))
        for field, pairs in evidence.items():
            for i, j, m in pairs:
                proof.append(dict(**key, test=field, loss_limit=metrics[field], peak_index=i, trough_index=j,
                                  peak=dates[i-1].date().isoformat() if i else "initial",
                                  trough=dates[j-1].date().isoformat(), multiplier=m))
    columns = ["sample", "cost_bps", "severe", "test", "loss_limit", "peak_index", "trough_index",
               "peak", "trough", "multiplier"]
    results = pd.DataFrame(rows)
    if len(results) != len(review.PERIODS)*len(review.COSTS) or results.isna().any().any():
        raise ArithmeticError("Incomplete bound review")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output/"bounds.csv", index=False, float_format="%.17g")
    pd.DataFrame(proof, columns=columns).to_csv(output/"certificates.csv", index=False, float_format="%.17g")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output or args.root/"results_blend_bound")
