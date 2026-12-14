"""用原账户的事前风险约束分层换股，运行 python run.py --losses。

原来两套选股各自用自身名单的逆波动权重设限，遇到更危险的股票时可能一起抬升限额。
此次为每种市场、资金、费用、交易日历重新建立原账户。只在它发出委托之前记录
同日批准的目标与不可卖库存两者中较大的权重对应的历史风险。候选账户保留自己的
现金、旧仓、卖出上限和两次成交保护。它只能按日期顺序读取当期参照，不读原账户
的后续成交、当次交易日行情、收益或回撤。股票缩减后也不向黄金重新分配。

对 63 和 252 日窗口，令损失为 max(-收益, 0)。分别对每一个 k 约束最差 k 日的平均
损失，另保留两种日波动及两种未截断的最差 5% 日均损失。每个指标都是权重的凸函数。
不可卖库存自身超过参照时保留该项较高的实际下限，不能假定空仓。沿不可卖库存到
候选目标的线段求最高可行比例。旧限额不得放松，首笔及次笔买入继续使用四项限额。
全曲线限额只在信号日检查拟成交目标。交易失败和后续价格变化仍会导致超限。

selection_only 只保留分层换股，four_limits 只比较原四项指标，no_substitution 不换股。
此试验是在看过分层换股和原风险复验后追加，未针对年份改变仓位规则。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import joint


def curve(path, *, four=False):
    values = joint.risk(path)
    if four:
        return values
    blocks = [values]
    for n in (63, 252):
        losses = np.sort(np.maximum(-path[-n:], 0.))[::-1]
        blocks.append(losses.cumsum()/np.arange(1, n+1))
    return np.concatenate(blocks)


def contract(base, proposal, limit, *, four=False):
    """给定相同标价下的库存和拟成交组合损益。返回比例及超限诊断。"""
    before = curve(proposal, four=four)
    floor = curve(base, four=four)
    if limit.shape != before.shape or not np.isfinite(limit).all():
        raise ValueError("Incomplete or invalid reference risk")
    bound = np.maximum(floor, limit)
    old = float((before-bound).max())
    if old <= 1.e-12:
        scale = 1.
    else:
        left, right = 0., 1.
        for _ in range(36):
            trial = .5*(left+right)
            if (curve(base+trial*(proposal-base), four=four) <= bound+1.e-12).all():
                left = trial
            else:
                right = trial
        scale = left
    after = curve(base+scale*(proposal-base), four=four)
    extra = float((after-bound).max())
    if extra > 1.e-10:
        raise ArithmeticError("Loss curve constraint failed")
    return scale, bound[:4], dict(common_scale=scale, constraints=len(bound),
                                 excess_before=old, excess_after=extra,
                                 locked_above_reference=max(0., float((floor-limit).max())),
                                 binding_rank=int(np.argmax(after-bound)))


@dataclass(frozen=True)
class Limit:
    index: int
    date: object
    values: np.ndarray


class Benchmark:
    """先记原账户每次信号的历史风险，再由另一账户逐次配对。"""

    def __init__(self, *, four=False):
        self.four = four
        self._limits = []
        self.cursor = 0

    def record(self, index, date, path):
        if self.cursor or (self._limits and (index <= self._limits[-1].index or date <= self._limits[-1].date)):
            raise ValueError("Out-of-order benchmark")
        self._limits.append(Limit(index, date, curve(path, four=self.four)))

    def take(self, index, date):
        if self.cursor >= len(self._limits):
            raise ValueError("No corresponding reference")
        item = self._limits[self.cursor]
        if index != item.index or date != item.date:
            raise ValueError("Mismatched reference time")
        self.cursor += 1
        return item.values.copy()

    def complete(self):
        if not self.cursor or self.cursor != len(self._limits):
            raise ArithmeticError("Incomplete pairing")

    def apply(self, policy, s, result, limits, upper, *, record):
        """在信号日确定股数之前执行。保留仍需出售但暂时受限的持仓。"""
        x, shocks, idx, bound, rate, held, nav = policy.pending
        slot = len(policy.units)+1
        i, names, old = policy.tickets[slot]
        if i != s.index or not np.array_equal(idx, names) or not np.array_equal(bound, old):
            raise ArithmeticError("Mismatched risk ticket")
        locked = np.maximum(held-limits[idx]/upper[idx]/nav, 0.)
        goal = np.maximum(result[idx], locked)
        if record:
            self.record(i, s.date, x@goal)
            return result
        official = self.take(i, s.date)
        scale, common, diagnostic = contract(x@locked, x@goal, official, four=self.four)
        tightened = np.minimum(bound, common)
        out = result.copy()
        out[idx] = np.minimum(result[idx], locked+scale*(goal-locked))
        after = curve(x@np.maximum(out[idx], locked), four=self.four)
        floor = curve(x@locked, four=self.four)
        error = float((after[:4]-tightened).max())
        if (error > 1.e-10 or (after > np.maximum(official, floor)+1.e-10).any()
                or (out > result+1.e-12).any() or (out < 0.).any()):
            raise ArithmeticError("Shared approval violated")
        policy.pending = x, shocks, idx, tightened, rate, held, nav
        policy.tickets[slot] = i, idx, tightened
        policy.rows[-1].update(stock_target=out[:-2].sum(), gold=out[-2], bond=out[-1],
                                risk_excess=error, **diagnostic)
        return out
