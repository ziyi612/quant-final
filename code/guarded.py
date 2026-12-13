"""股票和两只基金按成交风险预留仓位。运行 python run.py --guarded。

不重新训练收益模型。在原联合预算给出的可调整仓位和不动仓之间缩放，
用过去一年的每组连续两日涨跌作为下两天的模拟标价。对每个情景，
用两端历史风险的连线保守估计中间权重的风险。取最多允许 5% 情景
越界的仓位。若旧仓本身已经超限，尽量不让加仓进一步增加风险。

首笔买单另假设一笔卖单也没有成交，用上个收盘价复核。第一次撮合后，
按已到账的现金和剩余股份，重新用历史单日涨跌缩减第二笔买单。
不使用未来开盘价或成交结果，不增加卖单或原有买单的股数上限。

历史损益用包含基金分红的日收益。标价冲击只用价格变化，第一天的成交
按收盘，第二天假设也在收盘成交；实际模拟另按原规则在开盘或收盘撮合。
这些情景之间有重叠，无法覆盖停牌、意外退市和部分成交的任意组合。
情景分位数不表示未来的超限概率。实际偏离仍在第二次撮合后单独统计。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import joint
import priority
import rotation


def risks(paths):
    """每行代表一个情景下的 252 个历史单日损益。"""
    if paths.ndim != 2 or paths.shape[1] != 252 or not np.isfinite(paths).all():
        raise ValueError("Expected finite daily P&L scenarios")
    result = []
    for n in (63, 252):
        p = paths[:, -n:]
        k = int(np.ceil(.05*n))
        result.extend((p.std(1), -np.partition(p, k-1, axis=1)[:, :k].mean(1)))
    return np.column_stack(result)


def fraction(x, prior, aim, growth, nav, bound):
    """在固定和可调持仓之间插值，保留旧仓已经超限的计数。"""
    if (x.ndim != 2 or x.shape[0] != 252 or growth.ndim != 2 or growth.shape[1] != x.shape[1]
            or len(growth) == 0 or nav.shape != (len(growth),) or bound.shape != (4,)
            or prior.shape != (x.shape[1],) or aim.shape != prior.shape
            or not np.isfinite(nav).all() or not np.isfinite(bound).all()
            or (prior < 0).any() or (aim < prior-1e-12).any() or (growth < 0).any()):
        raise ValueError("Invalid reserve or scenario alignment")
    floor = risks((growth*prior)@x.T)
    full = risks((growth*aim)@x.T)
    cap = nav[:, None]*bound
    # 只有沿加仓方向风险变大且超过上限，才需减小比例。
    # 若起点已越界，减少该方向的风险或取消使风险继续变大的买单。
    frac = np.divide(cap-floor, full-floor, out=np.ones_like(full), where=(full > cap) & (full > floor))
    allowed = np.clip(frac.min(axis=1), 0., 1.)
    allowed[nav <= 0] = 0.
    rank = int(np.floor(.05*len(allowed)))
    return float(np.partition(allowed, rank)[rank]), int(((floor > cap).any(1) | (nav <= 0)).sum())


def two_days(shocks, held, locked, aim, costs):
    """首日成交后留仓在上下界之间。次日按涨跌方向分别取其中不利的一端。"""
    first, last = 1.+shocks[:-1], shocks[1:]
    change = first*last
    nav = 1.+shocks[:-1]@held-costs
    nav += np.minimum(change, 0.)@np.maximum(held, aim)+np.maximum(change, 0.)@locked
    return first*(1.+last), nav


def reduce_order(order, scale):
    if not 0. <= scale <= 1.:
        raise ValueError("Invalid quantity scale")
    return replace(order, units=order.units*scale, reserve=order.reserve*scale)


class Guard(joint.Budget):
    def __init__(self, series, forecasts, table, capital, fee, enabled, severe):
        super().__init__(series, forecasts, table, capital, fee, enabled)
        self.severe = severe
        self.bids = priority.Bids(priority=True, narrow=False, with_funds=True)
        self.pending = None

    def __call__(self, s, history, units, cash, target, limits, upper):
        if self.pending is not None:
            raise ArithmeticError("Unfinished reservation")
        result = super().__call__(s, history, units, cash, target, limits, upper)
        i, idx, bound = self.tickets[len(self.units)+1]
        x = joint.trailing(history, self.series, idx)
        shocks = x.copy()
        quotes = history[-253:, -2:]
        shocks[:, -2:] = quotes[1:]/quotes[:-1]-1.
        amount = units[idx]*history[-1, idx]
        nav = cash+amount.sum()
        held = amount/nav
        locked = np.maximum(held-limits[idx]/upper[idx]/nav, 0.)
        aim = np.maximum(result[idx], locked)
        rate = np.full(len(idx), self.equity.fee)
        if self.severe:
            rate += np.where(limits[idx] > 0, s.volatility[idx], 0.)*np.sqrt(.025)
        # 两个交易日合计不超过一个成交额上限。按较大报价和可能交易量预留。
        volume = np.maximum(held-locked, aim-held)
        costs = np.minimum(volume*upper[idx]*1.3, limits[idx]/nav)@rate
        growth, value = two_days(shocks, held, locked, aim, costs)
        guard, bad = fraction(x, locked, aim, growth, value, bound)
        cut = locked+guard*(aim-locked)
        result[idx] = np.minimum(cut, result[idx])
        excess = float((joint.risk(x@np.maximum(result[idx], locked))-bound).max())
        if (result < 0.).any() or result.sum() > 1.+1e-10 or excess > 1e-10:
            raise ArithmeticError("Unsafe investment target")
        self.rows[-1].update(guard=guard, locked_shocks=bad, stock_target=result[:-2].sum(),
                             gold=result[-2], bond=result[-1], risk_excess=excess)
        self.pending = x, shocks, idx, bound, rate, held, nav
        return result

    def reserve(self, request, ceiling, cash, remaining, fee, impact, *, mark, volatility, second):
        order = self.bids(request, ceiling, cash, remaining, fee, impact,
                          mark=mark, volatility=volatility, second=second)
        if second:
            return order
        x, _, idx, bound, rate, held, nav = self.pending
        buy = order.units[idx]*mark[idx]/nav
        cost = (order.units[idx]*order.ceiling[idx])@rate/nav
        # 第一笔买单不依赖任何卖单成功。不预知本次收盘价。
        scale, _ = fraction(x, held, held+buy, np.ones((1, len(idx))), np.array([1.-cost]), bound)
        self.rows[-1].update(first_scale=scale, postponed=(1.-scale)*buy.sum())
        return reduce_order(order, scale)

    def after_close(self, units, mark, cash, order, fee):
        x, shocks, idx, bound, rate, _, _ = self.pending
        self.pending = None
        nav = units@mark+cash
        held = units[idx]*mark[idx]/nav
        buy = order.units[idx]*mark[idx]/nav
        cost = (order.units[idx]*order.ceiling[idx])@rate/nav
        scale, bad = fraction(x, held, held+buy, 1.+shocks, 1.+shocks@held-cost, bound)
        self.rows[-1].update(second_scale=scale, first_shocks=bad, cancelled=(1.-scale)*buy.sum())
        return reduce_order(order, scale)


def account(prepared, table, groups, state, start, end, capital, fee, severe, rates, *, enabled=True):
    (b, _, _, fs, _), series = prepared
    controller = Guard(series, fs, table, capital, fee, enabled, severe)
    path, orders = rotation.account(prepared, groups, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=controller, buy_policy=controller.reserve)
    controller.measure(b.marks, path, orders)
    return path, orders
