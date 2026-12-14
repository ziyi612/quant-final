"""限时补足买单，允许任何一部分成交，不能假定减仓成功。

沿用 Guarded 的选股、目标、首两笔和成本。卖单可延续到下次调仓。只有第 3 至 5
个交易日允许重新尝试原买单，同时遵守原信号的总股数、买入金额上限、最新流动性、
股票总权重、现金和两套历史风险检查。禁止用本次卖出为同次买入融资。

检查时固定最近收盘标价，费用按报价上限扣减。对区间内每种成交比例计算风险上界。
新行情仍可能使收盘后的仓位高于限额。即使全停买入也不能消除原持仓和卖单的风险。
"""
from __future__ import annotations

import numpy as np

from adaptive import trade_limits
import joint
from working_orders import Sales


def envelope(x, held, sell, buy):
    """返回任意部分成交对标准差、最差 5% 日平均损失的上界所需系数。

    成交改变组合收益 y 的量为 Xδ，逐项有 -sell ≤ δ ≤ scale*buy。
    方差展开后，协方差取每一项更坏的端点，剩余二次项用逐日绝对值上界。
    最差 k 天允许每天取不同的不利端点，再对这一组损失取最差 k 天。
    因此以买单比例为自变量的四个上界都单调不减。
    """
    if (x.shape != (252, len(held)) or not held.shape == sell.shape == buy.shape or held.ndim != 1
            or not np.isfinite(x).all() or not np.isfinite([held, sell, buy]).all()
            or (held < 0.).any() or (sell < 0.).any() or (buy < 0.).any()
            or (sell > held+1.e-12).any() or ((sell > 0.) & (buy > 0.)).any()):
        raise ValueError("Invalid partial-fill scenario")
    rows = []
    for length in (63, 252):
        a = x[-length:]
        centered = a-a.mean(0)
        y = a@held
        cov = (y-y.mean())@centered/length
        vs, vb = (np.abs(centered)@np.column_stack([sell, buy])).T
        constant = y.var()+2*np.maximum(-cov, 0.)@sell+vs@vs/length
        linear = 2*(np.maximum(cov, 0.)@buy+vs@vb/length)
        quadratic = vb@vb/length
        floor = -y+np.maximum(a, 0.)@sell
        slope = np.maximum(-a, 0.)@buy
        rows.append((constant, linear, quadratic, floor, slope, int(np.ceil(.05*length))))
    return rows


def upper_risk(rows, scale):
    if not 0. <= scale <= 1.:
        raise ValueError("Invalid order fraction")
    risk = []
    for a, b, c, floor, slope, k in rows:
        adverse = floor+scale*slope
        risk.extend((np.sqrt(a+scale*(b+scale*c)), np.partition(adverse, -k)[-k:].mean()))
    return np.array(risk)


def fraction(paths, held, sell, buy, limits, cost):
    """费用两个元素依次为卖单和买单的最坏净值损耗。返回买入比例和仅卖出时的超限量。"""
    if (limits.shape != (4,) or not np.isfinite(limits).all() or not len(paths)
            or np.shape(cost) != (2,) or not np.isfinite(cost).all() or min(cost) < 0. or sum(cost) >= 1.):
        raise ValueError("Invalid trading cost or joint risk limit")
    metrics = [envelope(x, held, sell, buy) for x in paths]

    def excess(scale):
        bound = limits-np.maximum(limits, 0.)*(cost[0]+scale*cost[1])
        return max(float((upper_risk(rows, scale)-bound).max()) for rows in metrics)

    base = excess(0.)
    if base > 0.:
        return 0., base
    if excess(1.) <= 0.:
        return 1., base
    left, right = 0., 1.
    for _ in range(24):
        mid = .5*(left+right)
        if excess(mid) <= 0.:
            left = mid
        else:
            right = mid
    return left, base


class Completion(Sales):
    two_sided = True

    def set_goal(self, i, units, cash, mark, target):
        super().set_goal(i, units, cash, mark, target)
        self.stock_limit = float(target[:-2].sum())
        self.remaining = self.reference = None

    def budget(self, ticket, history, series):
        i, idx, bound = ticket
        if (i != self.signal or len(history) != i+1 or self.reference is not None
                or not (np.diff(idx) > 0).all() or not np.isin(np.flatnonzero(self.wanted), idx).all()):
            raise ValueError("Missing approval for a standing order")
        self.reference = joint.trailing(history, series, idx)
        self.series, self.idx, self.bound = series, idx.copy(), bound.copy()

    def settled(self, i, limits, total):
        if (i != self.signal+2 or self.remaining is not None or self.reference is None
                or not limits.shape == total.shape == self.wanted.shape or (total < 0.).any()
                or (total > limits+1.e-12).any() or not np.isfinite([total, limits]).all()):
            raise ValueError("Inconsistent balance after two sessions")
        self.remaining = np.maximum(0., limits-total)

    def sale_budget(self, daily):
        return daily

    def funded_cash(self, cash):
        return cash

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        age = i-self.signal
        if self.remaining is None or age < 2 or i != self.last or len(history) != i+1:
            raise ArithmeticError("Missing account settlement")
        if age >= 5:
            return super().prepare(i, units, cash, history, spec, cfg, upper)
        mark = history[-1]
        if (abs(mark@units+cash-self.wealth) > 1.e-9 or self.dealer.pending is not None
                or not np.isin(np.flatnonzero(units), self.idx).all()):
            raise ArithmeticError("New holdings or pending instructions")
        held = units*mark/self.wealth
        ask = np.maximum(0., units-self.goal)*mark/self.wealth
        bid = np.maximum(0., self.wanted-units)*mark/self.wealth
        participation = cfg["capacity_participation"]
        adv = self.inputs.capacity[i].astype(float)*100.
        daily = trade_limits(adv, spec["initial_capital"], participation)
        status = self.inputs.status[i]
        sell = np.zeros_like(held)
        buy = np.zeros_like(held)
        sell[:-2] = np.minimum(ask[:-2], np.where(status > 0, self.sale_budget(daily), 0.)/upper[:-2]/self.wealth)
        room = np.minimum(self.remaining[:-2], daily)
        buy[:-2] = np.minimum(bid[:-2], np.where(status == 1, room, 0.)/upper[:-2]/self.wealth)
        if sell.sum() < .0001:
            sell[:] = 0.
        scale, base = 0., np.nan
        if buy.sum() >= .0001 and cash > 0. and held[:-2].sum() < self.stock_limit:
            ix = self.idx
            recent = joint.trailing(history, self.series, ix)
            rate = spec["cost_bps"]/10000.+spec.get("impact_coefficient", 0.)*np.sqrt(participation)*(
                recent[-63:].std(0, ddof=1))
            # 只有在下单前已到账的现金可用。股票仓位也不预减同次委托的卖单。
            spending = min(self.funded_cash(cash)/self.wealth, self.stock_limit-held[:-2].sum())
            buy *= min(1., spending/(buy[ix]@(upper[ix]*(1.+rate))))
            cost = np.array([side[ix]@(upper[ix]*rate) for side in (sell, buy)])
            scale, base = fraction((self.reference, recent), held[ix], sell[ix], buy[ix], self.bound, cost)
        buy *= scale
        if buy.sum() < .0001:
            buy[:] = 0.
        self.checks.append(dict(index=i, signal=self.signal, equity=held[:-2].sum(), pending=ask.sum(),
                                tradable=sell.sum(), gap=bid.sum(), permitted=buy.sum(), scale=scale, floor=base))
        if not (sell.any() or buy.any()):
            return None
        ticket = self.dealer.prepare(i, units, cash, history, spec, cfg, upper, np.maximum(held-sell+buy, 0.))
        if ((ticket.funded.units > np.maximum(0., self.wanted-units)+1.e-10).any()
                or (ticket.funded.units*ticket.order.ceiling > self.remaining+1.e-10).any()
                or ticket.funded.reserve > cash+1.e-10):
            raise ArithmeticError("Unfunded or unauthorized retry")
        return ticket

    def execute(self, ticket, i, date, mark, *args):
        fill = self.dealer.execute(ticket, i, date, mark, *args)
        used = np.maximum(fill.change, 0.)*mark
        if ((used > self.remaining+1.e-10).any() or abs(used.sum()-fill.bought) > 1.e-10
                or (fill.bought > 0. and not 3 <= i-self.signal <= 5)):
            raise ArithmeticError("Purchase outside original approval")
        self.remaining = np.maximum(self.remaining-used, 0.)
        self.log[-1].update(signal=self.signal, age=i-self.signal)
        return fill
