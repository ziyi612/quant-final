"""原两日委托以外的次日减仓规则。用 common_risk 的事前预测，不使用标签。

在例行换仓结算后把实际拿到的股票份额记为基准 A。组内年度与季度历史二阶矩较大者
为原风险尺度 B。预测未来五个可持有交易日的日均下行二阶矩，取剔除年份后估计的
最小值 V。只有各估计都高于原尺度时才考虑卖出。保留比例为
min(1, (sqrt(B)+2c/sqrt(5))/sqrt(V))。c 是单边成本，压力时包括冲击上界。
这是把五日风险尺度与一轮往返成本比较的启发式缓冲，不是损失或净收益的上界。

每次信号只允许卖超出基准份额乘以保留比例的部分，避免同一预警每天按比例重复卖出。
基准按实际股数计量，成交受当天可申报的最大量约束。下一轮例行调仓才允许买回。
两只 ETF 不参与临时减仓。股票按上次例行信号时的分组确定风险，池外旧股取两边较低的
保留比例。可决策的日期只传入截至上一收盘的行情，预测不使用当天尚未完成的价格。
"""
from __future__ import annotations

import numpy as np

from adaptive import trade_limits
import balanced
import common_risk
from working_orders import Sales


def keep(base, estimate, fee):
    b, y, c = np.broadcast_arrays(base, estimate, fee)
    if not np.isfinite([b, y, c]).all() or (b <= 0.).any() or (y <= 0.).any() or (c < 0.).any():
        raise ValueError("Invalid risk or trading cost")
    return np.minimum(1., (np.sqrt(b)+2.*c/np.sqrt(common_risk.HORIZON))/np.sqrt(y))


def limits(days, archive, rule):
    if rule not in ("close", "intraday"):
        raise ValueError("Unknown risk forecast")
    calendar, _, forecasts = archive
    if (not calendar.is_unique or not calendar.is_monotonic_increasing or not days.is_unique or not days.is_monotonic_increasing
            or days.hasnans or calendar.hasnans):
        raise ValueError("Misaligned forecast calendar")
    base = np.maximum(forecasts["year"][:, :2], forecasts["quarter"][:, :2])
    estimate = forecasts[rule+"_low"][:, :2]
    positions = calendar.get_indexer(days)
    return {j: (base[i], estimate[i]) for j, i in enumerate(positions) if i >= 0}


def excess(anchor, held, group, base, forecast, fee):
    n = len(anchor)
    if (not anchor.shape == group.shape == held.shape == fee.shape == (n,)
            or not np.isin(group, [-1, 0, 1]).all() or base.shape != (2,) or forecast.shape != (2,)
            or not np.isfinite([anchor, held]).all() or (anchor < 0.).any() or (held < 0.).any()):
        raise ValueError("Invalid exposure history")
    retain = keep(base[:, None], forecast[:, None], fee[None, :])
    ratios = np.where(group < 0, retain.min(axis=0), retain[group, np.arange(n)])
    return np.maximum(0., held-anchor*ratios)


class Response(Sales):
    def __init__(self, inputs, days, archive, rule, *, auction=None):
        super().__init__(inputs, auction=auction)
        self.values = limits(days, archive, rule)
        self.dates = days

    def start(self, schedule):
        super().start(schedule)
        self.group = {}
        for s in schedule:
            rank = balanced.buckets(s)
            self.group[s.index] = np.minimum(rank[:-2], 1)

    def set_goal(self, *args):
        super().set_goal(*args)
        self.anchor = None

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        if (i != self.last or i < self.signal+2 or len(history) != i+1 or self.dealer.pending is not None
                or self.signal not in self.group or i not in self.values
                or abs(history[-1]@units+cash-self.wealth) > 1.e-9):
            raise ArithmeticError("Missing account or decision history")
        if self.anchor is None:
            if i != self.signal+2:
                raise ArithmeticError("Missing first settled holdings")
            self.anchor = units[:-2].copy()
        held = units*history[-1]/self.wealth
        ids = np.flatnonzero(units[:-2] > 0.)
        base, forecast = self.values[i]
        audit = dict(index=i, signal=self.signal, signal_date=self.dates[i], earliest=self.dates[i+1],
                     equity=held[:-2].sum(), small_ratio=forecast[0]/base[0], rest_ratio=forecast[1]/base[1],
                     need=0., feasible=0., ordered=False)
        self.checks.append(audit)
        if not len(ids) or (forecast <= base).all():
            return None
        participation = cfg["capacity_participation"]
        fee = np.full(len(ids), spec["cost_bps"]/10000.)
        if spec.get("impact_coefficient", 0.):
            price = history[-64:, ids]
            r = np.divide(price[1:], price[:-1], out=np.ones_like(price[1:]), where=price[:-1] > 0.)
            fee += spec["impact_coefficient"]*np.sqrt(participation)*r.std(0, ddof=1)
        gap = excess(self.anchor[ids], units[ids], self.group[self.signal][ids], base, forecast, fee)
        desired = gap*history[-1, ids]/self.wealth
        cap = trade_limits(100.*self.inputs.capacity[i, ids].astype(float), spec["initial_capital"], participation)
        cap = np.where(self.inputs.status[i, ids] > 0, cap/(upper[ids]*self.wealth), 0.)
        possible = np.minimum(cap, desired)
        audit.update(need=desired.sum(), feasible=possible.sum())
        if possible.sum() < .0001:
            return None
        target = held.copy()
        target[ids] = np.maximum(0., held[ids]-possible)
        ticket = self.dealer.prepare(i, units, cash, history, spec, cfg, upper, target)
        if (ticket.funded.units.any() or ticket.sell[-2:].any() or (ticket.sell[ids] > gap+1.e-10).any()
                or (ticket.sell[ids]*history[-1, ids]/self.wealth > possible+1.e-10).any()):
            raise ArithmeticError("Oversized risk sale")
        audit["ordered"] = True
        return ticket


class Continuous(Response):
    def settle_session(self, ticket, i, date, fee, session):
        if (ticket is not self.dealer.pending or i != ticket.index+1 or self.dealer.fee != fee or len(session) != 4
                or any(a.shape != (len(self.anchor),) for a in session)):
            raise ValueError("Invalid next-day fill")
        buy, sell, cost, proceeds = (np.r_[v, 0., 0.] for v in session)
        if buy.any() or cost.any():
            raise ArithmeticError("Daily protection must not buy")
        return self.dealer.finish(ticket, date, buy, sell, cost, proceeds, full_rate=True)
