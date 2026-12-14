"""临时股票委托只用信号收盘时的持仓和现金定量，下一交易日收盘撮合一次。

账户的最后两列是基金，计入净值但不交易。默认只允许单方向调仓。开启双向时
也不在同一收盘用卖出回款买入。所有委托都保留记录，便于在开盘前排除逆回购占款。
"""
from __future__ import annotations

import numpy as np

import execution
import settlement
from adaptive import trade_limits
from market_data import price_limits
from resilience import Fill, Ticket


class Dealer:
    def __init__(self, inputs, restrict=None, auction=None, *, two_sided=False):
        if inputs.status.ndim != 2 or inputs.status.shape != inputs.capacity.shape:
            raise ValueError("Misaligned daily stock inputs")
        self.two_sided = two_sided
        self.inputs = inputs
        self.restrict = restrict
        self.auction = auction
        self.pending = None
        self.last = -1
        self.log = []

    def prepare(self, i, units, cash, history, spec, cfg, upper, target):
        """先用报价上界限制股数，再为买单全额预留价格、佣金和冲击成本。"""
        days, n = self.inputs.status.shape
        if (self.pending is not None or not self.last < i < days or history.shape != (i+1, n+2)
                or any(a.shape != (n+2,) for a in (units, upper, target))):
            raise ValueError("Pending order, wrong date or incorrect instrument count")
        mark = history[-1]
        prior = float(units @ mark+cash)
        if not np.isfinite(prior) or prior <= 0:
            raise ValueError("Invalid account value")
        held = units*mark/prior
        delta = target-held
        # 以净值占比判定方向，避免权重换算回股数时对未动仓位产生尾差委托。
        more, less = delta > 1e-12, delta < -1e-12
        if more[-2:].any() or less[-2:].any() or (not self.two_sided and more.any() and less.any()):
            raise ValueError("Invalid order direction or change in fund position")

        participation = cfg["capacity_participation"]
        capital = spec["initial_capital"]
        if not (0 < participation <= 1 and 0 < capital < np.inf):
            raise ValueError("Invalid daily liquidity budget")
        adv = self.inputs.capacity[i].astype(float)*100  # 十万元转千元
        limits = np.r_[trade_limits(adv, capital, participation), 0., 0.]
        order = execution.plan(units, cash, mark, target, limits, upper)
        more[:n] &= self.inputs.status[i] == 1
        order.buy[~more] = 0.
        order.sell[~less] = 0.

        impact = None
        coefficient = spec.get("impact_coefficient", 0.)
        if coefficient:
            if i < 63:
                raise ValueError("Impact estimate requires 63 daily returns")
            active = (more | less) & (limits > 0)
            p = history[-64:, active]
            r = np.divide(p[1:], p[:-1], out=np.ones_like(p[1:]), where=p[:-1] > 0)
            vol = np.zeros_like(limits)
            vol[active] = r.std(axis=0, ddof=1)
            impact = settlement.Impact.build(vol, limits, participation, coefficient)
        if self.auction is not None:
            self.held = units.copy()
        self.fee = spec["cost_bps"]/10000
        funded = settlement.reserve_buy(order.buy, order.ceiling, cash, limits, self.fee, impact)
        maximum = np.divide(limits, order.ceiling, out=np.zeros_like(limits), where=order.ceiling > 0)
        desired = float(target[:n].sum())
        self.pending = Ticket(i, order, funded, np.minimum(order.sell, maximum), impact, prior,
                              float(held[:n].sum()), desired, desired, participation)
        return self.pending

    def execute(self, ticket, i, date, mark, previous, ended, bands, cfg, fee):
        """本次收盘才检查实际状态和限价。被拒的委托不向其他股票重分配。"""
        if (ticket is None or ticket is not self.pending or i != ticket.index+1 or fee != self.fee
                or i >= len(self.inputs.status) or ended.dtype != bool
                or any(a.shape != ticket.sell.shape for a in (mark, previous, ended, *bands))):
            raise ValueError("Unexpected daily settlement")
        status = np.r_[self.inputs.status[i], 0, 0]
        live = (status > 0) & (mark > 0) & (previous > 0) & ~ended
        change = np.divide(mark, previous, out=np.ones_like(mark), where=previous > 0)-1.
        band = price_limits(bands, date, status == 3, cfg)
        can_buy = live & (status == 1) & (change < band)
        can_sell = live & (change > -band) & (mark <= ticket.order.ceiling)
        if self.restrict is not None:
            for side, mask in (("buy", can_buy), ("sell", can_sell)):
                allowed = self.restrict(date, side, mask.copy())
                if allowed.shape != mask.shape or allowed.dtype != bool:
                    raise ValueError("Invalid auction restriction")
                mask &= allowed

        sell = np.where(can_sell, ticket.sell, 0.)
        proceeds = np.where(can_sell, mark, 0.)*sell
        buy, spend = settlement.match_buy(ticket.funded, mark, can_buy, fee)
        if self.auction is not None:
            buy, sell = self.auction.apply(i, "between", mark, buy, sell, self.held)
            spend, proceeds = buy*mark, sell*mark
        return self.finish(ticket, date, buy, sell, spend, proceeds)

    def finish(self, ticket, date, buy, sell, spend, proceeds, *, full_rate=False):
        """统一核算委托份额和现金。分时补单可按该日冲击费率的上界计费。"""
        if (ticket is None or ticket is not self.pending
                or not buy.shape == sell.shape == spend.shape == proceeds.shape == ticket.sell.shape
                or not np.isfinite([buy, sell, spend, proceeds]).all()
                or min(buy.min(), sell.min(), spend.min(), proceeds.min()) < 0.
                or ((buy > 0.) != (spend > 0.)).any() or ((sell > 0.) != (proceeds > 0.)).any()
                or ((buy > 0.) & (sell > 0.)).any() or (buy > ticket.funded.units+1.e-10).any()
                or (sell > ticket.sell+1.e-10).any() or (spend > buy*ticket.order.ceiling+1.e-10).any()
                or (proceeds > sell*ticket.order.ceiling+1.e-10).any()):
            raise ArithmeticError("Invalid funded equity settlement")
        fee = self.fee
        bought, sold = float(spend.sum()), float(proceeds.sum())
        traded = spend+proceeds
        limits = ticket.order.limits
        if (traded > limits+1e-12).any() or traded[-2:].any() or (not self.two_sided and min(bought, sold) > 0.):
            raise ArithmeticError("Inconsistent daily stock fill")
        utilization = np.divide(traded, limits, out=np.zeros_like(traded), where=limits > 0)
        impact = ticket.impact
        if impact is not None and full_rate:
            bi, si = float(spend@impact.rate_cap), float(proceeds@impact.rate_cap)
        else:
            bi, si = (0., 0.) if impact is None else (impact.charge(spend), impact.charge(proceeds))
        if bought*(1+fee)+bi > ticket.funded.reserve+1e-11 or sold*(1-fee) < si-1e-11:
            raise ArithmeticError("Insufficient funds for trading costs")
        self.log.append(dict(date=date, index=ticket.index, base=ticket.current, before=ticket.current,
                             requested=ticket.requested, target=ticket.target, bought=bought, sold=sold,
                             turnover=(bought+sold)/(2*ticket.prior), impact=bi+si,
                             max_participation=utilization.max()*ticket.participation,
                             fills=int(np.sum(traded > 1e-12))))
        self.pending = None
        self.last = ticket.index
        return Fill(buy-sell, bought, sold, ticket.funded.reserve, bi, si)
