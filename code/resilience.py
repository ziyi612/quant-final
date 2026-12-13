"""按可得信息把选股、全账户风险和资金可成交量拆开。

股票排序在定期信号日更新。组合风险在每个交易日收盘更新，仅用当时的
合格名单和过去行情。风险订单只减仓或只加仓，不在同一个收盘竞价中换股。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata

import execution
import settlement
from adaptive import centered_rank, trade_limits
from market_data import price_limits


def composite(x):
    """按三个独立观测维度分别排秩。并列值取均秩，缺失保持中性。"""
    if x.ndim != 2 or x.shape[1] != 3 or np.isinf(x).any():
        raise ValueError("Expected three input signals")
    n = np.maximum(1, np.isfinite(x).sum(axis=0))
    r = rankdata(x, axis=0, nan_policy="omit")
    ranks = np.nan_to_num((r-(n+1)/2)*np.sqrt(12.)/n)
    return centered_rank(ranks.sum(axis=1))


def rescore(panel, features, *, profit=True):
    """叠加一个因子预算。保留原始分数供对照账户复用。"""
    b, main, mid, old, px = panel
    fs = {}
    for s in main+mid:
        x = features[s.index]
        if x.shape != (s.eligible.sum(), 3):
            raise ValueError("Unaligned inputs")
        if not profit:
            x = x.copy()
            x[:, 2] = np.nan
        z = np.zeros(len(b.codes))
        z[s.eligible] = composite(x)/4
        f = old[s.index]
        fs[s.index] = replace(f, scores={k: v+z for k, v in f.scores.items()})
    return b, main, mid, fs, px


def basket(prices):
    """对一个固定成员的股票篮子，计算每天截至该日的风险和恢复指标。"""
    if prices.ndim != 2 or len(prices) < 22 or not prices.shape[1]:
        raise ValueError("Expected at least 22 closes")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Missing basket history")
    logs = np.log(prices)
    daily = np.diff(logs, axis=0).mean(axis=1)
    returns = sliding_window_view(daily, 21)
    v = returns.std(axis=1)
    mad = np.median(abs(returns-np.median(returns, axis=1, keepdims=True)), axis=1)
    bp = np.sqrt((np.pi/2)*np.mean(abs(returns[:, 1:]*returns[:, :-1]), axis=1))
    robust = np.median(np.vstack((v, 1.4826*mad, bp)), axis=0)
    level = logs.mean(axis=1)
    dd = level[21:]-sliding_window_view(level[11:], 11).max(axis=1)
    breadth = (prices[21:] > prices[16:-5]).mean(axis=1)
    return pd.DataFrame(dict(vol=robust, fast=returns[:, -5:].std(axis=1), slow=v, breadth=breadth,
                             drawdown=dd, daily=returns[:, -1]))


def corridor(market, small):
    """波动上限有优先权。普跌后的回补要求两组当天均已上涨。"""
    if not market.index.equals(small.index) or not market.index.is_monotonic_increasing:
        raise ValueError("Mismatched risk histories")
    risk = np.maximum(market.vol, small.vol)
    cap = np.clip(.02/np.maximum(risk, .00001), .5, 1.)
    improved = (small.fast < small.slow) & (market.breadth > .5)
    cap = np.where(improved, np.sqrt(cap), cap)
    recent = (market.drawdown < -.1).rolling(5, min_periods=1).max().astype(bool)
    recovery = (market.daily > 0) & (small.daily > 0) & recent
    floor = .75*recovery.rolling(5, min_periods=1).max()
    return pd.DataFrame(dict(risk=risk, improving=improved, ceiling=cap, floor=floor), index=market.index)


def risk_path(b, main):
    """月度名单在下一次定期观察前固定，不得以次月仍在交易的股票回填本月。"""
    starts = [s.index for s in main]+[len(b.dates)]
    if not main or starts[0] < 21 or min(np.diff(starts)) <= 0:
        raise ValueError("Invalid risk refresh dates")
    histories = [[], []]
    for s, stop in zip(main, starts[1:], strict=True):
        ids = np.flatnonzero(s.eligible)
        if len(ids) < 5 or s.date != b.dates[s.index] or not np.isfinite(s.raw[ids, 1]).all():
            raise ValueError("Insufficient portfolio universe")
        small = ids[np.argsort(-s.raw[ids, 1], kind="stable")[:len(ids)//5]]
        for frames, members in zip(histories, (ids, small), strict=True):
            x = basket(b.marks[s.index-21:stop, members])
            x.index = range(s.index, stop)
            frames.append(x)
    result = corridor(*(pd.concat(x) for x in histories))
    if (not np.isfinite(result.to_numpy(float)).all() or
            not result.index.equals(pd.RangeIndex(starts[0], len(b.dates)))):
        raise ValueError("Broken risk calendar")
    return result


def resize(held, desired, weights, tradable, cap):
    """减仓等比例，补仓只用原来入选的股票。价格漂移造成的超限股不可再加仓。"""
    if (not 0 <= desired <= 1+1e-10 or not 0 < cap <= 1 or not np.isfinite(held).all()
            or (held < 0).any() or held.sum() > 1+1e-10 or weights.sum() <= 0 or (weights < 0).any()
            or not np.isfinite(weights).all() or held.shape != weights.shape or tradable.shape != held.shape):
        raise ValueError("Invalid risk resizing inputs")
    now = held.sum()
    if desired < now:
        return held*(desired/now)
    want = weights*(desired/weights.sum())
    demand = np.maximum(0., np.minimum(want, cap)-held)*tradable
    return held+min(1., (desired-now)/max(1e-8, demand.sum()))*demand


@dataclass(frozen=True)
class Ticket:
    index: int
    order: execution.Orders
    funded: settlement.ReservedBuy
    sell: np.ndarray
    impact: settlement.Impact | None
    prior: float
    current: float
    requested: float
    target: float
    participation: float


@dataclass(frozen=True)
class Fill:
    change: np.ndarray
    bought: float
    sold: float
    reserved: float
    buy_impact: float
    sell_impact: float


class Controller:
    """每次从空账户启动，不从其他账户借仓位或资金。"""

    def __init__(self, inputs, risk, cap):
        self.inputs = inputs
        self.ceiling, self.floor = risk.ceiling.to_dict(), risk.floor.to_dict()
        self.cap = cap
        self.names = None
        self.prior = None
        self.pending = None
        self.log = []
        self.regular = []

    def aim(self, i):
        return min(max(self.base, self.floor[i]), self.ceiling[i])

    def rebalance(self, signal, target):
        i = signal.index
        self.base = float(target.sum())
        if self.base <= 0 or self.base > 1+1e-10 or (target < 0).any() or target.max() > self.cap+1e-10:
            raise ValueError("Invalid stock budget")
        self.names = target.copy()
        self.prior = i
        requested = self.aim(i)
        sized = target*min(requested/self.base, self.cap/target.max())
        self.regular.append(dict(signal_date=signal.date, base=self.base, requested=requested,
                                 ceiling=self.ceiling[i], floor=self.floor[i], max_weight=sized.max()))
        return sized

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        """限定接口只接收到信号日收盘。现金预留和成交上限也在此时确定。"""
        if self.prior is None or len(history) != i+1 or i < 63 or i < self.prior:
            raise ValueError("Missing or misdated account state")
        mark = history[-1]
        value = units*mark
        prior = float(value.sum()+cash)
        held = value/prior
        now, desired = float(held.sum()), self.aim(i)
        if i-self.prior < 2 or abs(now-desired) < .15:
            return None
        target = resize(held, desired, self.names, self.inputs.status[i] == 1, self.cap)
        participation = cfg["capacity_participation"]
        adv = self.inputs.capacity[i].astype(float)*100  # 十万元转为千元
        limits = trade_limits(adv, spec["initial_capital"], participation)
        order = execution.plan(units, cash, mark, target, limits, upper)
        impact = None
        if spec.get("impact_coefficient", 0.):
            p = history[-64:]
            r = np.divide(p[1:], p[:-1], out=np.ones_like(p[1:]), where=p[:-1] > 0)
            impact = settlement.Impact.build(r.std(axis=0, ddof=1), limits, participation,
                                             spec["impact_coefficient"])
        funded = settlement.reserve_buy(order.buy, order.ceiling, cash, limits, spec["cost_bps"]/10000, impact)
        maximum = np.divide(limits, order.ceiling, out=np.zeros_like(limits), where=order.ceiling > 0)
        self.prior = i
        self.pending = Ticket(i, order, funded, np.minimum(order.sell, maximum), impact, prior, now,
                              desired, float(target.sum()), participation)
        return self.pending

    def execute(self, ticket, i, date, mark, previous, ended, bands, cfg, fee):
        """只在下一次收盘撮合。涨跌停、停牌和风险警示以实际成交日为准。"""
        if ticket is None or ticket is not self.pending or i != ticket.index+1 or self.prior != ticket.index:
            raise ValueError("Wrong session, account, or duplicate order")
        status = self.inputs.status[i]
        live = (status > 0) & (mark > 0) & (previous > 0) & ~ended
        change = np.divide(mark, previous, out=np.ones_like(mark), where=previous > 0)-1
        band = price_limits(bands, date, status == 3, cfg)
        can_buy = live & (status == 1) & (change < band)
        can_sell = live & (change > -band) & (mark <= ticket.order.ceiling)
        sell = np.where(can_sell, ticket.sell, 0.)
        proceeds = sell*mark
        buy, spend = settlement.match_buy(ticket.funded, mark, can_buy, fee)
        bought, sold = float(spend.sum()), float(proceeds.sum())
        traded = spend+proceeds
        limits = ticket.order.limits
        if (traded > limits+1e-12).any() or min(bought, sold) > 1e-10:
            raise ArithmeticError("Unscheduled order exceeded capacity or traded both sides")
        utilization = np.divide(traded, limits, out=np.zeros_like(traded), where=limits > 0)
        impact = ticket.impact
        bi, si = (0., 0.) if impact is None else (impact.charge(spend), impact.charge(proceeds))
        self.log.append(dict(date=date, index=ticket.index, base=self.base, before=ticket.current,
                             requested=ticket.requested, target=ticket.target, bought=bought, sold=sold,
                             turnover=(bought+sold)/(2*ticket.prior), impact=bi+si,
                             max_participation=utilization.max()*ticket.participation,
                             fills=int(np.sum(traded > 1e-12))))
        self.pending = None
        return Fill(buy-sell, bought, sold, ticket.funded.reserve, bi, si)
