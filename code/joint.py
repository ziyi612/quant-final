"""合并股票组合优化与闲置资金配置，给股票和防御基金合计使用一个历史风险上限。

先扣留按当时成交额估计卖不掉的持仓。再按可用仓位提出股票及两只基金的目标。
若整体风险过高，就按相同比例收缩可变动的部分。没有给黄金设定预期收益。
历史风险取过去 63 和 252 个交易日的日标准差、最差 ceil(5% T) 天平均损失。
每一项的限额取原逆波动率可行目标和卖不掉的仓位两者中较高的风险。
这个限额只约束委托目标。补单完成后再用实际持仓和原有价格历史独立复核。
"""
from __future__ import annotations

from copy import copy

import numpy as np

import net_portfolio as net
import rotation
import unified


def risk(path):
    if path.shape != (252,) or not np.isfinite(path).all():
        raise ValueError("Expected one year of known returns")
    result = []
    for length in (63, 252):
        x = path[-length:]
        k = int(np.ceil(length*.05))
        result.extend([x.std(), -np.partition(x, k-1)[:k].mean()])
    return np.asarray(result)


def scale(locked, proposal, reference):
    limits = np.maximum(risk(locked), risk(reference))
    if (risk(proposal) <= limits+1e-12).all():
        return 1., limits
    lo, hi = 0., 1.
    # 两种风险都是持仓的凸函数。每条约束在线段上可接受的部分都从 0 开始。
    for _ in range(36):
        k = (lo+hi)*.5
        if (risk(locked+k*(proposal-locked)) <= limits+1e-12).all():
            lo = k
        else:
            hi = k
    return lo, limits


def trailing(history, series, idx):
    i = len(history)-1
    if i < 252 or len(idx) < 2 or not np.array_equal(idx[-2:], np.arange(history.shape[1]-2, history.shape[1])):
        raise ValueError("Misaligned risk history")
    marks = history[-253:, idx]
    r = np.divide(marks[1:], marks[:-1], out=np.ones_like(marks[1:]),
                  where=(marks[1:] > 0) & (marks[:-1] > 0))-1
    # 股票使用日线复权估值，基金计入该日的现金权益。
    r[:, -2:] = series.returns[i-251:i+1]
    return r


class Budget(rotation.FundBudget):
    def __init__(self, series, forecasts, table, capital, fee, enabled):
        super().__init__(series, enabled)
        self.equity = net.Policy(forecasts, table, unified.count(capital), fee/10000)
        self.units, self.tickets, self.closed = [], {}, {}

    def select(self, score, eligible, held, n, group):
        return net.select(score, eligible, held, n, group, self.equity.fee)

    def append(self, units):
        slot = len(self.units)
        if slot in self.tickets:
            self.closed[slot] = units[self.tickets[slot][1]].copy()
        self.units.append(units[-2:].copy())

    def __call__(self, s, history, units, cash, target, limits, upper):
        equity = self.equity(s, history, units, cash, target, limits, upper)
        combined = super().__call__(s, history, units, cash, equity, limits, upper)
        weights = units*history[-1]
        nav = weights.sum()+cash
        blocked = np.maximum((weights-limits/upper)/nav, 0.)
        # 卖不掉的旧基金也占用预算，不会因禁用某个品种而瞬间消失。
        old = blocked[-2:]
        extra = np.maximum(combined[-2:]-old, 0.)
        room = max(0., self.rows[-1]["room"]-old.sum())
        if extra.sum() > room:
            combined[-2:] = np.minimum(combined[-2:], old+extra*(room/extra.sum()))
        ref = self.equity.reference
        present = (units > 0) | (combined > 0) | (ref > 0)
        present[-2:] = True
        idx = np.flatnonzero(present)
        x = trailing(history, self.series, idx)
        fixed = blocked[idx]
        nominal = np.maximum(combined[idx], fixed)
        if nominal.sum() > 1+1e-9:
            raise ArithmeticError("Target double-counted stranded positions")
        fraction, bound = scale(x@fixed, x@nominal, x@np.maximum(ref[idx], fixed))
        goal = fixed+fraction*(nominal-fixed)
        # 卖单可以请求卖出超出额度的部分，撮合只执行限额以内的份额。
        result = np.zeros_like(target)
        result[idx] = np.minimum(goal, combined[idx])
        proxy = risk(x@np.maximum(result[idx], fixed))
        residual = float((proxy-bound).max())
        if (result < 0).any() or result.sum() > 1+1e-9 or residual > 1e-10:
            raise ArithmeticError("Portfolio budget exceeded")
        self.rows[-1].update(scale=fraction, risk_excess=residual, stock_target=result[:-2].sum(),
                             gold=result[-2], bond=result[-1], locked=blocked.sum(),
                             optimum_gap=self.equity.audit[-1]["optimum_gap"])
        slot = len(self.units)+1
        self.tickets[slot] = s.index, idx, bound
        return result

    def after_trading(self, daily, orders, final):
        if len(self.tickets) != len(orders) or len(self.units) != len(daily):
            raise ArithmeticError("Incomplete orders")
        if len(daily) in self.tickets:
            self.closed[len(daily)] = final[0][self.tickets[len(daily)][1]].copy()

    def measure(self, marks, daily, orders):
        """结算完成后才读取实际持仓与成交日价格，不向策略反馈。"""
        drift = []
        for slot, (i, idx, bound) in self.tickets.items():
            if daily.index[slot-1] != self.series.dates[i+2]:
                raise ArithmeticError("Invalid completion date")
            nav = daily.nav.iat[slot-1]-daily.receivable.iat[slot-1]-daily.uninvested_income.iat[slot-1]
            held = self.closed[slot]*marks[i+2, idx]/nav
            if abs(held.sum()+daily.cash.iat[slot-1]/nav-1) > 1e-9:
                raise ArithmeticError("Misaligned realized holdings")
            x = trailing(marks[:i+1], self.series, idx)
            drift.append(float((risk(x@held)-bound).max()))
        orders["post_trade_excess"] = drift
        orders["drift_above_one_bp"] = orders.post_trade_excess > .0001


def account(prepared, table, groups, state, start, end, capital, fee, severe, rates, *, enabled=True):
    (b, _, _, fs, _), series = prepared
    controller = Budget(series, fs, table, capital, fee, enabled)
    path, orders = rotation.account(prepared, groups, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=controller)
    controller.measure(b.marks, path, orders)
    return path, orders


def delayed(panel):
    """压力测试仅阻止第一笔买单，余单在第二个交易日按原额度结算。"""
    b = copy(panel[0])
    b.restrict_auction = lambda day, side, possible: np.zeros_like(possible) if side == "buy" else possible
    return (b, *panel[1:])
