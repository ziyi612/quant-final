"""跨日退出。在原两次撮合之外继续执行尚未完成的股票卖单。

原目标在信号日已知。按当日价格换为份额，后续不能因为价格变化追加股数。
以一基点组合净值作为再次发单的最小可卖总额，避免整手取整的小尾差造成
长时间反复下单。只有卖单，所有临时委托次一交易日收盘撮合。新信号覆盖旧指令，
下一轮换仓期间不能插单。任何多余现金留在本账户，使用逆回购时只作隔夜处理。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from adaptive import trade_limits
import daily_order


class Sales:
    two_sided = False

    def __init__(self, inputs, restrict=None, auction=None):
        self.dealer = daily_order.Dealer(inputs, restrict, auction, two_sided=self.two_sided)
        self.inputs = inputs
        self.log = self.dealer.log
        self.signal = self.last = -1
        self.goal = None
        self.checks = []

    def start(self, schedule):
        self.calendar = {s.index for s in schedule}
        if not self.calendar or len(self.calendar) != len(schedule):
            raise ValueError("Missing or duplicate rebalancing date")

    def observe(self, i, wealth):
        if (not np.isfinite(wealth) or wealth <= 0. or i < 0
                or (self.last >= 0 and i != self.last+1)):
            raise ValueError("Invalid or missing closing observation")
        self.last = i
        self.wealth = wealth

    def set_goal(self, i, units, cash, mark, target):
        if (i != self.last or i not in self.calendar or i <= self.signal or self.dealer.pending is not None
                or not units.shape == mark.shape == target.shape or units.ndim != 1
                or not np.isfinite([units, mark, target]).all() or not np.isfinite(cash) or cash < -1.e-12
                or (target < 0.).any() or target.sum() > 1.+1.e-9 or (units < 0.).any()
                or ((mark <= 0.) & ((units > 0.) | (target > 0.))).any()
                or abs(units@mark+cash-self.wealth) > 1.e-9):
            raise ArithmeticError("Out-of-order sale instructions")
        self.signal = i
        desired = np.divide(self.wealth*target, mark, out=np.zeros_like(target), where=mark > 0.)
        self.wanted = np.where(units < desired, desired, 0.)
        self.wanted[-2:] = 0.
        self.goal = np.where(units > desired, desired, np.inf)
        self.goal[-2:] = np.inf

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        if (self.goal is None or i != self.last or i < self.signal+2 or len(history) != i+1
                or self.dealer.pending is not None or abs(history[-1]@units+cash-self.wealth) > 1.e-9):
            raise ArithmeticError("Missing prior close or unfinished order")
        held = units*history[-1]/self.wealth
        need = np.maximum(units-self.goal, 0.)*history[-1]/self.wealth
        limit = trade_limits(100.*self.inputs.capacity[i], spec["initial_capital"], cfg["capacity_participation"])
        liquid = np.where(self.inputs.status[i] > 0, limit/(upper[:-2]*self.wealth), 0.)
        possible = np.minimum(need[:-2], liquid).sum()
        self.checks.append(dict(index=i, signal=self.signal, equity=held[:-2].sum(),
                                pending=need.sum(), tradable=possible))
        if possible < .0001:
            return None
        target = np.maximum(held-need, 0.)
        return self.dealer.prepare(i, units, cash, history, spec, cfg, upper, target)

    def execute(self, *args):
        fill = self.dealer.execute(*args)
        if fill.bought or (fill.change > 0).any():
            raise ArithmeticError("Exit instruction cannot purchase stock")
        return fill

    def audit(self, days, orders, severe):
        if self.dealer.pending is not None:
            raise ArithmeticError("Open instructions at end of sample")
        extra = pd.DataFrame(self.log)
        if len(extra):
            extra["signal_date"] = days[extra["index"]]
            if (not np.array_equal(extra.date, days[extra["index"]+1]) or not extra.date.is_unique
                    or extra.date.isin(set(orders.date) | set(orders.completion)).any()
                    or (extra.max_participation > (.025 if severe else .05)+1e-10).any()
                    or (not self.two_sided and extra.bought.ne(0.).any())):
                raise ArithmeticError("Invalid exit order history")
        return extra
