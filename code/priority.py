"""用一次可卖额度限制基金目标，并将股票的资金预留排在基金之前。

只收信号波动率、当时已知的上一收盘、剩余额度和已结算现金。成交日的价格与成交状态
在委托确定后由 settlement 读取。两次委托共用成交额度，第二次仅补买未成交股数。
价格为复权连续单位，忽略真实最小价位、排队次序及整数手限制。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import reserve
from settlement import ReservedBuy, reserve_buy


class ExitCap(reserve.FundOrders):
    """限额约束整个基金目标，不能保证未来一定能按今天的流动性卖出。"""

    def __call__(self, signal, history, units, cash, target, limits, upper):
        w = super().__call__(signal, history, units, cash, target, limits, upper)
        nav = cash + (units*history[-1]).sum()
        cap = (limits/upper)[-2:]/nav
        if not np.isfinite(cap).all() or (cap < 0).any():
            raise ValueError("Invalid estimated exit capacity")
        requested = w[-2:].copy()
        w[-2:] = np.minimum(requested, cap)
        self.audit[-1].update(gold_target=w[-2], bond_target=w[-1], gold_exit=cap[0], bond_exit=cap[1],
                              reduced_target=float((requested-w[-2:]).sum()))
        return w


def split_buy(request, ceiling, cash, remaining, fee, impact, fund_count=2):
    """买股票先按相同价格和参与率计算需求。即使卖单未成交，合并后的买单也已足额预留。"""
    if not 0 < fund_count < len(request):
        raise ValueError("No stock or fund group")
    equity = np.arange(len(request)) < len(request)-fund_count
    first = reserve_buy(np.where(equity, request, 0.), ceiling, cash, remaining, fee, impact)
    rest = max(0., cash-first.reserve)
    funds = reserve_buy(np.where(equity, 0., request), ceiling, rest, remaining, fee, impact)
    if first.reserve+funds.reserve > cash+1e-12:
        raise ArithmeticError("Overcommitted cash")
    return ReservedBuy(first.units+funds.units, ceiling, cash, first.reserve+funds.reserve)


class Bids:
    """波动限价和买单优先级可以分别关闭。审计值采用报价前的标记价格。"""

    def __init__(self, *, priority=True, narrow=True, with_funds=True):
        self.priority = priority and with_funds
        self.narrow = narrow
        self.with_funds = with_funds
        self.log = []

    def __call__(self, request, ceiling, cash, remaining, fee, impact, *, mark, volatility, second):
        if (len(self.log) % 2 != int(second) or request.ndim != 1
                or any(v.shape != request.shape for v in (ceiling, remaining, mark, volatility))
                or not np.isfinite(mark).all() or (mark < 0).any()
                or (mark > ceiling).any() or ((request > 0) & (mark <= 0)).any()):
            raise ValueError("Invalid order sequence, limits or prior prices")
        price = ceiling
        if self.narrow:
            valid = np.isfinite(volatility) & (volatility >= 0)
            price = np.where(valid, np.minimum(ceiling, mark*(1+.5*volatility)), ceiling)
        common = reserve_buy(request, price, cash, remaining, fee, impact)
        order = split_buy(request, price, cash, remaining, fee, impact) if self.priority else common
        if ((order.units > request+1e-12).any() or (order.units*price > remaining+1e-12).any()
                or (order.ceiling > ceiling).any() or order.reserve > cash+1e-12):
            raise ArithmeticError("Excess order, reserve or participation")
        n = len(mark)-(2 if self.with_funds else 0)
        extra = (order.units[:n]-common.units[:n]) @ mark[:n]
        if extra < -1e-10 or (self.priority and (order.units[n:] > common.units[n:]+1e-10).any()):
            raise ArithmeticError("Fund order displaced stock order")
        self.log.append(dict(stock_priority_gain=float(extra), stock_order=order.units[:n] @ mark[:n],
                             fund_order=order.units[n:] @ mark[n:], buy_reserve=order.reserve,
                             lower_quotes=int(((price < ceiling) & (order.units > 0)).sum())))
        return order

    def audit(self, orders):
        if len(self.log) != 2*len(orders):
            raise ValueError("Expected two settlement phases per event")
        return pd.concat([orders.reset_index(drop=True),
                          pd.DataFrame(self.log[::2]).add_prefix("first_"),
                          pd.DataFrame(self.log[1::2]).add_prefix("second_")], axis=1)
