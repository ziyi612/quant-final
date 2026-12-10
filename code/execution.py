"""三种成交模型中的两种。原来的收盘目标金额模型保留在 research.rebalance。

signal_units 锁定信号日的股数，收盘撮合时再按资金和成交额度同比例缩量，用于分离定量偏差。
staged 在前一收盘锁定目标份额，次日开盘卖出，看到卖出回款后才报收盘买单。
预留每笔买单在价格上界的全部现金和费用。收盘只决定是否成交及实际结算金额。

份额以连续复权单位计，可分割。开盘相对价和涨跌幅过滤是日线代理，
没有逐笔订单簿、排队成交或真实冲击成本信息。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Orders:
    buy: np.ndarray
    sell: np.ndarray
    ceiling: np.ndarray
    limits: np.ndarray


@dataclass(frozen=True)
class Funded:
    buy: np.ndarray
    sold: np.ndarray
    proceeds: np.ndarray
    reserve: float
    cash: float
    ceiling: np.ndarray


@dataclass(frozen=True)
class Fill:
    units: np.ndarray
    cash: float
    buys: np.ndarray
    sells: np.ndarray
    fee: float
    open_pnl: float = 0.
    reserve: float = 0.
    available: float = 0.
    cancelled: int = 0


def plan(units, cash, prior, target, limits, upper):
    """所有参数在信号日收盘可用。先把目标金额变为份额，再固定买卖方向。"""
    if (not all(np.isfinite(a).all() for a in (units, prior, target, limits, upper))
            or not np.isfinite(cash) or cash < -1e-12 or (units < 0).any() or (prior < 0).any()
            or (target < 0).any() or target.sum() > 1+1e-10 or (limits < 0).any()
            or (upper < 1).any() or ((prior <= 0) & ((target > 0) | (units > 0))).any()):
        raise ValueError("Invalid order inputs")
    nav = cash + units @ prior
    goal = np.divide(nav * target, prior, out=np.zeros_like(units), where=prior > 0)
    return Orders(np.maximum(goal-units, 0.), np.maximum(units-goal, 0.), prior*upper, limits)


def fund_at_open(orders, opening, can_sell, cash, fee):
    """按前一晚的卖单开盘成交。回款未知时不垫资，未成交卖单不产生可用资金。"""
    limit_units = np.divide(orders.limits, orders.ceiling, out=np.zeros_like(orders.buy),
                            where=orders.ceiling > 0)
    valid = can_sell & np.isfinite(opening) & (opening > 0) & (opening <= orders.ceiling)
    sold = np.where(valid, np.minimum(orders.sell, limit_units), 0.)
    proceeds = sold * np.where(valid, opening, 0.)
    available = float(cash + proceeds.sum() * (1-fee))
    requests = np.minimum(orders.buy, limit_units)
    quote = (requests @ orders.ceiling) * (1+fee)
    scale = min(1., available/quote) if quote > 0 else 0.
    buy = requests * scale
    reserve = float((buy @ orders.ceiling) * (1+fee))
    if reserve > available + 1e-12 or available < -1e-12:
        raise ArithmeticError("Underfunded order")
    return Funded(buy, sold, proceeds, reserve, available, orders.ceiling)


def settle_at_close(funded, units, marks, can_buy, fee):
    """不按收盘价重算买单数量。被拒订单留作现金，也不在同场分配给其他股票。"""
    valid = can_buy & (marks > 0) & (marks <= funded.ceiling)
    accepted = np.where(valid, funded.buy, 0.)
    buys = accepted * marks
    paid = float(buys.sum() * (1+fee))
    if paid > funded.reserve + 1e-12:
        raise ArithmeticError("Closing price breached the reserved amount")
    holdings = units - funded.sold + accepted
    return Fill(holdings, max(0., funded.cash-paid), buys, funded.proceeds,
                float((buys.sum()+funded.proceeds.sum())*fee),
                float(funded.proceeds.sum() - funded.sold @ marks),
                funded.reserve, funded.cash, int(((funded.buy > 0) & ~valid).sum()))


def clear_at_close(orders, units, cash, marks, can_buy, can_sell, fee):
    """用于和原模型比较。收盘撮合时的资金缩量依赖清算价，不是真正的事前资金预留。"""
    valid = marks > 0
    max_fill = np.divide(orders.limits, marks, out=np.zeros_like(marks), where=valid)
    sold = np.where(valid & can_sell, np.minimum(orders.sell, max_fill), 0.)
    sells = sold * marks
    available = cash + sells.sum() * (1-fee)
    request = np.where(valid & can_buy, np.minimum(orders.buy, max_fill), 0.)
    needed = (request @ marks) * (1+fee)
    bought = request * (min(1., available/needed) if needed > 0 else 0.)
    buys = bought * marks
    return Fill(units-sold+bought, max(0., float(available - buys.sum()*(1+fee))),
                buys, sells, float((sells.sum()+buys.sum())*fee))
