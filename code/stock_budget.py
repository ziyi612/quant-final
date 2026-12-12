"""成交额度、旧仓与净调仓。权重及成交额度都按信号日账户净值归一化。"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from capacity import distribute
from research import inverse_volatility_weights


def rebudget(target, limits, volatility, small, pullback, cap):
    """成交额度相对原目标的覆盖率越高，权重越看重小市值，否则更看重近期相对落后。

    两种属性仅在入选股票间排位，缺市值的外部检验统一用常数，所有股票同秩。
    仍在原单股上限内按逆波动率分配，不改变目标总额。
    """
    n = len(target)
    if (not n or not 0 < cap <= 1 or not (target > 0).all() or (limits < 0).any()
            or (volatility <= 0).any() or target.sum() > 1+1e-10 or (target > cap+1e-10).any()
            or any(x.shape != (n,) or not np.isfinite(x).all()
                   for x in (target, limits, volatility, small, pullback))):
        raise ValueError("Invalid selected exposures")
    known = np.minimum(1., limits/target).mean()
    a, b = [(rankdata(x)-.5)/n for x in (small, pullback)]
    relative = .5 + known*a + (1-known)*b
    if n*cap <= 1:
        # 原规则在股票不足时每股均已取相同上限比例，不强求满仓。
        return target.copy(), known
    return target.sum()*inverse_volatility_weights(volatility/relative, cap), known


def plan(held, target, movable, cap, direction):
    """月末先扣去受额度约束的旧仓。月中只向目标净买或净卖，不做反向换股。

    direction 取 0 表示月末，取正负 1 对应月中上调或下调。若建议方向与实际缺口相反则不发单。
    实际成交还受停牌、价格变动、买单资金预留和持仓漂移影响。这里的可动额度已除以委托上界。
    """
    if (direction not in (0, 1, -1) or held.ndim != 1 or not 0 < cap <= 1
            or any(x.shape != held.shape or not np.isfinite(x).all() or (x < 0).any()
                   for x in (held, target, movable))
            or max(held.sum(), target.sum()) > 1+1e-9 or (target > cap+1e-10).any()):
        raise ValueError("Invalid holdings, target, limits or decision")
    floor = np.maximum(0., held-movable)
    goal = target.sum()
    gap = goal-held.sum()
    if direction == 0:
        retained = np.minimum(target, held)
        room = max(0., goal-np.maximum(retained, floor).sum())
        buy = target-retained
        out = retained+buy*min(1., room/buy.sum()) if buy.any() else retained
    elif direction < 0 and gap < 0:
        out = held.copy()
        names = held > 0
        out[names] = distribute(held[names], floor[names], held[names], goal)
    elif direction > 0 and gap > 0:
        out = held.copy()
        demand = target-held
        names = (demand > 0) & (movable > 0)
        if names.any():
            out[names] += distribute(demand[names], np.zeros(names.sum()),
                                     np.minimum(movable[names], demand[names]), gap)
    else:
        out = held.copy()
    projected = np.clip(out, floor, held+movable)
    if ((out < 0).any() or out.sum() > 1+1e-9 or (out > np.maximum(held, cap)+1e-10).any()
            or (not direction and projected.sum() > max(goal, np.maximum(np.minimum(target, held), floor).sum())+1e-9)
            or (direction and ((out-held)*direction < -1e-10).any())
            or (direction and abs(out.sum()-held.sum()) > abs(gap)+1e-9)):
        raise ArithmeticError("Outside inventory or target constraints")
    return out


class Budget:
    def __init__(self, schedule, cap, *, use_weights, use_plan):
        self.schedule = schedule
        self.cap = cap
        self.use_weights = use_weights
        self.use_plan = use_plan
        self.log = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        if len(history) != signal.index+1 or len(history) < 6:
            raise ValueError("Wrong information cutoff")
        value = units*history[-1]
        nav = cash + value.sum()
        held = value/nav
        movable = limits/(nav*upper)
        action = self.schedule[signal.index]
        ids = np.flatnonzero(target > 0)
        new = target.copy()
        coverage = 0.
        if ids.size:
            size = signal.raw[ids, 1]
            relative = -np.log(history[-1, ids]/history[-6, ids])
            alt, coverage = rebudget(target[ids], limits[ids]/nav, signal.volatility[ids],
                                     size, relative, self.cap)
            if self.use_weights:
                new[ids] = alt
        if abs(new.sum()-target.sum()) > 1e-10:
            raise ArithmeticError("Reweighting changed total stock target")
        orders = plan(held, new, movable, self.cap, action) if self.use_plan else new
        floor = np.maximum(0., held-movable)
        possible = np.clip(orders, floor, held+movable)
        self.log.append(dict(signal_date=signal.date, held=held.sum(), desired=target.sum(), action=action,
                             coverage=coverage, floor=floor.sum(), projected=possible.sum(),
                             before_orders=np.clip(new, floor, held+movable).sum(),
                             buy_request=np.maximum(0., orders-held).sum(),
                             sell_request=np.maximum(0., held-orders).sum()))
        return orders

    @staticmethod
    def after_close(units, mark, cash, order, fee):
        return order
