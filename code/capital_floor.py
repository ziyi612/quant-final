"""按账户的实际回撤空间控制委托。运行 python code/capital_floor.py。

固定用起始资金和历次可交易净值收盘高点的 85% 作下限，分红和回购利息不再投资。
这与此前提出的 15% 研究目标一致。之后每次决策重放截至当时一年中所有连续 1 至 5
日的组合损失。固定份额，按复利计算各股及基金的累计收益，共 1250 个情景。
只保留在每个情景中能承受的最大加仓比例。交易额度内卖不完的旧股计入下限，
其自身不能达标时，各情景均不得加重缺口。购入时另在卖单全落空和首日实际结算后
分别复核。若可交易净值已低于保护线，不再买入。每次仅沿被批准的原订单缩小买单。

original 是原账户，overnight 只换隔夜回购。scheduled 限制原调仓和两笔买单；
daily 在此基础上每天复核，超出空间时才向下一收盘提交股票卖单，基金只能例行调仓。
后两组也只用隔夜回购。选择规则和收益估计不变，无年份开关。观察过原研究结果。
成本按买卖报价上限预留，历史压力不覆盖未来跳空、退市、个股拒单或成交后实际仓位。
价格急跌可能跌穿保护线，长期不恢复仓位。表内同时报告实际回撤与空仓天数。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import exit_budget as inventory
import funds
import guarded
import joint
import risk_watch as watch
import rotation
from adaptive import trade_limits
from working_orders import Sales


FLOOR = .85
METHODS = ("original", "overnight", "scheduled", "daily")


def stress(changes, low, high):
    """低位是不能再减的持仓，高位是计划持仓。只计算两个端点，共用同一组历史。"""
    if (changes.shape != (252, len(low)) or low.ndim != 1 or high.shape != low.shape
            or not np.isfinite(changes).all() or not np.isfinite([low, high]).all()
            or (changes < -1.).any() or (low < 0.).any() or (high < low-1.e-12).any()):
        raise ValueError("Invalid historical stress inputs")
    weights = np.column_stack([low, high])
    growth = 1.+changes
    gross = growth.copy()
    cases = []
    for n in range(1, 6):
        if n > 1:
            gross = gross[:-1]*growth[n-1:]
        cases.append((1.-gross)@weights)
    return np.vstack(cases)


def permitted(changes, low, high, nav, peak, costs):
    """给出在全部仿射损失约束中可行的最高比例；已无空间时只允许最低库存。"""
    if (not np.isfinite([nav, peak]).all() or nav <= 0. or peak+1.e-12 < nav
            or np.shape(costs) != (2,) or not np.isfinite(costs).all() or min(costs) < 0.):
        raise ValueError("Invalid protection capital or trading cost")
    budget = max(0., 1.-FLOOR*peak/nav)
    a, b = (stress(changes, low, high)+costs).T
    ceiling = np.maximum(a, budget)
    worse = b > ceiling
    scale = 0. if budget <= 0. else (float(((ceiling-a)[worse]/(b-a)[worse]).min()) if worse.any() else 1.)
    resulting = a+scale*(b-a)
    gap = float((resulting-ceiling).max())
    if not 0. <= scale <= 1. or gap > 1.e-10 or not np.isfinite(resulting).all():
        raise ArithmeticError("Inconsistent loss allowance")
    return scale, dict(peak=peak, nav=nav, available=budget, initial=b.max(), unavoidable=a.max(),
                       accepted=resulting.max(), scale=scale, excess=gap)


def liquidation(changes, weights, capacity, rates, nav, peak):
    if (capacity.shape != weights.shape or rates.shape != weights.shape or (capacity < 0.).any()
            or (rates < 0.).any() or not np.isfinite([capacity, rates]).all()):
        raise ValueError("Invalid liquidity budget")
    movable = np.minimum(weights, capacity)
    fraction, report = permitted(changes, weights-movable, weights, nav, peak, (movable@rates, 0.))
    return (1.-fraction)*movable, report


class Monitor(Sales):
    def __init__(self, inputs, series, active):
        super().__init__(inputs)
        self.series = series
        self.active = active
        self.high = 1.

    def observe(self, i, wealth):
        super().observe(i, wealth)
        self.high = max(self.high, wealth)

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        if not self.active:
            return None
        if (i != self.last or i < self.signal+2 or self.dealer.pending is not None
                or len(history) != i+1 or abs(units@history[-1]+cash-self.wealth) > 1.e-9):
            raise ArithmeticError("Mistimed or unfinished capital check")
        ids = np.flatnonzero(units[:-2] > 0.)
        names = np.r_[ids, len(units)-2, len(units)-1]
        x = joint.trailing(history, self.series, names)
        held = units*history[-1]/self.wealth
        participation = cfg["capacity_participation"]
        amount = trade_limits(self.inputs.capacity[i, ids].astype(float)*100., spec["initial_capital"], participation)
        allowed = np.where(self.inputs.status[i, ids] > 0, amount/(upper[ids]*self.wealth), 0.)
        rates = upper[names]*(spec["cost_bps"]/10000.+spec.get("impact_coefficient", 0.)
                              *np.sqrt(participation)*x[-63:].std(axis=0, ddof=1))
        sales, detail = liquidation(x, held[names], np.r_[allowed, 0., 0.], rates, self.wealth, self.high)
        self.checks.append(dict(index=i, stage="between", **detail))
        if not (sales > 1.e-12).any():
            return None
        goal = held.copy()
        goal[names] = np.maximum(held[names]-sales, 0.)
        order = self.dealer.prepare(i, units, cash, history, spec, cfg, upper, goal)
        if (order.funded.units.any() or order.sell[-2:].any()
                or (order.sell[names]*history[-1, names]/self.wealth > sales+1.e-10).any()):
            raise ArithmeticError("Unfunded interim liquidation")
        return order


class Ledger(inventory.Ledger):
    def __init__(self, prepared, table, inputs, capital, fee, severe, method):
        super().__init__(prepared, table, inputs, capital, fee, severe, "guarded", None)
        self.monitor = Monitor(inputs, prepared[1], method == "daily") if method != "original" else None
        self.protection = method in ("scheduled", "daily")

    def __call__(self, s, history, units, cash, target, limits, upper):
        goal = super().__call__(s, history, units, cash, target, limits, upper)
        if not self.protection:
            return goal
        m = self.monitor
        x, _, idx, bound, rates, held, nav = self.pending
        minimum = np.maximum(held-limits[idx]/upper[idx]/nav, 0.)
        maximum = np.maximum(goal[idx], minimum)
        amount = np.maximum(held-minimum, maximum-held)
        charge = np.minimum(amount*upper[idx]*1.3, limits[idx]/nav)@rates
        z, detail = permitted(x, minimum, maximum, nav, max(m.high, nav), (charge, charge))
        m.checks.append(dict(index=s.index, stage="scheduled", **detail))
        goal[idx] = np.minimum(goal[idx], minimum+z*(maximum-minimum))
        risk = (joint.risk(x@np.maximum(goal[idx], minimum))-bound).max()
        if risk > 1.e-10 or (goal < 0.).any():
            raise ArithmeticError("Capital floor violated prior constraint")
        self.rows[-1].update(stock_target=goal[:-2].sum(), gold=goal[-2], bond=goal[-1], risk_excess=risk)
        m.set_goal(s.index, units, cash, history[-1], goal)
        return goal

    def resize(self, order, mark, first, pending, units=None, cash=None):
        x, _, idx, _, rates, held, nav = pending
        if not first:
            nav = units@mark+cash
            held = units[idx]*mark[idx]/nav
        demand = order.units[idx]*mark[idx]/nav
        cost = (order.units[idx]*order.ceiling[idx])@rates/nav
        z, detail = permitted(x, held, held+demand, nav, max(self.monitor.high, nav), (0., cost))
        self.monitor.checks.append(dict(index=self.monitor.signal+int(not first),
                                        stage="first" if first else "second", **detail))
        return guarded.reduce_order(order, z)

    def reserve(self, *args, **kwargs):
        order = super().reserve(*args, **kwargs)
        if self.protection and not kwargs["second"]:
            return self.resize(order, kwargs["mark"], True, self.pending)
        return order

    def after_close(self, units, mark, cash, order, fee):
        prior = self.pending
        result = super().after_close(units, mark, cash, order, fee)
        if self.protection:
            return self.resize(result, mark, False, prior, units, cash)
        return result


def evaluate(pool, table, group, state, job, inputs, plans, method):
    if method not in METHODS:
        raise ValueError("Unknown capital protection")
    label, start, end, capital, fee, severe = job
    ledger = Ledger(pool, table, inputs, capital, fee, severe, method)
    rates = plans[int(method != "original")] if plans else None
    d, t = rotation.account(pool, group, state, start, end, capital, fee, severe, rates,
                            model="net", joint=ledger, buy_policy=ledger.reserve, between=ledger.monitor)
    b = pool[0][0]
    ledger.measure(b.marks, d, t)
    watch_data = watch.inspect(pool, inputs, ledger, d, t, capital, severe)
    if (d.cash.min() < -1.e-10 or (t.risk_excess > 1.e-10).any() or d.index[-1].year > 2025
            or (t.max_participation > (.025 if severe else .05)+1.e-10).any()):
        raise ArithmeticError("Invalid capital ledger")
    checks, sales = pd.DataFrame(), pd.DataFrame()
    if ledger.protection:
        m = ledger.monitor
        checks = pd.DataFrame(m.checks)
        checks["date"] = b.dates[checks["index"]]
        for stage in ("scheduled", "first", "second"):
            expected = t.date if stage == "second" else t.signal_date
            actual = checks.loc[checks.stage.eq(stage), "date"]
            if not actual.reset_index(drop=True).equals(expected):
                raise ArithmeticError("Misaligned capital approval date")
        sales = m.audit(b.dates, t, severe)
        if len(sales) and (not sales["index"].isin(checks.loc[checks.stage.eq("between"), "index"]).all()
                           or sales.bought.any() or method != "daily"):
            raise ArithmeticError("Unapproved sale")
    investable = d.cash+d.stock+d.gold+d.bond
    high = investable.cummax().clip(lower=1.)
    dd = investable/high-1.
    empty = (d.stock+d.gold+d.bond) < 1.e-8
    stats = dict(**inventory.study.ledger.describe(d, capital), regular=len(t), extra=len(sales),
                 over_limit_days=int((investable < FLOOR*high-1.e-10).sum()), lowest=dd.min(),
                 empty=int(empty.sum()), longest_empty=int(empty.groupby((~empty).cumsum()).sum().max()),
                 small_fraction=watch_data.small_value.sum()/max(d.stock.sum(), 1.e-12))
    return stats, d.assign(trading_drawdown=dd, empty=empty), checks, sales, inventory.legs(b, ledger, d)


def compare(book, series, plans, job):
    panel, table, group, inputs, profiles = book
    label, start, _, capital, fee, severe = job
    state = inventory.study.consensus(panel, profiles, start)
    pool = funds.append(panel, series)
    accounts, paths, approvals, orders, shifts, pairs = [], [], [], [], [], []
    for method in METHODS:
        key = dict(sample=label, capital=capital, cost_bps=fee, severe=severe, rule=method)
        stats, d, checks, sales, legs = evaluate(pool, table, group, state, job, inputs, plans, method)
        if method == "original":
            ref, attribution = d, legs
        else:
            if method == "overnight":
                pd.testing.assert_frame_equal(ref.drop(columns="interest"), d.drop(columns="interest"), check_exact=True)
            pairs.append(dict(**key, **inventory.study.base.compare(ref, d, capital)))
            shifts.append(inventory.effects(attribution, legs).assign(**key))
        if len(sales):
            orders.append(sales.assign(**key))
        if len(checks):
            approvals.append(checks.assign(**key))
        accounts.append(dict(**key, **stats))
        paths.append(d.reset_index().assign(**key))
    out = dict(accounts=pd.DataFrame(accounts), daily=pd.concat(paths), checks=pd.concat(approvals),
               effects=pd.concat(shifts), comparisons=pd.DataFrame(pairs))
    if orders:
        out["sales"] = pd.concat(orders)
    return out


def finish(parts, output):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    ids = ["sample", "capital", "cost_bps", "severe", "rule"]
    wanted = [(j[0], *j[3:], rule) for sample in ("crisis", "archive", "regular", "jitter")
              for j in watch.cases(sample) for rule in METHODS]
    c = tables["checks"]
    if (sorted(tables["accounts"][ids].itertuples(index=False, name=None)) != sorted(wanted)
            or c.duplicated(ids+["date", "stage"]).any() or c.excess.gt(1.e-10).any()
            or not c.scale.between(0., 1.).all() or tables["daily"].duplicated(ids+["date"]).any()
            or (c.peak < c.nav-1.e-10).any() or not (c.nav > 0.).all()
            or (c.accepted > np.maximum(c.unavoidable, c.available)+1.e-10).any()):
        raise ArithmeticError("Incomplete comparison or breached conditional loss allowance")
    inventory.study.base.save(tables, output)
    print(tables["accounts"].to_string(index=False))
    return tables


def run(data, output):
    parts = []
    for book, series, plans, job, _ in watch.books(data):
        parts.append(compare(book, series, plans, job))
        print(*job, flush=True)
    return finish(parts, output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_capital_floor")
    args = parser.parse_args()
    run(args.data, args.output)
