"""逐日复核实际仓位，并用相同的行情重新标定调仓日的参照风险。

运行 python code/risk_response.py。默认沿用 Guarded 的选股、仓位、调仓和费用。
加 --selection 单独复验 matched 中已定义的 no_relative_limit 分支。只使用新的月度
斜率校准与分层换股，保留原股票预算，交叉比较以下五种执行方式。结果目录为
results_selection_response，selection 表示只换股，其他组加上相应执行方式后缀。
该分支在查看过原研究结果后才扩展复验。不能用该样本证明它有独立预测能力。
original 使用原现金计划，overnight 是只改变逆回购期限的对照。uniform、project 每次
按调仓日的固定限额检查。relative 还要求同一项风险高于按最新历史重算的限额。
参照权重固定，价格历史变化，因此两个限额的差异只来自风险估计，不包含调仓或价格漂移。
重新标定不改变原始限额，也不改变 daily 中按原始限额报告的超限天数。

每天收盘后用过去 63 天及 252 天的日标准差和最差 5% 日均损失检查实际仓位。
调仓两笔完成后，若有一项比相应限额高一个基点以上，才考虑在下一交易日收盘卖出。
两套参照共用原来的一基点监测阈值。不预测次日涨跌，不追买或提前调用次日交易状态。
月内只卖股票，不能动用基金或假设未来能成交。现金只作隔夜回购。若停牌、跌停、
冲击或再次下跌使风险超标，次日重新检查。日线撮合假设同主研究。

uniform 按相同比例卖出可减持的仓位。project 和 relative 求最接近原持仓的可行减仓。
这是对既有风险预算的执行试验。样本已用于以前研究，未加入 2026 年，也不参与升版。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from adaptive import trade_limits
import balanced_study as study
import funds
import joint
import net_portfolio as net
import risk_watch as watch
import rotation
from working_orders import Sales


ARMS = ("original", "overnight", "uniform", "project", "relative")
SELECTION = {arm: "selection" if arm == "original" else "selection_"+arm for arm in ARMS}


def reprice(x, targets):
    """两列分别为不可卖的库存权重与原来的可成交参照权重。"""
    if (x.ndim != 2 or x.shape[0] != 252 or targets.shape != (x.shape[1], 2)
            or not np.isfinite(x).all() or not np.isfinite(targets).all()
            or (targets < 0.).any() or (targets[:, 1] < targets[:, 0]).any()):
        raise ValueError("Invalid reference basket")
    return np.maximum(joint.risk(x@targets[:, 0]), joint.risk(x@targets[:, 1]))


def trigger(risk, bound, updated, *, relative):
    if any(np.shape(v) != (4,) for v in (risk, bound, updated)) or not np.isfinite([risk, bound, updated]).all():
        raise ValueError("Invalid risk measurements")
    cap = np.maximum(bound, updated) if relative else bound
    return float((risk-cap).max()) > watch.BASIS_POINT, cap


def projection(x, held, capacity, rates, bound, *, uniform=False):
    """最小化 0.5 * sum(sale_i**2 / held_i)，约束成交费、可卖量和四个风险指标。

    当前标价下，任何卖出费用都按最高委托价及最大冲击率估算。对于负的尾部损失限额
    不依赖费用导致的分母缩小。全额卖出可卖部分后，仍超过限额的指标只能把该端点
    当作可达到的上界。若全卖端点会引起新的超标或使已有超标恶化，放弃这笔减仓。

    风险函数是凸函数。每次在当前点取支持平面，得到线性必要约束 A sale >= c。
    在这些约束的非负乘子上求对偶，得到成本下界。用可行的等比例减仓保底。
    不允许把未通过原风险函数复核的近似解拿去下单。
    """
    if (x.shape != (252, len(held)) or held.ndim != 1 or not held.shape == capacity.shape == rates.shape
            or bound.shape != (4,) or not np.isfinite(x).all() or not np.isfinite(bound).all()
            or not np.isfinite([held, capacity, rates]).all() or (held < 0.).any()
            or held.sum() > 1.+1.e-9 or (capacity < 0.).any() or (capacity > held).any()
            or (rates < 0.).any() or rates@capacity >= 1.):
        raise ValueError("Invalid sale constraints")
    tradable = capacity > 0.
    zero = np.zeros_like(held)
    path = x@held
    before = joint.risk(path)
    y = joint.risk(path-x@capacity)
    limit = np.maximum(bound, np.maximum(y, y/(1.-rates@capacity)))
    initial = float((before-bound).max())
    info = dict(initial=initial, full=float((limit-bound).max()), proposed=0., fallback=0.,
                projected=initial, steps=0, objective=0., lower=0.)
    if (not tradable.any() or initial <= watch.BASIS_POINT or (limit > np.maximum(before, bound)+1.e-12).any()
            or (before-limit).max() <= 1.e-12):
        return zero, info
    a, h, cap, fee = x[:, tradable], held[tradable], capacity[tradable], rates[tradable]
    fixed = path-a@h
    charge = np.outer(np.maximum(limit, 0.), fee)

    def objective(sale):
        return float(.5*(sale/h)@sale)

    def residual(sale):
        return joint.risk(path-a@sale)+charge@sale-limit

    # 在全卖与零卖之间取第一个可行比例。也是求解器失败时已验证过的备选解。
    left, right = 0., 1.
    for _ in range(35):
        mid = .5*(left+right)
        if (residual(mid*cap) <= 1.e-13).all():
            right = mid
        else:
            left = mid
    best = right*cap
    info["fallback"] = float(best.sum())
    planes, needs = [], []
    multipliers = np.zeros(0)
    sale = np.zeros_like(cap)
    for step in range(0 if uniform else 16):
        risk, slopes = net.risks(a, h-sale, fixed)
        delta = risk+charge@sale-limit
        violated = np.flatnonzero(delta > 1.e-11)
        if not len(violated):
            break
        for j in violated:
            row = slopes[j]-charge[j]
            scale = np.sqrt((row*row)@h)
            if scale > 1.e-14:
                planes.append(row/scale)
                needs.append((row@sale+delta[j])/scale)
        if len(planes) <= len(multipliers):
            break
        matrix, rhs = np.asarray(planes), np.array(needs)

        def dual(p):
            trial = np.clip(h*(p@matrix), 0., cap)
            slack = matrix@trial-rhs
            return p@slack-objective(trial), slack

        warm = np.pad(multipliers, (0, len(rhs)-len(multipliers)))
        opt = minimize(dual, warm, jac=True, bounds=[(0., None)]*len(warm), method="L-BFGS-B",
                       options={"maxiter": 80, "ftol": 1.e-14, "gtol": 1.e-11})
        if not np.isfinite(opt.x).all() or not np.isfinite(opt.fun):
            break
        multipliers = np.maximum(0., opt.x)
        info["lower"] = max(info["lower"], -float(dual(multipliers)[0]))
        info["steps"] = step+1
        sale = np.clip(h*(multipliers@matrix), 0., cap)
        if (residual(sale) <= 1.e-11).all():
            if objective(sale) < objective(best):
                best = sale
            break
    # 有限次割平面尚未收敛时，用凸性向已知可行端点移动，并再次核算。
    if not uniform and objective(sale) < objective(best):
        v, end = residual(sale), residual(cap)
        fraction = np.divide(v, v-end, out=np.zeros_like(v), where=(v > 1.e-11) & (v > end))
        trial = sale+np.clip(fraction.max(), 0., 1.)*(cap-sale)
        if objective(trial) < objective(best) and (residual(trial) <= 1.e-11).all():
            best = trial
    out = zero.copy()
    out[tradable] = best
    after = joint.risk(x@(held-out))
    high = np.maximum(after, after/(1.-rates@out))
    if ((out < 0.).any() or (out > capacity+1.e-12).any() or (high > limit+1.e-9).any()
            or info["lower"] > objective(best)+1.e-7):
        raise ArithmeticError("Risk or dual bound violated")
    info.update(proposed=float(best.sum()), projected=float((high-bound).max()), objective=objective(best))
    return out, info


class Ledger(watch.Positions):
    """与原控制器使用同一套委托，另存构成风险限额的股票和基金权重。"""

    def __call__(self, s, history, units, cash, target, limits, upper):
        result = super().__call__(s, history, units, cash, target, limits, upper)
        self.current = self.tickets[len(self.units)+1]
        i, idx, bound = self.current
        if not hasattr(self, "references"):
            self.references = {}
        mark = units*history[-1]
        locked = np.maximum(mark[idx]-limits[idx]/upper[idx], 0.)/(mark.sum()+cash)
        fixed = np.maximum(self.equity.reference[idx], locked)
        self.references[i] = np.column_stack([locked, fixed])
        x = joint.trailing(history, self.series, idx)
        np.testing.assert_allclose(reprice(x, self.references[i]), bound, atol=1.e-12, rtol=0.)
        return result

    def revalue(self, i, history):
        return reprice(history, self.references[i])


class Response(Sales):
    """原调仓两笔全部结束后，才能发出次日减仓指令。"""

    def __init__(self, inputs, ledger, method):
        if method not in ARMS[1:]:
            raise ValueError("Unknown response")
        super().__init__(inputs)
        self.ledger, self.method = ledger, method

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        start, idx, bound = self.ledger.current
        if (i != self.last or start not in self.calendar or i < start+2 or len(history) != i+1
                or self.dealer.pending is not None or abs(history[-1]@units+cash-self.wealth) > 1.e-9
                or not np.isin(np.flatnonzero(units), idx).all()):
            raise ArithmeticError("Missing portfolio or invalid response time")
        x = joint.trailing(history, self.ledger.series, idx)
        all_weights = history[-1]*units/self.wealth
        w = all_weights[idx]
        actual, updated = joint.risk(x@w), self.ledger.revalue(start, x)
        alert, cap = trigger(actual, bound, updated, relative=self.method == "relative")
        excess = float((actual-cap).max())
        self.checks.append(dict(index=i, signal=start, alert=alert, excess=excess, initial=excess,
                                full=0., proposed=0., fallback=0., projected=excess, steps=0, objective=0., lower=0.))
        if not alert or self.method == "overnight":
            return None
        stocks = idx[:-2]
        participation = cfg["capacity_participation"]
        volume = trade_limits(self.inputs.capacity[i, stocks].astype(float)*100.,
                              spec["initial_capital"], participation)
        liquid = np.where(self.inputs.status[i, stocks] > 0, volume/upper[stocks]/self.wealth, 0.)
        capacity = np.r_[np.minimum(liquid, w[:-2]), 0., 0.]
        costs = upper[idx]*(spec["cost_bps"]/10000.+spec.get("impact_coefficient", 0.)
                            *np.sqrt(participation)*x[-63:].std(axis=0, ddof=1))
        sell, info = projection(x, w, capacity, costs, cap, uniform=self.method == "uniform")
        self.checks[-1].update(info)
        if not (sell > 1.e-12).any():
            return None
        goal = all_weights.copy()
        goal[idx] = np.maximum(0., w-sell)
        ticket = self.dealer.prepare(i, units, cash, history, spec, cfg, upper, goal)
        if ((ticket.sell[idx]*history[-1, idx]/self.wealth > capacity+1.e-10).any()
                or ticket.funded.units.any() or ticket.sell[-2:].any()):
            raise ArithmeticError("Unapproved response order")
        return ticket


def analyze(prepared, table, group, inputs, state, job, rates, method, picker=None):
    label, start, end, capital, fee, severe = job
    b, _, _, fs, _ = prepared[0]
    ledger = Ledger(prepared[1], fs, table, capital, fee, True, severe)
    response = None if method == "original" else Response(inputs, ledger, method)
    path, orders = rotation.account(prepared, group, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=ledger, buy_policy=ledger.reserve, between=response,
                                    substitute=picker)
    ledger.measure(b.marks, path, orders)
    d = watch.inspect(prepared, inputs, ledger, path, orders, capital, severe)
    _, summary = watch.review(d, path.nav+path.interest)
    active = d.age.ge(2)
    triggered = d.relative_excess.gt(watch.BASIS_POINT)
    if (triggered & ~d.alert).any():
        raise ArithmeticError("Inconsistent relative alerts")
    checks, extra = pd.DataFrame(), pd.DataFrame()
    if response is not None:
        extra = response.audit(b.dates, orders, severe)
        checks = pd.DataFrame(response.checks)
        checks["date"] = b.dates[checks["index"]]
        checks["signal_date"] = b.dates[checks.signal]
        expected = d.loc[d.age.gt(2).shift(-1, fill_value=False)]
        field = "relative_excess" if method == "relative" else "live_excess"
        np.testing.assert_array_equal(checks.date, expected.index)
        np.testing.assert_allclose(checks.excess, expected[field], atol=1.e-11, rtol=0.)
        np.testing.assert_array_equal(checks.alert, expected[field].gt(watch.BASIS_POINT))
        if len(extra) and (not extra["index"].isin(checks.loc[checks.alert, "index"]).all()
                           or extra.bought.any() or method == "overnight"):
            raise ArithmeticError("Unapproved or premature sale")
    rule = SELECTION[method] if picker is not None else method
    key = dict(sample=label, capital=capital, cost_bps=fee, severe=severe, rule=rule)
    stats = dict(**key, **study.ledger.describe(path, capital), **summary,
                 relative_alerts=int((triggered & active).sum()), extra=len(extra),
                 extra_sold=extra.sold.sum() if len(extra) else 0.,
                 average_excess=d.live_excess[active].clip(lower=0.).mean())
    daily = path.join(d[["age", "live_excess", "frozen_excess", "relative_excess", "alert", "small_value"]])
    return stats, daily.reset_index().assign(**key), extra.assign(**key), checks.assign(**key)


def compare(book, job, series, plans, choices=None):
    pool, table, group, inputs, profiles = book
    prepared = funds.append(pool, series)
    state = study.consensus(pool, profiles, job[1])
    rows, daily, logs, checks = [], [], [], []
    for arm in ARMS:
        rates = plans[int(arm != "original")] if plans is not None else None
        picker = study.peers.Selector(choices, job[4], pool[0].codes) if choices is not None else None
        stats, daily_path, extra, signals = analyze(prepared, table, group, inputs, state, job, rates, arm, picker)
        if arm == "overnight":
            columns = ["date", "nav", "trading_cost", "stock", "gold", "bond", "live_excess", "relative_excess"]
            pd.testing.assert_frame_equal(daily[0][columns], daily_path[columns], check_exact=True)
        if not extra.empty:
            logs.append(extra)
        if not signals.empty:
            checks.append(signals)
        daily.append(daily_path)
        rows.append(stats)
    return pd.DataFrame(rows), pd.concat(daily), pd.concat(logs) if logs else pd.DataFrame(), pd.concat(checks)


def finish(parts, output, *, selection=False):
    results = {key: pd.concat([p[i] for p in parts if len(p[i])], ignore_index=True)
               for i, key in enumerate(("summary", "daily", "orders", "checks"))}
    summary = results["summary"]
    columns = ["sample", "capital", "cost_bps", "severe", "rule"]
    names = tuple(SELECTION.values()) if selection else ARMS
    expected = [(job[0], *job[3:], arm) for name in ("crisis", "archive", "regular", "jitter")
                for job in watch.cases(name) for arm in names]
    if (sorted(summary[columns].itertuples(index=False, name=None)) != sorted(expected)
            or results["daily"].duplicated([*columns, "date"]).any()
            or results["orders"].duplicated([*columns, "date"]).any()
            or results["checks"].duplicated([*columns, "date"]).any()
            or not (summary.alerts >= summary.relative_alerts).all()):
        raise ArithmeticError("Incomplete risk comparison")
    study.base.save(results, output)
    print(summary[["sample", "rule", "cost_bps", "severe", "alerts", "relative_alerts", "annualized_return",
                   "max_drawdown", "sharpe_rf0", "worst_5pct_loss", "extra"]].to_string(index=False))
    return results


def run(data, output, *, selection=False):
    parts = []
    for book, series, plans, job, choices in watch.books(data, selection=selection):
        print(*job, flush=True)
        parts.append(compare(book, job, series, plans, choices))
    return finish(parts, output, selection=selection)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--selection", action="store_true", help="交叉复验分层换股和各项风险处理")
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    folder = "results_selection_response" if opts.selection else "results_risk_response"
    run(opts.data, opts.output or root/folder, selection=opts.selection)
