"""在可成交范围内优化净收益，按历史风险的支持平面逐步缩小可行域。

股票不做空、不用杠杆。投资名单按预估收益和换股成本决定。对名单内股票，
给定可交易的逆波动率参照 v、当前权重 h、净买卖的单边费率 c 和预估月超额收益 a，
求最大 a'w-c|w-h|_1-d/2 sum((w_i-v_i)^2 / v_i)。d 由历史月度斜率的不确定性确定。
同时要求仓位和交易上下界可行，且过去一季和一年日波动与最差 5% 日均损失均不高于
同名单的 v。历史目标约束不等于将来实际成交和损益的保证，未必优于其他选股名单。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import rotation

FREEZE = pd.Timestamp("2020-01-01")


def historical(panel):
    """按常规月末计算从首次收盘交易至 21 个交易日后的截面回归斜率。"""
    b, main, _, forecasts, _ = panel
    rows = []
    for s in main:
        i = s.index
        if i+22 >= len(b.dates) or b.dates[i+22] >= FREEZE:
            continue
        ids = np.flatnonzero(s.eligible)
        start, end = b.dates[i+1], b.dates[i+22]
        returns = b.marks[i+22, ids]/b.marks[i+1, ids]-1.
        returns[b.out[ids] <= np.datetime64(end.date())] = -1.
        score = rotation.standard(forecasts[i].scores["pressure"][ids])
        if not np.isfinite(returns).all() or s.date >= start or start >= end or len(ids) == 0:
            raise ValueError("Invalid signal or return history")
        centered = np.clip(returns-np.median(returns), -.25, .25)
        slope = score@centered/len(ids)
        rows.append(dict(date=s.date, maturity=end, names=len(ids), slope=slope))
    return pd.DataFrame(rows)


def coefficients(history, day):
    boundary = min(pd.Timestamp(day.year, 1, 1), FREEZE)
    settled = history.loc[history.maturity < boundary]
    if (len(settled) < 24 or not settled.date.is_monotonic_increasing or not settled.date.is_unique
            or not (settled.date < settled.maturity).all() or not np.isfinite(settled.slope).all()):
        raise ValueError("Insufficient or invalid realized return history")
    x = settled.slope.to_numpy()
    premium = max(0., float(np.median(x)))
    scale = max(1e-6, premium, (np.quantile(x, .75)-np.quantile(x, .25))/1.349)
    return dict(premium=premium, dispersion=float(scale), cutoff=boundary, last_label=settled.maturity.max(),
                observations=len(x))


def prepare(panel, history):
    b, ss, mid, fs, prices = panel
    predictions, rows = {}, []
    for s in sorted(ss+mid, key=lambda s: s.index):
        info = coefficients(history, s.date)
        f = fs[s.index]
        score = rotation.standard(f.scores["pressure"][s.eligible])
        value = np.zeros(len(b.codes))
        value[s.eligible] = score*info["premium"]
        predictions[s.index] = replace(f, scores={"net": value})
        rows.append(dict(signal_date=s.date, **info))
    return (b, ss, mid, predictions, prices), pd.DataFrame(rows)


def bounded(base, lo, hi, total):
    """按原权重比例填补缺口，截到当日成交量和持仓上限。"""
    if (not (base > 0).all() or not (hi >= lo).all() or not (lo >= 0).all()
            or total < lo.sum()-1e-10 or total > hi.sum()+1e-10
            or not np.isfinite([*base, *lo, *hi, total]).all()):
        raise ValueError("Incompatible stock budget")
    if abs(lo.sum()-total) <= 1e-12:
        return lo.copy()
    if abs(hi.sum()-total) <= 1e-12:
        return hi.copy()
    low, high = 0., float(np.max(hi/base))
    for _ in range(48):
        k = (low+high)*.5
        if np.clip(k*base, lo, hi).sum() > total:
            high = k
        else:
            low = k
    return np.clip(low*base, lo, hi)


def risks(returns, weights, fixed):
    """日标准差和最差 ceil(5% T) 天的平均损失，以及对股票权重的次梯度。"""
    if returns.shape != (252, len(weights)) or fixed.shape != (252,):
        raise ValueError("Expected a trailing year of aligned observations")
    y = returns@weights+fixed
    stats, gradients = [], []
    for n in (63, 252):
        block, r = returns[-n:], y[-n:]
        sd = r.std()
        k = int(np.ceil(n*.05))
        worst = np.argsort(r, kind="stable")[:k]
        grad = (r-r.mean())@block/(n*sd) if sd > 1e-14 else np.zeros(len(weights))
        stats.extend((sd, -r[worst].mean()))
        gradients.extend((grad, -block[worst].mean(0)))
    return np.asarray(stats), np.asarray(gradients)


def benefit(w, anchor, held, alpha, fee):
    return alpha@w-fee*np.abs(w-held).sum()-.5*np.sum((w-anchor)**2/anchor)


def solve_relaxation(anchor, held, alpha, fee, lo, hi, planes, rhs, warm):
    """给定支持平面，求低维对偶的最小值。首个乘子对应等式，其他乘子非负。"""
    a, c = np.asarray(planes), np.asarray(rhs)

    def solve(multipliers):
        linear = alpha-multipliers@a
        delta = anchor*(1.+linear)-held
        w = np.clip(held+np.sign(delta)*np.maximum(np.abs(delta)-fee*anchor, 0.), lo, hi)
        return w

    def dual(multipliers):
        w = solve(multipliers)
        grad = c-a@w
        return benefit(w, anchor, held, alpha, fee)+multipliers@grad, grad

    bounds = [(None, None)]+[(0., None)]*(len(planes)-1)
    res = minimize(dual, np.pad(warm, (0, len(c)-len(warm))), jac=True, bounds=bounds, method="L-BFGS-B",
                   options={"maxiter": 80, "ftol": 1.e-13, "gtol": 1.e-10})
    if len(planes) > 3:
        refined = minimize(dual, res.x, jac=True, bounds=bounds, method="SLSQP",
                           options={"maxiter": 60, "ftol": 1.e-14})
        if refined.fun < res.fun:
            res = refined
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):
        raise ArithmeticError("Nonfinite convex solver iterate")
    # 给定其余乘子，利用总仓位关于首个乘子的单调性修复数值误差。
    mult = res.x.copy()
    left, right = mult[0]-1., mult[0]+1.
    for _ in range(48):
        mult[0] = .5*(left+right)
        w = solve(mult)
        if w.sum() > c[0]:
            left = mult[0]
        else:
            right = mult[0]
    return w, res.x, res.fun


def polish(w, lo, hi, returns, fixed, bound):
    """接近约束边界时，在未触及上下界的坐标上消除残差，保持总仓位不变。"""
    x = w.copy()
    for _ in range(48):
        actual, gradients = risks(returns, x, fixed)
        delta = actual-bound
        j = int(np.argmax(delta))
        if delta[j] <= 1.e-11:
            break
        free = (x > lo+1.e-10) & (x < hi-1.e-10)
        if free.sum() < 2:
            break
        direction = gradients[j, free]
        direction = direction-direction.mean()
        norm = direction@direction
        if norm < 1e-18:
            break
        correction = (delta[j]+1e-11)*direction/norm
        slack = np.where(correction > 0, x[free]-lo[free], hi[free]-x[free])
        multiplier = min(1., float((slack/np.maximum(np.abs(correction), 1.e-18)).min()))
        x[free] = np.clip(x[free]-correction*multiplier, lo[free], hi[free])
    return x


def allocate(anchor, held, mu, uncertainty, fee, lo, hi, returns, fixed):
    """只接收当时已知的截面和历史。未收敛时退回可行点并记录最优值上界差距。"""
    if (not np.isfinite(returns).all() or not np.isfinite(fixed).all() or (anchor <= 0).any()
            or not np.isfinite([*anchor, *held, *mu, uncertainty, fee, *lo, *hi]).all()
            or (held < 0).any() or fee < 0 or uncertainty <= 0
            or (lo < 0).any() or (lo > anchor+1e-12).any() or (anchor > hi+1e-12).any()):
        raise ValueError("Invalid risk optimization inputs")
    target, _ = risks(returns, anchor, fixed)
    alpha = (mu-mu.mean())/uncertainty
    rate = fee/uncertainty
    planes, rhs = [np.ones(len(anchor))], [anchor.sum()]
    y = np.zeros(1)
    best, objective = anchor.copy(), benefit(anchor, anchor, held, alpha, rate)
    upper = np.inf
    for step in range(24):
        w, y, bound = solve_relaxation(anchor, held, alpha, rate, lo, hi, planes, rhs, y)
        upper = min(upper, bound)
        if abs(w.sum()-anchor.sum()) > 1e-9:
            break
        r, grad = risks(returns, w, fixed)
        failed = np.flatnonzero(r > target+1.e-9)
        trial = benefit(w, anchor, held, alpha, rate)
        if not len(failed):
            if trial > objective:
                best, objective = w, trial
            break
        for k in failed:
            slope = grad[k]-grad[k].mean()
            norm = np.linalg.norm(slope)
            if norm > 1e-12:
                planes.append(slope/norm)
                rhs.append((target[k]-r[k]+slope@w)/norm)
    if np.array_equal(best, anchor) and abs(w.sum()-anchor.sum()) <= 1e-9:
        z = polish(w, lo, hi, returns, fixed, target)
        if (abs(z.sum()-anchor.sum()) <= 1e-9 and (z >= lo-1.e-12).all() and (z <= hi+1.e-12).all()
                and (risks(returns, z, fixed)[0] <= target+1.e-9).all()):
            gain = benefit(z, anchor, held, alpha, rate)
            if gain > objective:
                best, objective = z, gain
    if np.array_equal(best, anchor) and abs(w.sum()-anchor.sum()) <= 1e-9:
        # 切平面法迭代用尽时，在参照与最后一次近似解之间找可行点。
        left, right = 0., 1.
        for _ in range(36):
            t = (left+right)/2
            z = (1-t)*anchor+t*w
            if (risks(returns, z, fixed)[0] <= target+1.e-9).all():
                left = t
            else:
                right = t
        z = (1-left)*anchor+left*w
        gain = benefit(z, anchor, held, alpha, rate)
        if gain > objective:
            best, objective = z, gain
    final, _ = risks(returns, best, fixed)
    if (final > target+1.1e-9).any() or upper < objective-1.e-7:
        raise ArithmeticError("Broken risk constraint or dual estimate")
    info = dict(steps=step+1, planes=len(planes)-1, daily_risk_excess=float((final-target).max()),
                optimum_gap=max(upper-objective, 0.)*uncertainty,
                expected_net_gain=(objective-benefit(anchor, anchor, held, alpha, rate))*uncertainty)
    return best, info


def select(scores, eligible, held, n, group, fee):
    """比较等额买卖的净收益。原持仓可省去一次卖出和一次新买。"""
    import unified
    return unified.quota(scores+2*fee*held, eligible, held, n, 0., group=group)


class Policy:
    """将无法卖出的旧仓计入预算，买单上限使用两次撮合共用的同一份成交额度。"""

    def __init__(self, forecasts, table, n, fee):
        self.forecasts = forecasts
        self.table = table.set_index("signal_date")
        if not self.table.index.is_unique:
            raise ValueError("Duplicate stock forecast date")
        self.n = n
        self.fee = fee
        self.audit = []

    def upper_bounds(self, signal, idx, target, stranded, lo, hi):
        return hi

    def optimize(self, anchor, held, mu, uncertainty, lo, hi, returns, fixed):
        return allocate(anchor, held, mu, uncertainty, self.fee, lo, hi, returns, fixed)

    def __call__(self, signal, history, units, cash, target, limits, upper):
        i = signal.index
        idx = np.flatnonzero(target > 0)
        budget = target.sum()
        if (i < 252 or len(history) != i+1 or not 0 < len(idx) <= self.n or not signal.eligible[idx].all()
                or not 0 < budget <= 1.+1e-10 or target.max() > .02+1e-10):
            raise ValueError("Invalid stock target")
        mark = history[-1]
        nav = units@mark+cash
        h = units*mark/nav
        cap = limits/upper/nav
        left = np.maximum(h-cap, 0.)
        # 在所有旧股（包括不能买入的）上计算超出目标上界仍无法卖出的部分。
        hi = np.minimum(.02, h[idx]+cap[idx])
        lo = np.minimum(left[idx], hi)
        stranded = left.copy()
        stranded[idx] -= lo
        hi = self.upper_bounds(signal, idx, target, stranded, lo, hi)
        residue = float(stranded.sum())
        total = np.clip(budget-residue, 0., hi.sum())
        nominal = target[idx]
        tick = dict(steps=0, planes=0, daily_risk_excess=0., optimum_gap=0., expected_net_gain=0.)
        count = 0
        if total <= lo.sum()+1e-12:
            anchor = lo*min(1., total/max(lo.sum(), 1e-12))
            w = anchor
        elif total >= hi.sum()-1e-12:
            w = anchor = hi
        else:
            anchor = bounded(nominal, lo, hi, total)
            positive = anchor > 1e-14
            w = anchor.copy()
            ids = idx[positive]
            p = history[-253:, ids]
            r = p[1:]/p[:-1]-1
            frozen = np.flatnonzero(stranded > 0)
            fixed = np.zeros(252)
            if len(frozen):
                p = history[-253:, frozen]
                q = np.divide(p[1:], p[:-1], out=np.ones_like(p[1:]), where=(p[:-1] > 0) & (p[1:] > 0))
                fixed = (q-1.)@stranded[frozen]
            d = self.table.at[signal.date, "dispersion"]
            mu = self.forecasts[i].scores["net"][ids]
            w[positive], tick = self.optimize(anchor[positive], h[ids], mu, d, lo[positive], hi[positive],
                                              r, fixed)
            count = int(np.sum(np.abs(w-anchor) > 1e-9))
        if ((w > hi+1e-10).any() or (w < -1e-12).any() or w.sum() > budget+1e-9
                or abs(w.sum()-total) > 1e-9 or not np.isfinite(w).all()):
            raise ArithmeticError("Non-executable target")
        self.reference = np.zeros_like(target)
        self.reference[idx] = anchor
        desired = np.zeros_like(target)
        desired[idx] = w
        self.audit.append(dict(signal_date=signal.date, exposure=budget, planned=w.sum(), stranded=residue,
                               adjusted=count, target_cap=w.max(), **tick))
        return desired

    @staticmethod
    def after_close(units, mark, cash, order, fee):
        return order


def account(panel, table, groups, state, start, end, capital, fee, severe, rates, *, optimize=True):
    import breadth
    import intramonth
    import pressure
    import repo_cash
    import research
    import settlement
    import unified as u

    b, main, mid, fs, px = panel
    spec, _, by = breadth.settings("ordered", fee, state)
    n = u.count(capital)
    quotas = []

    def choose(scores, eligible, held, count, buffer):
        selected = select(scores, eligible, held, count, groups, fee/10000)
        quotas.append(np.bincount(groups[selected], minlength=len(u.MARKETS)))
        return selected

    spec.update(model="net", capacity_blend=False, holdings=n, initial_capital=capital, selector=choose)
    if severe:
        spec["impact_coefficient"] = 1.
    ix = [j for j, s in enumerate(main) if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    if not ix or pd.Timestamp(end) > b.dates[-1] or not np.isfinite(fee) or fee < 0:
        raise ValueError("Invalid portfolio period or costs")
    regular = [main[j] for j in ix]
    schedule = intramonth.routine(regular, [mid[j] for j in ix], by) if mid else regular
    spec["confirmed_exposure"] = {s.index: pressure.exposure(by[s.date]) for s in schedule}
    cfg = dict(research.DEFAULT_CONFIG, initial_capital_rmb=capital, capacity_participation=.025 if severe else .05,
               approximate_price_limit_filter=True, backtest_start=str(b.dates[schedule[0].execute_index].date()),
               backtest_end=end)
    policy = Policy(fs, table, n, fee/10000) if optimize else None
    d, orders, _ = settlement.replay(b, schedule, fs, spec, cfg, px, "next_close" if severe else "next_open",
                                     target_rule=policy)
    path = d.set_index("date")[["nav", "cash", "bought", "sold", "trading_cost"]].copy()
    path["interest"] = 0.
    if rates is not None:
        book, _ = repo_cash.sweep(d.set_index("date"), *rates, capital)
        np.testing.assert_array_equal(book.date, d.date)
        path["interest"] = (book.nav-book.base_nav).to_numpy()
    if (not np.array_equal(np.sum(quotas, axis=1), orders.selected) or (np.asarray(quotas) > n//2).any()
            or (orders.max_participation > cfg["capacity_participation"]+1e-10).any()):
        raise ArithmeticError("Bad name counts or participation")
    orders[list(u.MARKETS)] = np.asarray(quotas)
    if optimize:
        diag = pd.DataFrame(policy.audit)
        if not diag.signal_date.equals(orders.signal_date):
            raise ArithmeticError("Unexpected rebalancing calendar")
        orders = pd.concat([orders, diag.drop(columns="signal_date")], axis=1)
    return path, orders
