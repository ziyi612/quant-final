"""在原账户已批准的买单之间做条件换股。运行 python run.py --swaps。

只动尚未持有、准备新买的股票。候选必须同交易板块、同市值层、同年波动层，
已有持仓和两只基金目标不变。先按同层新旧得分差乘原委托权重做一对一匹配，
再从这些配对中选出能同时满足风险约束的子集。得分单位只作排序用途，不代表收益。
市值和计划换手的相等只针对同一期、同一笔库存的换股前后。实际成交及下期持仓会变。

每期直接比较换股前后的 63、252 日波动及历史损失曲线，不靠降低总仓位达标。
另复查原两日保护，若其可买比例降低则放弃本次替换。首笔和第二笔仍以成交前
的真实持仓和现金按原四项限额重算。无法担保未来损失、成交或收益改善。
此机制是在前几轮复验之后提出的，2020 至 2025 年已知，不能再充当盲测。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

import balanced
import guarded
import joint
import losses
import matched
import net_portfolio as net


def supports(base, change, z, *, four=False):
    """每列是一次等额替换对过去每日损益的增量。给出风险对开关 z 的次梯度。"""
    _, grad = net.risks(change, z, base)
    if four:
        return grad
    result = [grad]
    path = base+change@z
    for n in (63, 252):
        order = np.argsort(path[-n:], kind="stable")
        daily = -change[-n:][order]*(path[-n:][order] < 0.)[:, None]
        result.append(daily.cumsum(axis=0)/np.arange(1, n+1)[:, None])
    return np.vstack(result)


def subset(base, change, gain, *, four=False):
    """二元开关的凸约束外逼近。只接受逐条回代可行的整数解。

    在某个 z* 处用风险函数的支持平面给出必要条件，反复收紧整数线性问题。
    若最优解通过原风险检查，则对给定的一对一配对集也是最优。求解预算耗尽时
    放弃整批换股。此处不在所有可能的匹配之间作全局最优承诺。
    """
    if (gain.ndim != 1 or change.shape != (252, len(gain)) or not np.isfinite(gain).all()
            or (gain <= 0.).any() or not np.isfinite(change).all()):
        raise ValueError("Invalid substitutions")
    cap = losses.curve(base, four=four)
    empty = np.zeros(len(gain), dtype=bool)
    z = np.ones(len(gain))
    current = losses.curve(base+change@z, four=four)
    if (current <= cap+1.e-12).all():
        return z.astype(bool), 0, False
    planes = supports(base, change, np.zeros_like(z), four=four)
    rhs = np.zeros(len(planes))
    for step in range(1, 17):
        bad = current > cap+1.e-12
        normal = supports(base, change, z, four=four)[bad]
        planes = np.vstack((planes, normal))
        rhs = np.r_[rhs, cap[bad]-current[bad]+normal@z]
        scale = np.abs(planes).max(1)
        active = scale > 1.e-15
        # z=0 永远可行。消除舍入造成的极小负截距，并让每条约束的数量级接近。
        cuts = LinearConstraint(planes[active]/scale[active, None], -np.inf,
                                np.maximum(0., rhs[active])/scale[active])
        solved = milp(-gain/gain.max(), integrality=1, bounds=Bounds(0., 1.), constraints=cuts,
                      options={"node_limit": 512, "mip_rel_gap": 0.})
        if solved.status == 1:
            return empty, step, True
        if not solved.success or not np.isfinite(solved.x).all():
            raise ArithmeticError("Integer substitution failed with a feasible zero solution")
        trial = (solved.x > .5).astype(float)
        if np.array_equal(trial, z):
            return empty, step, True
        z = trial
        current = losses.curve(base+change@z, four=four)
        if (current <= cap+1.e-12).all():
            return z.astype(bool), step, False
    return empty, step, True


def pairs(groups, score, idx, units, target, limits, upper, nav, impact):
    """只替换未持有的新买单。替代股不得缩减成交额度、放宽报价或提高冲击费率。"""
    size = len(groups)
    if (not score.shape == groups.shape or not all(a.shape == (size+2,) for a in
            (units, target, limits, upper, impact)) or not 0 < nav < np.inf or idx.ndim != 1
            or not np.array_equal(idx[-2:], [size, size+1]) or idx[0] < 0 or (np.diff(idx) <= 0).any()
            or not np.isfinite(score[groups >= 0]).all() or (target < 0.).any() or (units < 0.).any()
            or (limits < 0.).any() or (upper < 1.).any()
            or not all(np.isfinite(a).all() for a in (units, target, limits, upper, impact))):
        raise ValueError("Unaligned order or invalid capacity")
    names = idx[:-2]
    vacant = (units[:size] == 0.) & (target[:size] == 0.) & (groups >= 0)
    vacant[names] = False
    fresh = names[(units[names] == 0.) & (target[names] > 0.) & (groups[names] >= 0)]
    sources, dest = [], []
    for k in np.unique(groups[fresh]):
        old = fresh[groups[fresh] == k]
        new = np.flatnonzero(vacant & (groups == k))
        if not len(new):
            continue
        feasible = ((limits[new] >= limits[old, None]) & (upper[new] <= upper[old, None])
                    & (impact[new] <= impact[old, None]) & (limits[old, None] > 0.)
                    & (limits[new]/upper[new]/nav >= target[old, None]-1.e-12))
        benefit = target[old, None]*(score[new]-score[old, None])
        gain = np.where(feasible & (benefit > 0.), benefit, 0.)
        rows, cols = linear_sum_assignment(-gain)
        take = gain[rows, cols] > 0.
        sources.extend(old[rows[take]])
        dest.extend(new[cols[take]])
    a, b = np.asarray(sources, dtype=int), np.asarray(dest, dtype=int)
    return np.searchsorted(idx, a), b, target[a]*(score[b]-score[a])


def safety(x, shocks, idx, bound, held, locked, aim, upper, limits, rate, nav):
    volume = np.maximum(held-locked, aim-held)
    costs = np.minimum(volume*upper[idx]*1.3, limits[idx]/nav)@rate
    growth, value = guarded.two_days(shocks, held, locked, aim, costs)
    return guarded.fraction(x, locked, aim, growth, value, bound)


class Exchange:
    def __init__(self, snapshots, market, *, include_cost=True, four=False):
        self.snapshots = snapshots
        self.market = market
        self.include_cost = include_cost
        self.four = four
        self.audit = []

    def apply(self, policy, s, history, units, result, limits, upper):
        x, shocks, idx, bound, rate, held, nav = policy.pending
        slot = len(policy.units)+1
        i, names, old = policy.tickets[slot]
        snap = self.snapshots[s.index]
        if (i != s.index or snap.date != s.date or not np.array_equal(names, idx)
                or not np.array_equal(old, bound) or history.shape != (i+1, len(result))
                or s.eligible[-2:].any() or (self.audit and self.audit[-1]["signal_date"] >= s.date)):
            raise ValueError("Inconsistent approval, calendar or fund positions")
        eligible = s.eligible[:-2]
        groups = matched.strata(eligible, self.market, s.raw[:-2, 1], snap.volatility)
        groups = 5*groups+balanced.buckets(s)[:-2]
        score = policy.equity.forecasts[i].scores["net"][:-2]
        evidence = snap.evidence if self.include_cost else snap.without_cost
        priority = score+score[eligible].std()*evidence
        impact = np.zeros_like(result)
        if policy.severe:
            impact[s.eligible] = s.volatility[s.eligible]*np.sqrt(.025)
        src, dest, gain = pairs(groups, priority, idx, units, result, limits, upper, nav, impact)
        locked = np.maximum(held-limits[idx]/upper[idx]/nav, 0.)
        aim = np.maximum(result[idx], locked)
        baseline = x@aim
        prices = history[-253:, dest]
        if (prices <= 0.).any() or not np.isfinite(prices).all():
            raise ValueError("Missing settlement history")
        incoming = prices[1:]/prices[:-1]-1.
        change = (incoming-x[:, src])*aim[src]
        use, rounds, stopped = subset(baseline, change, gain, four=self.four)
        before = safety(x, shocks, idx, bound, held, locked, aim, upper, limits, rate, nav)
        after = before
        foregone = 0
        out = result.copy()
        if use.any():
            which = src[use]
            buy = dest[use]
            new, prices_only, ids, fees = x.copy(), shocks.copy(), idx.copy(), rate.copy()
            new[:, which] = prices_only[:, which] = incoming[:, use]
            ids[which] = buy
            fees[which] = policy.equity.fee+impact[buy]
            after = safety(new, prices_only, ids, bound, held, locked, aim, upper, limits, fees, nav)
            if after[0] < before[0]-1.e-12 or after[1] > before[1]:
                foregone = int(use.sum())
                use[:] = False
                after = before
            else:
                out[buy] = result[idx[which]]
                out[idx[which]] = 0.
                order = np.argsort(ids)
                idx = ids[order]
                x, shocks = new[:, order], prices_only[:, order]
                held, locked, rate = held[order], locked[order], fees[order]
                policy.pending = x, shocks, idx, bound, rate, held, nav
                policy.tickets[slot] = i, idx, bound
        approved = np.maximum(out[idx], locked)
        final = x@approved
        diff = losses.curve(final, four=self.four)-losses.curve(baseline, four=self.four)
        error = (joint.risk(final)-bound).max()
        held_all = units*history[-1]/nav
        turnover = .5*(np.abs(out-held_all).sum()-np.abs(result-held_all).sum())
        moved = np.abs(out-result)
        exposure = out.sum()-result.sum()
        # 检验每个分层的金额。转移双方都必须为空仓，保留原有委托金额的多重集合。
        if (error > 1.e-10 or diff.max() > 1.e-10 or abs(turnover) > 1.e-12 or abs(exposure) > 1.e-12
                or (moved[units != 0.] > 0.).any() or moved[-2:].any() or moved[~s.eligible].any()
                or not np.array_equal(np.sort(out), np.sort(result))
                or np.abs(np.bincount(groups[eligible], (out-result)[:-2][eligible])).max() > 1.e-12):
            raise ArithmeticError("Exposure, size, turnover or historical risk changed outside bounds")
        policy.rows[-1].update(risk_excess=error)
        self.audit.append(dict(signal_date=s.date, offered=len(gain), swapped=int(use.sum()),
                               discarded=foregone, iterations=rounds, unresolved=stopped,
                               moved_weight=.5*moved.sum(), priority_gain=gain[use].sum(),
                               budget_change=exposure, turnover_change=turnover, checked=len(diff),
                               curve_change=diff.max(), reserve_before=before[0], reserve_after=after[0]))
        return out


FIELDS = ["offered", "swapped", "discarded", "iterations", "unresolved", "moved_weight", "priority_gain",
          "budget_change", "turnover_change", "checked", "curve_change", "reserve_before", "reserve_after"]


def validate(tables, cols):
    q = tables["exchanges"]
    t = tables["scheduled"]
    keys = cols+["signal_date"]
    expected = t.loc[t["sample"] != "calibration_only", keys].reset_index(drop=True)
    if (not expected.equals(q[keys].reset_index(drop=True)) or q.duplicated(keys).any()
            or (q.swapped+q.discarded > q.offered).any() or not q.swapped.ge(0).all()
            or not q.moved_weight.between(0., 1.).all() or not q.priority_gain.ge(0.).all()
            or (q.unresolved & q.swapped.ne(0)).any() or (q.swapped.gt(0) != q.moved_weight.gt(0.)).any()
            or not q.checked.eq(np.where(q["sample"].eq("four_limits"), 4, 319)).all()
            or (q.reserve_before-q.reserve_after > 1.e-12).any() or q.curve_change.gt(1.e-10).any()
            or q[["budget_change", "turnover_change"]].abs().gt(1.e-12).any().any()):
        raise ArithmeticError("Missing or unsafe matched exchanges")
