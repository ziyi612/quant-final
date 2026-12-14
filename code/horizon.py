"""按预测的持续时间区分建仓与持有。使用 python run.py --horizon。

把标准化的原评分分成三个在当期合格股票中两两正交的部分。
第一部分是对板块、全市场和板块内的市值秩、对数市值的投影。第二部分是
继续加入对数成交额、对数波动率得到的增量。第三部分是余项，仍可能含有
行业、非线性规模、流动性等影响。分解顺序事先指定，不能解释为因果效应。

在下一个收盘后分三段，每段 21 个交易日。对同一份当期评分分别估计三个
持有阶段的相对收益，不在后两段重新筛股。以年为单位留出，删除与被留出
样本持有期交叠的训练观测，按预测误差在统一斜率和分项斜率间插值。
模型的年份、标签时间和拟合记录见 horizon_study。禁止用校准截止后的样本。

给定当前信号，不知道以后会出现的信号和可买卖量。把每个后续月份当作
一个最多持有一份的近似决策，边际名额收益按当月预测和原板块名额估算。
继续持有比空仓多出的价值，等于相对该门槛的预测加上再下期持仓价值，
受一次卖出和一次买入的成本限制。只将这一项加到首月的预测。
实际换仓费、金额优化、限额和风险审批仍按原账户逐次计算。这个近似不等于
求解整个多资产动态规划。信号期限与交易成本的动机可见 Gârleanu 与
Pedersen (2009) https://www.nber.org/papers/w15205 ，此处另用线性费用与离散名额。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from adaptive import centered_rank
import net_portfolio as net
import rotation
import unified


LEGS = ("size_venue", "volume_volatility", "residual")
DAYS = 21
STEPS = 3
LENGTH = 1+DAYS*STEPS
RULES = ("guarded", "first", "horizon", "without_size")


def separate(score, size, group, adv, volatility):
    n = len(score)
    if (not score.shape == size.shape == group.shape == adv.shape == volatility.shape == (n,)
            or n < 5 or not np.isin(group, (0, 1, 2)).all()
            or not np.isfinite([score, size, adv, volatility]).all() or (adv <= 0).any() or (volatility < 0).any()):
        raise ValueError("Invalid score or conditioning variables")
    z = rotation.standard(score)
    board = np.equal.outer(group, np.unique(group))
    local = np.zeros(n)
    for mask in board.T:
        local[mask] = centered_rank(size[mask])
    size_basis = np.column_stack((board, board*centered_rank(size)[:, None], board*local[:, None],
                                  rotation.standard(size)))
    full = np.column_stack((size_basis, rotation.standard(np.log(adv)),
                            rotation.standard(np.log(np.maximum(volatility, 1.e-8)))))

    def fitted(x):
        return x@np.linalg.lstsq(x, z, rcond=None)[0]

    a, b = fitted(size_basis), fitted(full)
    x = np.column_stack((a, b-a, z-b))
    gram = x.T@x/n
    if (np.abs(gram-np.diag(np.diag(gram))).max() > 1.e-8 or not np.isfinite(x).all()
            or np.abs(x.sum(1)-z).max() > 1.e-9):
        raise ArithmeticError("Unstable signal decomposition")
    return x


def factors(signal, group, forecast):
    ids = np.flatnonzero(signal.eligible)
    if len(ids) < 5 or ids[-1] >= len(group):
        raise ValueError("Stocks only")
    fs = forecast.scores
    z = fs["net" if "net" in fs else "pressure"][ids]
    x = separate(z, signal.raw[ids, 1], group[ids], signal.adv[ids], signal.volatility[ids])
    return ids, x


def outcomes(b, s, ids):
    """事后标签。起点已退市者此后没有敞口，新退市者损失全额。中心只取该段期初尚存者。"""
    points = s.index+1+DAYS*np.arange(STEPS+1)
    if points[-1] >= len(b.dates) or s.execute_index != points[0] or b.dates[s.index] != s.date:
        raise ValueError("Incomplete or shifted holding period")
    dates = b.dates[points].to_numpy()
    alive = ~(b.out[ids, None] <= dates[None, :])
    p = b.marks[np.ix_(points, ids)].T
    if (not (p[alive] > 0).all() or not np.isfinite(p[alive]).all()
            or not (np.diff(dates) > np.timedelta64(0, "D")).all() or not alive.any(0).all()):
        raise ValueError("Invalid forward marks")
    valid = alive[:, :-1]
    returns = np.divide(np.where(alive[:, 1:], p[:, 1:], 0.), p[:, :-1],
                        out=np.ones((len(p), STEPS)), where=valid)-1.
    center = np.nanmedian(np.where(valid, returns, np.nan), axis=0)
    return np.where(valid, np.clip(returns-center, -.25, .25), 0.)


@dataclass(frozen=True)
class Moment:
    date: pd.Timestamp
    maturity: pd.Timestamp
    calendar: str
    count: int
    gram: np.ndarray
    gain: np.ndarray


def historical(panel, group):
    b, main, mid, forecasts, _ = panel
    for calendar, schedule in (("main", main), ("mid", mid)):
        for s in schedule:
            end = s.index+LENGTH
            if end >= len(b.dates) or b.dates[end] >= net.FREEZE or s.date.year <= 2015 <= b.dates[end].year:
                continue
            ids, x = factors(s, group, forecasts[s.index])
            y = outcomes(b, s, ids)
            yield Moment(s.date, b.dates[end], calendar, len(ids), np.mean(x*x, axis=0), x.T@y/len(ids))


def average(rows):
    """每期计算截面矩，每类日历等权，再对有观测的信号年等权。"""
    groups = {}
    for row in rows:
        groups.setdefault(row.date.year, {}).setdefault(row.calendar, []).append(np.column_stack((row.gram, row.gain)))
    block = [np.mean([np.mean(v, axis=0) for v in months.values()], axis=0) for months in groups.values()]
    if not block:
        raise ValueError("No settled stock returns")
    a = np.mean(block, axis=0)
    if not np.isfinite(a).all() or (a[:, 0] < 0.).any() or not np.isclose(a[:, 0].sum(), 1.):
        raise ValueError("Corrupt cross-sectional moments")
    return a[:, :1], a[:, 1:]


def coefficients(rows):
    gram, gain = average(rows)
    same = gain.sum(0)/gram.sum()
    separate = np.divide(gain, gram, out=np.broadcast_to(same, gain.shape).copy(), where=gram > 1.e-10)
    return same, separate


def training(rows, year):
    hold = [r for r in rows if r.date.year == year]
    first, last = min(r.date for r in hold), max(r.maturity for r in hold)
    train = [r for r in rows if r.maturity < first or r.date > last]
    if not train or {r.date.year for r in train} & {year}:
        raise ValueError("Incomplete purged validation split")
    return train, hold


def fit(history, boundary):
    if boundary != pd.Timestamp(boundary.year, 1, 1) or boundary > net.FREEZE:
        raise ValueError("Expected a frozen annual boundary")
    rows = [r for r in history if r.maturity < boundary]
    years = sorted({r.date.year for r in rows})
    if (len(years) < 3 or any(r.maturity <= r.date or r.date.year <= 2015 <= r.maturity.year for r in rows)
            or len({r.date for r in rows}) != len(rows)):
        raise ValueError("Invalid or insufficient learning history")
    top, bottom = np.zeros(STEPS), np.zeros(STEPS)
    for y in years:
        train, hold = training(rows, y)
        base, individual = coefficients(train)
        gap = individual-base
        gram, gain = average(hold)
        top += np.sum(gap*(gain-base*gram), axis=0)
        bottom += np.sum(gap**2*gram, axis=0)
    # 每期只学一个混合比例，约束在两个可解释的预测之间。
    weight = np.clip(np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 1.e-16), 0., 1.)
    base, individual = coefficients(rows)
    result = base+weight*(individual-base)
    records = [dict(cutoff=boundary, last_label=max(r.maturity for r in rows), observations=len(rows),
                    years=len(years), stage=j+1, common=base[j], weight=weight[j],
                    loss_reduction=(2*top[j]*weight[j]-bottom[j]*weight[j]**2)/len(years),
                    **dict(zip(LEGS, result[:, j], strict=True))) for j in range(STEPS)]
    return result, records


def boundary_value(returns, group, count):
    """先按板块名额截断，再按账户总名额截断，价格取最后入选者和首位候补者的中点。"""
    if (not isinstance(count, (int, np.integer)) or count < 2 or returns.shape != group.shape
            or returns.ndim != 1 or not len(returns) or not np.isfinite(returns).all()
            or not np.isin(group, (0, 1, 2)).all()):
        raise ValueError("Invalid marginal name")
    local = np.full(len(returns), -np.inf)
    pool, cap = [], count//2
    for k in np.unique(group):
        mask = group == k
        ranked = np.sort(returns[mask])[::-1]
        pool.extend(ranked[:cap])
        if len(ranked) > cap:
            local[mask] = (ranked[cap-1]+ranked[cap])/2
    ordered = np.sort(pool)[::-1]
    market = (ordered[count-1]+ordered[count])/2 if len(pool) > count else 0.
    return np.maximum(local, market)


def continuation(means, group, count, fee):
    if (means.shape != (len(group), STEPS) or not np.isfinite(means).all()
            or fee < 0 or not np.isfinite(fee)):
        raise ValueError("Invalid holding value")
    value = np.zeros(len(means))
    for j in range(STEPS-1, 0, -1):
        estimate = means[:, j]+value
        value = np.clip(estimate-boundary_value(estimate, group, count), -fee, fee)
    return value


def update(panel, group, gains, rule, capital, fee_bps):
    if rule not in RULES:
        raise ValueError("Unknown holding policy")
    if rule == "guarded":
        return panel
    b, main, mid, forecasts, prices = panel
    new = dict(forecasts)
    for i, (ids, x, coef) in gains.items():
        if rule == "without_size":
            # 仅扣除第一项的显式贡献，不能保证最终持仓与市值无关。
            means = x[:, 1:]@coef[1:]
        else:
            means = x@coef
        z = means[:, 0].copy()
        if rule != "first":
            z += continuation(means, group[ids], unified.count(capital), fee_bps/10_000.)
        old = forecasts[i]
        vector = np.zeros(len(b.codes))
        vector[ids] = z
        new[i] = replace(old, scores={**old.scores, "net": vector})
    return b, main, mid, new, prices
