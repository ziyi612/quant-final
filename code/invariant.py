"""在四种市场环境之间求同一套最保守的增量收益预测。

只用已经结算的月末样本。按之后 21 日市场等权涨跌与小盘相对大盘的
涨跌把训练数据分成四组。环境仅用于划分过去的标签。应用时没有环境分类器，
只用一组固定系数。按年冻结，最后一个可用的月度收益必须早于 2020 年，
训练不使用建仓或结算跨入 2015 年的样本。早期试验和其他模型已看过历史行情。

先按当日交易板块与市值五分位分层，各非空层等权。特征去掉层均值以及
层内可由市值和旧预测线性解释的部分。只对合格池的统计暴露施加正交条件，
入选及成交后的实际仓位仍可偏离。每日损失与持仓限制仍由原账户计算。

各环境损失为该组的平均平方预测误差相对零预测的变化，加单位岭惩罚。
最小化四组损失的最大值。对偶在四个环境的混合概率上求最小上界，
同时用最差环境核对原始目标下界。若无法保证训练目标严格改善则不增加预测。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import earnings
import net_portfolio as net
import rotation


FIELDS = ("book", "trend", "stability", "amount", "week", "month", "quarter", "market_tail",
          "size_tail", "independent_risk", *earnings.FACTORS)
DIM = len(FIELDS)


def orthogonal(z, score, size, groups):
    """按板块、市值层等权，并剔除原有预测与层内连续市值敞口。"""
    n = len(score)
    if (not n or not score.shape == size.shape == groups.shape == (n,) or z.shape != (n, DIM)
            or not np.isfinite([score, size]).all() or not np.isfinite(z).all()
            or not np.isin(groups, [0, 1, 2]).all()):
        raise ValueError("Inconsistent exposures")
    rank = np.argsort(np.argsort(-size, kind="stable"))
    cells = groups.astype(int)*5+rank*5//n
    _, cell, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weights = 1./(len(counts)*counts[cell])
    joint = np.column_stack([rotation.standard(score), rotation.standard(size), z])
    means = np.zeros((len(counts), joint.shape[1]))
    np.add.at(means, cell, joint)
    centered = joint-(means/counts[:, None])[cell]
    basis, features = centered[:, :2], centered[:, 2:]
    factor = np.sqrt(weights[:, None])
    coef = np.linalg.lstsq(basis*factor, features*factor, rcond=None)[0]
    x = features-basis@coef
    if (np.max(np.abs((weights[:, None]*basis).T@x)) > 1.e-8 or abs(weights.sum()-1.) > 1.e-10):
        raise ArithmeticError("Residual factors not orthogonal")
    return x, weights, cells % 5


def design(panel, group, signal, fiscal):
    b, _, _, forecasts, _ = panel
    i = signal.index
    mask = signal.eligible
    p = b.marks[i-252:i+1, mask]
    if (i < 252 or b.dates[i] != signal.date or signal.execute_index != i+1 or mask.sum() < 5
            or not (p > 0.).all() or not np.isfinite(p).all() or not (signal.adv[mask] > 0.).all()):
        raise ValueError("Insufficient trailing data")
    r = p[1:]/p[:-1]-1.
    value, size, trend, stable = signal.raw[mask].T
    market = r.mean(1)
    order = np.argsort(-size, kind="stable")
    cut = len(size)//5
    spread = r[:, order[:cut]].mean(1)-r[:, order[-cut:]].mean(1)
    tail = int(np.ceil(len(market)*.05))
    zm = r[np.argsort(market, kind="stable")[:tail]].mean(0)
    zs = r[np.argsort(spread, kind="stable")[:tail]].mean(0)
    residual_risk = (r[-63:]-market[-63:, None]).std(0)
    raw = np.column_stack([value, trend, stable, signal.adv[mask], p[-1]/p[-6], p[-1]/p[-22], p[-1]/p[-64],
                           zm, zs, residual_risk, fiscal[mask]])
    fs = forecasts[i].scores
    old = fs["pressure" if "pressure" in fs else "net"][mask]
    return orthogonal(earnings.rank(raw), old, size, group[mask])


@dataclass(frozen=True)
class Moment:
    date: pd.Timestamp
    maturity: pd.Timestamp
    state: int
    cov: np.ndarray
    gain: np.ndarray


def historical(panel, groups, reports):
    b, main = panel[:2]
    signals = [s for s in main if s.index+22 < len(b.dates) and b.dates[s.index+22] < net.FREEZE
               and not s.date.year <= 2015 <= b.dates[s.index+22].year]
    if not signals:
        return []
    fiscal, _ = earnings.snapshots(reports, [s.date for s in signals], b.codes)
    history = []
    for s, f in zip(signals, fiscal, strict=True):
        i = s.index
        x, mass, size = design(panel, groups, s, f)
        maturity = b.dates[i+22]
        ret = b.marks[i+22, s.eligible]/b.marks[i+1, s.eligible]-1.
        ret[b.out[s.eligible] <= np.datetime64(maturity.date())] = -1.
        if not np.isfinite(ret).all():
            raise ValueError("Missing monthly outcomes")
        y = np.clip(ret-np.median(ret), -.25, .25)
        state = 2*int(ret.mean() >= 0.)+int(ret[size == 0].mean() >= ret[size == 4].mean())
        history.append(Moment(s.date, maturity, state, (x.T*mass)@x, x.T@(mass*y)))
    return history


def solve(cov, gain):
    """对偶目标为 gᵀH⁻¹g/2。梯度是同一预测在每个环境内的净目标改善。"""
    if (cov.shape != (4, DIM, DIM) or gain.shape != (4, DIM) or not np.isfinite(gain).all()
            or not np.isfinite(cov).all() or not np.allclose(cov, cov.transpose(0, 2, 1))
            or np.linalg.eigvalsh(cov).min() < -1.e-8):
        raise ValueError("Invalid conditional moments")
    hess = cov+np.eye(DIM)

    def dual(p):
        gradient = p@gain
        w = np.linalg.solve(np.tensordot(p, hess, axes=1), gradient)
        value = .5*gradient@w
        improvement = gain@w-.5*(hess@w)@w
        return value, improvement, w

    scale = max(1.e-15, float(np.max(np.abs(gain)))**2)

    def objective(p):
        upper, changes, _ = dual(p)
        return upper/scale, changes/scale

    ans = minimize(objective, np.full(4, .25), method="SLSQP", jac=True, bounds=[(0., 1.)]*4,
                   constraints={"type": "eq", "fun": lambda p: p.sum()-1., "jac": lambda p: np.ones_like(p)},
                   options={"ftol": 1.e-13, "maxiter": 200})
    p = np.clip(ans.x, 0., 1.)
    if not np.isfinite(p).all() or p.sum() <= 0.:
        raise ArithmeticError("Invalid dual weights")
    p /= p.sum()
    upper, improvement, w = dual(p)
    lower = improvement.min()
    if not np.isfinite([upper, lower]).all() or lower > upper+1.e-12:
        raise ArithmeticError("Invalid dual solution")
    if not ans.success or upper-lower > 1.e-6*scale+1.e-13 or lower <= 0.:
        return np.zeros(DIM), p, 0., upper
    return w, p, lower, upper


def fit(history, day, *, pooled=False):
    boundary = min(pd.Timestamp(day.year, 1, 1), net.FREEZE)
    sample = [m for m in history if m.maturity < boundary]
    if (len(sample) < 24 or any(not m.date < m.maturity or m.date.year <= 2015 <= m.maturity.year
                               or m.state not in range(4) for m in sample)
            or any(a.date >= b.date for a, b in zip(sample, sample[1:]))):
        raise ValueError("Missing, duplicated or unseasoned month")
    cases = [[m for m in sample if m.state == k] for k in range(4)]
    counts = np.array([len(part) for part in cases])
    if pooled:
        h = np.mean([m.cov for m in sample], axis=0)+np.eye(DIM)
        g = np.mean([m.gain for m in sample], axis=0)
        weights = np.linalg.solve(h, g)
        p = counts/len(sample)
        lower = upper = .5*g@weights
    elif counts.min() >= 3:
        cov = np.stack([np.mean([m.cov for m in part], axis=0) for part in cases])
        gain = np.stack([np.mean([m.gain for m in part], axis=0) for part in cases])
        weights, p, lower, upper = solve(cov, gain)
    else:
        weights, p, lower, upper = np.zeros(DIM), np.full(4, .25), 0., 0.
    info = dict(boundary=boundary, last_label=max(m.maturity for m in sample), months=len(sample),
                worst=lower, gap=upper-lower, **dict(zip(FIELDS, weights, strict=True)))
    for k in range(4):
        info.update({f"months_{k}": counts[k], f"mass_{k}": p[k]})
    return weights, info


def augment(panel, groups, history, reports, *, pooled=False):
    b, main, mid, fs, prices = panel
    signals = sorted(main+mid, key=lambda s: s.index)
    fiscal, known = earnings.snapshots(reports, [s.date for s in signals], b.codes)
    rows, estimates, scores = [], {}, {}
    for s, values, dates in zip(signals, fiscal, known, strict=True):
        if (dates >= np.datetime64(s.date.date())).any():
            raise ValueError("Premature financial statement")
        year = min(s.date.year, net.FREEZE.year)
        if year not in estimates:
            estimates[year] = fit(history, s.date, pooled=pooled)
        weights, info = estimates[year]
        x, _, _ = design(panel, groups, s, values)
        forecast = fs[s.index]
        alpha = forecast.scores["net"].copy()
        increment = x@weights
        alpha[s.eligible] += increment
        scores[s.index] = replace(forecast, scores={"net": alpha})
        rows.append(dict(signal_date=s.date, dispersion=increment.std(), **info))
    return (b, main, mid, scores, prices), pd.DataFrame(rows)
