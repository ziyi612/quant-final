"""从盘中价格变化估计原评分以外的一个月收益。试验入口 python run.py --flow。

前收盘可见的连续成交量和价格汇总见 flow_inputs。按证券代码散列分成两半，
分别将四个占比的截面秩对原分数、市场与规模组、成交额、风险和近期收益取残差。
每边的模型只用另一边在 2016–2019 年已结算的 21 日收益。旧评分和风控保持原口径，
没有对其重新分样本。不同证券同受市场冲击，两个半组并非独立样本。

月末、月中、错日历分别估计。在每个日历中依次剔除一个信号年，余下至少两年。
截面标准化后各日期等权，用单位矩阵作岭罚项，不选择表现最好的日历或罚项。
若全部估计同向，取绝对值最小的预测，再在不改方向、不放大任何预测的条件下
恢复截面正交性。只给原净收益预测加上估计值，不改变风险预算与调仓机制。
正交仅针对预测向量。排序、费用、持仓和交易约束会让最终持仓出现风格偏移。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import earnings
import flow_inputs
import net_portfolio as net


DIM = len(flow_inputs.FIELDS)
CALENDARS = ("regular", "mid", "jitter")


def split(names):
    """固定、与行情无关。加入新股票不改变原分组。"""
    return np.array([hashlib.sha256(str(x).encode("ascii")).digest()[0] & 1 for x in names])


def standard(raw):
    x = raw-raw.mean(0)
    return x/np.maximum(1.e-10, x.std(0))


def design(values, observed, raw, group, adv, vol, recent, old):
    n = len(observed)
    if (not n or values.shape != (n, DIM) or raw.shape != (n, 4)
            or not group.shape == adv.shape == vol.shape == recent.shape == old.shape == observed.shape == (n,)
            or not np.isfinite(values).all() or np.isinf(raw).any()
            or not np.isfinite([raw[:, 1], adv, vol, group, old, observed]).all()
            or not ((observed > 0) & (observed <= flow_inputs.LENGTH)).all()
            or not ((adv > 0.) & (vol >= 0.)).all() or not np.isin(group, (0, 1, 2)).all()):
        raise ValueError("Invalid equity cross-section")
    size = raw[:, 1]
    bucket = np.argsort(np.argsort(-size, kind="stable"))*5//n
    cells = np.eye(15)[group.astype(int)*5+bucket]
    change = np.where(np.isfinite(recent), recent, np.nan)
    controls = np.column_stack([earnings.rank(raw), size, np.log(adv), np.log(np.maximum(vol, .0001)),
                                change, old, observed])
    controls = np.where(np.isfinite(controls), controls, np.nan_to_num(np.nanmedian(controls, axis=0)))
    basis = np.column_stack([cells, standard(controls)])
    q, singular, _ = np.linalg.svd(basis, full_matrices=False)
    q = q[:, singular > singular[0]*1.e-10]
    ranked = standard(earnings.rank(values.astype(float)))
    x = ranked-q@(q.T@ranked)
    if not np.isfinite(x).all() or np.max(np.abs(q.T@x)) > 1.e-8:
        raise ArithmeticError("Intraday features not neutral")
    return x, q


def neutral(proposal, q):
    """把向量投影到逐项区间与列空间正交补的交集。零始终是可行解。"""
    if (proposal.ndim != 1 or q.ndim != 2 or len(proposal) != len(q)
            or not np.isfinite(proposal).all() or not np.isfinite(q).all()):
        raise ValueError("Invalid neutrality problem")
    scale = np.max(np.abs(proposal), initial=0.)
    if not scale or not q.shape[1]:
        return proposal.copy()
    c = proposal/scale
    low, high = np.minimum(c, 0.), np.maximum(c, 0.)

    def dual(lam):
        t = q@lam
        z = np.clip(c-t, low, high)
        return -.5*np.sum((z-c)**2)-t@z, -(q.T@z)

    sol = minimize(dual, np.zeros(q.shape[1]), jac=True, method="L-BFGS-B",
                   options={"ftol": 1.e-15, "gtol": 1.e-11, "maxiter": 500})
    if np.max(np.abs(sol.jac)) > 1.e-7:
        sol = minimize(dual, sol.x, jac=True, method="BFGS", options={"gtol": 1.e-11, "maxiter": 500})
    result = np.clip(c-q@sol.x, low, high)
    if not np.isfinite(result).all() or np.max(np.abs(q.T@result)) > 1.e-6:
        raise ArithmeticError("Could not restore neutral exposure")
    return result*scale


@dataclass(frozen=True)
class Observation:
    date: pd.Timestamp
    maturity: pd.Timestamp
    calendar: str
    fold: int
    gram: np.ndarray
    gain: np.ndarray


def labels(b, s, ids):
    """只供构造历史样本与事后单独核算，不参与当期截面处理。"""
    i = s.index
    end = b.dates[i+22]
    y = b.marks[i+22, ids]/b.marks[i+1, ids]-1.
    y[b.out[ids] <= np.datetime64(end.date())] = -1.
    if not np.isfinite(y).all() or (y < -1.).any() or not s.date < b.dates[i+1] < end:
        raise ValueError("Incomplete forward labels")
    return np.clip(y-np.median(y), -.25, .25)


def chunks(panel, group, archive, s, assignment):
    b, _, _, forecasts, _ = panel
    dates, names, values, counts = archive
    n, i = len(names), s.index
    if (not np.array_equal(names, b.codes[:n]) or len(group) != n or len(b.codes) != n+2
            or len(assignment) != n or i < 21 or s.execute_index != i+1 or s.date != b.dates[i]):
        raise ValueError("Unaligned equity inputs")
    idx = dates.get_loc(s.date)
    observed = counts[idx]
    for k in range(2):
        ids = np.flatnonzero(s.eligible[:n] & (observed > 0) & (assignment == k))
        if not len(ids):
            continue
        old = forecasts[i].scores["net"][ids]
        recent = b.marks[i, ids]/b.marks[i-21, ids]-1.
        x, q = design(values[idx, ids], observed[ids], s.raw[ids], group[ids], s.adv[ids],
                      s.volatility[ids], recent, old)
        yield k, ids, x, q


def historical(panel, group, archive, primary):
    """收益结束日必须在冻结日之前。拟合时还会按当时可用记录截断。"""
    b, main, mid = panel[:3]
    if primary not in ("regular", "jitter") or (primary == "jitter" and mid):
        raise ValueError("Unexpected estimation calendar")
    assignment = split(archive[1])
    result = []
    for calendar, signals in ((primary, main), ("mid", mid)):
        for s in signals:
            if s.date.year < 2016 or s.index+22 >= len(b.dates) or b.dates[s.index+22] >= net.FREEZE:
                continue
            for fold, ids, x, q in chunks(panel, group, archive, s, assignment):
                y = labels(b, s, ids)
                result.append(Observation(s.date, b.dates[s.index+22], calendar, fold,
                                          x.T@x/len(ids), x.T@y/len(ids)))
    return result


def fit(history, day, fold):
    if fold not in (0, 1):
        raise ValueError("Unexpected prediction group")
    boundary = min(pd.Timestamp(day.year, 1, 1), net.FREEZE)
    settled = [m for m in history if m.fold == 1-fold and m.maturity < boundary]
    if (len({(m.calendar, m.date) for m in settled}) != len(settled)
            or any(m.calendar not in CALENDARS or m.date.year < 2016 or m.date >= m.maturity
                   or m.gain.shape != (DIM,) or m.gram.shape != (DIM, DIM)
                   or not np.isfinite(m.gram).all() or not np.isfinite(m.gain).all() for m in settled)):
        raise ValueError("Bad calibration sample")
    years = sorted({m.date.year for m in settled})
    rows = []
    for calendar in CALENDARS:
        for skip in years:
            pool = [m for m in settled if m.calendar == calendar and m.date.year != skip]
            if len({m.date.year for m in pool}) < 2:
                return []
            gram = np.mean([m.gram for m in pool], axis=0)
            gain = np.mean([m.gain for m in pool], axis=0)
            coeff = np.linalg.solve(gram+np.eye(DIM), gain)
            rows.append(dict(cutoff=boundary, target_fold=fold, source_fold=1-fold, source=calendar,
                             omit=skip, observations=len(pool), last_label=max(m.maturity for m in pool),
                             **dict(zip(flow_inputs.FIELDS, coeff, strict=True))))
    return rows


def agree(x, coefficients):
    if not len(coefficients):
        return np.zeros(len(x))
    predictions = x@coefficients.T
    return np.maximum(predictions.min(1), 0.)+np.minimum(predictions.max(1), 0.)

def augment(panel, group, archive, history, start, end):
    b, main, mid, forecasts, prices = panel
    revised, audit, models = dict(forecasts), [], {}
    assignment = split(archive[1])
    for s in sorted(list(main)+list(mid), key=lambda t: t.index):
        if not pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end):
            continue
        f = forecasts[s.index]
        vector = f.scores["net"].copy()
        for k, ids, x, q in chunks(panel, group, archive, s, assignment):
            key = min(s.date.year, net.FREEZE.year), k
            if key not in models:
                models[key] = fit(history, s.date, k)
            rows = models[key]
            coef = np.array([[r[c] for c in flow_inputs.FIELDS] for r in rows])
            proposal = agree(x, coef)
            delta = neutral(proposal, q)
            vector[ids] += delta
            audit.append(dict(signal_date=s.date, fold=k, fits=len(rows),
                              eligible=int((s.eligible[:-2] & (assignment == k)).sum()), observed=len(ids),
                              agreed=int(np.count_nonzero(proposal)), revised=int((np.abs(delta) > 1.e-12).sum()),
                              proposal_sd=proposal.std(), correction_sd=delta.std(), max_change=np.abs(delta).max(),
                              max_projection=np.abs(q.T@delta).max()))
        revised[s.index] = replace(f, scores={**f.scores, "net": vector})
    coefficients = [r for model in models.values() for r in model]
    return (b, main, mid, revised, prices), pd.DataFrame(audit), pd.DataFrame(coefficients)


def measure(panel, revised, start, end):
    """计算事后单期边际解释力。使用所有合格股票，未覆盖的调整记零，不当成交收益。"""
    b, main, mid, forecasts, _ = panel
    rows = []
    for label, signals in (("primary", main), ("mid", mid)):
        for s in signals:
            i = s.index
            if (b.dates[s.execute_index] < pd.Timestamp(start) or i+22 >= len(b.dates)
                    or b.dates[i+22] > pd.Timestamp(end)):
                continue
            ids = np.flatnonzero(s.eligible[:-2])
            y = labels(b, s, ids)
            old = forecasts[i].scores["net"][ids]
            new = revised[3][i].scores["net"][ids]
            delta = new-old
            rms = np.sqrt(np.mean(delta**2))
            correction = delta/rms if rms > 1.e-12 else np.zeros_like(delta)
            rows.append(dict(signal_date=s.date, maturity=b.dates[i+22], schedule=label, names=len(ids),
                             old_mse=np.mean((y-old)**2), new_mse=np.mean((y-new)**2),
                             old_slope=np.mean(standard(old)*y), added_slope=np.mean(correction*y),
                             new_slope=np.mean(standard(new)*y), correction_rms=rms))
    return pd.DataFrame(rows)
