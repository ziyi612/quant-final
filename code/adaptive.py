"""按已兑现的月度截面更新因子权重，评分只使用信号日已知信息。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FEATURES = ("value_bp", "small_size", "momentum_12_1", "low_volatility",
            "earnings_to_book", "low_traded_value_to_cap", "reversal_21d")
WINDOWS = {"short": (6, 24), "central": (12, 36), "long": (18, 48)}


def centered_rank(x: np.ndarray) -> np.ndarray:
    """截面秩映射到均值 0、标准差 1，缺失盈利信息给中性分。"""
    finite = np.isfinite(x)
    z = np.zeros(len(x))
    if finite.sum() > 1:
        ranks = rankdata(x[finite])
        sd = ranks.std()
        if sd > 0:
            z[finite] = (ranks - ranks.mean()) / sd
    return z


def exposures(bundle, signal) -> tuple[np.ndarray, float]:
    i = signal.index
    ids = np.flatnonzero(signal.eligible)
    pb, pe, mv = (bundle.frames[k].iloc[i].to_numpy()[ids] for k in ("pb", "pe_ttm", "total_mv"))
    # PB / PE_TTM 近似过去十二个月盈利相对账面净资产的比例。
    quality = np.divide(pb, pe, out=np.full_like(pb, np.nan), where=pe > 0)
    # 成交额为千元，总市值为万元。这里衡量成交额相对总市值的大小。
    activity = signal.adv[ids] / (10 * mv)
    price = bundle.marks[i, ids]
    previous = bundle.marks[i - 21, ids]
    recent = np.divide(price, previous, out=np.ones_like(price), where=previous > 0) - 1
    reversal = -recent / np.maximum(signal.volatility[ids] * np.sqrt(21), 1e-8)
    raw = np.column_stack((signal.raw[ids], quality, -activity, reversal))
    x = np.column_stack([centered_rank(col) for col in raw.T])
    return x, float(np.isfinite(quality).mean()) if len(ids) else 0.0


def marginal_skill(x: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """每月单独估计偏秩相关的岭回归系数，避免股票多的月份支配结果。"""
    y = centered_rank(realized)
    n, k = x.shape
    return np.linalg.solve(x.T @ x + n * np.eye(k), x.T @ y)


def consensus(history: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """两段证据冲突时保留先验。单因子未归一化的倍率始终在 0.5 到 2 之间。"""
    if len(history) < fast:
        return np.full(len(FEATURES), 1 / len(FEATURES))

    def evidence(rows):
        # 稳健中心限制极端月份的影响。该量仅用于收缩，不作显著性检验。
        center = np.median(rows, axis=0)
        spread = 1.4826 * np.median(np.abs(rows - center), axis=0)
        return np.tanh(np.sqrt(len(rows)) * center / (2 * spread + 1e-8))

    a, b = evidence(history[-fast:]), evidence(history[-slow:])
    tilt = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)
    raw = np.exp2(tilt)
    return raw / raw.sum()


@dataclass
class Forecast:
    scores: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]
    quality_coverage: float


def anchored_score(signal, x: np.ndarray, learned: np.ndarray) -> tuple[np.ndarray, float]:
    """创新信号只取四个已有风格不能线性解释的部分。

    用当月截面做投影，不用收益标签。核心权重向等权收缩一半，
    三个辅助特征合计获得相当于一个核心因子的预算，不放大低方差残差。
    """
    core = signal.z[signal.eligible]
    controls = np.column_stack((np.ones(len(x)), core))
    extra = x[:, 4:]
    residuals = extra - controls @ np.linalg.lstsq(controls, extra, rcond=None)[0]
    core_weights = 0.5 * (learned[:4] / learned[:4].sum() + 0.25)
    blend = residuals @ (learned[4:] / learned[4:].sum())
    score = np.zeros(len(signal.eligible))
    score[signal.eligible] = core @ core_weights + 0.25 * blend
    error = np.max(np.abs(controls.T @ blend), initial=0.0) / max(len(x), 1)
    return score, float(error)


def market_breadth(bundle, signal, windows=(63, 126, 252)):
    """到信号日为止，对所有合格股票计算各窗口累计涨幅为正的比例。"""
    ids = np.flatnonzero(signal.eligible)
    i = signal.index
    current = bundle.marks[i, ids]
    rates = [np.mean(current > bundle.marks[i - n, ids]) for n in windows] if len(ids) else [0.]
    breadth = float(np.median(rates))
    # 半数以上股票走强时满仓。仅在弱市收缩，半仓为下限。
    return breadth, float(np.clip(2 * breadth, 0.5, 1.0))


def peer_score(bundle, signal, groups=5, *, trend=None):
    """按信号日总市值分组，在同等规模的股票之间比较质量、估值和交易拥挤。

    四个维度等预算。价值兼看账面和盈利，防御兼看价格和成交额，
    趋势跳过最近一个月。全市场分数和组内分数各占一半以降低分组边界的影响。
    """
    ids = np.flatnonzero(signal.eligible)
    i = signal.index
    score = np.zeros(len(signal.eligible))
    if not len(ids):
        return score
    pe = bundle.frames["pe_ttm"].iloc[i].to_numpy()[ids]
    mv = bundle.frames["total_mv"].iloc[i].to_numpy()[ids]
    earnings = np.divide(1., pe, out=np.full_like(pe, np.nan), where=pe > 0)
    momentum = signal.raw[ids, 2] if trend is None else np.asarray(trend, dtype=float)
    if momentum.shape != ids.shape or not np.isfinite(momentum).all():
        raise ValueError("Invalid trend for eligible securities")
    characteristics = np.column_stack((signal.raw[ids, 0], earnings, signal.raw[ids, 3],
                                       -signal.adv[ids] / mv, momentum))
    global_ranks = np.column_stack([centered_rank(x) for x in characteristics.T])
    local_ranks = np.empty_like(global_ranks)
    for group in np.array_split(np.argsort(mv, kind="stable"), groups):
        local_ranks[group] = np.column_stack([centered_rank(x) for x in characteristics[group].T])
    bp, ep, stable, quiet, trend = ((global_ranks + local_ranks) / 2).T
    size = centered_rank(-mv)
    score[ids] = (size + (bp + ep) / 2 + (stable + quiet) / 2 + trend) / 4
    return score


def local_percentile(values: np.ndarray, size: np.ndarray, groups: int = 5) -> np.ndarray:
    """每只股票和按规模相邻的约 1/5 股票比较，中秩处理并列，缺失赋中性。

    同一市值的股票共享窗口中心。两端窗口平移，保证局部比较的样本数不缩小。
    """
    if groups <= 0 or len(values) != len(size) or not np.isfinite(size).all():
        raise ValueError("Invalid size neighbourhood")
    n = len(values)
    if not n:
        return np.empty(0)
    width = (n + groups - 1) // groups
    order = np.argsort(size, kind="stable")
    v = values[order]
    start = np.clip(np.floor(rankdata(size[order]) - (width+1)/2).astype(int), 0, n-width)
    peers = np.lib.stride_tricks.sliding_window_view(v, width)[start]
    count = np.isfinite(peers).sum(axis=1)
    # 比例从 0 到 1，缺失观测不占分母。每行包含自身。
    less = np.count_nonzero(peers < v[:, None], axis=1)
    ties = np.count_nonzero(peers == v[:, None], axis=1)
    rank = np.divide(less + 0.5 * ties, count, out=np.zeros(n), where=count > 0)
    rank[~np.isfinite(v)] = np.nan
    result = np.empty(n)
    result[order] = centered_rank(rank)
    return result


def sliding_scores(bundle, signal) -> dict[str, np.ndarray]:
    """连续市值邻域，并比较去掉任意一个风格后选股依据是否依然充分。

    所有权重和邻域宽度在比较前固定，无收益拟合。去一项后的四个均分中，
    最低分等于删去最大贡献项后的均分。与原四项均分各取一半。
    """
    ids = np.flatnonzero(signal.eligible)
    i = signal.index
    mv = bundle.frames["total_mv"].iloc[i].to_numpy()[ids]
    pe = bundle.frames["pe_ttm"].iloc[i].to_numpy()[ids]
    ep = np.divide(1., pe, out=np.full_like(pe, np.nan), where=pe > 0)
    columns = (signal.raw[ids, 0], ep, signal.raw[ids, 3], -signal.adv[ids]/mv, signal.raw[ids, 2])
    bp, ep, stable, quiet, trend = [(centered_rank(x) + local_percentile(x, mv)) / 2 for x in columns]
    blocks = np.column_stack((centered_rank(-mv), (bp+ep)/2, (stable+quiet)/2, trend))
    plain = blocks.mean(axis=1)
    floor = (blocks.sum(axis=1) - blocks.max(axis=1)) / 3
    scores = {}
    for name, value in (("sliding", plain), ("deletion", (plain+floor)/2)):
        scores[name] = np.zeros(len(signal.eligible))
        scores[name][ids] = value
    return scores


def walk_forward(bundle, signals, cfg, masks, label_fn):
    """先计入已到期的标签，再生成本月打分。最后一个未执行信号也保留。"""
    history = deque(maxlen=max(slow for _, slow in WINDOWS.values()))
    pending = deque()
    pending_signal = None
    forecasts, rows = {}, []
    smoothed = {}
    prior_pool = np.zeros(len(bundle.codes), dtype=bool)
    for s in signals:
        while pending and pending[0][0] <= s.index:
            end, prev, x0 = pending.popleft()
            if prev.execute_index >= end or end > s.index:
                raise ValueError("Invalid training interval")
            y, _, _ = label_fn(bundle, prev, end, cfg, masks[prev.execute_index])
            history.append((prev.index, end, marginal_skill(x0, y[prev.eligible])))

        x, coverage = exposures(bundle, s)
        skill = np.array([h[2] for h in history])
        weights = {"fixed": np.full(len(FEATURES), 1 / len(FEATURES))}
        scores = {}
        for key, (fast, slow) in WINDOWS.items():
            weights[key] = consensus(skill, fast, slow)
            rows.append({"signal_date": s.date, "window": key, "fast_months": fast,
                         "slow_months": slow, "matured_months": min(len(history), slow),
                         "first_training_signal": bundle.dates[history[-min(len(history), slow)][0]]
                         if history else pd.NaT,
                         "last_label_end": bundle.dates[history[-1][1]] if history else pd.NaT,
                         "quality_coverage": coverage, **dict(zip(FEATURES, weights[key]))})
        for key, w in weights.items():
            score = np.zeros(len(bundle.codes))
            score[s.eligible] = x @ w
            scores[key] = score
        # 只平滑连续入池股票。离池后重新入池不继承过期分数。
        for key in WINDOWS:
            current, orthogonality_error = anchored_score(s, x, weights[key])
            if orthogonality_error > 1e-9:
                raise ArithmeticError("Residual exposure is not orthogonal to controls")
            if key == "central":
                scores["anchor_raw"] = current
            continuous = s.eligible & prior_pool
            blended = current.copy()
            if key in smoothed:
                blended[continuous] = 0.5 * (current[continuous] + smoothed[key][continuous])
            smoothed[key] = blended
            scores["anchor_" + key] = blended
        for groups in (1, 3, 5, 10):
            scores[f"peer{groups}"] = peer_score(bundle, s, groups)
        prior_pool = s.eligible
        forecasts[s.index] = Forecast(scores, weights, coverage)
        # 上一期从上次成交收盘起算，到本次成交收盘才完整兑现。
        # 本次成交在信号日之后，所以这段收益在本次评分时仍不可见。
        if s.execute_index is not None and pending_signal is not None:
            prev, x0 = pending_signal
            if prev.eligible.sum() >= 20:
                pending.append((s.execute_index, prev, x0))
        pending_signal = (s, x) if s.execute_index is not None else None
    return forecasts, pd.DataFrame(rows)


def risk_budget(bundle, signal, selected, weights, cfg):
    """用候选篮子的两段历史波动率控制总仓位，不借款、不做空。"""
    if not len(selected):
        return 0.0, np.nan
    end = signal.index + 1
    p = bundle.marks[end - 253:end, selected]
    if len(p) != 253 or (p <= 0).any():
        raise ValueError("A complete year of prices is required for the risk budget")
    returns = (p[1:] / p[:-1] - 1) @ weights
    risk = max(np.std(returns[-63:], ddof=1), np.std(returns, ddof=1)) * np.sqrt(cfg["annual_trading_days"])
    scale = min(1.0, cfg["annual_risk_budget"] / risk) if risk > 0 else 1.0
    return float(scale), float(risk)


def trade_limits(adv: np.ndarray, initial_capital: float, participation: float) -> np.ndarray:
    """限额按初始净值单位表示，随实际组合资产增长而变得更紧。"""
    valid = np.isfinite(adv) & (adv > 0)
    return np.where(valid, adv * 1000 * participation / initial_capital, 0.0)
