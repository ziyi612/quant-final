"""从历史联动关系衡量近期相对强弱与波动。仅在信号日计算，截面限当日合格股。"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from adaptive import centered_rank


def links(history):
    """相关性只用较早的 231 天估计，不让最近一月的背离改变近邻身份。

    对每日收益减去当日截面中位数后，对每只股票沿时间去均值并把离群值截到三倍标准差。
    只保留正相关的近邻，数量为合格数平方根向上取整。边界上同相关的证券均分余下名额。
    没有正相关近邻时以市场中位数为参照。权重不含未来标签。
    """
    if history.ndim != 2 or len(history) != 231 or not np.isfinite(history).all() or not history.shape[1]:
        raise ValueError("Expected 231 complete days of residual returns")
    n = history.shape[1]
    z = np.clip((history-history.mean(0))/(history.std(0)+1e-10), -3., 3.)
    z -= z.mean(0)
    z /= np.maximum(np.linalg.norm(z, axis=0), 1e-8)
    corr = z.T @ z
    np.fill_diagonal(corr, 0.)
    k = int(np.ceil(np.sqrt(n)))
    boundary = np.maximum(0., np.partition(corr, n-k, axis=1)[:, n-k, None])
    above = corr > boundary
    ties = (corr == boundary) & (corr > 0)
    part = (k-above.sum(1))/np.maximum(1, ties.sum(1))
    corr *= above + ties*part[:, None]
    totals = corr.sum(1)
    corr /= np.where(totals > 0, totals, 1.)[:, None]
    return csr_matrix(corr)


def features(prices):
    """最后一行为当日估值。返回近五日相对落后、近六十三日相对稳定两个截面标准秩。"""
    if (prices.ndim != 2 or len(prices) != 253 or not prices.shape[1]
            or not np.isfinite(prices).all() or (prices <= 0).any()):
        raise ValueError("Expected 253 complete price marks")
    r = np.diff(np.log(prices), axis=0)
    r -= np.median(r, axis=1)[:, None]
    matrix = links(r[:-21])
    spread = r - (matrix @ r.T).T
    scale = spread[:-21].std(0) + 1e-8
    short = -spread[-5:].sum(0)/scale
    stable = -spread[-63:].std(0)
    return centered_rank(short), centered_rank(stable)


def overlay(prices):
    first, second = features(prices)
    return (first+second)/2
