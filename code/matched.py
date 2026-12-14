"""在已选名单的交易板块、市值和波动层内择优，运行 python run.py --matched。

先按账户自己的持仓和原净收益模型确定各层名额，再用新增的量价和已披露信息换股。
两次排序各针对一次最终换仓，持有加分代表省下的双边费用，并不重复扣款。
辅助信号只决定候选名单，不进入金额优化。估计收益斜率仍用原信号，剔除穿越
2015 年的标签。用本次拟选名单和原逆波动权重回放过去一季、一年的日冲击，分别
计算对同期合格池等权组合的回撤倍数。二者平均值超过一时，原股票预算除以该值，
再经过金额优化、股基联合风险和两日成交约束。该回放是假设权重固定的风险估计，
不能用于报告实际收益。全部决策只依赖信号日及此前已知资料。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import diversified
import net_portfolio


@dataclass(frozen=True)
class Snapshot:
    date: object
    volatility: np.ndarray
    evidence: np.ndarray
    without_cost: np.ndarray


def observations(panel, inputs, costs):
    """只使用当日合格股票。年波动取前 252 个日收益的总体标准差，含当日。"""
    b, main, mid = panel[:3]
    result = {}
    for s in main+mid:
        i = s.index
        if i < 252 or i in result or b.dates[i] != s.date:
            raise ValueError("Invalid matching date")
        p = b.marks[i-252:i+1, s.eligible]
        if not (np.isfinite(p) & (p > 0.)).all():
            raise ValueError("Missing matching history")
        vol, value, reduced = np.full((3, len(s.eligible)), np.nan)
        vol[s.eligible] = (p[1:]/p[:-1]-1.).std(axis=0)
        value[s.eligible] = diversified.evidence(s, inputs, costs)
        reduced[s.eligible] = diversified.evidence(s, inputs, costs, include_cost=False)
        result[i] = Snapshot(s.date, vol, value, reduced)
    return result


def strata(eligible, market, size, volatility, *, bins=20, split=True):
    """由小到大分层，再在同板块、同层内将波动从低到高等分。并列时沿用代码顺序。"""
    ids = np.flatnonzero(eligible)
    if (eligible.dtype != bool or not market.shape == size.shape == volatility.shape == eligible.shape
            or bins < 1 or not len(ids) or not np.isin(market[ids], (0, 1, 2)).all()
            or not np.isfinite(size[ids]).all() or not np.isfinite(volatility[ids]).all()
            or (volatility[ids] < 0).any()):
        raise ValueError("Invalid matching characteristics")
    group = np.full(len(eligible), -1, dtype=int)
    order = ids[np.argsort(-size[ids], kind="stable")]
    group[order] = market[order]*bins+np.arange(len(ids))*bins//len(ids)
    if split:
        subdivisions = np.zeros_like(group)
        for k in np.unique(group[ids]):
            names = ids[group[ids] == k]
            rank = names[np.argsort(volatility[names], kind="stable")]
            subdivisions[rank] = np.arange(len(rank))*2//len(rank)
        group[ids] = group[ids]*2+subdivisions[ids]
    return group


def choose(original, groups, score, held, fee, evidence):
    """相同分层精确保留名额。没有有效原溢价，或没有增量信息时保留原名单。"""
    eligible = groups >= 0
    if (not score.shape == held.shape == groups.shape == evidence.shape or held.dtype != bool
            or not (np.isfinite(fee) and fee >= 0) or len(original) == 0
            or len(np.unique(original)) != len(original) or (original < 0).any()
            or (original >= len(groups)).any() or not eligible[original].all()
            or not np.isfinite(score[eligible]).all() or not np.isfinite(evidence[eligible]).all()):
        raise ValueError("Invalid selection inputs")
    scale = score[eligible].std()
    result = original.copy()
    if scale > 1.e-12 and evidence[eligible].std() > 1.e-12:
        priority = score+scale*evidence+2.*fee*held
        for bucket in np.unique(groups[original]):
            slots = groups[original] == bucket
            names = np.flatnonzero(groups == bucket)
            rank = np.argsort(-priority[names], kind="stable")
            result[slots] = names[rank[:slots.sum()]]
    if not np.array_equal(groups[result], groups[original]) or len(np.unique(result)) != len(original):
        raise ArithmeticError("Substitution changed risk group counts")
    return result


def drawdown(x):
    """一元起步，连同首个交易日计算全段最大回撤的正值。"""
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (x <= -1.).any():
        raise ValueError("Invalid stress returns")
    y = np.r_[0., np.log1p(x).cumsum()]
    return -np.expm1(np.min(y-np.maximum.accumulate(y)))


def relative_loss(equity, market):
    """拟选股票的单位风险相对合格池等权组合。较低历史损失不提高原有市场仓位。"""
    if equity.shape != (252,) or market.shape != (252,):
        raise ValueError("Expected 252 daily stress observations")
    portfolio = [drawdown(equity[-k:]) for k in (63, 252)]
    broad = [drawdown(market[-k:]) for k in (63, 252)]
    ratios = np.divide(portfolio, np.maximum(broad, 1.e-9))
    return dict(relative_scale=1./max(1., ratios.mean()), portfolio_loss63=portfolio[0],
                portfolio_loss252=portfolio[1], market_loss63=broad[0], market_loss252=broad[1])


def limit(signal, history, target):
    """用当日已知名单和权重回放历史冲击，不回填实际持仓。传入值的末两位为基金。"""
    i = signal.index
    if (i < 252 or history.shape != (i+1, len(target)) or not np.isfinite(target).all()
            or (target < 0).any() or not 0 < target.sum() <= 1.+1.e-10
            or target[-2:].any() or target[~signal.eligible].any() or signal.eligible[-2:].any()):
        raise ValueError("Invalid proposed stock exposure")
    p = history[-253:, signal.eligible]
    if not (np.isfinite(p) & (p > 0.)).all():
        raise ValueError("Missing equity history")
    returns = p[1:]/p[:-1]-1.
    weights = target[signal.eligible]/target.sum()
    audit = relative_loss(returns@weights, returns.mean(axis=1))
    return target*audit["relative_scale"], dict(proposed=target.sum(), **audit)


def break_ties(scores, eligible, held, n, market, fee, volatility, codes):
    """净得分并列时优先取历史波动较低者，只有两者仍相同才按证券代码排序。"""
    if (len(np.unique(codes)) != len(codes) or codes.shape != scores.shape
            or not np.isfinite(volatility[eligible]).all()):
        raise ValueError("Invalid tie-break inputs")
    order = np.lexsort((codes, volatility))
    choice = net_portfolio.select(scores[order], eligible[order], held[order], n, market[order], fee)
    return order[choice]


class Selector:
    def __init__(self, snapshots, cost_bps, codes, *, bins=20, split=True, include_cost=True):
        self.snapshots = snapshots
        self.codes = codes
        self.fee = cost_bps/10000
        self.bins = bins
        self.split = split
        self.include_cost = include_cost
        self.audit = []

    def __call__(self, signal, original, score, eligible, held, market, n):
        x = self.snapshots[signal.index]
        if x.date != signal.date or not np.array_equal(eligible, signal.eligible[:-2]):
            raise ValueError("Mismatched matching date or universe")
        net = score[eligible]+2.*self.fee*held[eligible]
        ties = len(np.unique(net)) < len(net)
        if ties:
            original = break_ties(score, eligible, held, n, market, self.fee, x.volatility, self.codes)
        groups = strata(eligible, market, signal.raw[:-2, 1], x.volatility,
                        bins=self.bins, split=self.split)
        evidence = x.evidence if self.include_cost else x.without_cost
        result = choose(original, groups, score, held, self.fee, evidence)
        replaced = ~np.isin(result, original)
        self.audit.append(dict(signal_date=signal.date, substituted=int(replaced.sum()), tie_break=ties,
                               occupied_groups=len(np.unique(groups[result])),
                               original_volatility=x.volatility[original].mean(),
                               selected_volatility=x.volatility[result].mean(),
                               original_information=evidence[original].mean(),
                               selected_information=evidence[result].mean()))
        return result
