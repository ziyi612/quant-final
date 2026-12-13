"""用其他两组证券已经实现的持有期收益学习排序。依赖 scikit-learn 1.8.0。

训练只取原月末样本，信号日在 t，使用 t+1 收盘到 t+22 收盘的相对收益和
这 21 个交易日内相对建仓价的最低收益。退市按全损做保守代理。训练目标不是
成交模拟。策略账户仍逐笔处理现金、停牌、容量、费用和交易延迟。
每个代码只有一个固定分组，建模前去掉该组所有收益，再计算其余组的月度目标。
特征的横截面相对位置与市场指标允许使用当天所有合格证券的已知信息。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import numpy as np
import pandas as pd

import rotation

N_GROUPS = 3
FREEZE = pd.Timestamp("2020-01-01")
FEATURES = ("book", "size", "trend", "stability", "amount", "turnover", "attention", "supply",
            "profit", "impulse", "location", "quiet", "working", "operating", "r5", "r21", "r63",
            "distance", "compression", "best", "worst", "relative_vol", "beta", "tail",
            "skew", "persistence", "impact")


def group_codes(codes):
    """使用完整证券代码（含交易所后缀）的稳定哈希，和收益、行号及随机种子无关。"""
    def number(x):
        return int.from_bytes(hashlib.sha256(str(x).encode("ascii")).digest()[:8], "little") % N_GROUPS
    return np.array([number(x) for x in codes], dtype=np.int8)


def features(prices, raw, adv, first, second):
    """最多一年历史，不输入日期、交易所、代码或分组号。缺失财报对应中性秩。"""
    n = len(adv)
    if (prices.shape != (253, n) or not np.all(np.isfinite(prices) & (prices > 0))
            or raw.shape != (n, 4) or first.shape != (n, 3) or second.shape != (n, 5)
            or not np.all(np.isfinite(adv) & (adv > 0)) or not np.isfinite(raw).all() or not n):
        raise ValueError("Invalid duration, price, or feature alignment")
    daily = np.diff(np.log(prices), axis=0)
    recent = daily[-63:]
    market = np.median(recent, axis=1, keepdims=True)
    z = recent-market
    vol = z.std(axis=0)
    beta = np.mean((recent-recent.mean(0))*(market-market.mean()), axis=0)/(np.var(market)+1e-10)
    # 当全体均值明显低于中位数时，衡量个股对左尾的敏感度。
    excess = z.mean(1)
    tail = z[excess <= np.quantile(excess, .2)].mean(0)
    r5, r21, r63 = (daily[-k:].sum(0) for k in (5, 21, 63))
    compression = np.log((recent[-21:].std(0)+1e-8)/(daily.std(0)+1e-8))
    xs = np.column_stack([raw, -adv, -adv*np.exp(raw[:, 1]), first, second, r5, r21, r63,
                          np.log(prices[-1]/prices[-126:].max(0)), compression,
                          np.max(recent[-21:], 0), np.min(recent[-21:], 0), vol, beta, tail,
                          np.mean(z**3, axis=0)/(vol**3+1e-9), np.sum(np.sign(z), axis=0),
                          np.mean(np.abs(recent), axis=0)/np.maximum(adv, 1.)])
    if xs.shape != (n, len(FEATURES)) or np.isinf(xs).any():
        raise ValueError("Invalid learning features")
    return np.stack([rotation.ranks(c) for c in xs.T], axis=1).astype(np.float32)


@dataclass(frozen=True)
class Sample:
    date: pd.Timestamp
    groups: np.ndarray
    x: np.ndarray


@dataclass(frozen=True)
class Label:
    case: Sample
    known: pd.Timestamp
    returns: np.ndarray
    worst: np.ndarray


def sample(b, s, inputs, groups):
    ids = np.flatnonzero(s.eligible)
    i = s.index
    if i < 252 or s.date != b.dates[i] or s.execute_index != i+1 or s.date.year > 2025:
        raise ValueError("Invalid score session")
    x = features(b.marks[i-252:i+1, ids], s.raw[ids], s.adv[ids], inputs.features[i], inputs.secondary[i])
    return Sample(s.date, groups[ids], x)


def label(b, s, case):
    first, last = s.index+1, s.index+22
    if last >= len(b.dates) or b.dates[last] >= FREEZE:
        return None
    if s.date != case.date or s.date != b.dates[first-1] or s.eligible.sum() != len(case.groups):
        raise ValueError("Misaligned training month")
    names = np.flatnonzero(s.eligible)
    price = b.marks[first:last+1, names]
    if not (price[0] > 0).all() or not np.isfinite(price).all():
        raise ValueError("Missing close in training window")
    path = price/price[[0]]-1
    known = b.dates[last]
    path[-1, b.out[names] <= np.datetime64(known.date())] = -1.
    return Label(case, known, path[-1].astype(float), path.min(0))


def design(months, group, start):
    """先剔除目标组再形成收益排名，每月总权重相同，避免后期证券数量增多改变权重。"""
    if group not in range(N_GROUPS) or start > FREEZE or start != pd.Timestamp(start.year, 1, 1):
        raise ValueError("Invalid prediction boundary")
    xx, yy, ww, dates = [], [], [], []
    previous = None
    for a in months:
        if a.known >= start:
            continue
        if a.known <= a.case.date or (previous is not None and a.case.date <= previous):
            raise ValueError("Duplicate or reversed training dates")
        previous = a.case.date
        take = a.case.groups != group
        r, worst = a.returns[take], a.worst[take]
        if len(r) < 100:
            continue
        if (not np.isfinite(r).all() or not np.isfinite(worst).all() or (worst > r).any()
                or (worst < -1).any() or (worst > 0).any()):
            raise ValueError("Invalid realized labels")
        excess = (r-np.median(r)).clip(-.25, .25)
        adjusted = excess/max(.04, 5*np.median(abs(excess)))
        target = .5*adjusted+.25*rotation.ranks(r)+.25*rotation.ranks(worst)
        xx.append(a.case.x[take])
        yy.append(target-target.mean())
        ww.append(np.full(len(r), 1./len(r)))
        dates.append(a.known)
    if len(xx) < 24:
        raise ValueError("Insufficient realized months")
    w = np.concatenate(ww)
    return np.concatenate(xx), np.concatenate(yy), w/w.mean(), dates


class Learner:
    """每年首日以前的月度结果更新一次，2020 年起一直复用同三份模型。"""

    def __init__(self):
        self.history = []
        self.models = {}
        self.fits = []

    def predict(self, cases):
        from sklearn import __version__
        from sklearn.ensemble import HistGradientBoostingRegressor
        from threadpoolctl import threadpool_limits

        if not cases or len({a.date for a in cases}) != len(cases):
            raise ValueError("Expected distinct decision dates")
        for a in cases:
            if (not np.isin(a.groups, np.arange(N_GROUPS)).all()
                    or a.x.shape != (len(a.groups), len(FEATURES)) or not np.isfinite(a.x).all()):
                raise ValueError("Invalid prediction rows")
        result = {a.date: np.full(len(a.groups), np.nan) for a in cases}
        # 只在本次训练、预测时限制并行度，减少平台相关的浮点并行归约差异。
        with threadpool_limits(limits=1):
            for year in sorted({min(a.date.year, FREEZE.year) for a in cases}):
                items = [a for a in cases if min(a.date.year, FREEZE.year) == year]
                for g in range(N_GROUPS):
                    key = year, g
                    if key not in self.models:
                        boundary = pd.Timestamp(year, 1, 1)
                        x, y, w, dates = design(self.history, g, boundary)
                        model = HistGradientBoostingRegressor(
                            loss="squared_error", learning_rate=.08, max_iter=64, max_leaf_nodes=8, max_bins=63,
                            min_samples_leaf=256, l2_regularization=100., random_state=321, early_stopping=False)
                        self.models[key] = model.fit(x, y, sample_weight=w)
                        self.fits.append(dict(year=year, excluded=g, labels=len(y), months=len(dates),
                                              first_known=min(dates), last_known=max(dates),
                                              boundary=boundary, sklearn=__version__))
                    rows = [a.x[a.groups == g] for a in items]
                    if not sum(map(len, rows)):
                        continue
                    values = self.models[key].predict(np.concatenate(rows))
                    parts = np.split(values, np.cumsum([len(r) for r in rows])[:-1])
                    for a, v in zip(items, parts, strict=True):
                        result[a.date][a.groups == g] = v
        if any(not np.isfinite(a).all() for a in result.values()):
            raise ArithmeticError("Missing out-of-fold predictions")
        return result


def observe(learner, panel, inputs, calendar):
    """只允许常规月末标签入库，错日与月中只预测。"""
    b, main, mid = panel[:3]
    groups = group_codes(b.codes)
    allowed = {s.index for s in main} if calendar in ("crisis", "archive", "regular") else set()
    samples = []
    for s in sorted(main+mid, key=lambda x: x.index):
        if calendar == "crisis" and s.index not in allowed:
            continue
        a = sample(b, s, inputs, groups)
        if s.index in allowed:
            outcome = label(b, s, a)
            if outcome is not None:
                learner.history.append(outcome)
        if calendar != "crisis":
            samples.append(a)
    return samples


def score(panel, samples, predictions):
    """学习分与原有固定规则分各占一半。两边都按当天合格公司标准化。"""
    b, main, mid, fs, px = panel
    output, diagnostics = {}, []
    for s, a in zip(sorted(main+mid, key=lambda x: x.index), samples, strict=True):
        if s.date != a.date or s.eligible.sum() != len(a.groups):
            raise ValueError("Invalid cross-fit score date or universe")
        i = s.index
        old = rotation.standard(fs[i].scores["pressure"][s.eligible])
        new = rotation.standard(predictions[s.date])
        values = {}
        for model, value in [("crossfit", .5*(old+new)), ("prior", old), ("learned", new)]:
            signal = np.zeros(len(b.codes))
            signal[s.eligible] = rotation.standard(value)
            values[model] = signal
        output[i] = replace(fs[i], scores=values)
        numbers = np.bincount(a.groups, minlength=N_GROUPS)
        diagnostics.append(dict(signal_date=s.date, year=min(s.date.year, FREEZE.year), eligible=len(new),
                                group0=numbers[0], group1=numbers[1], group2=numbers[2],
                                score_correlation=float(np.mean(old*new))))
    return (b, main, mid, output, px), pd.DataFrame(diagnostics)


def restrict(panel, group):
    """分组回测。市场广度和横截面排名仍按全市场计算，两方只能买同组证券。"""
    if group not in range(N_GROUPS):
        raise ValueError("Invalid restricted account")
    b, main, mid, fs, prices = panel
    included = group_codes(b.codes) == group

    def eligible(s):
        return replace(s, eligible=s.eligible & included)

    return b, list(map(eligible, main)), list(map(eligible, mid)), fs, prices
