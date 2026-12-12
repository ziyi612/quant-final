"""盘中抛压与振幅稳定性。仅压缩信号日所需的两个横截面原始特征，不保存未来回报。

从本地历史日线重建    python code/pressure.py bars.sqlite data
O H L C P 依次是开高低收和昨收，日内相对卖压 (O-C)/(H-L)。
一字行情无价格方向，停牌无新信息，在 63 日平均中均计零。另用最近 126 个
交易日有报价的相对振幅 (H-L)/P 计算变异系数。少于一半记录不作判断。
两个窗口沿用原来的季度风控和半年度趋势尺度。均为日线代理，不能辨认真实主动买卖。
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from adaptive import centered_rank
from continuation import readonly
from market_data import dated_rows
from midmonth import months
from persistence import calendar_hash
from transfer import period_indices


def features(body, width):
    """输入为信号日及其前 125 个交易日。两个变量均以昨收归一化，缺报记 NaN。"""
    if body.ndim != 2 or width.shape != body.shape or len(body) != 126:
        raise ValueError("Need two aligned 126-day panels")
    valid = np.isfinite(body) & np.isfinite(width) & (width >= 0)
    valid &= np.abs(body) <= width + 1e-7
    good = (valid.sum(0) >= 63) & (valid[-63:].sum(0) >= 32)
    ratio = np.divide(body[-63:], width[-63:], out=np.zeros_like(body[-63:], dtype=float),
                      where=valid[-63:] & (width[-63:] > 0))
    w = np.where(valid, width, 0.)
    count = np.maximum(1, valid.sum(0))
    mean = w.sum(0) / count
    spread = np.sqrt(np.where(valid, (w-mean)**2, 0.).sum(0)/count)
    z = np.stack((ratio.mean(0), -spread/(mean+1e-8)))
    z[:, ~good | (mean <= 0)] = np.nan
    return z


def screens(body, width, indices):
    if any(i < 125 or i >= len(body) for i in indices):
        raise ValueError("Misaligned feature history")
    return np.stack([features(body[i-125:i+1], width[i-125:i+1]) for i in indices])


def extract(db, dates, codes, ix):
    start, stop = dates[0].strftime("%Y-%m-%d"), dates[ix[-1]].strftime("%Y-%m-%d")
    lookup = {s: i for i, s in enumerate(dates.strftime("%Y-%m-%d"))}
    prices = np.full((5, ix[-1]+1, len(codes)), np.nan, np.float32)
    query = ("SELECT date,open,high,low,close,preclose FROM daily_bars WHERE code=? AND adjustflag='3' "
             "AND date BETWEEN ? AND ? AND tradestatus=1 AND volume>0 ORDER BY date")
    for j, code in enumerate(codes):
        name = code[-2:].lower()+"."+code[:6]
        rows = dated_rows(db, query, name, start, stop)
        if rows:
            prices[:, [lookup[r[0]] for r in rows], j] = np.asarray([r[1:] for r in rows], np.float32).T
    op, high, low, close, prior = prices.astype(float)
    prior[prior <= 0] = np.nan
    return screens((op-close)/prior, (high-low)/prior, ix).astype(np.float32)


def panels(data):
    import firstday
    yield from firstday.panels(data)
    with np.load(data/"history.npz", allow_pickle=False) as src:
        dates = pd.DatetimeIndex(src["dates"])
        ix, _ = period_indices(dates, "2005-02-01")
        for m in ("sh", "sz"):
            yield m+"_past", dates, src[m+"_codes"], ix
            subset = dates[dates <= "2015-12-31"]
            codes = src[m+"_codes"][src[m+"_first"] < len(subset)]
            yield m+"_fifth", subset, codes, months(subset, early=True)
        dates = dates[(dates >= "2009-10-01") & (dates <= "2015-12-31")]
    with np.load(data/"chinext_early.npz", allow_pickle=False) as src:
        yield "archive", dates, src["codes"], period_indices(dates, "2011-01-01")[0]
    with np.load(data/"market.npz", allow_pickle=False) as src:
        dates = pd.DatetimeIndex(src["dates"])
    for m, file in (("sh", "market"), ("sz", "transfer"), ("chinext", "chinext")):
        with np.load(data/(file+".npz"), allow_pickle=False) as src:
            yield m, dates, src["codes"], np.union1d(period_indices(dates)[0], months(dates))


def pack(bars, data):
    result = {}
    with closing(readonly(bars)) as db:
        for key, dates, codes, ix in panels(data):
            result[key] = extract(db, dates, codes, ix)
            result[key+"_days"] = dates[ix].to_numpy("datetime64[D]")
            result[key+"_codes"] = codes
            result[key+"_calendar"] = calendar_hash(dates.to_numpy("datetime64[D]"))
    with TemporaryDirectory(dir=data) as folder:
        path = Path(folder)/"pressure.npz"
        np.savez_compressed(path, **result)
        path.replace(data/path.name)


def read(data, key, b, ss, *, path=None):
    with np.load(data/"pressure.npz" if path is None else path, allow_pickle=False) as src:
        x = src[key]
        dates = pd.DatetimeIndex(src[key+"_days"])
        if (not np.array_equal(b.codes, src[key+"_codes"]) or dates.has_duplicates
                or not dates.is_monotonic_increasing or dates[-1] > b.dates[-1]
                or src[key+"_calendar"].item() != calendar_hash(b.dates.to_numpy("datetime64[D]"))
                or x.shape != (len(dates), 2, len(b.codes)) or np.isinf(x).any()
                or (np.abs(x[:, 0]) > 1.000001).any() or (x[:, 1] > 0).any()
                or not np.array_equal(np.isnan(x[:, 0]), np.isnan(x[:, 1]))):
            raise ValueError("Invalid pressure signal panel")
    ix = dates.get_indexer([s.date for s in ss])
    if (ix < 0).any() or (np.diff(ix) <= 0).any() or any(b.dates[s.index] != s.date for s in ss):
        raise ValueError("Missing or unordered pressure signal")
    return x[ix].astype(float)


def conviction(x):
    """两项分别排位，取较弱的一项再排一次。缺失特征保持中性。"""
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("Expected two cross-sectional features")
    good = np.isfinite(x).all(0)
    out = np.zeros(x.shape[1])
    a, b = (centered_rank(v[good]) for v in x)
    out[good] = centered_rank(np.minimum(a, b))
    return out


def overlay(x, eligible, score, holdings=100):
    if (x.shape != (2, len(eligible)) or score.shape != eligible.shape
            or not np.isfinite(score).all() or eligible.dtype != bool or holdings < 1):
        raise ValueError("Invalid base selection or exposure")
    rank = conviction(x[:, eligible])
    # 沿用五组比较。可选股票不多于目标数时关闭，达到五倍时用足一个因子预算。
    strength = np.clip((len(rank)/holdings-1)/4, 0., 1.)
    result = score.copy()
    result[eligible] += .25*strength*rank
    return result


def exposure(value):
    """从原有广度仓位中预留一个单股上限，即目标的 2%。保留原规则的四分之一仓位下限。"""
    if not .25 <= value <= 1.:
        raise ValueError("Invalid prior exposure")
    return max(.25, .98*value)


SHADOWS = ("confirmed", "pressure", "retention")


def votes(signals, returns):
    """每月只用三条独立净值在此信号收盘时已经结算的表现。无跨账户资金转移。

    一个月份仅投一票，选择对数收益减去负收益绝对值之后最高者，同分均分。
    每次新建账户均从等权开始。每项初始一票，最多再回看 12 个完整调仓间隔。
    """
    dates = pd.DatetimeIndex(signals)
    if not len(dates) or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Invalid signal dates")
    paths = [returns[name] for name in SHADOWS]
    idx = paths[0].index
    if (idx.has_duplicates or not idx.is_monotonic_increasing or not len(idx) or idx[0] <= dates[0]
            or any(not s.index.equals(idx) for s in paths) or (idx.get_indexer(dates[1:]) < 0).any()):
        raise ValueError("Inconsistent shadow calendars")
    cuts = idx.searchsorted(dates, side="right")
    ballots, weights = [], {dates[0]: np.full(3, 1/3)}
    for t, day in enumerate(dates[1:]):
        block = np.column_stack([s.iloc[cuts[t]:cuts[t+1]].to_numpy() for s in paths])
        if not len(block) or not np.isfinite(block).all() or (block <= -1).any():
            raise ValueError("Empty or invalid shadow returns")
        logs = np.log1p(block)
        value = (logs+np.minimum(logs, 0)).sum(0)
        top = value >= value.max()-1e-12
        ballots.append(top/top.sum())
        weights[day] = (1+np.sum(ballots[-12:], axis=0))/(3+min(len(ballots), 12))
    return weights


def retain(signal, held, forecasts, spec, cfg, nav):
    """调仓前看旧评分前 N 名中，多少股票的成交限额足够买入一份等权仓位。

    可交易比例同时收缩新增评分、留仓分和额外现金。限额相对当期资产计算，无需下一日成交。
    留仓分相当于标准化因子权重的一半，只在合格股中比较，不强制持有停牌或不合格股票。
    """
    n = spec["holdings"]
    if (nav is None or not np.isfinite(nav) or nav <= 0 or n < 1 or spec["risk_budget"] != "regime"
            or spec["model"] != "pressure" or held.shape != signal.eligible.shape):
        raise ValueError("Need a funded pressure account")
    f = forecasts[signal.index].scores
    base = f["tilt"]
    ids = np.flatnonzero(signal.eligible)
    if not len(ids):
        raise ValueError("Empty eligible stock pool")
    top = ids[np.argsort(-base[ids], kind="stable")[:n]]
    cap = signal.adv[top]*1000*cfg["capacity_participation"]/(spec["initial_capital"]*nav)
    if not np.isfinite(cap).all() or (cap < 0).any():
        raise ValueError("Invalid participation estimates")
    rate = float((cap >= 1/n).mean())
    budget = spec["confirmed_exposure"][signal.index]
    if "shadow_weights" in spec:
        w = spec["shadow_weights"][signal.date]
        if (w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any()
                or not np.isclose(w.sum(), 1., rtol=0., atol=1e-12)):
            raise ValueError("Invalid weights")
        # 先合并评分，再按实际持仓和实际净值发一次委托。影子账户不能给本账户提供资金。
        active = w[1]+w[2]*rate
        score = base+active*(f["pressure"]-base)+.125*w[2]*rate*held
    else:
        active = rate
        score = base+rate*(f["pressure"]-base+.125*held)
    return score, float(np.clip((1-active)*budget + active*exposure(budget), .25, 1.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    pack(args.bars, args.data)
