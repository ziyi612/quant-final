"""美元计价股票的成交实验。用 us_panel.py 指定的同一份历史归档重建。

python code/us_execution.py us-stocks.zip data
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs

固定取小写股票标识 SHA-256 第一字节模 4 为零的证券，另按第三位分成互补两半。
原归档依赖后期仍有记录的证券，可能幸存者偏差严重，缺乏可靠的退市、代码变更和点时复权。
使用文件给出的连续单位价格。记录相对回报和交易状态，仅为补单日期保留相对开盘价。
成交额按收盘价乘量估算，单位千美元。缺报按原价估值，交易受阻。严禁删除后来缺报的股票。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

import us_panel
from market_data import month_ends

FIRST, LAST = "2006-04-01", "2016-12-31"


def part(name):
    return hashlib.sha256(name.encode("ascii")).digest()[0] % 8


def schedule(days):
    months = pd.period_range(FIRST, LAST, freq="M")
    ends = month_ends(days)
    ends = ends[(days[ends] >= "2006-03-01") & (days[ends] <= "2016-11-30")]
    mid = days.searchsorted(months.to_timestamp()+pd.Timedelta(days=14), side="right")-1
    order = np.column_stack((ends, mid)).ravel()
    if (len(order) != 258 or order[0] < 252 or order[-1]+2 >= len(days) or (np.diff(order) < 2).any()
            or not days[ends].to_period("M").equals(months-1)
            or not days[mid].to_period("M").equals(months)
            or any(not days[order+k].to_period("M").equals(months.repeat(2)) for k in (1, 2))):
        raise ValueError("Unexpected USD decision calendar")
    return order


def pack(archive, destination):
    with open(archive, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != us_panel.SHA256:
            raise ValueError("Unexpected US archive digest")
    with ZipFile(archive) as z:
        days, dates = us_panel._calendar(z)
        first = days.get_loc(pd.Timestamp("2005-02-25"))
        days = days[first:]
        second = schedule(days)+2
        codes, closes, liquid, opens = [], [], [], []
        for path in sorted(z.namelist()):
            if not path.startswith("Stocks/") or not path.endswith(".us.txt"):
                continue
            name = path[len("Stocks/"):-len(".us.txt")].lower()
            if part(name) % 4 != 0:
                continue
            index, bars = us_panel._observations(z.read(path), dates)
            prices = bars[index >= first]
            ix = index[index >= first]-first
            if not len(ix):
                continue
            code = name.upper()+".US"
            op, _, _, close, volume = prices.T
            amt = np.zeros(len(days))
            amt[ix] = close*volume/1000
            rel, opening = np.zeros(len(days)), np.zeros(len(days))
            rel[ix[1:]] = close[1:]/close[:-1]-1
            opening[ix[1:]] = op[1:]/close[:-1]
            codes.append(code)
            closes.append(rel)
            liquid.append(amt)
            opens.append(opening[second])
    compress(destination, days, np.array(codes), np.column_stack(closes),
             np.column_stack(liquid), np.column_stack(opens))


def compress(destination, days, codes, growth, amount, opening):
    ids = schedule(days)
    mean, median = [], []
    for i in ids:
        v = amount[i-19:i+1]
        mean.append(np.floor(v.mean(0)))
        median.append(np.floor(np.median(v, axis=0)))
    np.savez_compressed(destination, codes=codes, dates=days.to_numpy("datetime64[D]"),
                        growth=growth, traded=amount > 0, opening=opening, mean=mean, median=median)

CALENDAR = "115aa23c9ea6a794f24ac874d0f5cbc37b1ff8fa084dd3b0615ae1655e014373"
IDENTIFIERS = "a6e6e2edc5703da15354278b3d06ccdbbe6174f34c95dee81db98f1a0483c4b7"
GROUPS = ("all", "a", "b")


def load(data, group, path=None):
    if group not in GROUPS:
        raise ValueError("Unknown stock split")
    with np.load(data/"dollars.npz" if path is None else path, allow_pickle=False) as f:
        if set(f.files) != {"dates", "codes", "growth", "traded", "opening", "mean", "median"}:
            raise ValueError("Unexpected dollar archive")
        dates, codes = f["dates"], f["codes"]
        if (dates.dtype != "datetime64[D]" or dates.shape != (2984,) or codes.shape != (1623,)
                or hashlib.sha256(dates.tobytes()).hexdigest() != CALENDAR
                or hashlib.sha256("\n".join(codes).encode("ascii")).hexdigest() != IDENTIFIERS):
            raise ValueError("Inconsistent calendar or stock identities")
        mask = np.array([part(s[:-3].lower()) for s in codes])
        ids = mask == {"a": 0, "b": 4}.get(group, -1) if group != "all" else mask % 4 == 0
        growth, traded, opening, mean, median = [f[k][:, ids] for k in ("growth", "traded", "opening", "mean", "median")]
    days, codes = pd.DatetimeIndex(dates), codes[ids]
    index = schedule(days)
    if (growth.shape != (len(days), len(codes)) or traded.shape != growth.shape or traded.dtype != bool
            or not np.isfinite(growth).all() or (growth <= -1).any() or (growth[~traded] != 0).any()
            or any(x.shape != (len(index), len(codes)) or not np.isfinite(x).all() or (x < 0).any()
                   for x in (mean, median, opening)) or (opening[~traded[index+2]] > 0).any()
            or not np.array_equal(1+growth[0], np.ones(len(codes)))):
        raise ValueError("Invalid stock input")
    price = np.cumprod(1+growth, axis=0)
    price[~np.maximum.accumulate(traded, axis=0)] = 0.
    return days, codes, price, traded, opening, mean, median


def signal(i, date, prices, traded, normal, capacity, strict):
    """价格、交易状态都止于信号日。准入允许过去 252 日最多 12 日缺报。"""
    from adaptive import Forecast, centered_rank
    from breadth import budgets, describe_market
    from links import overlay
    from regime import exposure, short_votes
    from research import Signal
    from stability import signal_rule

    if prices.shape != traded.shape or len(prices) != 253 or normal.shape != prices.shape[1:]:
        raise ValueError("Incomplete history for decision")
    ids = np.flatnonzero((prices[0] > 0) & traded[-1] & (traded[1:].sum(0) >= 240))
    if len(ids) < 25:
        raise ValueError("Too few actively traded stocks")
    ids = ids[normal[ids] >= np.quantile(normal[ids], .2)]
    if strict:
        moves = prices[1:, ids]/prices[:-1, ids]-1
        ids = ids[(np.abs(moves) <= .301).all(0)]
    if len(ids) < 25:
        raise ValueError("Insufficient filtered history")
    p = prices[:, ids]
    uniform = np.ones(len(ids))
    _, long = signal_rule(p, uniform, np.zeros(len(ids)))
    short = short_votes(p[-22:], uniform)["confirmed_all"]
    base = exposure(long["confirmed"], short)
    ordered = budgets(base, **describe_market(p[-64:]))["ordered"]
    adv = np.where(traded[-20:].all(0), capacity, 0.)
    n = prices.shape[1]
    ok = np.zeros(n, bool)
    ok[ids] = True
    daily = np.divide(prices[-63:], prices[-64:-1], out=np.ones((63, n)), where=prices[-64:-1] > 0)-1
    vol = daily.std(0, ddof=1)
    raw = np.zeros((n, 4))
    raw[ids, 2] = p[-22]/p[0]-1
    raw[:, 3] = -vol
    score = np.zeros(n)
    score[ids] = (centered_rank(-vol[ids])+centered_rank(raw[ids, 2])+overlay(p))/3
    return (Signal(i, date, i+1, ok, np.zeros_like(raw), adv, raw, vol),
            Forecast({"tilt": score, "pressure": score.copy()}, {}, np.nan), ordered)


def prepare(data, group, strict=False, path=None):
    from market_data import Bundle, auction_bands

    days, codes, marks, traded, op, mean, median = load(data, group, path)
    if any(x.any() for x in auction_bands(codes)):
        raise ValueError("Unexpected trading board")
    frames = {name: pd.DataFrame(x, index=days, columns=codes)
              for name, x in dict(close=marks, vol=traded, is_st=np.zeros_like(traded),
                                  adj_factor=np.ones_like(traded)).items()}
    nat = np.full(len(codes), np.datetime64("NaT", "D"))
    b = Bundle(frames, days, codes, frames["close"], marks, nat, nat.copy(), {}, pd.Series(index=days, dtype=float), [])
    signals, fs, px, stats = [], {}, {}, []
    for j, index in enumerate(schedule(days)):
        i = int(index)
        s, fs[i], ordered = signal(i, days[i], marks[i-252:i+1], traded[i-252:i+1],
                                    mean[j], (median if strict else mean)[j], strict)
        px[days[i+2]] = op[j], traded[i+2].astype(np.uint8)
        stats.append(dict(signal_date=s.date, ordered=ordered, confirmed=ordered, count=int(s.eligible.sum())))
        signals.append(s)
    return [(b, signals[::2], signals[1::2], fs, px)], pd.DataFrame(stats).set_index("signal_date")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/"dollars.npz"
        pack(args.archive, path)
        load(args.data, "all", path)
        path.replace(args.data/"dollars.npz")
