"""连续竞价可退出量。分钟、逐笔和盘前状态的固定版本见 minute_inputs、call_sizes。

2022 年至旧快照结束，一分钟聚合成可交易的五分钟。后 49 个交易日全部改用逐笔。
其中用于实际范围内委托的十五天见 standing_ticks，另三十四天只用于事后模拟退出，
不用于建仓决策。额外分片与 call_sizes 同一版本。depth_sources 保存确切标识、长度
和 SHA256，不保留逐笔原件。按同板块、同风险标志与同一参与率计算整日卖出能力。
每段可出售股数不超过上一段与本段股数中较小者的 1% 或 5%。上午下午开市第一段
只观察，触及模拟涨跌幅边界的区间不交易。压力侧科创板一律整 200 股，其他整 100 股，
忽略尾单豁免和科创板逐股追加。只能视为按整批保守模拟的卖出额度，真实排队未知。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

import numpy as np
import pandas as pd

import bar_execution
import call_sizes
import market_data
from market_snapshot import Archive
import minute_inputs
import research
import standing_ticks
import tick_session


FILE = "depth_capacity.npz"
SOURCES = "depth_sources.npz"
LEVELS = ("one", "five")
DIGEST = "7e2f31640f8d59b09b75de28523474f3a9a6d58bb875be57eaf901a5be57a5e0"


def sources(data, days):
    path = data/SOURCES
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unknown depth manifest")
    parts = list(call_sizes.ARCHIVES+call_sizes.FOLLOW_UP)
    with np.load(path, allow_pickle=False) as z:
        names = ("day", "prefix", "number", "length", "digest")
        for day, prefix, number, size, digest in zip(*(z[k] for k in names), strict=True):
            if not re.fullmatch("[a-f0-9]{64}", digest) or not 0 < size < 10**9 or number < 0:
                raise ValueError("Invalid depth partition")
            parts.append((str(day), str(prefix), int(number), int(size), str(digest)))
    if (len(parts) != len({tuple(x[:3]) for x in parts}) or len(days) != 49 or days.has_duplicates
            or not days.is_monotonic_increasing or not standing_ticks.DATES.isin(days).all()
            or sorted({x[0] for x in parts}) != list(days.strftime("%Y-%m-%d"))):
        raise ValueError("Incomplete tick history")
    return parts


def files(cache, day, parts, fetch=False):
    import pyarrow.parquet as pq
    for date, prefix, number, length, digest in parts:
        if date == str(day.date()):
            key = f"trade_date={date}/code_prefix={prefix}/part-{number:05d}.parquet"
            path = Archive(call_sizes.BASE+key, length, digest).local(cache/"ticks"/date/prefix, fetch)
            yield prefix, pq.ParquetFile(path)


def batches(previous, st, bars, codes, days):
    """返回两档参与率下可用的整批数。只统计连续交易区间。"""
    n = len(days)*len(codes)
    if (not len(days) or not len(codes) or not days.is_monotonic_increasing
            or days.hasnans or days.has_duplicates or not pd.Index(codes).is_unique
            or previous.shape != st.shape or previous.shape != (n,) or bars.shape != (n, 48, 3)
            or bars.dtype != np.uint32 or previous.dtype != np.int32 or st.dtype != bool or (previous < 0).any()):
        raise ValueError("Unaligned quote archive")
    masks = market_data.auction_bands(codes)
    lots = np.where(masks[0], 200, 100)
    out = np.empty((n, 2), np.uint32)
    for j, day in enumerate(days):
        loc = slice(j*len(codes), (j+1)*len(codes))
        price = previous[loc]
        band, lower, upper = bar_execution.cent_bounds(price, masks, day, st[loc], research.DEFAULT_CONFIG)
        hi, lo, size = np.moveaxis(bars[loc], -1, 0)
        if (hi < lo).any() or ((lo == 0) & (size > 0)).any():
            raise ValueError("Invalid intraday range")
        ok = bar_execution.tradable(price, band, hi, lo, (lower, upper))
        count = np.minimum(size[:, :-1], size[:, 1:])
        count[~ok[:, 1:]] = 0
        count[:, 23] = 0
        for k, divisor in enumerate((100, 20)):
            units = (count//(lots[:, None]*divisor)).sum(1, dtype=np.int64)
            if (units >= 2**32).any():
                raise ArithmeticError("Invalid day volume")
            out[loc, k] = units
    return out


@dataclass(frozen=True)
class Capacity:
    days: pd.DatetimeIndex
    names: np.ndarray
    previous: np.ndarray
    lots: np.ndarray
    index: np.ndarray | None = None
    used: np.ndarray | None = None

    def __post_init__(self):
        size = len(self.days)*len(self.names)
        n = size if self.index is None else len(self.index)
        if (not 0 < n <= size < 2**32 or self.days.hasnans or self.days.has_duplicates
                or not self.days.is_monotonic_increasing or not pd.Index(self.names).is_unique
                or self.previous.shape != (n,) or self.previous.dtype != np.int32 or (self.previous < 0).any()
                or self.lots.shape != (n, 2) or self.lots.dtype != np.uint32
                or (self.lots[:, 0] > self.lots[:, 1]).any() or (self.lots[self.previous == 0] > 0).any()
                or (self.index is not None and (self.index.shape != (n,) or self.index.dtype != np.uint32
                    or not (self.index[1:] > self.index[:-1]).all() or self.index[-1] >= size or self.used is not None))
                or (self.used is not None and (self.used.shape != (n,) or self.used.dtype != bool))):
            raise ValueError("Invalid exit capacity")

    def lookup(self, rows, cols, level):
        if (level not in LEVELS or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu"
                or (rows < 0).any() or (rows >= len(self.days)).any() or (cols < 0).any()
                or (cols >= len(self.names)).any()):
            raise ValueError("Missing liquidation date or stock")
        key = rows.astype(np.int64)*len(self.names)+cols.astype(np.int64)
        if self.index is not None:
            pos = np.searchsorted(self.index, key)
            if (pos >= len(self.index)).any() or not np.array_equal(self.index[pos], key):
                raise ValueError("Missing exit records, rebuild with full data")
            key = pos
        if self.used is not None:
            self.used[key] = True
        return self.previous[key], self.lots[key, LEVELS.index(level)]


def pack(table, data, filename=FILE):
    if table.used is None or not table.used.any():
        raise ValueError("No exit capacity queries to store")
    idx = np.flatnonzero(table.used)
    i, j = np.divmod(idx, len(table.names))
    columns, c = np.unique(j, return_inverse=True)
    np.savez_compressed(data/filename, days=table.days.to_numpy("datetime64[D]"), names=table.names[columns],
                        index=(i*len(columns)+c).astype(np.uint32), previous=table.previous[idx],
                        one=table.lots[idx, 0], five=table.lots[idx, 1])


def read(data, filename=FILE):
    with np.load(data/filename, allow_pickle=False) as z:
        return Capacity(pd.DatetimeIndex(z["days"]), z["names"], z["previous"],
                        np.column_stack([z["one"], z["five"]]), z["index"])


def build(market, cache, data, *, fetch=False, record=False):
    """复用分钟执行试验的原档。只重建其余逐笔日期。"""
    tape = market.tape
    days, names, codes = minute_inputs.universe(data, cache, fetch)
    later = days[days > minute_inputs.snapshot_forward.END]
    parts = sources(data, later)
    if (tape.index is not None or not np.array_equal(tape.codes, names)
            or not tape.dates.equals(days[days <= minute_inputs.snapshot_forward.END].append(standing_ticks.DATES))):
        raise ValueError("Need full continuous market history")
    prev, st = minute_inputs.reference(cache, days, names, fetch)
    n = len(codes)
    out = np.empty((len(days)*n, 2), np.uint32)
    for i, j in enumerate(tape.dates.get_indexer(days)):
        if j < 0:
            quotes = tick_session.aggregate(codes, files(cache, days[i], parts, fetch))[0]
            print(days[i].date(), "tick shares", quotes[:, :, 2].sum(), flush=True)
        else:
            part = slice(j*n, (j+1)*n)
            np.testing.assert_array_equal(tape.previous[part], prev[i])
            np.testing.assert_array_equal(tape.st[part], st[i])
            quotes = tape.bars[part]
        out[i*n:(i+1)*n] = batches(prev[i], st[i], quotes, names, days[i:i+1])
    used = np.zeros(len(out), bool) if record else None
    return Capacity(days, names, prev.ravel(), out, used=used)
