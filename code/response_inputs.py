"""在已有 --past 与 --depth 离线行情外，补齐风险应对实际查询过的分时数据。

日历和代码均显式映射。旧记录须与原始重建完全相同，新记录必须与旧记录互斥。
按顺序重建时先运行 past_study、minute_study、depth_study 并生成 risk_path。
只保存交易所时段报价与可参与的整批数，没有账户委托、已成交股数、模型参数或收益。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import depth_inputs
import depth_study
import minute_inputs
import past_inputs


FILES = {
    "early": ("response_early_bars.npz", "response_early_prices.npz", "response_early_capacity.npz"),
    "recent": ("response_recent_bars.npz", "response_recent_prices.npz", "response_recent_capacity.npz"),
}


def locations(table, days, names):
    if table.index is None or not table.days.equals(days):
        raise ValueError("Need a matching sparse capacity file")
    columns = pd.Index(names).get_indexer(table.names)
    if (columns < 0).any():
        raise ValueError("Unknown capacity ticker")
    rows, j = np.divmod(table.index.astype(np.int64), len(table.names))
    return rows*len(names)+columns[j]


def append(held, extra):
    days, names = held.days, np.union1d(held.names, extra.names)
    if len(days)*len(names) >= 2**32:
        raise ValueError("Too many stock sessions")
    keys = np.concatenate([locations(t, days, names) for t in (held, extra)])
    order = np.argsort(keys)
    return depth_inputs.Capacity(days, names, np.r_[held.previous, extra.previous][order],
                                 np.vstack([held.lots, extra.lots])[order], keys[order].astype(np.uint32))


def reference(data, period):
    if period == "early":
        return past_inputs.read(data), depth_inputs.read(data, past_inputs.CAPACITY)
    if period != "recent":
        raise ValueError("Unknown history")
    prices = minute_inputs.read(data, known=minute_inputs.read(data), files=depth_study.FILES)
    return prices, depth_inputs.read(data)


def pack(data, period, market, capacity):
    supplement(data, reference(data, period), (market, capacity), FILES[period])


def supplement(data, known, observed, files):
    """只存实际查询中原离线档案尚未覆盖的分时价格与退出量。"""
    original, limits = known
    market, capacity = observed
    if capacity.used is None:
        raise ValueError("Unrecorded capacity observations")
    key = locations(limits, capacity.days, capacity.names)
    for field in ("previous", "lots"):
        np.testing.assert_array_equal(getattr(capacity, field)[key], getattr(limits, field))
    keep = capacity.used.copy()
    keep[key] = False
    depth_inputs.pack(replace(capacity, used=keep), data, files[2])
    minute_inputs.pack(market, data, known=original, files=files[:2])


def read(data, period):
    original, limits = reference(data, period)
    files = FILES[period]
    return (minute_inputs.read(data, known=original, files=files[:2]),
            append(limits, depth_inputs.read(data, files[2])))


def raw(data, cache, fetch, *, period, record=False):
    if period == "early":
        return past_inputs.build(data, cache, fetch, record)[:2]
    if period != "recent":
        raise ValueError("Unknown period")
    market = minute_inputs.load(data, cache, fetch, record)
    table = depth_inputs.build(market, cache, data, fetch=fetch, record=record)
    return market, table
