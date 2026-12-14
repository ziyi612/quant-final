"""把两个时期的执行数据接到同一账户，不拼接两份回测收益。

前段使用 past_study 和 risk_orders 中的原始可成交量子集。后段从 2022 年首日
起切换到 minute_inputs，并补齐因为持仓、现金和风险预算延续而新增的查询。两套
档案的日期必须先后相接，证券按代码匹配。不会用后段行情回填前段缺失值。

2022 年开始建仓仍需看到上年的历史可卖量。有 304 只可能查询旧记录、但未进入
旧档候补名单的股票。158 只已有 flow_inputs 中的行情标识，另 146 只用同版本
的过去行情，carry_sources 保存标识和 SHA256。按原全市场当日截面选股，清单只
决定读取原档的范围。前段候补与后段候补在打包时均可由相同源码重建。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
import depth_inputs
import exit_depth
import flow_inputs
import minute_inputs
import past_inputs
import response_inputs


SOURCES = "carry_sources.npz"
DIGEST = "d4dc121f8073172859cd749014697be3bda9128391e42c96e2b9e2a1c801925b"
PREVIOUS = "carry_prior.npz"
FILES = ("carry_bars.npz", "carry_prices.npz", "carry_capacity.npz")
EARLY = ("carry_early_bars.npz", "carry_early_prices.npz", "carry_early_capacity.npz")


def sources(data):
    extra, files = past_inputs.manifest(data/SOURCES, DIGEST, 146, 606_358_229)
    old = flow_inputs.archive(data)
    with np.load(data/SOURCES, allow_pickle=False) as z:
        prior = z["prior"]
    if (len(prior) != 304 or not (prior[1:] > prior[:-1]).all()
            or len(np.intersect1d(prior, past_inputs.sources(data)[0]))
            or not np.array_equal(np.setdiff1d(prior, list(old)), extra)):
        raise ValueError("Invalid coverage of earlier candidates")
    old.update(zip(extra, files, strict=True))
    return prior, [old[c] for c in prior]


def history(data, cache, fetch=False, record=False):
    names, files = sources(data)
    days, previous, st, volume = past_inputs.reference(cache, names, fetch)
    count = exit_depth.LOOKBACK
    bars = np.empty((count, len(names), 48, 3), np.uint32)
    totals = np.empty_like(volume[-count:])
    for j, (code, source) in enumerate(zip(names, files, strict=True)):
        path = source.local(cache/code[-2:], fetch)
        tape, _, daily = past_inputs.security(path, days, code)
        bars[:, j], totals[:, j] = tape[-count:], daily[-count:]
    used = np.zeros(totals.size, bool) if record else None
    dates, previous = days[-count:], previous[-count:].ravel()
    lots = depth_inputs.batches(previous, st[-count:].ravel(), bars.reshape(-1, 48, 3), names, dates)
    table = depth_inputs.Capacity(dates, names, previous, lots, used=used)
    return table, past_inputs.coverage(dates, names, totals, volume[-count:])


def calendar(before, after):
    dates = before.append(after)
    if (not len(before) or not len(after) or dates.hasnans or not dates.is_monotonic_increasing
            or not dates.is_unique):
        raise ValueError("Market histories must not overlap")
    return dates


class Prices:
    """执行器和均价结算器用同一个日期和证券映射。"""

    def __init__(self, before, after):
        self.parts = before, after
        self.tape = self
        self.cut = len(before.tape.dates)
        self.dates = calendar(before.tape.dates, after.tape.dates)
        self.codes = np.union1d(before.tape.codes, after.tape.codes)
        self.columns = [pd.Index(v.tape.codes).get_indexer(self.codes) for v in self.parts]

    def reset(self):
        for part in self.parts:
            part.reset()

    @property
    def count(self):
        return sum(p.count for p in self.parts)

    def summary(self):
        return dict(fallback_fills=sum(p.missing for p in self.parts), filled_intervals=self.count)

    def locate(self, i, j):
        if (not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.dates) or j.ndim != 1
                or j.dtype.kind not in "iu" or (j < 0).any() or (j >= len(self.codes)).any()):
            raise ValueError("Missing session or stock")
        side = int(i >= self.cut)
        col = self.columns[side][j]
        if (col < 0).any():
            raise ValueError("No execution record in the required history")
        return self.parts[side], i-side*self.cut, col

    def lookup(self, i, j):
        source, row, col = self.locate(i, j)
        return source.tape.lookup(row, col)

    def __call__(self, i, j, *args):
        source, row, col = self.locate(i, j)
        return source(row, col, *args)


class Limits:
    """允许五日退出和一年的历史估计窗口跨越原档分界。"""

    def __init__(self, before, prior, after):
        self.tables = before, prior, after
        if not before.days[-len(prior.days):].equals(prior.days) or len(np.intersect1d(before.names, prior.names)):
            raise ValueError("Invalid earlier capacity supplement")
        self.days = calendar(before.days, after.days)
        self.names = np.unique(np.concatenate([t.names for t in self.tables]))
        self.columns = [pd.Index(t.names).get_indexer(self.names) for t in self.tables]
        self.cut = len(before.days)
        self.offsets = (0, self.cut-len(prior.days), self.cut)

    def lookup(self, rows, cols, level):
        i, j = np.broadcast_arrays(rows, cols)
        if (level not in depth_inputs.LEVELS or i.dtype.kind not in "iu" or j.dtype.kind not in "iu"
                or (i < 0).any() or (j < 0).any() or (i >= len(self.days)).any() or (j >= len(self.names)).any()):
            raise ValueError("Unmapped exit position")
        before = i < self.cut
        first = before & (self.columns[0][j] >= 0)
        prices = np.empty(i.shape, np.int32)
        lots = np.empty(i.shape, np.uint32)
        for k, mask in enumerate((first, before & ~first, ~before)):
            if mask.any():
                r = i[mask].astype(np.int64)-self.offsets[k]
                c = self.columns[k][j[mask]]
                prices[mask], lots[mask] = self.tables[k].lookup(r, c, level)
        return prices, lots


def connect(early, prior, recent):
    prices = Prices(early[0], recent[0])
    limits = Limits(early[1], prior, recent[1])
    return prices, limits


def align_prices(prices, days):
    """用逐日退出表恢复交易日历。无查询日只保留日期，缺失的委托报价仍须报错。"""
    tape = prices.tape
    keys = bar_inputs.locations(tape, days, tape.codes)
    if len(days)*len(tape.codes) >= 2**32:
        raise ValueError("Execution calendar too large")
    aligned = replace(tape, dates=days, index=keys.astype(np.uint32))
    return bar_average.Pricing(aligned, prices.values)


def part(data, period):
    base, stock = response_inputs.read(data, period)
    files = EARLY if period == "early" else FILES
    prices = minute_inputs.read(data, known=base, files=files[:2])
    capacity = response_inputs.append(stock, depth_inputs.read(data, files[2]))
    return align_prices(prices, capacity.days), capacity


def read(data):
    return connect(part(data, "early"), depth_inputs.read(data, PREVIOUS), part(data, "recent"))


def pack(data, earlier, prior, recent):
    depth_inputs.pack(prior, data, PREVIOUS)
    for period, bundle, files in (("early", earlier, EARLY), ("recent", recent, FILES)):
        original = response_inputs.read(data, period)
        response_inputs.supplement(data, original, bundle, files)
