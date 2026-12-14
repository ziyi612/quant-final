"""按当时股票池计算盘中共同涨跌。供风险预测，不作为可成交的指数或可获得的收益。

在月末收盘按 eligible、当期总市值划分最小一组和其余四组。次日生效，至下次
月末收盘。每日从前收参考价出发，组内等权，日内份额固定。连续交易区间有成交时
取该段最高价与最低价的中点，无成交延用上一标记，最后按日线收盘价计量剩余变化。
每条变化均相对于当日前收而非上一段，因此整日变化之和等于该组当日的等权收益。
若正式日线无成交或无有效参考价，当天该股变化计零。日线有成交但无盘中记录，
全部变动放在最后，另报覆盖度。不能用收盘后才知道的数值预测当天的风险。

python code/risk_path.py EARLY RECENT --pack 从 flow_inputs 同一批原始数据和
market_snapshot 的日线构建两个组的 49 段变化。同时核对盘中选股统计量，显式加
--fetch 才下载。离线重放仅需日期、每日分组总数、有效数量、盘中覆盖与变化本身。
来源变化会改变统计量。市场共同波动不等于特定持仓的波动，分组没有计入退出成本。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

import balanced
import flow_inputs
import market_snapshot
import minute_inputs
import resilience_inputs
import snapshot_forward


FILE = "risk_path.npz"
NAMES = ("small", "rest")


def membership(days, names, signals):
    """严格用上一收盘或更早的月末名单。返回第一张名单以后的交易日分组。"""
    if not (days.is_unique and days.is_monotonic_increasing and pd.Index(names).is_unique and len(signals)):
        raise ValueError("Invalid stock universe or calendar")
    dates = pd.DatetimeIndex([s.date for s in signals])
    if (not dates.is_unique or not dates.is_monotonic_increasing or not dates.isin(days).all()
            or not dates.to_period("M").equals(pd.period_range(dates[0], dates[-1], freq="M"))):
        raise ValueError("Missing or duplicate size assignment")
    groups = np.full((len(days), len(names)), -1, np.int8)
    stops = np.r_[days.get_indexer(dates)+1, len(days)]
    for j, s in enumerate(signals):
        if len(s.eligible) not in (len(names), len(names)+2) or s.eligible[len(names):].any():
            raise ValueError("Non-stock asset in size grouping")
        rank = balanced.buckets(s)[:len(names)]
        groups[stops[j]:stops[j+1]] = np.minimum(rank, 1)
    return groups


def schedule(data, days, names):
    sample = "regular"
    p, _ = resilience_inputs.panel(resilience_inputs.load(data, sample), sample)
    if not np.array_equal(p[0].codes, names):
        raise ValueError("Misaligned historical market")
    signals = p[1]
    del p
    _, forward = snapshot_forward.load(data)
    p = forward[0]
    if not np.array_equal(p[0].codes, names):
        raise ValueError("Misaligned extension")
    return membership(days, names, list(signals)+list(p[1]))


def changes(previous, close, bars):
    """输入的日线价格为元，分时价格为分。无成交段延用前值。"""
    if (previous.ndim != 1 or previous.shape != close.shape or bars.shape != (len(previous), 48, 3)
            or bars.dtype != np.uint32 or (bars[:, :, 0] < bars[:, :, 1]).any()
            or not np.isfinite([previous, close]).all() or not ((previous > 0) & (close > 0)).all()):
        raise ValueError("Invalid session prices")
    valid = bars[:, :, 2] > 0
    if ((bars[:, :, 1] == 0) & valid).any():
        raise ValueError("Trade with missing quote")
    value = (bars[:, :, 0].astype(float)+bars[:, :, 1])*.005
    idx = np.maximum.accumulate(np.where(valid, np.arange(1, 49), 0), axis=1)
    marks = np.take_along_axis(np.column_stack([previous, value]), idx, axis=1)
    moves = np.diff(np.column_stack([previous, marks, close]), axis=1)/previous[:, None]
    return moves, valid.sum(1)


class Recorder:
    def __init__(self, days, names, groups, reference):
        shape = len(days), len(names)
        if (groups.shape != shape or not np.isin(groups, [-1, 0, 1]).all()
                or reference.shape != (3, *shape) or np.isinf(reference).any() or (reference[2] < 0.).any()
                or not days.is_unique or not days.is_monotonic_increasing or not pd.Index(names).is_unique):
            raise ValueError("Misaligned daily quotes or size history")
        self.days, self.names, self.groups = days, names, groups
        self.previous, self.close, volume = reference
        self.active = (groups >= 0) & (self.previous > 0.) & (self.close > 0.) & (volume > 0.)
        self.visited = np.zeros(shape, bool)
        self.returns = np.zeros((len(days)*2, 49), float)
        self.measured = np.zeros((len(days)*2, 2), np.int64)

    def add(self, rows, cols, bars, *, block=10_000):
        if (not len(rows) or not len(cols) or not block > 0 or bars.shape != (len(rows)*len(cols), 48, 3)
                or rows.ndim != 1 or cols.ndim != 1 or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu"
                or min(rows.min(), cols.min()) < 0 or rows.max() >= len(self.days) or cols.max() >= len(self.names)
                or len(np.unique(rows)) != len(rows) or len(np.unique(cols)) != len(cols)):
            raise ValueError("Unexpected quote block")
        block_ids = np.ix_(rows, cols)
        if self.visited[block_ids].any():
            raise ValueError("Repeated quote block")
        self.visited[block_ids] = True
        use = np.flatnonzero(self.active[block_ids].ravel())
        for j in range(0, len(use), block):
            ix = use[j:j+block]
            r, c = rows[ix//len(cols)], cols[ix % len(cols)]
            d, count = changes(self.previous[r, c], self.close[r, c], bars[ix])
            k = r*2+self.groups[r, c]
            np.add.at(self.measured[:, 0], k, count > 0)
            np.add.at(self.measured[:, 1], k, count)
            np.add.at(self.returns, k, d)

    def finish(self):
        if ((self.groups >= 0) & ~self.visited).any():
            raise ArithmeticError("Incomplete eligible population")
        total = np.column_stack([(self.groups == g).sum(1) for g in range(2)])
        keep = total.sum(1) > 0
        if not keep.any() or (total[keep] == 0).any() or not keep[np.flatnonzero(keep)[0]:].all():
            raise ArithmeticError("Incomplete signals")
        n = np.column_stack([(self.active & (self.groups == g)).sum(1) for g in range(2)])
        info = self.measured.reshape(-1, 2, 2)
        size = np.stack([total, n, info[:, :, 0], info[:, :, 1]], axis=2)[keep]
        moves = self.returns.reshape(-1, 2, 49)[keep]/total[keep, :, None]
        actual = np.divide(self.close, self.previous, out=np.ones_like(self.close), where=self.active)-1.
        for g in range(2):
            direct = np.where(self.groups == g, actual, 0.).sum(1)[keep]/total[keep, g]
            np.testing.assert_allclose(moves[:, g].sum(1), direct, atol=1.e-12, rtol=1.e-12)
        return self.days[keep], moves, size


def save(data, days, moves, counts):
    np.savez_compressed(data/FILE, days=days.to_numpy("datetime64[D]"), moves=moves, counts=counts.astype(np.uint32))


def read(data):
    with np.load(data/FILE, allow_pickle=False) as z:
        days, moves, counts = pd.DatetimeIndex(z["days"]), z["moves"], z["counts"]
    calendar, _, _ = flow_inputs.calendar(data)
    if (not days.equals(calendar[calendar >= "2016-02-01"]) or moves.shape != (len(days), 2, 49)
            or counts.shape != (len(days), 2, 4) or counts.dtype != np.uint32 or not np.isfinite(moves).all()
            or not (counts > 0).all() or (counts[:, :, 1:3] > counts[:, :, :2]).any()
            or (counts[:, :, 3] > counts[:, :, 2]*48).any() or (counts[:, :, 3] < counts[:, :, 2]).any()
            or (np.cumsum(moves, axis=-1) <= -1.).any()):
        raise ValueError("Inconsistent common return paths")
    return days, moves, counts


def build(data, early, recent, fetch):
    days, names, _ = flow_inputs.calendar(data)
    groups = schedule(data, days, names)
    with tarfile.open(minute_inputs.daily_archive(recent, fetch), mode="r:") as source:
        daily = market_snapshot.bars(source, days, names, fields=("preclose", "close", "volume"))
    recorder = Recorder(days, names, groups, daily)
    values, observed = flow_inputs.build(data, early, recent, fetch, record=recorder.add)
    check = flow_inputs.read(data)
    np.testing.assert_array_equal(values, check[2])
    np.testing.assert_array_equal(observed, check[3])
    return recorder.finish()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path)
    parser.add_argument("recent", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    opts = parser.parse_args()
    days, moves, counts = build(opts.data, opts.early, opts.recent, opts.fetch)
    if opts.pack:
        save(opts.data, days, moves, counts)
    restored = read(opts.data)
    np.testing.assert_array_equal(restored[0], days)
    np.testing.assert_array_equal(restored[1], moves)
    np.testing.assert_array_equal(restored[2], counts)
    print(len(days), "complete sessions")
