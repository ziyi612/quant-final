"""比较按区间最差价与按成交量加权均价执行同一套委托的结果。

python code/bar_average.py 用独立账户复算 paced.py 的四个分时试验。参与上限、
每笔最大金额与股数、整手和交易范围不变。每段买入价取成交额除以股数后向上
取整到分，卖出向下取整。若缺金额或算出的均价超出该段高低价，仍用该段最差价。
当期价格只影响结算，不倒推已预留的订单。账户变化会影响后续决策。沿用原来的单边费率
和冲击成本假设。市场均价不能保证取得，亦未模拟真实排队或订单对价格的影响。

fallback_fills 和 filled_intervals 分别统计使用最差价的非空成交段数及全部非空成交段数。
离线额外输入仅含新委托涉及的分时行情和实际有成交的证券日的均价相对最低价的差值。
在 paced.py 重建后，可用 python code/bar_average.py CACHE --pack 重建，来源同 bar_inputs。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bar_inputs
import closing_window
import paced


FILE = "average_prices.npz"
QUOTES = "average_capacity.npz"
UNAVAILABLE = np.iinfo(np.uint16).max


def encode(high, low, volume, amount):
    """用两倍的分差和一个零值标记表示均价。整数分返回奇数，夹在相邻两分间为偶数。"""
    if (not high.shape == low.shape == volume.shape == amount.shape or (high < low).any()
            or not np.isfinite([high, low, volume]).all() or (volume < 0).any() or (low < 1).any()
            or (high % 1 != 0).any() or (low % 1 != 0).any()):
        raise ValueError("Invalid interval quotes")
    price = np.divide(amount*100., volume, out=np.zeros_like(amount, dtype=float), where=volume > 0.)
    ok = np.isfinite(price) & (price >= low-1.e-8) & (price <= high+1.e-8)
    price = np.where(ok, price, low)
    # 只消除浮点误差。超出高低价的记录不向内截断成有效均价。
    lower = np.floor(price+1.e-8)
    upper = np.ceil(price-1.e-8)
    numbers = lower+upper-2.*low+1.
    if (numbers <= 0.).any() or (numbers >= UNAVAILABLE).any():
        raise ArithmeticError("Price offset outside file representation")
    return np.where(ok, numbers, 0).astype(np.uint16)


def build(tape, cache, fetch=False, target=None):
    """对全市场逐块读取原始金额。target 可指定磁盘映射的临时工作数组。"""
    if tape.index is not None:
        raise ValueError("Cannot estimate unrecorded quotations from a sparse archive")
    codes = pd.Index([name[:6] for name in tape.codes])
    if not codes.is_unique:
        raise ValueError("Nonunique stock codes")
    if target is None:
        target = np.zeros((len(tape.previous), 48), np.uint16)
    if target.shape != (len(tape.previous), 48) or target.dtype != np.uint16:
        raise ValueError("Invalid price workspace")
    for year in closing_window.ARCHIVES:
        where = np.flatnonzero(tape.dates.year == year)
        if not len(where) or not (np.diff(where) == 1).all():
            raise ValueError("Incomplete year")
        part = target[where[0]*len(codes):(where[-1]+1)*len(codes)].reshape(-1)
        seen = np.zeros(len(part), bool)
        part[:] = 0
        batches = bar_inputs.batches(cache, year, tape.dates[where], codes, fetch, values=True)
        for keys, high, low, volume, amount in batches:
            if seen[keys].any():
                raise ValueError("Duplicate price observation")
            seen[keys] = True
            part[keys] = encode(high, low, volume, amount)
        print(year, "bars", int(seen.sum()), "fallback", int((seen & (part == 0)).sum()), flush=True)
    return target


class Pricing:
    def __init__(self, tape, values):
        if values.shape != (len(tape.previous), 48) or values.dtype != np.uint16:
            raise ValueError("Unaligned interval prices")
        self.tape = tape
        self.values = values
        self.used = np.zeros(len(tape.previous), bool) if tape.used is not None else None
        self.reset()

    def reset(self):
        self.count = self.missing = 0

    def summary(self):
        return dict(fallback_fills=self.missing, filled_intervals=self.count)

    def __call__(self, i, j, side, bars, fill, adverse):
        if (fill.shape != adverse.shape or fill.shape != (len(j), 48) or side.shape != j.shape
                or bars.shape != (len(j), 48, 3) or side.dtype != bool):
            raise ValueError("Unaligned trade valuation")
        active = fill > 0.
        traded = active.any(axis=1)
        keys = self.tape.locate(i, j[traded])
        if self.used is not None:
            self.used[keys] = True
        raw = self.values[keys].astype(np.int64)
        if (raw == UNAVAILABLE).any():
            raise ValueError("Uncovered average trade price")
        low = bars[traded, :, 1]
        prices = low+(raw-side[traded, None])//2
        valid = raw > 0
        if ((prices < low) & valid).any() or ((prices > bars[traded, :, 0]) & valid).any():
            raise ArithmeticError("Rounded price outside original range")
        self.count += int(active.sum())
        self.missing += int((active[traded] & ~valid).sum())
        quotes = adverse.copy()
        quotes[traded] = np.where(valid, prices, adverse[traded])
        return quotes


def existing(data):
    return bar_inputs.combine(paced.existing(data), bar_inputs.read(data, paced.FILE))


def pack(pricing, data, *, extra=None):
    tape, selected = pricing.tape, pricing.used
    if selected is None or not selected.any() or tape.used is None or (selected & ~tape.used).any():
        raise ValueError("Missing execution tape")
    filename, quotes = (FILE, QUOTES) if extra is None else extra
    if extra is None:
        primary = existing(data)
    else:
        known = read(data)
        primary = known.tape
        locations = bar_inputs.locations(primary, tape.dates, tape.codes)
        priced = (known.values[:, 0] != UNAVAILABLE)
        np.testing.assert_array_equal(pricing.values[locations[priced]], known.values[priced])
        selected = selected.copy()
        selected[locations[priced]] = False
        if not selected.any():
            raise ValueError("No new trade prices to save")
    bar_inputs.supplement(tape, primary, data/quotes)
    i, j = np.divmod(np.flatnonzero(selected), len(tape.codes))
    rows, r = np.unique(i, return_inverse=True)
    columns, c = np.unique(j, return_inverse=True)
    np.savez_compressed(data/filename, dates=tape.dates[rows].to_numpy("datetime64[D]"), codes=tape.codes[columns],
                        index=(r*len(columns)+c).astype(np.uint32), values=pricing.values[selected])


def read(data, *, extra=None):
    tape = bar_inputs.combine(existing(data), bar_inputs.read(data, QUOTES))
    files = [FILE]
    if extra is not None:
        tape = bar_inputs.combine(tape, bar_inputs.read(data, extra[1]))
        files.append(extra[0])
    dest = np.full((len(tape.index), 48), UNAVAILABLE, np.uint16)
    for filename in files:
        append_prices(tape, dest, data/filename)
    return Pricing(tape, dest)


def append_prices(tape, dest, path):
    with np.load(path, allow_pickle=False) as src:
        days, codes = pd.DatetimeIndex(src["dates"]), pd.Index(src["codes"])
        keys, values = src["index"], src["values"]
        if (not days.is_unique or not days.is_monotonic_increasing or not codes.is_unique
                or not len(keys) or keys.ndim != 1 or keys.dtype != np.uint32 or not (keys[1:] > keys[:-1]).all()
                or keys[-1] >= len(days)*len(codes) or values.shape != (len(keys), 48) or values.dtype != np.uint16
                or (values == UNAVAILABLE).any()):
            raise ValueError("Invalid average price table")
        i, j = np.divmod(keys, len(codes))
        dates, columns = tape.dates.get_indexer(days), pd.Index(tape.codes).get_indexer(codes)
        if (dates < 0).any() or (columns < 0).any():
            raise ValueError("Missing quote labels")
        wanted = dates[i]*len(tape.codes)+columns[j]
        idx = np.searchsorted(tape.index, wanted)
        if (idx >= len(tape.index)).any() or not np.array_equal(tape.index[idx], wanted):
            raise ValueError("Missing quotes for average prices")
        if (dest[idx, 0] != UNAVAILABLE).any():
            raise ValueError("Repeated interval prices")
        dest[idx] = values


def run(data, cache, output, fetch=False, rebuild=False):
    if cache is None:
        if fetch or rebuild:
            raise ValueError("A full historical archive is required")
        pricing = read(data)
    else:
        raw = bar_inputs.load(data, cache, fetch, rebuild)
        pricing = Pricing(raw, build(raw, cache, fetch))
    parts = [paced.compare(book, plan, job, pricing.tape, pricing=pricing)
             for book, plan, job in paced.study.histories(data)]
    result = paced.finish(parts, output)
    if not result["accounts"].filled_intervals.equals(result["accounts"].bars):
        raise ArithmeticError("Incomplete settlement pricing")
    if rebuild:
        pack(pricing, data)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_average")
    opts = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opts.data, opts.cache, opts.output, opts.fetch, opts.pack)
