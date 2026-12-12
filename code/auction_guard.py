"""仅对 2018–2025 月末方案加严交易许可。维持原限幅、停牌、委托数量与资金约束。

用成交日除权昨收、该日状态和板块限幅计算名义价格边界，按分四舍五入。
收盘买卖、补买开盘与延迟至收盘补买分别判断，仅在撮合时使用对应标志。
不估计成交队列，不区分所有特殊复牌与不限幅情形，仅作保守压力检验。
python code/auction_guard.py bars.sqlite data
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from continuation import readonly
from market_data import Bundle, REFORM, dated_rows, describe, wide_bands

FILES = {"sh": "market", "sz": "transfer", "chinext": "chinext"}
BITS = {"buy": 1, "sell": 2, "next_open": 4, "next_close": 8}


EXPECTED = {
    "sh": "ec3849c5854c3ac996b6c7695a81bb9f0867161cebb8b71615979fa6d3652ba9",
    "sz": "3692cbc2a9211de14d12f341f855db4fa54afaacc6e300d525c07e58d3bb4bba",
    "chinext": "b34ef1c9128c7ab7dcd27512a6f1f6035e4a89af57f3cc575335541c6609858c",
}


def sessions(dates):
    starts = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    ix = dates.searchsorted(starts)
    if (not dates.is_monotonic_increasing or dates.has_duplicates or ix[0] < 1 or ix[-1]+1 >= len(dates)
            or not dates[ix].to_period("M").equals(starts.to_period("M"))
            or not dates[ix+1].to_period("M").equals(starts.to_period("M"))):
        raise ValueError("Expected all course execution dates")
    return ix


def nominal_limits(preclose_cents, percent):
    """正整数分，进位使用四舍五入，避免浮点数与银行家舍入改变边界。"""
    base = np.asarray(preclose_cents, dtype=np.int64)
    percent = np.asarray(percent, dtype=np.int64)
    return (base*(100+percent)+50)//100, (base*(100-percent)+50)//100


def rates(days, codes, st):
    star, growth, old = wide_bands(codes)
    after = np.asarray(days >= REFORM)[:, None]
    wide = np.where(after, growth, star)
    narrow = st & ~(after & old)
    return np.where(wide, 20, np.where(narrow, 5, 10))


def extract(db, codes, days):
    """两个执行日均使用当日标志。无成交、未上市或无有效报价由原撮合规则处理。"""
    lookup = {str(d.date()): i for i, d in enumerate(days)}
    sql = ("SELECT date,preclose,close,open,isST FROM daily_bars WHERE code=? AND adjustflag='3' "
           "AND tradestatus=1 AND volume>0 AND date IN ("+",".join("?" for _ in days)+")")
    raw = np.zeros((4, len(days), len(codes)), np.int64)
    for j, code in enumerate(codes):
        rows = dated_rows(db, sql, code[-2:].lower()+"."+code[:6], *lookup)
        if not rows:
            continue
        ix = [lookup[r[0]] for r in rows]
        values = np.asarray([r[1:] for r in rows], float)
        values[:, :3] *= 100
        if (not np.isfinite(values).all() or (values[:, :3] <= 0).any()
                or not np.isin(values[:, 3], (0, 1)).all() or len(set(ix)) != len(ix)
                or not np.allclose(values, np.rint(values), rtol=0., atol=1e-6)):
            raise ValueError(f"Unexpected tick, status or duplicate for {code}")
        raw[:, ix, j] = np.rint(values).astype(np.int64).T
    pre, close, op, st = raw
    up, down = nominal_limits(pre, rates(days, codes, st == 1))
    closed = (pre > 0) & (close >= up)
    lower = (pre > 0) & (close <= down)
    opened = (pre > 0) & (op >= up)
    return (closed[::2].astype(np.uint8) | (lower[::2].astype(np.uint8) << 1)
            | (opened[1::2].astype(np.uint8) << 2) | (closed[1::2].astype(np.uint8) << 3))


def identity(days, codes, flags):
    h = hashlib.sha256()
    for arr, dtype in ((days, "datetime64[D]"), (codes, "<U9"), (flags, np.uint8)):
        h.update(np.asarray(arr, dtype=dtype).tobytes())
    return h.hexdigest()


def pack(bars, data, destination):
    with np.load(data/"market.npz", allow_pickle=False) as source:
        dates = pd.DatetimeIndex(source["dates"])
    ix = sessions(dates)
    days = dates[(ix[:, None]+np.arange(2)).ravel()]
    out = {}
    with closing(readonly(bars)) as db:
        for market, file in FILES.items():
            with np.load(data/(file+".npz"), allow_pickle=False) as src:
                codes = src["codes"]
            out[market] = extract(db, codes, days)
            if identity(days, codes, out[market]) != EXPECTED[market]:
                raise ValueError("Unexpected auction input for "+market)
    np.savez_compressed(destination, **out)


@dataclass
class GuardedBundle(Bundle):
    restrictions: dict

    def restrict_auction(self, date, side, allowed):
        """现有撮合先判是否准许，只能再撤销，不能放宽。"""
        first, flags = self.restrictions[date]
        if (side not in BITS or first != (side in ("buy", "sell"))
                or allowed.dtype != bool or allowed.shape != flags.shape):
            raise ValueError("Wrong auction side, date or mask")
        return allowed & ((flags & BITS[side]) == 0)


def guard(data, market, b, ss, px):
    """绑定三市场课程期月末账户。报价、信号、下单时的可用现金与成交量上限不变。"""
    ix = sessions(b.dates)
    selected = [s for s in ss if pd.Timestamp("2018-01-01") <= b.dates[s.execute_index] <= pd.Timestamp("2025-12-31")]
    if ([s.execute_index for s in selected] != ix.tolist()
            or any(s.index+1 != s.execute_index or s.date != b.dates[s.index] for s in selected)
            or any(d not in px for d in b.dates[ix+1])):
        raise ValueError("Unmatched monthly signals or second day quotes")
    path = data/"auction_guard.npz"
    with np.load(path, allow_pickle=False) as src:
        flags = src[market]
    days = b.dates[(ix[:, None]+np.arange(2)).ravel()]
    if (flags.shape != (len(ix), len(b.codes)) or flags.dtype != np.uint8
            or identity(days, b.codes, flags) != EXPECTED[market]):
        raise ValueError("Misaligned or altered exchange price boundaries")
    flags.setflags(write=False)
    grants = {day: (i % 2 == 0, flags[i//2]) for i, day in enumerate(days)}
    return GuardedBundle(**dict(vars(b), manifest=b.manifest+[describe(path)]), restrictions=grants), px


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/"auction_guard.npz"
        pack(args.bars, args.data, path)
        path.replace(args.data/path.name)
