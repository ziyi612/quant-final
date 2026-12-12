"""补足 2016 年 2 月至 2017 年 12 月的 23 个月中信号。与后续月中快照共用完整
日历、历史证券并集和报价终止标志，仅新增对应截面、开盘报价与压力特征。
该段股票与日收益曾用于其他实验，新增检验仅改变决策和交易时点。
python code/extra_mid.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import before_end
import midmonth
import pressure
from market_data import MONTHLY, describe

FIRST, LAST = "2016-02-01", "2017-12-31"
FILE = "extra_mid.npz"


def months(dates, *, early=False):
    if (early or dates.has_duplicates or not dates.is_monotonic_increasing
            or dates[-1] != pd.Timestamp(midmonth.LAST)):
        raise ValueError("Expected the full course calendar")
    anchors = pd.date_range(FIRST, LAST, freq="MS")+pd.Timedelta(days=14)
    ix = dates.searchsorted(anchors, side="right")-1
    if (ix[0] < 252 or any(not dates[ix+k].to_period("M").equals(anchors.to_period("M"))
                          for k in range(3))):
        raise ValueError("Missing earlier monthly sessions")
    return ix


def inputs(data, market, path=None):
    return midmonth.inputs(data, market, path if path is not None else data/FILE, schedule=months)


def read(data, market, b, ss, path=None):
    return before_end.read(data, market, b, ss, path if path is not None else data/FILE)


def combined(data, market):
    """拼合 119 个辅助决策日，沪市 ST 由调用方在合并后统一处理。"""
    first, left, opening = inputs(data, market)
    b, right, prices = midmonth.inputs(data, market)
    if (not first.dates.equals(b.dates) or not np.array_equal(first.codes, b.codes)
            or not np.array_equal(first.ipo, b.ipo) or not np.array_equal(first.out, b.out, equal_nan=True)
            or not np.array_equal(first.marks, b.marks, equal_nan=True)
            or not np.array_equal([s.index for s in left], months(b.dates))
            or not np.array_equal([s.index for s in right], midmonth.months(b.dates))
            or opening.keys() & prices.keys()):
        raise ValueError("Incompatible auxiliary panels")
    ix = np.array([s.index for s in left])
    for key in MONTHLY:
        b.frames[key].iloc[ix] = first.frames[key].iloc[ix].to_numpy()
    if market != "sh":
        rows = np.r_[ix, ix+1]
        for key in ("vol", "is_st"):
            b.frames[key].iloc[rows] = first.frames[key].iloc[rows].to_numpy()
    b.manifest.extend([describe(data/FILE), describe(data/"pressure.npz")])
    x = np.concatenate([read(data, market, first, left), pressure.read(data, market, b, right)])
    return b, left+right, {**opening, **prices}, x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "raw", "pe", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/FILE
        before_end.pack(args.bars, args.financial, args.raw, args.pe, args.data, path, schedule=months)
        for market in midmonth.SOURCES:
            b, ss, _ = inputs(args.data, market, path)
            read(args.data, market, b, ss, path)
            del b, ss
        path.replace(args.data/FILE)
