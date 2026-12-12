"""月末前三个交易日收盘后发出信号。按每月交易日历倒数第 4、3、2 日依次决策、
收盘成交及开盘补单。估值、压力特征和成交时点与月末和月中比较组错开；
日收益及股票池来源相同，不能视为新的市场周期。
python code/before_end.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import midmonth
import pressure
from continuation import readonly
from market_data import month_ends
from persistence import calendar_hash

FIRST, LAST = midmonth.FIRST, midmonth.LAST
FILE = "before_end.npz"


def months(dates, *, early=False):
    if early or dates.has_duplicates or not dates.is_monotonic_increasing or dates[-1] != pd.Timestamp(LAST):
        raise ValueError("Expected the course calendar")
    ends = month_ends(dates)
    ix = ends[dates[ends] >= pd.Timestamp(FIRST)]-3
    wanted = pd.period_range(FIRST, LAST, freq="M")
    if len(ix) != len(wanted) or ix[0] < 252 or not dates[ix].to_period("M").equals(wanted):
        raise ValueError("Missing pre-month-end sessions")
    return ix


def pack(bars, financial, raw, pe, data, destination, *, schedule=months):
    calendar, _ = midmonth.calendar_data(data, False)
    dates = pd.DatetimeIndex(calendar)
    ix = schedule(dates)
    extra = {}
    with closing(readonly(bars)) as db:
        for market, filename in midmonth.SOURCES.items():
            with np.load(data/filename, allow_pickle=False) as src:
                codes = src["codes"]
            key = "pressure_"+market
            extra[key] = pressure.extract(db, dates, codes, ix)
            extra[key+"_codes"] = codes
            extra[key+"_days"] = calendar[ix]
            extra[key+"_calendar"] = calendar_hash(calendar)
    midmonth.pack(bars, financial, raw, pe, data, destination, schedule=schedule, extra=extra)


def inputs(data, market, path=None):
    """保留原始沪市状态，调用方统一按所选风险警示口径修订。"""
    return midmonth.inputs(data, market, path if path is not None else data/FILE, schedule=months)


def read(data, market, b, ss, path=None):
    return pressure.read(data, "pressure_"+market, b, ss, path=path if path is not None else data/FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "raw", "pe", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/FILE
        pack(args.bars, args.financial, args.raw, args.pe, args.data, path)
        for market in midmonth.SOURCES:
            b, ss, _ = inputs(args.data, market, path)
            read(args.data, market, b, ss, path)
            del b, ss
        path.replace(args.data/FILE)
