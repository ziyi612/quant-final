"""沪深两地每月第十个交易日收盘后独立决策，第十一日收盘首次成交，第十二日开盘补买。

期间为 2005 年 2 月至 2015 年 12 月，首月从首次成交日计入。沿用 history.npz 的日线。
131 个信号中 41 个与每月 15 日或之前最后一个交易日重合，全部保留。仅检验日期敏感性。
python code/tenth.py bars.sqlite financial.sqlite data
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
from persistence import calendar_hash

FIRST, LAST = midmonth.EARLY_FIRST, midmonth.EARLY_LAST
FILE = "tenth.npz"


def months(dates, *, early=True):
    if (not early or dates.has_duplicates or not dates.is_monotonic_increasing or not len(dates)
            or dates[0] != pd.Timestamp("2004-01-02") or dates[-1] != pd.Timestamp(LAST)):
        raise ValueError("Expected the historical calendar through December 2015")
    starts = pd.date_range(FIRST, LAST, freq="MS")
    ix = dates.searchsorted(starts)+9
    if (len(ix) != 131 or ix[0] < 252 or ix[-1]+2 >= len(dates)
            or any(not dates[ix+k].to_period("M").equals(starts.to_period("M")) for k in range(3))):
        raise ValueError("Missing tenth trading day or subsequent execution sessions")
    return ix


def pack(bars, financial, data, destination):
    calendar, _ = midmonth.calendar_data(data, True)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates)
    extra = {}
    with closing(readonly(bars)) as db, np.load(data/"history.npz", allow_pickle=False) as src:
        for market in midmonth.ARCHIVE:
            codes = src[market+"_codes"][src[market+"_first"] < len(dates)]
            key = "pressure_"+market
            extra[key] = pressure.extract(db, dates, codes, ix)
            extra[key+"_codes"] = codes
            extra[key+"_days"] = calendar[ix]
            extra[key+"_calendar"] = calendar_hash(calendar)
    midmonth.pack(bars, financial, None, None, data, destination, early=True, schedule=months, extra=extra)


def inputs(data, market, path=None):
    if market not in midmonth.ARCHIVE:
        raise ValueError("Expected sh or sz")
    path = data/FILE if path is None else path
    b, ss, px = midmonth.inputs(data, market, path, early=True, schedule=months)
    return b, ss, px, pressure.read(data, "pressure_"+market, b, ss, path=path)


def replay(b, ss, forecasts, prices, spec, policy, exposure_by_date=None, *, mode="next_open"):
    return midmonth.replay(b, ss, forecasts, prices, spec, policy, exposure_by_date,
                           mode=mode, early=True, schedule=months)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/FILE
        pack(args.bars, args.financial, args.data, path)
        for market in midmonth.ARCHIVE:
            inputs(args.data, market, path)
        path.replace(args.data/FILE)
