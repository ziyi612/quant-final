"""2011 至 2015 年创业板月中补充信号、两次成交所需状态与压力特征。

与月末账户共用证券标识、报价起止日和日线。每月 15 日或之前最后交易日收盘发信号，
下一交易日收盘首次成交，随后一个交易日开盘补买。保留合格股票少于 100 只的月份，投不满的部分留现金。
日期变化仅检验交易时点敏感性，不能视为独立市场样本。
python code/gem_mid.py bars.sqlite financial.sqlite data
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import firstday
import pressure
import research as r
from continuation import readonly
from early_chinext import FIRST, LAST
from market_data import describe, sha256
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays

FILE = "gem_mid.npz"


def months(dates):
    if (dates.has_duplicates or not dates.is_monotonic_increasing or not len(dates)
            or dates[0] != pd.Timestamp("2009-10-09") or dates[-1] != pd.Timestamp(LAST)):
        raise ValueError("Expected the early ChiNext calendar")
    targets = pd.date_range(FIRST, LAST, freq="MS")+pd.Timedelta(days=14)
    ix = dates.searchsorted(targets, side="right")-1
    if (len(ix) != 60 or ix[0] < 252 or ix[-1]+2 >= len(dates)
            or any(not dates[ix+k].to_period("M").equals(targets.to_period("M")) for k in range(3))):
        raise ValueError("Missing decision or execution day")
    return ix


def pack(bars, financial, data, destination):
    source, calendar, _, daily = firstday.sample(data, "chinext", True)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates)
    codes = daily["codes"]
    x = extract_arrays(bars, financial, dates, symbols=["sz."+c[:6] for c in codes],
                       start=FIRST, signal_indices=ix)
    for key, expected in dict(daily, dates=calendar).items():
        if not np.array_equal(x.pop(key), expected):
            raise ValueError(f"Inconsistent ChiNext daily data in {key}")
    x.pop("opening")
    with closing(readonly(bars)) as db:
        x["second_open"], x["second_status"] = get_openings(db, "sz", codes, dates[ix+2])
        features = pressure.extract(db, dates, codes, ix)
    np.savez_compressed(destination, **x, source_sha256=np.array(sha256(source)),
                        pressure=features, pressure_codes=codes, pressure_days=calendar[ix],
                        pressure_calendar=calendar_hash(calendar))


def inputs(data, path=None):
    source, calendar, benchmark, daily = firstday.sample(data, "chinext", True)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates)
    path = data/FILE if path is None else path
    with np.load(path, allow_pickle=False) as src:
        if (src["source_sha256"].item() != sha256(source)
                or not np.array_equal(src["pressure_days"], calendar[ix])):
            raise ValueError("Incorrect ChiNext source or signal dates")
        x = {key: src[key] for key in ("adv20", "pb", "pe_ttm", "total_mv", "capital_available",
                                      "status", "second_open", "second_status")}
    x.update(daily, dates=calendar, opening=np.full_like(x["adv20"], np.nan))
    b, adv, _ = from_arrays(x, calendar, benchmark, source, chinext=True, start=FIRST, signal_indices=ix)
    b.manifest.append(describe(path))
    px = growth_auctions(x, dates, start=FIRST, signal_indices=ix)
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    ss = r.build_signals(b, cfg, adv20=adv, signal_indices=ix)
    if ([s.index for s in ss] != ix.tolist() or any(not s.eligible.any() for s in ss)
            or any(s.execute_index != s.index+1 or dates[s.index+2] not in px for s in ss)):
        raise ValueError("Incomplete ChiNext midmonth signals")
    return b, ss, px, pressure.read(data, "pressure", b, ss, path=path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/FILE
        pack(args.bars, args.financial, args.data, path)
        inputs(args.data, path)
        path.replace(args.data/FILE)
