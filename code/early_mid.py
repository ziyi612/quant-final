"""2005 年 2 月至 2016 年 1 月沪深月中信号及两次成交。仅以 history.npz 补齐日线。

每月 15 日（含）之前最后一个交易日收盘后取信号，随后两个交易日分别按收盘和开盘撮合。
沿用月末面板的证券标识、首末记录与日收益。每地 132 期，其中 5 期信号日恰与该月
第 5 个交易日重合。其他时点用同一市场历史重建，不能视为新的行情周期。
python code/early_mid.py bars.sqlite financial.sqlite data
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import history as h
import pressure
import research as r
from continuation import readonly
from market_data import describe, sha256
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays

FIRST, LAST = h.FIRST, h.LAST
FILE = "early_mid.npz"
DAILY = ("codes", "first", "last", "returns_e8")


def months(dates):
    if (dates.has_duplicates or not dates.is_monotonic_increasing or not len(dates)
            or dates[0] != pd.Timestamp("2004-01-02") or dates[-1] != pd.Timestamp(LAST)):
        raise ValueError("Expected historical daily calendar")
    start = pd.date_range(FIRST, LAST, freq="MS")
    ix = dates.searchsorted(start + pd.Timedelta(days=14), side="right") - 1
    if (len(ix) != 132 or ix[0] < 252 or ix[-1]+2 >= len(dates)
            or any(not dates[ix+k].to_period("M").equals(start.to_period("M")) for k in range(3))):
        raise ValueError("Missing historical mid-month session")
    return ix


def pack(bars, financial, data, destination):
    source = data/"history.npz"
    arrays = dict(source_sha256=np.array(sha256(source)))
    with np.load(source, allow_pickle=False) as src, closing(readonly(bars)) as db:
        calendar = src["dates"]
        dates = pd.DatetimeIndex(calendar)
        ix = months(dates)
        for market in h.MARKETS:
            codes = src[market+"_codes"]
            fields = extract_arrays(bars, financial, dates, market=market, start=FIRST,
                                    symbols=[market+"."+c[:6] for c in codes], signal_indices=ix)
            if not np.array_equal(fields.pop("dates"), calendar):
                raise ValueError("Unexpected source calendar")
            for k in DAILY:
                if not np.array_equal(fields.pop(k), src[market+"_"+k]):
                    raise ValueError(f"Daily history mismatch for {market} {k}")
            fields.pop("opening")
            fields["second_open"], fields["second_status"] = get_openings(
                db, market, codes, dates[ix+2], keep_status=True)
            arrays.update({market+"_"+k: v for k, v in fields.items()})
            key = "pressure_"+market
            arrays[key] = pressure.extract(db, dates, codes, ix)
            arrays[key+"_days"] = calendar[ix]
            arrays[key+"_codes"] = codes
            arrays[key+"_calendar"] = calendar_hash(calendar)
    np.savez_compressed(destination, **arrays)


def inputs(data, market, path=None):
    if market not in h.MARKETS:
        raise ValueError("Expected sh or sz")
    source = data/"history.npz"
    path = data/FILE if path is None else path
    prefix = market+"_"
    with np.load(source, allow_pickle=False) as daily, np.load(path, allow_pickle=False) as src:
        calendar, benchmark = daily["dates"], daily["sse_price"]
        dates = pd.DatetimeIndex(calendar)
        ix = months(dates)
        if (src["source_sha256"].item() != sha256(source)
                or not np.array_equal(calendar[ix], src["pressure_"+market+"_days"])):
            raise ValueError("Misaligned daily archive or signal dates")
        x = {k[len(prefix):]: src[k] for k in src.files if k.startswith(prefix)}
        x.update({k: daily[prefix+k] for k in DAILY})
    x.update(dates=calendar, opening=np.full_like(x["adv20"], np.nan))
    b, adv, _ = from_arrays(x, calendar, benchmark, source, market=market, start=FIRST, signal_indices=ix)
    b.manifest.append(describe(path))
    px = growth_auctions(x, dates, start=FIRST, signal_indices=ix)
    ss = r.build_signals(b, dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST),
                         adv20=adv, signal_indices=ix)
    if ([s.index for s in ss] != ix.tolist() or any(not s.eligible.any() for s in ss)
            or not all(s.execute_index == s.index+1 and b.dates[s.index+2] in px for s in ss)):
        raise ValueError("Incomplete historical mid-month panel")
    return b, ss, px, pressure.read(data, "pressure_"+market, b, ss, path=path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bars", "financial", "data"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/FILE
        pack(args.bars, args.financial, args.data, path)
        for market in h.MARKETS:
            inputs(args.data, market, path)
        path.replace(args.data/FILE)
