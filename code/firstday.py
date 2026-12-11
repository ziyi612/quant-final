"""改变决策和成交时点，以首个交易日的截面重新建仓。

2011 至 2015 年创业板、2016 年 2 月至 2017 年 12 月三个市场。每月首日收盘后
决策，次日收盘成交，第三日开盘补买。原回测在首日成交，复用相同历史日收益。
python code/firstday.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import early_chinext as ec
import midmonth
import research as r
from continuation import readonly
from market_data import MONTHLY, describe, load_bundle, sha256
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays

FIRST, LAST = "2016-02-01", "2017-12-29"
EARLY_FIRST, EARLY_LAST = ec.FIRST, ec.LAST
ARCHIVE = {"chinext": "chinext_early.npz"}
SOURCES = midmonth.SOURCES


def months(dates, *, early=False):
    first, last = (EARLY_FIRST, EARLY_LAST) if early else (FIRST, LAST)
    anchors = pd.date_range(first, last, freq="MS")
    ix = dates.searchsorted(anchors)
    if (dates.has_duplicates or not dates.is_monotonic_increasing or ix[0] < 252
            or ix[-1]+2 >= len(dates) or dates[-1] != pd.Timestamp(last)
            or any(not dates[ix+k].to_period("M").equals(anchors.to_period("M")) for k in range(3))):
        raise ValueError("Invalid monthly session schedule")
    return ix


def sample(data, market, early):
    """行号从原预热首日起算。剔除期末以后才出现的股票，末日以后消失的报价不标退市。"""
    source = data/(ARCHIVE if early else SOURCES)[market]
    calendar, benchmark = ec.calendar(data) if early else midmonth.calendar_data(data, False)
    n = calendar.searchsorted(np.datetime64(EARLY_LAST if early else LAST), side="right")
    with np.load(source, allow_pickle=False) as src:
        if market == "chinext":
            if src["calendar_sha256"].item() != calendar_hash(calendar):
                raise ValueError("Unexpected ChiNext calendar")
        elif not np.array_equal(src["dates"], calendar):
            raise ValueError("Unexpected market calendar")
        if market == "sh":
            keep = src["ipo"] <= calendar[n-1]
            x = dict(codes=src["codes"][keep])
        else:
            first = src["first"]
            keep = first < n
            x = dict(codes=src["codes"][keep], first=first[keep], last=np.minimum(src["last"][keep], n-1),
                     returns_e8=src["returns_e8"][keep, :n])
    return source, calendar[:n], benchmark[:n], x


def panels(data):
    for market, early in (("chinext", True), ("sh", False), ("sz", False), ("chinext", False)):
        _, calendar, _, x = sample(data, market, early)
        dates = pd.DatetimeIndex(calendar)
        key = "archive_first" if early else market+"_first"
        yield key, dates, x["codes"], months(dates, early=early)


def pack(bars, financial, raw, pe, data, destination):
    result = {}
    for key, dates, codes, ix in panels(data):
        early = key == "archive_first"
        market = "chinext" if early else key.split("_")[0]
        source, _, _, orig = sample(data, market, early)
        if market == "sh":
            x = {}
            for field in MONTHLY:
                path = pe if field == "pe_ttm" else raw/f"{field}_sh.csv"
                frame = pd.read_csv(path, index_col=0, parse_dates=True)
                if not frame.index[:len(dates)].equals(dates) or frame.columns.has_duplicates:
                    raise ValueError("Unexpected Shanghai data")
                x[field] = frame.loc[dates[ix], codes].to_numpy(dtype=float).T
        else:
            x = extract_arrays(bars, financial, dates, symbols=["sz."+c[:6] for c in codes],
                               start=EARLY_FIRST if early else FIRST, signal_indices=ix)
            for name, expected in orig.items():
                if not np.array_equal(x.pop(name), expected):
                    raise ValueError(f"Daily price mismatch in {name}")
            x.pop("opening")
            x.pop("dates")
        with closing(readonly(bars)) as db:
            exchange = "sh" if market == "sh" else "sz"
            x["second_open"], flags = get_openings(db, exchange, codes, dates[ix+2])
            if market != "sh":
                x["second_status"] = flags
        x["days"] = dates[ix].to_numpy("datetime64[D]")
        x["source_sha256"] = np.array(sha256(source))
        result.update({key+"_"+k: v for k, v in x.items()})
    np.savez_compressed(destination, **result)


def inputs(data, market, path=None, *, early=False):
    source, calendar, benchmark, orig = sample(data, market, early)
    first, last = (EARLY_FIRST, EARLY_LAST) if early else (FIRST, LAST)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates, early=early)
    path = data/"firstday.npz" if path is None else path
    prefix = "archive_first_" if early else market+"_first_"
    with np.load(path, allow_pickle=False) as src:
        x = {k[len(prefix):]: src[k] for k in src.files if k.startswith(prefix)}
    if x.pop("source_sha256").item() != sha256(source) or not np.array_equal(x.pop("days"), calendar[ix]):
        raise ValueError("Incorrect daily file or first session dates")
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=first, backtest_end=last)
    if market == "sh":
        b, adv = load_bundle(cfg), None
        keep = b.ipo <= calendar[-1]
        b.codes, b.ipo, b.out = b.codes[keep], b.ipo[keep], b.out[keep]
        if not np.array_equal(b.codes, orig["codes"]) or not b.dates.equals(dates):
            raise ValueError("Inconsistent Shanghai calendar or universe")
        b.out[b.out > calendar[-1]] = np.datetime64("NaT")
        b.names = {}
        b.adjusted, b.marks = b.adjusted.iloc[:, keep], b.marks[:, keep]
        b.frames = {k: v.iloc[:, keep] for k, v in b.frames.items() if k not in MONTHLY}
        shape = (len(ix), len(b.codes))
        for field in MONTHLY:
            values = x[field].T
            if values.shape != shape or np.isinf(values).any():
                raise ValueError("Invalid Shanghai valuation")
            b.frames[field] = pd.DataFrame(values, index=dates[ix], columns=b.codes).reindex(b.dates)
        op = x["second_open"]
        if op.shape != shape or np.isinf(op).any() or (op <= 0).any():
            raise ValueError("Invalid Shanghai third session openings")
        prices = dict(zip(dates[ix+2], ((v, None) for v in op)))
    else:
        x.update(orig, dates=calendar, opening=np.full_like(x["adv20"], np.nan))
        b, adv, _ = from_arrays(x, calendar, benchmark, source, chinext=market == "chinext",
                                start=first, signal_indices=ix)
        prices = growth_auctions(x, dates, start=first, signal_indices=ix)
    b.manifest.append(describe(path))
    ss = r.build_signals(b, cfg, adv20=adv, signal_indices=ix)
    if [s.index for s in ss] != ix.tolist() or any(not s.eligible.any() for s in ss):
        raise ValueError("Missing first session universe")
    return b, ss, prices


def replay(b, ss, forecasts, prices, spec, policy, exposure_by_date=None, *, mode="next_open", early=False):
    return midmonth.replay(b, ss, forecasts, prices, spec, policy, exposure_by_date,
                           mode=mode, early=early, schedule=months)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "raw", "pe", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/"firstday.npz"
        pack(args.bars, args.financial, args.raw, args.pe, args.data, path)
        for market in SOURCES:
            inputs(args.data, market, path)
        inputs(args.data, "chinext", path, early=True)
        path.replace(args.data/path.name)
