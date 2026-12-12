"""错开月末决策日，重新抽取截面和竞价数据。

2005 年 2 月到 2015 年 12 月每月第 5 个交易日、2018 至 2025 年每月 15 日或此前
最后一个交易日，均在收盘后决策，在接下来的两个交易日依次使用
收盘和开盘撮合。股票、日收益及市场周期与原样本重叠，仅验证信号日期与执行敏感度。
首月从首次成交日开始计收益。沪市后段沿用课程宽表，其他样本沿用带公告日过滤的股本库。
可从原始数据重建，日常回放直接读取压缩包。
    python code/midmonth.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data
    python code/midmonth.py bars.sqlite financial.sqlite data --early
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import research as r
from capacity import check_bounds, run_window
from capacity_stress import check_costs
from continuation import readonly
from history import check_funding
from market_data import MONTHLY, describe, load_bundle, sha256
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays

SOURCES = {"sh": "market.npz", "sz": "transfer.npz", "chinext": "chinext.npz"}
FIRST, LAST = "2018-01-01", "2025-12-31"
ARCHIVE = {"sh": "history.npz", "sz": "history.npz"}
EARLY_FIRST, EARLY_LAST = "2005-02-01", "2015-12-31"


def months(dates, *, early=False):
    """早期从每月首个交易日往后数四日。后期遇到节假日按交易日历往前找。"""
    first, last = (EARLY_FIRST, EARLY_LAST) if early else (FIRST, LAST)
    anchors = pd.date_range(first, last, freq="MS")
    ix = (dates.searchsorted(anchors)+4 if early else
          dates.searchsorted(anchors+pd.Timedelta(days=14), side="right")-1)
    if (dates.has_duplicates or not dates.is_monotonic_increasing or ix[0] < 252
            or ix[-1]+2 >= len(dates) or dates[-1] != pd.Timestamp(last)
            or any(not dates[ix+k].to_period("M").equals(anchors.to_period("M")) for k in range(3))):
        raise ValueError("Missing monthly signals or execution sessions")
    return ix


def calendar_data(data, early):
    with np.load(data/("history.npz" if early else "market.npz"), allow_pickle=False) as src:
        dates = src["dates"]
        if early:
            n = dates.searchsorted(np.datetime64(EARLY_LAST), side="right")
            return dates[:n], src["sse_price"][:n]
        return dates, src["benchmark"]


def archive_fields(src, market, n):
    """仅保留截止日及以前的行、股票和终止记录。截止日仍在报价的不标记未来退市日。"""
    prefix = market+"_"
    first = src[prefix+"first"]
    keep = first < n
    return dict(codes=src[prefix+"codes"][keep], first=first[keep],
                last=np.minimum(src[prefix+"last"][keep], n-1),
                returns_e8=src[prefix+"returns_e8"][keep, :n])


def extract(market, bars, financial, raw, pe, data, *, early=False, schedule=months):
    source = data/(ARCHIVE if early else SOURCES)[market]
    dates = pd.DatetimeIndex(calendar_data(data, early)[0])
    ix = schedule(dates, early=early)
    exchange = "sh" if market == "sh" else "sz"
    with np.load(source, allow_pickle=False) as src:
        orig = archive_fields(src, market, len(dates)) if early else src
        codes = orig["codes"]
        if market == "sh" and not early:
            x = {}
            for field in MONTHLY:
                path = pe if field == "pe_ttm" else raw/f"{field}_sh.csv"
                frame = pd.read_csv(path, index_col=0, parse_dates=True)
                if not frame.index.equals(dates) or not frame.columns.equals(pd.Index(codes)):
                    raise ValueError("Shanghai snapshot source differs from course calendar or codes")
                x[field] = frame.iloc[ix].to_numpy(dtype=float).T
        else:
            x = extract_arrays(bars, financial, dates, symbols=[exchange+"."+c[:6] for c in codes],
                               market=exchange, start=dates[ix[0]+1], signal_indices=ix)
            for name in ("codes", "first", "last", "returns_e8"):
                if not np.array_equal(x.pop(name), orig[name]):
                    raise ValueError(f"Mismatch against daily panel in {name}")
            x.pop("opening")
            x.pop("dates")
    with closing(readonly(bars)) as db:
        x["second_open"], flags = get_openings(db, exchange, codes, dates[ix+2], keep_status=early)
        if early or market != "sh":
            x["second_status"] = flags
    x["source_sha256"] = np.array(sha256(source))
    return {market+"_"+k: val for k, val in x.items()}


def pack(bars, financial, raw, pe, data, destination, *, early=False, schedule=months, extra=None):
    dates = pd.DatetimeIndex(calendar_data(data, early)[0])
    x = dict(signal_dates=dates[schedule(dates, early=early)].to_numpy("datetime64[D]"))
    for market in (ARCHIVE if early else SOURCES):
        x.update(extract(market, bars, financial, raw, pe, data, early=early, schedule=schedule))
    if extra:
        if x.keys() & extra.keys():
            raise ValueError("Duplicate scheduled data fields")
        x.update(extra)
    np.savez_compressed(destination, **x)


def inputs(data, market, path=None, *, early=False, schedule=months):
    """保留原日历和行号。只在信号日装入估值，在首笔和补单时读相应成交状态。"""
    source = data/(ARCHIVE if early else SOURCES)[market]
    last = EARLY_LAST if early else LAST
    if path is None:
        path = data/("fifth.npz" if early else "midmonth.npz")
    calendar, benchmark = calendar_data(data, early)
    dates = pd.DatetimeIndex(calendar)
    ix = schedule(dates, early=early)
    first = str(dates[ix[0]+1].date())
    with np.load(path, allow_pickle=False) as src:
        if not np.array_equal(src["signal_dates"], calendar[ix]):
            raise ValueError("Wrong set of midmonth dates")
        prefix = market+"_"
        x = {k[len(prefix):]: src[k] for k in src.files if k.startswith(prefix)}
    if x.pop("source_sha256").item() != sha256(source):
        raise ValueError("Midmonth snapshot bound to another daily file")
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=first, backtest_end=last)
    if market == "sh" and not early:
        b, adv = load_bundle(cfg), None
        shape = (len(ix), len(b.codes))
        for field in MONTHLY:
            values = x[field].T
            if values.shape != shape or np.isinf(values).any():
                raise ValueError("Invalid Shanghai midmonth valuation")
            b.frames[field] = pd.DataFrame(values, index=dates[ix], columns=b.codes).reindex(b.dates)
        op = x["second_open"]
        if op.shape != shape or np.isinf(op).any() or (op <= 0).any():
            raise ValueError("Invalid Shanghai midmonth openings")
        prices = dict(zip(dates[ix+2], ((v, None) for v in op)))
    else:
        with np.load(source, allow_pickle=False) as orig:
            if early:
                x.update(archive_fields(orig, market, len(dates)))
            else:
                same_dates = (np.array_equal(orig["dates"], calendar) if market == "sz" else
                              orig["calendar_sha256"].item() == calendar_hash(calendar))
                if not same_dates:
                    raise ValueError("Mismatched midmonth daily calendar")
                x.update({k: orig[k] for k in ("codes", "first", "last", "returns_e8")})
        x.update(dates=calendar, opening=np.full_like(x["adv20"], np.nan))
        b, adv, _ = from_arrays(x, calendar, benchmark, source, chinext=market == "chinext",
                                market="sh" if market == "sh" else "sz", start=first, signal_indices=ix)
        prices = growth_auctions(x, dates, start=first, signal_indices=ix)
    b.manifest.append(describe(path))
    ss = r.build_signals(b, cfg, adv20=adv, signal_indices=ix)
    if [s.index for s in ss] != ix.tolist() or any(not s.eligible.any() for s in ss):
        raise ValueError("Missing midmonth universe")
    return b, ss, prices


def replay(b, ss, forecasts, prices, spec, policy, exposure_by_date=None, *, mode="next_open", early=False,
           schedule=months):
    """与月末版使用相同交易引擎，从第一笔成交日计算净值，单独检查调仓日及资金。"""
    ix = schedule(b.dates, early=early)
    if ([s.index for s in ss] != ix.tolist() or any(s.date != b.dates[s.index] for s in ss)
            or any(s.execute_index != s.index+1 for s in ss)):
        raise ValueError("Incomplete or misaligned monthly ledger")
    if exposure_by_date is not None:
        if spec["risk_budget"] not in ("confirmed", "regime"):
            raise ValueError("Unexpected risk rule for external exposure")
        spec = dict(spec, confirmed_exposure={s.index: exposure_by_date[s.date] for s in ss})
    start = ix[0]+1
    cfg = dict(r.DEFAULT_CONFIG, initial_capital_rmb=spec["initial_capital"],
               backtest_start=str(b.dates[start].date()), backtest_end=str(b.dates[-1].date()))
    d, t, _ = run_window(b, ss, forecasts, prices, spec, cfg, policy, mode=mode)
    if (not np.array_equal(d.date, b.dates[start:]) or not np.array_equal(t.signal_date, b.dates[ix])
            or not np.array_equal(t.date, b.dates[ix+1]) or not np.array_equal(t.completion, b.dates[ix+2])
            or not np.isfinite(d.select_dtypes("number")).all().all()
            or not np.isfinite(t.select_dtypes("number")).all().all()):
        raise ValueError("Shifted or incomplete daily ledger")
    check_bounds(t, policy, cfg)
    if spec.get("impact_coefficient", 0.) == 0:
        check_funding(d, t, ix+1-start, spec["cost_bps"], 1., 1.)
    else:
        check_costs(d, spec["cost_bps"], spec["impact_coefficient"])
    return d, t


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("financial", type=Path)
    parser.add_argument("raw", type=Path, nargs="?")
    parser.add_argument("pe", type=Path, nargs="?")
    parser.add_argument("data", type=Path)
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    if not args.early and (args.raw is None or args.pe is None):
        parser.error("The later sample needs the Shanghai source directory and earnings file")
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/("fifth.npz" if args.early else "midmonth.npz")
        pack(args.bars, args.financial, args.raw, args.pe, args.data, path, early=args.early)
        for name in (ARCHIVE if args.early else SOURCES):
            inputs(args.data, name, path, early=args.early)
        path.replace(args.data/path.name)
