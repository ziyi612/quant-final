"""用第二份行情和有公告日期的股本记录续接课程样本，离线执行无需连接数据库。

从本地只读行情库、财务库、课程原始数据目录和 market.npz 重建
    python code/continuation.py bars.sqlite financial.sqlite raw_dir data/market.npz data/forward.npz

股本的生效日不晚于信号日，公告日严格早于信号日。数据源并非逐日归档的历史版本，
公告日过滤不能排除供应商后续修订。用重叠的 2025 年截面单独计量换源影响。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from forward import AS_OF, END
from market_data import Bundle, describe, month_ends


def readonly(path: Path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def known_capital(rows: list, day: str):
    """先按适用期、再按已知更正日排序，避免晚报的旧期记录覆盖新一期。"""
    return max((r for r in rows if r[0] <= day and r[1] < day and r[2] > 0),
               key=lambda r: r[:2], default=None)


def pack(bars: Path, financial: Path, raw: Path, market: Path, destination: Path):
    with np.load(market, allow_pickle=False) as source:
        codes = source["codes"]
        old_dates = pd.DatetimeIndex(source["dates"])
    if old_dates[-1] != pd.Timestamp(AS_OF):
        raise ValueError("Unexpected end of course data")
    price = pd.read_csv(raw / "csi300_daily.csv", index_col="date").close.loc[:END]
    price.index = pd.to_datetime(price.index)
    if price.index.has_duplicates or not price.index.is_monotonic_increasing:
        raise ValueError("Invalid index date order")
    if not price.loc[old_dates[0]:AS_OF].index.equals(old_dates):
        raise ValueError("Course and index calendars differ")
    dates = price.index[price.index > AS_OF]
    all_dates = old_dates.append(dates)
    months = all_dates[month_ends(all_dates)[:-1]]
    months = months[months >= "2025-01-01"]
    # 只保留有可能建仓的月份首日开盘相对价。6 月 4 日是截尾日，不是月末信号。
    first = all_dates[~all_dates.to_period("M").duplicated()]
    first = first[first >= "2016-02-01"]
    if dates[-1] != pd.Timestamp(END) or months[-1].month != 5:
        raise ValueError("Missing part of the extension calendar")
    def lookup(idx):
        return {t.strftime("%Y-%m-%d"): k for k, t in enumerate(idx)}
    daily = lookup(dates)
    ends, starts = lookup(months), lookup(first)
    needed = sorted(set(daily) | set(ends) | set(starts))
    metadata = pd.read_csv(raw / "sse_stock_basic.csv", index_col="code")
    symbols = ["sh." + code[:6] for code in codes]
    outside = metadata.loc[~metadata.index.isin(symbols)]
    if ((outside.ipoDate <= str((dates[-1] - pd.Timedelta(days=365)).date())) &
            (outside.outDate.isna() | (outside.outDate > AS_OF))).any():
        raise ValueError("Potentially eligible listing absent from course universe")
    if metadata.index.has_duplicates:
        raise ValueError("Duplicate security in the listing calendar")
    terminal = pd.to_datetime(metadata.loc[symbols, "outDate"])
    terminal = terminal.where((terminal > AS_OF) & (terminal <= END)).to_numpy(dtype="datetime64[D]")
    n = len(codes)
    shape = (len(dates), n)
    returns = np.zeros(shape)
    close, amount = (np.full(shape, np.nan) for _ in range(2))
    st = np.full(shape, -1, dtype=np.int8)
    opening = np.full((len(first), n), np.nan)
    monthly = (len(months), n)
    pb, pe, mv = (np.full(monthly, np.nan) for _ in range(3))
    report, announce = (np.full(monthly, np.datetime64("NaT"), dtype="datetime64[D]") for _ in range(2))
    query = ("SELECT date,open,preclose,close,volume,amount,tradestatus,pctChg,pbMRQ,peTTM,isST "
             "FROM daily_bars WHERE code=? AND adjustflag='3' AND date IN ("
             + ",".join("?" for _ in needed) + ")")
    with closing(readonly(bars)) as db, closing(readonly(financial)) as financial_db:
        for j, code in enumerate(symbols):
            ipo, out = metadata.loc[code, ["ipoDate", "outDate"]]
            records = [(r, a, json.loads(value).get("total_capital") or 0.)
                       for r, a, value in financial_db.execute(
                           "SELECT report_date, announce_date, data_json FROM qmt_financial_data "
                           "WHERE code=? AND table_name='Capital' AND report_date<=? AND announce_date<?",
                           (code, max(ends), max(ends))) if r and a]
            observed = set()
            for row in db.execute(query, (code, *needed)):
                day, op, prev, px, vol, amt, status, change, book, earnings, is_st = row
                if day < ipo or (pd.notna(out) and day >= out):
                    continue
                if day in observed or status not in (0, 1):
                    raise ValueError(f"Invalid quote for {code} on {day}")
                observed.add(day)
                traded = status == 1 and (vol or 0) > 0
                if day in starts and traded and (op or 0) > 0 and (prev or 0) > 0:
                    opening[starts[day], j] = op / prev
                if day in ends and traded and (px or 0) > 0:
                    k = ends[day]
                    if (book or 0) > 0:
                        pb[k, j] = book
                    if (earnings or 0) > 0:
                        pe[k, j] = earnings
                    cap = known_capital(records, day)
                    if cap:
                        report[k, j], announce[k, j] = cap[:2]
                        mv[k, j] = px * cap[2] / 10000  # 元乘股数，转换为万元
                if day in daily:
                    i = daily[day]
                    if (px or 0) <= 0 or is_st not in (0, 1) or (status == 1 and change is None):
                        raise ValueError(f"Incomplete daily fields for {code} on {day}")
                    close[i, j], st[i, j] = px, is_st
                    if status == 1:
                        returns[i, j] = change / 100
                    if traded:
                        if (amt or 0) <= 0:
                            raise ValueError(f"No amount for traded stock {code} on {day}")
                        amount[i, j] = amt / 1000  # 对齐课程的千元口径
            if any(day >= ipo and (pd.isna(out) or day < out) and day not in observed for day in daily):
                raise ValueError(f"Missing daily quotation for {code}")
    np.savez_compressed(destination, codes=codes, dates=dates.to_numpy("datetime64[D]"),
                        returns=returns.T, index_close=price.loc[dates].to_numpy(float),
                        close=close, amount=amount, is_st=st, terminal=terminal,
                        opening=opening, first=first.to_numpy("datetime64[D]"),
                        months=months.to_numpy("datetime64[D]"), total_mv=mv, pb=pb, pe_ttm=pe,
                        report=report, announce=announce)


def read_extension(path: Path, bundle: Bundle) -> dict:
    with np.load(path, allow_pickle=False) as data:
        x = dict(data)
    dates, months, first = (pd.DatetimeIndex(x[k]) for k in ("dates", "months", "first"))
    n = len(bundle.codes)
    if not np.array_equal(x["codes"], bundle.codes) or bundle.dates[-1] != pd.Timestamp(AS_OF):
        raise ValueError("Extension universe or boundary differs from the course data")
    for index in (dates, months, first):
        if index.empty or index.has_duplicates or index.hasnans or not index.is_monotonic_increasing:
            raise ValueError("Invalid extension calendar")
    full = bundle.dates.append(dates)
    expected = full[month_ends(full)[:-1]]
    wanted = full[~full.to_period("M").duplicated()]
    if (dates[0] <= bundle.dates[-1] or dates[-1] != pd.Timestamp(END)
            or not expected[expected >= "2025-01-01"].equals(months)
            or not wanted[wanted >= max(first[0], full[0])].equals(first[first >= full[0]])):
        raise ValueError("Extension signal or execution calendar mismatch")
    dims = {"close": len(dates), "amount": len(dates), "is_st": len(dates),
            "opening": len(first), **{k: len(months) for k in ("pb", "pe_ttm", "total_mv", "report", "announce")}}
    if any(x[k].shape != (count, n) for k, count in dims.items()):
        raise ValueError("Invalid extension dimensions")
    if (x["returns"].shape != (n, len(dates)) or x["terminal"].shape != (n,)
            or x["index_close"].shape != (len(dates),) or not np.isfinite(x["index_close"]).all()
            or np.any(x["index_close"] <= 0) or not np.isfinite(x["returns"]).all()
            or (x["returns"] <= -1).any() or not np.isin(x["is_st"], (-1, 0, 1)).all()):
        raise ValueError("Invalid extension values")
    for key in ("close", "amount", "opening", "pb", "pe_ttm", "total_mv"):
        values = x[key]
        if np.isinf(values).any() or (values <= 0).any():
            raise ValueError("Invalid positive field " + key)
    active = np.isnat(x["terminal"]) | (x["dates"][:, None] < x["terminal"])
    active &= np.isnat(bundle.out)
    if (not np.array_equal(active, np.isfinite(x["close"]))
            or not np.array_equal(active, x["is_st"] >= 0)):
        raise ValueError("Unexplained missing daily observation")
    known = np.isfinite(x["total_mv"])
    if (not np.array_equal(~np.isnat(x["announce"]), known)
            or not np.array_equal(~np.isnat(x["report"]), known)
            or (x["announce"] >= x["months"][:, None]).any()
            or (x["report"] > x["months"][:, None]).any()):
        raise ValueError("Market cap uses unavailable information")
    return x


def extend_bundle(bundle: Bundle, x: dict, history: int) -> Bundle:
    """只拼接生成新信号所需的历史窗口，保留旧复权单位，便于原持仓连续计价。"""
    tail = slice(-history-1, None)
    new_dates = pd.DatetimeIndex(x["dates"], name="date")
    dates = bundle.dates[tail].append(new_dates)
    new_marks = bundle.marks[-1] * np.cumprod(1 + x["returns"].T, axis=0)
    factors = np.divide(new_marks, x["close"], out=np.full_like(new_marks, np.nan), where=x["close"] > 0)
    extra = {"close": x["close"], "amount": x["amount"], "vol": x["amount"] > 0,
             "is_st": np.where(x["is_st"] < 0, np.nan, x["is_st"]), "adj_factor": factors}
    fields = {}
    for k, original in bundle.frames.items():
        if k in extra:
            data = pd.DataFrame(extra[k], index=new_dates, columns=bundle.codes)
        else:
            data = pd.DataFrame(x[k], index=pd.DatetimeIndex(x["months"]), columns=bundle.codes).reindex(new_dates)
        fields[k] = pd.concat([original.iloc[tail], data])
    adjusted = pd.concat([bundle.adjusted.iloc[tail],
                          pd.DataFrame(new_marks, index=new_dates, columns=bundle.codes).where(new_marks > 0)])
    benchmark = pd.concat([bundle.benchmark.iloc[tail], pd.Series(x["index_close"], index=new_dates)])
    return replace(bundle, frames=fields, dates=dates, adjusted=adjusted, marks=adjusted.fillna(0.).to_numpy(),
                   benchmark=benchmark, out=np.where(np.isnat(x["terminal"]), bundle.out, x["terminal"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bars", "financial", "raw", "market", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    pack(**vars(args))
    print(describe(args.destination))
