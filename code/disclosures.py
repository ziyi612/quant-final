"""按公告可得日期读取同报告期的扣非净利润变化。原库没有逐日版本快照。

提取时仅保留报表期、三表均披露的日期和计算必需的字段。只使用源库中
每个代码、每一张表、每季首条有时间戳的公告。可以控制日期，无法由此排除
数据商事后覆盖早期报表的可能。生成命令见 resilience_inputs.py。
"""
from __future__ import annotations

import json
from contextlib import closing

import numpy as np
import pandas as pd

from continuation import readonly
from market_data import PERMANENT, listed_as

FILE = "disclosures.npz"
PROFIT = "net_profit_incl_min_int_inc_after"
ASSETS = "tot_assets"
EQUITY = "tot_shrhldr_eqy_excl_min_int"
SOURCES = {"Balance": (ASSETS, EQUITY, "total_current_assets", "total_current_liability"),
           "Income": (PROFIT, "oper_profit"), "CashFlow": ()}


def rows(db, source):
    """不以一条无效记录为由回头挑选更新的版本。"""
    query = (
        "SELECT code, report_date, announce_date, data_json FROM qmt_financial_data "
        "WHERE table_name=? AND report_date>='2004-01-01' AND report_date<'2026-01-01' "
        "AND announce_date>report_date AND announce_date<'2026-01-01' "
        "ORDER BY code, report_date, announce_date"
    )
    previous = None
    for code, period, day, raw in db.execute(query, (source,)):
        if (code, period) == previous or period[4:] not in ("-03-31", "-06-30", "-09-30", "-12-31"):
            continue
        previous = code, period
        if not code.startswith(("sh.", "sz.")):
            continue
        record = json.loads(raw)
        if (str(record.get("m_timetag")) == period.replace("-", "") and
                str(record.get("m_anntime")) == day.replace("-", "")):
            yield code, period, day, *(record.get(k) for k in SOURCES[source])


def reports(frames, codes):
    """以当时的证券代码为准，遇代码变更时汇入同一个永久代码。"""
    valid = set(codes)
    fields, stamps = [], []
    for source in SOURCES:
        x = frames[source].copy()
        symbols = x.code.replace(PERMANENT)
        x["ticker"] = symbols.str[3:]+"."+symbols.str[:2].str.upper()
        ok = [c == listed_as(s, d) for c, s, d in zip(x.code, symbols, x.day, strict=True)]
        x = x[x.ticker.isin(valid) & np.asarray(ok, dtype=bool)].copy()
        x["day"], x["period"] = pd.to_datetime(x.day), pd.to_datetime(x.period)
        x = x[(x.day-x.period).dt.days.between(1, 130)]
        x = x.sort_values("day", kind="stable").drop_duplicates(["ticker", "period"])
        x = x.set_index(["ticker", "period"]).drop(columns="code").rename(columns={"day": source})
        fields.append(x)
        stamps.append(source)
    z = pd.concat(fields, axis=1, join="inner")
    z = z[(z[ASSETS] > 0) & np.isfinite(z[ASSETS]) & (z[EQUITY] > 0)].copy()
    z["known"] = z[stamps].max(axis=1)
    z["profit"] = z[PROFIT].where(np.isfinite(z[PROFIT]))
    z["assets"] = z[ASSETS]
    wc = (z.total_current_assets-z.total_current_liability)/z.assets
    z["working"] = wc.where(np.isfinite(wc))
    z["operating"] = z.oper_profit.where(np.isfinite(z.oper_profit))
    return z[["known", "profit", "assets", "working", "operating"]].sort_index().reset_index()


def pack(financial, codes, path):
    with closing(readonly(financial)) as db:
        frames = {key: pd.DataFrame(rows(db, key), columns=["code", "period", "day", *fields])
                  for key, fields in SOURCES.items()}
    write(reports(frames, codes), path)


def write(x, path):
    codes, ids = np.unique(x.ticker.to_numpy(dtype="U9"), return_inverse=True)
    np.savez_compressed(path, codes=codes, ticker=ids.astype(np.uint16),
                        period=x.period.to_numpy("datetime64[D]"), known=x.known.to_numpy("datetime64[D]"),
                        profit=x.profit.to_numpy(float), assets=x.assets.to_numpy(float),
                        working=x.working.to_numpy(np.float32), operating=x.operating.to_numpy(float))


def read(data):
    with np.load(data/FILE, allow_pickle=False) as src:
        codes, ids = src["codes"], src["ticker"]
        if (ids.ndim != 1 or ids.dtype != np.uint16 or not len(ids) or codes.ndim != 1 or
                ids.max() >= len(codes) or len(np.unique(codes)) != len(codes)):
            raise ValueError("Invalid disclosure identifiers")
        frame = pd.DataFrame(dict(ticker=codes[ids], period=src["period"], known=src["known"],
                                  profit=src["profit"], assets=src["assets"],
                                  operating=src["operating"], working=src["working"]))
    if (frame.duplicated(["ticker", "period"]).any() or not frame.period.dt.is_quarter_end.all()
            or not (frame.known-frame.period).dt.days.between(1, 130).all()
            or not frame.known.lt("2026-01-01").all() or not frame.period.ge("2004-01-01").all()
            or not np.isfinite(frame.assets).all() or not frame.assets.gt(0).all()
            or np.isinf(frame[["profit", "working", "operating"]].to_numpy()).any()):
        raise ValueError("Invalid disclosure fields or dates")
    return frame


def snapshots(frame, dates, codes, *, with_quality=False):
    """返回最新一季的同比变化和两期的最迟公告日。信号当日公告推迟到下一交易日。

    当年累计扣非净利润减去上年同期值，除以上年同期总资产。尚无同期记录、
    最新一期没有利润值或报告期末距观察日超过 190 天，均返回缺失值。
    """
    dates, codes = pd.DatetimeIndex(dates), pd.Index(codes)
    if (not len(dates) or not dates.is_unique or not dates.is_monotonic_increasing or
            dates.hasnans or not codes.is_unique):
        raise ValueError("Expected unique dates and tickers")
    days = dates.to_numpy("datetime64[D]")
    x = frame.loc[frame.ticker.isin(codes) & (frame.known < dates[-1])].copy()
    year_ago = x.copy()
    year_ago["period"] += pd.DateOffset(years=1)
    x = x.merge(year_ago, on=["ticker", "period"], how="left", suffixes=("", "_prev"), validate="1:1")
    x["score"] = (x.profit-x.profit_prev)/x.assets_prev
    x["known"] = x[["known", "known_prev"]].max(axis=1)
    x = x.sort_values(["known", "period"])
    x = x[x.period == x.groupby("ticker").period.cummax()].copy()
    x["i"] = days.searchsorted(x.known.to_numpy("datetime64[D]"), side="right")
    x = x[x.i < len(days)].drop_duplicates(["i", "ticker"], keep="last")
    # 行号随公告时间递增，向前取过去的最后一条记录，绝不反向填补。
    link = np.zeros((len(days), len(codes)), np.int32)
    link[x.i.to_numpy(), codes.get_indexer(x.ticker)] = np.arange(1, len(x)+1)
    np.maximum.accumulate(link, axis=0, out=link)
    missing = np.datetime64("NaT", "D")
    known = np.r_[missing, x.known.to_numpy("datetime64[D]")][link]
    period = np.r_[missing, x.period.to_numpy("datetime64[D]")][link]
    recent = (days[:, None]-period) <= np.timedelta64(190, "D")
    score = np.r_[np.nan, x.score.to_numpy(float)][link]
    good = recent & np.isfinite(score)
    if (known[recent] >= np.broadcast_to(days[:, None], link.shape)[recent]).any():
        raise ArithmeticError("Undisclosed report in valuation")
    result = np.where(good, score, np.nan), np.where(good, known, missing)
    if not with_quality:
        return result
    quality = [np.where(recent, np.r_[np.nan, x[k].to_numpy(float)][link], np.nan)
               for k in ("working", "operating")]
    return (*result, *quality, np.where(recent, known, missing))
