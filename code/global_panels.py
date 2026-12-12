"""按独立日期、品种和交易所重建三组价格检验输入。仅供原始资料复核。

美国同 us_panel.py。1980–1999 年股票和 2000–2016 年 ETF 分开提取。
印度数据 Timoth Dev A, NSE India Adjusted Equity Panel v3, CC BY-NC 4.0
https://www.kaggle.com/datasets/timontunes/nse-india-adjusted-equity-panel/versions/3
https://creativecommons.org/licenses/by-nc/4.0/
仅按年份下载 prices_2016.parquet 至 prices_2025.parquet，需要 pyarrow。
衍生处理包括换算日内相对价、拆分不连续证券区间、再投资估值和按月汇总。
数据作者称保留退市标的。但未核实历史名册、代码沿用或终止结算。仅适合非商业研究。
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import us_panel as us


NSE_DIGEST = "9966169a475d3f01cf6113dc60c3aeeaf77e713c04450996c5c0f9b663c797bb"


def _us_calendar(z):
    """1980–1999 年 XNYS 日历与 exchange_calendars 4.13.4 全量对照过。"""
    anchors = ("aa", "aep", "aet", "ba", "bmy", "cat", "cl", "cnp", "cvx", "dis")
    tables = [[r[:10] for r in z.read("Stocks/"+k+".us.txt").splitlines()
               if b"1980" <= r[:4] < b"2000"] for k in anchors]
    if any(t != tables[0] for t in tables[1:]) or len(tables[0]) != 5055:
        raise ValueError("Inconsistent early sessions")
    # 十个参照序列在 1999-11-16 均缺报，有十四个其他代码报价。1985-09-27 交易所休市。
    days = np.array(sorted(tables[0]+[b"1999-11-16"]), dtype="S10")
    dates = pd.DatetimeIndex(days.astype("U10"), name="date")
    if dates.has_duplicates or (dates.dayofweek > 4).any():
        raise ValueError("Invalid exchange calendar")
    return dates, days


def _early_quotes(raw, days):
    lines = [s for s in raw.splitlines() if b"1980" <= s[:4] < b"2000" and s[:10] != b"1985-09-27"]
    if not lines:
        return None, None
    a = np.loadtxt(BytesIO(b"\n".join(lines)), delimiter=",", usecols=range(6),
                   dtype=[("date", "S10"), ("ohlcv", "f8", 5)], ndmin=1)
    idx = days.searchsorted(a["date"])
    if (np.diff(idx) <= 0).any() or not np.array_equal(days[idx], a["date"]):
        raise ValueError("Unexpected early quote dates")
    q = a["ohlcv"]
    op, high, low, close, _ = q.T
    valid = (np.isfinite(q).all(1) & (q > 0).all(1)
             & (high >= np.maximum(op, close)) & (low <= np.minimum(op, close)))
    return idx[valid], q[valid]


def _result(dates, codes, table):
    if len(set(codes)) != len(codes):
        raise ValueError("Repeated identifier")
    return dict(dates=dates, codes=np.array(codes),
                **{k: table[:len(codes), j].T for j, k in enumerate(us.FIELDS)})


def _us(zip_path, early):
    with open(zip_path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != us.SHA256:
            raise ValueError("Archive digest mismatch")
    with ZipFile(zip_path) as z:
        dates, days = _us_calendar(z) if early else us._calendar(z)
        prefix = "Stocks/" if early else "ETFs/"
        symbols = sorted(x for x in z.namelist() if x.startswith(prefix) and x.endswith(".us.txt"))
        # SPY 之前用于日历核验。从新股票池剔除。两个目录的证券代码没有交集。
        if not early:
            symbols.remove("ETFs/spy.us.txt")
        table = np.empty((len(symbols), 6, len(days)))
        codes = []
        for name in symbols:
            raw = z.read(name)
            if early and b"\n19" not in raw:
                continue
            idx, rows = (_early_quotes if early else us._observations)(raw, days)
            if idx is None or not len(idx):
                continue
            panel = table[len(codes)]
            panel.fill(np.nan)
            us._fill(panel, idx, rows)
            codes.append(Path(name).stem.upper())
    return _result(dates, codes, table)


def indian_inputs(folder):
    """NSE 的 EQ 和 BE 系列，保留产品混合与新老代码。始末日不在样本内的字段不使用。

    量用实际成交额（千卢比），四价用对上次收盘的比，避开复权价格的绝对水平。
    估值用含股息的日总回报连乘。公司行动造成的断点和超出五个交易日的间断均重新开始，
    不允许在断点间产生信号或实现交易。同一证券在各时点仍只有一个有效代码。
    """
    files = [Path(folder)/f"prices_{y}.parquet" for y in range(2016, 2026)]
    h = hashlib.sha256()
    for f in files:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    if h.hexdigest() != NSE_DIGEST:
        raise ValueError("NSE file digest mismatch")
    fields = ["OPEN_ADJ", "HIGH_ADJ", "LOW_ADJ", "CLOSE_ADJ"]
    cols = ["DATE", "SESS", "SYMBOL", "SEGMENT", "TURNOVER_CR", "RET_1D", "EVENT_MASK", *fields]
    x = pd.concat([pd.read_parquet(p, columns=cols) for p in files], ignore_index=True)
    calendar = x[["DATE", "SESS"]].drop_duplicates().sort_values("DATE")
    dates = pd.DatetimeIndex(calendar.DATE, name="date")
    if (dates.has_duplicates or not np.array_equal(calendar.SESS, np.arange(2478))
            or dates[0] != pd.Timestamp("2016-01-01") or dates[-1] != pd.Timestamp("2025-12-31")
            or x.duplicated(["SYMBOL", "SESS"]).any()):
        raise ValueError("Invalid NSE trading sessions")
    gap = x.groupby(["SYMBOL", "SEGMENT"], sort=False).SESS.diff()
    start = x.RET_1D.isna()
    if ((gap <= 0).any() or not np.array_equal(start, gap.isna() | (gap > 5))
            or (x.EVENT_MASK & ~start).any() or (x.RET_1D <= -1).any()):
        raise ValueError("Inconsistent NSE discontinuities")
    parts = start.groupby(x.SYMBOL).cumsum()
    table = np.full((int(start.sum()), 6, len(dates)), np.nan)
    codes = []
    bars = x[fields].to_numpy(dtype=float)
    amounts = x.TURNOVER_CR.to_numpy(dtype=float)*10000.
    daily = x.RET_1D.fillna(0.).to_numpy(dtype=float)
    sessions = x.SESS.to_numpy()
    for (symbol, piece), rows in x.groupby(["SYMBOL", parts], sort=True).indices.items():
        panel = table[len(codes)]
        ix = sessions[rows]
        q = bars[rows]
        # 成交额因披露精度舍入为零时保留价格估值，在交易和流动性过滤中按缺报处理。
        ok = amounts[rows] > 0
        panel[4, ix[ok]] = amounts[rows][ok]
        rel = q[1:]/q[:-1, 3, None]
        panel[:4, ix[1:][ok[1:]]] = rel[ok[1:]].T
        stamps = np.arange(ix[0], ix[-1]+1)
        panel[5, stamps] = np.cumprod(1+daily[rows])[ix.searchsorted(stamps, side="right")-1]
        codes.append(f"{symbol}#{piece}.IN")
    return _result(dates, codes, table)


def global_inputs(source, market):
    if market == "india":
        return indian_inputs(source)
    if market not in ("us_early", "us_etf"):
        raise ValueError("Unknown price sample")
    return _us(source, market == "us_early")
