"""早期美国行情。来源与授权同 us_panel.py 的 Kaggle CC0 日线压缩包。
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs

1950 至 1961 年没有报价，1962 至 1969 年仅有两只股票，1970 年日历不完整。
选取 1971 至 1979 年，独立于 1980 年起的信号与预热期。该档只含 43 个历史标识，
全部有期末报价。按 global_check.past 逐月筛选并预留两次成交的严格口径仅有 25 期，
信号从 1977-10-31 至 1979-10-31，每期 25 至 34 只。放宽到 240 日有报价可得 55 期。
原始标识可能与后期重合，历史价格可能经事后复权或代码合并，幸存者偏差严重。
仅作额外压力检验，不代表当时完整的上市公司名册。
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

import us_panel as us


# exchange_calendars 4.13.4 XNYS，1971-01-01 至 1979-12-31，完整日历共 2272 日。
CALENDAR_SHA = "cf7c641c7e9392b0c8bf49ed37acf3ba48b9c1726c6779b91478bb1fc2a88807"


def _lines(archive, name):
    with archive.open(name) as f:
        header = f.readline().strip()
        first = f.readline()
        if not first or first[:4] >= b"1980":
            return []
        if header != us.HEADER:
            raise ValueError("Unexpected early quote format")
        lines = [first] + f.readlines()
    # 只有一个代码在耶稣受难日误报，交易所当日休市。
    return [x for x in lines if b"1971" <= x[:4] < b"1980" and x[:10] != b"1978-03-24"]


def inputs(zip_path):
    """仅载入先前测试日期之前的样本。字段和无成交时的估值约定同 us_panel.us_inputs。"""
    with open(zip_path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != us.SHA256:
            raise ValueError("Unexpected US archive")
    with ZipFile(zip_path) as z:
        names = sorted(k for k in z.namelist() if k.startswith("Stocks/") and k.endswith(".us.txt"))
        if len(names) != 7195 or len(set(names)) != len(names):
            raise ValueError("Invalid stock directory")
        raw = {k: lines for k in names if (lines := _lines(z, k))}
    calendar = np.array(sorted({x[:10] for lines in raw.values() for x in lines}), dtype="S10")
    dates = pd.DatetimeIndex(calendar.astype("U10"), name="date")
    if (len(dates) != 2272 or len(raw) != 43
            or hashlib.sha256(dates.to_numpy("datetime64[D]").tobytes()).hexdigest() != CALENDAR_SHA):
        raise ValueError("Unexpected early prices or trading calendar")
    table = np.full((len(raw), len(us.FIELDS), len(dates)), np.nan)
    codes = []
    for name, lines in raw.items():
        a = np.loadtxt(BytesIO(b"".join(lines)), delimiter=",", usecols=range(6),
                       dtype=[("date", "S10"), ("ohlcv", "f8", 5)], ndmin=1)
        idx = calendar.searchsorted(a["date"])
        if np.any(np.diff(idx) <= 0):
            raise ValueError("Duplicate or unordered sessions")
        q = a["ohlcv"]
        op, high, low, close, _ = q.T
        good = (np.isfinite(q).all(1) & (q > 0).all(1)
                & (high >= np.maximum(op, close)) & (low <= np.minimum(op, close)))
        if good.any():
            us._fill(table[len(codes)], idx[good], q[good])
            codes.append(name.split("/")[-1][:-4].upper())
    return dict(dates=dates, codes=np.array(codes),
                **{k: table[:len(codes), j, :].T for j, k in enumerate(us.FIELDS)})
