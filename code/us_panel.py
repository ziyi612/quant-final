"""从完整、固定摘要的 Kaggle 股票 ZIP 中重建美国市场检验用行情。

来源 https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs
仅使用 Stocks/ 的 2000 至 2016 年日线。另一个 Data/Stocks/ 目录是重复副本。
该快照按代码归档，未提供完整历史证券名册、退市结算或点时复权版本，存在幸存者偏差、
代码复用和修订风险。成交额用文件中的收盘价乘成交量近似，不能还原真实逐笔金额。
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd


SHA256 = "d9317c8fb2d63b9b00db5f933b6c9639d2bf7ea3b918169bb5cec5903dce85a1"
FIELDS = ("open", "high", "low", "close", "amount", "marks")
REFERENCE = ("msft", "ibm", "ko", "mcd", "csco", "jnj", "intc", "orcl", "pg", "mmm")
HEADER = b"Date,Open,High,Low,Close,Volume,OpenInt"


def _calendar(archive):
    """十份相互独立的股票报价表共享完整日历，SPY 上市行情文件只有其中一部分。"""
    def days(name):
        lines = archive.read(name).splitlines()[1:]
        return [x[:10] for x in lines if b"2000" <= x[:4] < b"2017"]

    tables = [days("Stocks/" + stock + ".us.txt") for stock in REFERENCE]
    if len(tables[0]) != 4277 or any(x != tables[0] for x in tables[1:]):
        raise ValueError("Conflicting reference calendars")
    spy = days("ETFs/spy.us.txt")
    if spy != [d for d in tables[0] if d >= b"2005-02-25" and d != b"2011-02-17"]:
        raise ValueError("Unexpected SPY coverage")
    calendar = pd.DatetimeIndex([d.decode("ascii") for d in tables[0]], name="date")
    if (calendar.has_duplicates or not calendar.is_monotonic_increasing
            or (calendar.dayofweek > 4).any()):
        raise ValueError("Invalid trading sessions")
    return calendar, np.array(tables[0], dtype="S10")


def _observations(raw, calendar):
    """仅用当日记录判断是否有成交。零量、无效价格和高低价冲突均作为缺报。"""
    if not raw:
        return np.empty(0, dtype=int), np.empty((0, 5))
    if raw.partition(b"\n")[0].strip() != HEADER:
        raise ValueError("Unexpected price file header")
    a = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1, usecols=range(6),
                   dtype=[("date", "S10"), ("ohlcv", "f8", 5)], ndmin=1)
    within = (a["date"] >= b"2000") & (a["date"] < b"2017")
    days, rows = a["date"][within], a["ohlcv"][within]
    if np.any(days[1:] <= days[:-1]):
        raise ValueError("Duplicate or unordered stock session")
    idx = calendar.searchsorted(days)
    offered = calendar[idx.clip(max=len(calendar)-1)] == days
    # 快照额外出现的 19 个日期都是星期六，禁止当成正常交易时段。
    if not offered.all() and (pd.DatetimeIndex(days[~offered].astype("U10")).dayofweek != 5).any():
        raise ValueError("Unrecognized weekday")
    op, high, low, close, _ = rows.T
    valid = (offered & np.isfinite(rows).all(axis=1) & (rows > 0).all(axis=1)
             & (high >= np.maximum(op, close)) & (low <= np.minimum(op, close)))
    return idx[valid], rows[valid]


def _fill(panel, idx, rows):
    """首笔成交无前收盘。日线缺报期间仅沿用历史估值，不提供可成交价格。"""
    close = rows[:, 3]
    relative = rows[1:, :4] / close[:-1, None]
    panel[:4, idx[1:]] = relative.T
    panel[4, idx] = close * rows[:, 4] / 1000.
    stamps = np.arange(idx[0], idx[-1]+1)
    panel[5, stamps] = close[idx.searchsorted(stamps, side="right")-1]


def us_inputs(zip_path):
    """返回时间在行、证券在列的矩阵。日内四价为相对上次有效收盘的倍数。

    amount 是千美元，marks 是源文件价格。首笔交易前、末次记录后没有估值。
    末次报价日期只能用于事后核查，不能据此提前筛掉证券或以末日价格预先卖出。
    低于 252 次有效成交的证券无法形成完整观察窗。回测还须各时点独立检查历史长度。
    """
    digest = hashlib.sha256()
    with open(zip_path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("Unexpected US market archive")
    with ZipFile(zip_path) as archive:
        dates, calendar = _calendar(archive)
        names = sorted(f for f in archive.namelist() if f.startswith("Stocks/") and f.endswith(".us.txt"))
        if len(names) != 7195 or len(set(names)) != len(names):
            raise ValueError("Unexpected stock directory")
        # 只保留一张连续表，逐只解压。空余行不写入导出的快照。
        table = np.empty((len(names), len(FIELDS), len(calendar)), dtype=float)
        codes = []
        for name in names:
            idx, rows = _observations(archive.read(name), calendar)
            if len(idx) < 252:
                continue
            panel = table[len(codes)]
            panel.fill(np.nan)
            _fill(panel, idx, rows)
            codes.append(name.split("/")[-1][:-4].upper())
    if len(codes) != len(set(codes)):
        raise ValueError("Duplicate US symbol")
    return dict(dates=dates, codes=np.array(codes),
                **{key: table[:len(codes), j, :].T for j, key in enumerate(FIELDS)})
