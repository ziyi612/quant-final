"""追加两组本币计价的月度仓位检验。沿用 global_check.rows，不改权重或选股。

python code/extra_global.py au.zip br.zip data/extra_global.npz
两份原始 ZIP 均由作者标为 CC0，使用以下固定版本。
Ash Bellett, Australian Historical Stock Prices, v1
https://www.kaggle.com/datasets/ashbellett/australian-historical-stock-prices/versions/1
Larxel, Brazilian Stock Market, v859
https://www.kaggle.com/datasets/andrewmvd/brazilian-stock-market/versions/859

澳洲取固定百家大型公司，巴西按股票类别代码筛选。均有幸存者偏差，不包含完整退市结算。
依据当日有效报价和正成交量模拟可交易状态。停牌、数据缺失和退市无法区分。
估值用源文件 Adj Close，成交额用 Close 乘成交量近似。只作历史压力检验。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import global_check as gc


MARKETS = ("australia", "brazil")
ZIP_SHA = {
    "australia": "9937335a0d0ec1e827910d25ec63546dc6fff7b2d92443470c0bb0a9c69ebd23",
    "brazil": "cb8d65fddcdbdce366a0fa8d15402dd07e95d466d6f8af939d89b1b92b758d9e",
}
CALENDAR = {
    # 与 exchange_calendars 4.13.4 的 XASX、BVMF 各自全量日历核对。
    "australia": "e24acc4f32dd0287c532c22626eeeccfb983edf9dccb409f5d6e84a37568770e",
    "brazil": "2e24d82b0788ff5021b58c90c6786ce922be0a13d7d159b600119ab2571f34df",
}
CLOSED = {
    "australia": "2000-01-26 2000-06-12",
    "brazil": ("2012-11-15 2016-04-21 2017-06-15 2017-09-07 2017-10-12 2017-11-02 "
               "2017-11-15 2017-11-20 2017-12-25 2017-12-29 2018-01-25"),
}
MISSING = {"australia": "2011-03-14 2011-08-01 2011-10-03 2011-11-01", "brazil": "2020-11-20"}


def panels(path, market):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ZIP_SHA[market]:
            raise ValueError("Unexpected market ZIP")
    with ZipFile(path) as z:
        if market == "australia":
            x = pd.concat([pd.read_csv(z.open(k)).assign(Symbol=Path(k).stem) for k in sorted(z.namelist())])
            x = x[x.Date.str[:4] < "2020"].copy()
        else:
            x = pd.read_csv(z.open("bovespa_stocks.csv"))
            # 后续年份有重复、报价字段冲突和股票池断层。完整年份仅取 2010–2021。
            x = x[(x.Date.str[:4] < "2022") & x.Symbol.str.fullmatch("[A-Z][A-Z0-9]{3}[3456]")].copy()
    x["Date"] = pd.to_datetime(x.Date.str[:10], format="%Y-%m-%d")
    if x.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Repeated quote")
    valid = ((x.Volume > 0) & (x["Adj Close"] > 0) & (x.Low > 0) & (x.High >= x.Close)
             & (x.Low <= x.Close) & (x.High >= x.Open) & (x.Low <= x.Open))
    x = x[valid & ~x.Date.isin(pd.to_datetime(CLOSED[market].split()))].copy()
    x["amount"] = x.Close*x.Volume/1000
    dates = pd.DatetimeIndex(x.Date.unique()).union(pd.to_datetime(MISSING[market].split())).sort_values()
    if hashlib.sha256(dates.to_numpy("datetime64[D]").tobytes()).hexdigest() != CALENDAR[market]:
        raise ValueError("Exchange calendar mismatch")
    # 2011 年澳洲三个入场或退出日全市场缺报，剔除这一整年并在两段分别预热。
    # 巴西整日缺报仅出现于月内，保留日期和缺报，严格口径将按原规则中断。
    ranges = (dates[dates.year < 2011], dates[dates.year > 2011]) if market == "australia" else (dates,)
    for section in ranges:
        frame = x.loc[x.Date.isin(section)].pivot(index="Date", columns="Symbol",
                                                 values=["amount", "Adj Close"]).reindex(section)
        prices = frame["Adj Close"]
        # 始终沿用上次有效估值，交易开关只看当日金额，避免用事后报价判断停牌或退出。
        marks = prices.ffill()
        cash = frame["amount"].reindex(columns=marks.columns)
        if not (cash.iloc[~section.to_period("M").duplicated()].count(axis=1) >= 25).all():
            raise ValueError("Insufficient execution-day coverage")
        yield dict(dates=section, codes=marks.columns.to_numpy(), marks=marks.to_numpy(), amount=cash.to_numpy())


def pack(australia, brazil, destination):
    items = []
    for market, path in zip(MARKETS, (australia, brazil), strict=True):
        for sample in panels(path, market):
            items.extend(gc.rows(sample, market))
    items.sort(key=lambda item: item[:3])
    gc.save(items, destination, markets=MARKETS)


def read(data):
    path = Path(data)
    return gc.read(path/"extra_global.npz" if path.is_dir() else path, markets=MARKETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("australia", "brazil", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.australia, args.brazil, args.destination)
