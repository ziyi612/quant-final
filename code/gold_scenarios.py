"""历史金价路径压力测试，按月重新设定涨跌。只用作组合稳健性检验。

数据来自 World Bank Prospects Group, Commodity Price Data (The Pink Sheet).
https://datacatalog.worldbank.org/search/dataset/0038238/commodity-prices-history-and-projections
https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/world-bank-commodities-price-data-the-pink-sheet
按 CC BY 4.0 使用 https://creativecommons.org/licenses/by/4.0/ 。仅保留 1972 年 12 月
至 2015 年 12 月美元月均价的相邻月对数变化。项目自行计算和变换，世界银行未背书。
2026-12-02 版工作簿 SHA256 d7a0549513bec7dc4e3d86973f9ff723082cfd045b2c4a3283b6a4088ecc4e14
如需重建，安装 openpyxl 后运行 python code/gold_scenarios.py CMO-Historical-Data-Monthly.xlsx data

1973 至 2010 每年一月开始连续六年，逐月替换黄金 ETF 在 2020 至 2025 年的整月价格涨跌。
保留原日对数变化相对当月日均值的偏离、开盘相对昨收、成交额和原交易日历。由此构造
整条合成路径，再交给回测逐日读取。这不是预测时可用的信号，不还原当年汇率、交易条件、
股债联动或实际 ETF 收益。各段存在重叠，同一股票价格路径被重复使用。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

FILE = "gold_scenarios.npz"
MONTHS = pd.period_range("1973-01", "2015-12", freq="M")
STARTS = tuple(range(1973, 2011))
TARGET = pd.period_range("2020-01", "2025-12", freq="M")


def extract(workbook, destination):
    from openpyxl import load_workbook

    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        sheet = book["Monthly Prices"]
        if sheet["BR5"].value != "Gold" or "nominal US dollars" not in sheet["A2"].value:
            raise ValueError("Expected the monthly USD price sheet")
        wanted = pd.period_range("1972-12", "2015-12", freq="M").strftime("%YM%m")
        series = {}
        for line in sheet.iter_rows(min_row=7, max_col=70, values_only=True):
            if line[0] == "2016M01":
                break
            if line[0] in wanted:
                if line[0] in series:
                    raise ValueError("Duplicate monthly gold series")
                series[line[0]] = float(line[69])
        prices = np.array([series[x] for x in wanted])
        if len(series) != 517 or not np.all(np.isfinite(prices) & (prices > 0)):
            raise ValueError("Incomplete reference gold prices")
        np.savez_compressed(destination, months=MONTHS.to_numpy(dtype="datetime64[M]"),
                            log_change=np.diff(np.log(prices)))
    finally:
        book.close()


def read(data):
    with np.load(data/FILE, allow_pickle=False) as f:
        if set(f.files) != {"months", "log_change"} or not np.array_equal(
                f["months"], MONTHS.to_numpy(dtype="datetime64[M]")):
            raise ValueError("Unexpected reference price dates")
        values = f["log_change"]
    if values.shape != (len(MONTHS),) or not np.isfinite(values).all():
        raise ValueError("Invalid historical changes")
    return values


def substitute(series, history, year):
    if year not in STARTS:
        raise ValueError("Unknown stress date")
    i = (year-STARTS[0])*12
    scenario = history[i:i+len(TARGET)]
    if len(scenario) != len(TARGET) or not np.isfinite(scenario).all():
        raise ValueError("Incomplete synthetic path")
    months = series.dates.to_period("M")
    price, returns = series.price.copy(), series.returns.copy()
    if (series.income[:, 0] != 0).any() or not (price[:, 0] > 0).all():
        raise ValueError("Need positive gold prices without separate income")
    logs = np.diff(np.log(price[:, 0]), prepend=np.log(price[0, 0]))
    shift = np.zeros(len(months))
    for m, delta in zip(TARGET, scenario, strict=True):
        mask = months == m
        if not mask.any() or not series.traded[mask, 0].all():
            raise ValueError("Missing simulation month")
        shift[mask] = (delta-logs[mask].sum())/mask.sum()
    price[:, 0] *= np.exp(shift.cumsum())
    moved = shift != 0
    returns[moved, 0] = np.expm1(logs[moved]+shift[moved])
    if not np.isfinite(price).all() or not (price[:, 0] > 0).all():
        raise ArithmeticError("Invalid stressed prices")
    actual = np.diff(np.log(price[:, 0]), prepend=np.log(price[0, 0]))
    totals = pd.Series(actual, index=months).groupby(level=0).sum()
    np.testing.assert_allclose(totals.loc[TARGET], scenario, rtol=0., atol=1e-10)
    return replace(series, price=price, returns=returns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        dest = Path(folder)/FILE
        extract(args.workbook, dest)
        read(Path(folder))
        dest.replace(args.data/FILE)
