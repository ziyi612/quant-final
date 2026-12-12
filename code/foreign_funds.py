"""美国黄金和国债基金的两组替代行情。重建时执行
python code/foreign_funds.py us-stocks.zip data/foreign_funds.npz

Boris Marjanovic, Huge Stock Market Dataset，作者在 Kaggle 标注为 CC0 公有领域。
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs
作者说明日线已经调整现金分红及拆分。复权版本、逐笔事件和交易时点无法独立确认，
使用文件中的连续价格，仅按前一有效收盘归一化。没有单独现金事件记录，不再加分红。
收盘价乘成交量仅近似成交额，近 20 个交易日均值按千美元向下取整。上市历史和存续
情况可能存在选择偏差。2011-02-17 四只基金都缺报，按前收估值、禁交易，
包含该日的 20 日窗口成交额度归零。原始价格和逐日交易量均不随缓存提供。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

import funds
import us_panel

SYMBOLS = ("GLD.US", "IEF.US", "IAU.US", "SHY.US")
FIRST, LAST = "2005-02-25", "2016-12-30"
MISSING = "2011-02-17"
CALENDAR = "115aa23c9ea6a794f24ac874d0f5cbc37b1ff8fa084dd3b0615ae1655e014373"


def _relative(size, ix, bars):
    """先补齐交易所日历再计算滚动成交额。缺报不能跨过，次日相对最近收盘报价。"""
    if (bars.shape != (len(ix), 5) or not len(ix) or ix[0] != 0 or ix[-1] >= size
            or (np.diff(ix) <= 0).any() or not np.isfinite(bars).all() or (bars <= 0).any()):
        raise ValueError("Invalid fund observations")
    close = bars[:, 3]
    relative = np.zeros((size, 2))
    relative[ix[1:], 0] = close[1:]/close[:-1]-1
    relative[ix[1:], 1] = bars[1:, 0]/close[:-1]
    value = np.full(size, np.nan)
    value[ix] = close*bars[:, 4]/1000.
    adv = np.floor(pd.Series(value).rolling(20).mean().fillna(0.).to_numpy())
    return relative[:, 0], relative[:, 1], adv


def pack(source, destination):
    with Path(source).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != us_panel.SHA256:
            raise ValueError("Unexpected source archive")
    with ZipFile(source) as archive:
        dates, calendar = us_panel._calendar(archive)
        start = dates.get_loc(FIRST)
        dates = dates[start:]
        if dates[-1] != pd.Timestamp(LAST):
            raise ValueError("Unexpected reference calendar")
        valid = np.flatnonzero(dates != MISSING)
        groups = []
        for symbol in SYMBOLS:
            raw = archive.read("ETFs/"+symbol.lower()+".txt")
            idx, rows = us_panel._observations(raw, calendar)
            use = idx >= start
            if not np.array_equal(idx[use]-start, valid):
                raise ValueError("Unexpected quotation gap for "+symbol)
            groups.append(_relative(len(dates), valid, rows[use]))
    growth, opening, adv = (np.column_stack(parts) for parts in zip(*groups, strict=True))
    np.savez_compressed(destination, dates=dates.to_numpy("datetime64[D]"), symbols=np.array(SYMBOLS),
                        price_return=growth, opening=opening, adv_thousands=adv)


def read(data, alt=False, path=None):
    """首组 GLD 与 IEF，第二组 IAU 与 SHY。成交额单位为千美元。"""
    source = Path(data)/"foreign_funds.npz" if path is None else path
    with np.load(source, allow_pickle=False) as f:
        keys = ("price_return", "opening", "adv_thousands")
        if (set(f.files) != set(keys+("dates", "symbols")) or not np.array_equal(f["symbols"], SYMBOLS)):
            raise ValueError("Unexpected US fund cache")
        days = f["dates"]
        growth, opening, adv = (f[k] for k in keys)
    if (days.shape != (2984,) or days.dtype != "datetime64[D]"
            or hashlib.sha256(days.tobytes()).hexdigest() != CALENDAR
            or any(x.shape != (len(days), 4) or not np.isfinite(x).all() for x in (growth, opening, adv))):
        raise ValueError("Invalid US sessions or observations")
    dates = pd.DatetimeIndex(days, name="date")
    traded = dates != MISSING
    can_quote = traded.copy()
    can_quote[0] = False
    complete = pd.Series(traded).rolling(20).sum().eq(20).to_numpy()
    if ((growth <= -1).any() or (growth[~can_quote] != 0).any()
            or (opening[~can_quote] != 0).any() or (opening[can_quote] <= 0).any()
            or (adv != np.floor(adv)).any() or (adv[~complete] != 0).any() or (adv[complete] <= 0).any()):
        raise ValueError("Fund marks, gaps or turnover limits do not match the calendar")
    pair = slice(2, 4) if alt else slice(0, 2)
    changes = growth[:, pair]
    price = np.cumprod(1+changes, axis=0)
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("Invalid cumulative marks")
    result = funds.Series(dates, price, opening[:, pair], np.zeros_like(price), np.zeros_like(price, dtype=int),
                          adv[:, pair], changes, np.repeat(traded[:, None], 2, axis=1))
    result.symbols = SYMBOLS[pair]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.destination.parent) as folder:
        path = Path(folder)/"foreign_funds.npz"
        pack(args.archive, path)
        for alt in (False, True):
            read(folder, alt)
        path.replace(args.destination)
