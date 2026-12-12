"""五组市场的月末、月中交错仓位检验输入，仅保留匿名的半月统计量。

python code/half_month.py us-stocks.zip nse_dir au.zip br.zip data/half_month.npz
原始文件及许可见 global_panels.py、us_panel.py 和 extra_global.py。
印度源自 Timoth Dev A，NSE India Adjusted Equity Panel v3，CC BY-NC 4.0。
https://www.kaggle.com/datasets/timontunes/nse-india-adjusted-equity-panel
https://creativecommons.org/licenses/by-nc/4.0/

两次均在信号后一个交易日收盘成交，分别按当期合格池等权计算，未扣交易成本。
一般每段单独建仓，成交和退出假设同 global_check.py。无完整退市或排队信息。
read(data) 仅供事后配对，要求两段均有至少 25 只合格证券。完整时序请用
read(data, complete=True)。月末入池后若月中不能交易，原仓自然延续且不计中间买卖。
该月中行 can_trade=False，沿用月末信号、不调整目标；blocked 仍按原始本金统计。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import extra_global as extra
import global_check as gc
from market_data import month_ends


MARKETS = gc.MARKETS + extra.MARKETS
COLUMNS = (*gc.COLUMNS, "mid")
ALL_COLUMNS = (*COLUMNS, "can_trade")


def carry(first, through):
    """月中没有有效信号，先按市值记账。两段毛值连乘须还原原篮子整月持有。"""
    half = first[0]
    if not np.isfinite(half) or half <= -1:
        raise ValueError("Invalid marked portfolio")
    end = tuple((value-half)/(1+half) for value in through[:2])
    np.testing.assert_allclose((1+half)*(1+np.array(end)), 1+np.array(through[:2]), atol=1e-12)
    return (half, half, 0.), (*end, through[2])


def rows(x, market, *, complete=False):
    days, prices, amounts = x["dates"], x["marks"], x["amount"]
    if (days.has_duplicates or not days.is_monotonic_increasing or days.hasnans or days[-1].year > 2025
            or len(set(x["codes"])) != len(x["codes"])
            or prices.shape != amounts.shape or prices.shape != (len(days), len(x["codes"]))):
        raise ValueError("Invalid price or calendar panel")
    ends = month_ends(days)
    months = days[ends].to_period("M")
    if not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Missing calendar month")
    middle = days.searchsorted(months.to_timestamp()+pd.Timedelta(days=14), side="right")-1
    for gaps in (False, True):
        for a, b, c in zip(ends[:-2], middle[1:-1], ends[1:-1], strict=True):
            if a < 252:
                continue
            if not (a+1 < b < c and days[b+1].month == days[c].month):
                raise ValueError("Invalid midmonth schedule")
            pair = []
            for i in (a, b):
                ids, signal = gc.past(prices[i-252:i+1], amounts[i-251:i+1], gaps)
                if signal is None:
                    break
                pair.append((ids, signal))
            if not pair or (not complete and len(pair) != 2):
                continue
            if len(pair) == 1:
                ids, signal = pair[0]
                first, rest = carry(gc.outcome(prices[a+1:b+2, ids], amounts[a+1:b+2, ids]),
                                    gc.outcome(prices[a+1:c+2, ids], amounts[a+1:c+2, ids]))
                yield market, gaps, days[a], days[a+1], days[b+1], len(ids), *signal, *first, False, True
                yield market, gaps, days[b], days[b+1], days[c+1], len(ids), *signal, *rest, True, False
                continue
            for i, j, (ids, signal) in zip((a, b), (b, c), pair, strict=True):
                gross = gc.outcome(prices[i+1:j+2, ids], amounts[i+1:j+2, ids])
                row = market, gaps, days[i], days[i+1], days[j+1], len(ids), *signal, *gross, i == b
                yield (*row, True) if complete else row


def save(records, destination):
    frame = pd.DataFrame.from_records(records, columns=ALL_COLUMNS)
    fields = {k: frame[k].to_numpy("datetime64[D]" if k in gc.DATES else str if k == "market" else None)
              for k in ALL_COLUMNS}
    np.savez_compressed(destination, **fields)
    read(destination, complete=True)


def pack(us_zip, nse_dir, australia, brazil, destination):
    from global_panels import global_inputs

    items = []
    for m in gc.MARKETS:
        items.extend(rows(global_inputs(nse_dir if m == "india" else us_zip, m), m, complete=True))
    for m, path in zip(extra.MARKETS, (australia, brazil), strict=True):
        for sample in extra.panels(path, m):
            items.extend(rows(sample, m, complete=True))
    save(sorted(items, key=lambda r: r[:3]), destination)


def read(data, *, complete=False):
    path = Path(data)
    with np.load(path/"half_month.npz" if path.is_dir() else path, allow_pickle=False) as f:
        if set(f.files) != set(ALL_COLUMNS):
            raise ValueError("Unexpected half-month fields")
        df = pd.DataFrame({k: f[k] for k in ALL_COLUMNS})
    if (df.isna().any().any() or df.gaps.dtype != bool or df.mid.dtype != bool
            or df.can_trade.dtype != bool or not df.can_trade[~df.mid].all()
            or df["count"].dtype.kind not in "iu" or (df["count"] < 25).any()
            or not np.isfinite(df[list(gc.VALUES)]).all().all()
            or any(df[k].dtype.kind != "M" for k in gc.DATES)
            or not ((df.date < df.entry) & (df.entry < df.exit) & (df.exit.dt.year <= 2025)).all()
            or not df.base.between(.25, 1.).all() or (df[["v21", "v63"]] < 0).any().any()
            or (df.ret_zero < -1).any() or (df.ret_zero > df.ret+1e-12).any()):
        raise ValueError("Invalid half-month data")
    for col in ("week", "month", "quarter", "blocked"):
        n = df[col]*df["count"]
        if not df[col].between(0, 1).all() or not np.allclose(n, np.rint(n), rtol=0, atol=1e-9):
            raise ValueError("Invalid breadth or blocked share")
    if (not np.array_equal(df.mid.to_numpy(), np.arange(len(df)) % 2 == 1)
            or not np.array_equal(df.market.to_numpy()[::2], df.market.to_numpy()[1::2])
            or not np.array_equal(df.gaps.to_numpy()[::2], df.gaps.to_numpy()[1::2])):
        raise ValueError("Invalid row order")
    groups = df.groupby(["market", "gaps"])
    if set(groups.groups) != {(m, g) for m in MARKETS for g in (False, True)}:
        raise ValueError("Missing half-month panel")
    for _, group in groups:
        first = group.iloc[::2].reset_index(drop=True)
        mid = group.iloc[1::2].reset_index(drop=True)
        months = first.entry.dt.to_period("M")
        if (len(first) != len(mid) or first.mid.any() or not mid.mid.all()
                or not first.exit.equals(mid.entry) or not (first.entry < mid.date).all()
                or not (first.date.dt.to_period("M")+1).equals(months)
                or not mid.date.dt.to_period("M").equals(months)
                or not mid.entry.dt.to_period("M").equals(months)
                or not mid.exit.dt.to_period("M").equals(months+1)
                or (mid.date.dt.day > 15).any() or (mid.entry.dt.day <= 15).any()
                or (first.entry.to_numpy()[1:] < mid.exit.to_numpy()[:-1]).any()):
            raise ValueError("Incomplete, shifted or overlapping half-month pair")
        frozen = ~mid.can_trade
        same = ["count", "base", "week", "month", "quarter", "v21", "v63"]
        if (not first.loc[frozen, same].equals(mid.loc[frozen, same])
                or not first.ret[frozen].equals(first.ret_zero[frozen])
                or (first.blocked[frozen] != 0).any()):
            raise ValueError("Cannot reset holdings or signals during a blocked rebalance")
    if complete:
        return df
    keep = np.repeat(df.can_trade.to_numpy().reshape(-1, 2).all(axis=1), 2)
    return df.loc[keep, list(COLUMNS)].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("us_zip", "nse_dir", "australia", "brazil", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.us_zip, args.nse_dir, args.australia, args.brazil, args.destination)
