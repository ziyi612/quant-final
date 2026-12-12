"""仅检验仓位信号的跨市场迁移，不复用选股或市值因子。

python code/global_check.py us-stocks.zip nse_dir data/global_check.npz
原始文件、日期、授权和缺报处理见 global_panels.py 与 us_panel.py。
印度年度行情源自 Timoth Dev A，NSE India Adjusted Equity Panel v3，CC BY-NC 4.0。
https://www.kaggle.com/datasets/timontunes/nse-india-adjusted-equity-panel
https://creativecommons.org/licenses/by-nc/4.0/
下列输入为按市场和月份汇总的衍生统计量。缺少完整退市资料，可能存在幸存者偏差。
每个月独立建仓。成交额为正时假设能够按收盘成交，未计手续费、冲击和持仓限制。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import month_ends
import regime
import stability


MARKETS = ("us_early", "us_etf", "india")
DATES = ("date", "entry", "exit")
VALUES = ("base", "week", "month", "quarter", "v21", "v63", "ret", "ret_zero", "blocked")
COLUMNS = ("market", "gaps", *DATES, "count", *VALUES)


def past(prices, amounts, gaps):
    """只读截至信号日的固定区间。成交额不足最低两成分位的证券不入池，缺报计零。"""
    if prices.ndim != 2 or len(prices) != 253 or amounts.shape != prices[1:].shape:
        raise ValueError("Need 253 marks and 252 turnover observations")
    valid = np.isfinite(amounts) & (amounts > 0)
    ids = np.flatnonzero(valid[-1] & (valid.sum(0) >= (240 if gaps else 252))
                         & np.isfinite(prices).all(0) & (prices > 0).all(0))
    if len(ids) < 25:
        return ids, None
    liquidity = np.where(valid[-20:, ids], amounts[-20:, ids], 0.).mean(0)
    ids = ids[liquidity >= np.quantile(liquidity, .2)]
    if len(ids) < 25:
        return ids, None
    p = prices[:, ids]
    # 接口需要市值和选股分数，常量占位。只使用其全体股票的两个字段，完全忽略小盘组。
    uniform = np.ones(len(ids))
    _, long = stability.signal_rule(p, uniform, np.zeros(len(ids)))
    short = regime.short_votes(p[-22:], uniform)["confirmed_all"]
    base = regime.exposure(long["confirmed"], short)
    broad = [(p[-1] > p[-n-1]).mean() for n in (5, 21, 63)]
    daily = np.log(p[-63:]/p[-64:-1]).mean(1)
    return ids, (base, *broad, daily[-21:].std(ddof=0), daily.std(ddof=0))


def outcome(mark, amount):
    """从首次买入日至退出日。买入失败留现金，卖出受阻分别沿用最后估值、归零。"""
    first = mark[0]
    bought = (amount[0] > 0) & np.isfinite(first) & (first > 0)
    blocked = bought & ~((amount[-1] > 0) & np.isfinite(mark[-1]))
    last = pd.DataFrame(mark).ffill().to_numpy()[-1]
    gross = np.divide(last, first, out=np.ones(len(first)), where=bought)
    return (gross-1).mean(), np.where(blocked, -1., gross-1).mean(), blocked.mean()


def rows(x, market):
    days, marks, amount = x["dates"], x["marks"], x["amount"]
    if (not days.is_monotonic_increasing or days.has_duplicates or days[-1].year > 2025
            or len(set(x["codes"])) != len(x["codes"])
            or amount.shape != marks.shape or marks.shape != (len(days), len(x["codes"]))):
        raise ValueError("Invalid market panel")
    ends = month_ends(days)
    for gaps in (False, True):
        for i, j in zip(ends[:-2], ends[1:-1], strict=True):
            if i < 252:
                continue
            ids, signal = past(marks[i-252:i+1], amount[i-251:i+1], gaps)
            if signal is None:
                continue
            future = outcome(marks[i+1:j+2, ids], amount[i+1:j+2, ids])
            yield market, gaps, days[i], days[i+1], days[j+1], len(ids), *signal, *future


def save(records, destination, markets=MARKETS):
    frame = pd.DataFrame.from_records(records, columns=COLUMNS)
    fields = {k: frame[k].to_numpy("datetime64[D]" if k in DATES else str if k == "market" else None)
              for k in COLUMNS}
    np.savez_compressed(destination, **fields)
    read(destination, markets)


def pack(us_zip, nse_dir, destination):
    from global_panels import global_inputs

    records = []
    for market in MARKETS:
        sample = global_inputs(nse_dir if market == "india" else us_zip, market)
        records.extend(rows(sample, market))
        del sample
    save(records, destination)


def read(data, markets=MARKETS):
    """每个市场同时列出严格口径和允许 12 个缺报日的敏感性检验。blocked 为受阻本金比例。"""
    path = Path(data)
    with np.load(path/"global_check.npz" if path.is_dir() else path, allow_pickle=False) as f:
        if set(f.files) != set(COLUMNS):
            raise ValueError("Unexpected timing fields")
        df = pd.DataFrame({k: f[k] for k in COLUMNS})
    if (df.isna().any().any() or df.gaps.dtype != bool or df["count"].dtype.kind not in "iu"
            or (df["count"] < 25).any() or not np.isfinite(df[list(VALUES)]).all().all()
            or (df[list(DATES)].dtypes.map(lambda t: t.kind) != "M").any()
            or not ((df.date < df.entry) & (df.entry < df.exit) & (df.exit.dt.year <= 2025)).all()
            or not (df.entry.dt.to_period("M") == df.date.dt.to_period("M")+1).all()
            or not (df.exit.dt.to_period("M") == df.date.dt.to_period("M")+2).all()
            or not df.base.between(.25, 1.).all()
            or (df[["v21", "v63"]] < 0).any().any()
            or (df.ret_zero < -1).any() or (df.ret_zero > df.ret+1e-12).any()):
        raise ValueError("Invalid timing data")
    for col in ("week", "month", "quarter", "blocked"):
        n = df[col]*df["count"]
        if not df[col].between(0, 1).all() or not np.allclose(n, np.rint(n), atol=1e-9, rtol=0):
            raise ValueError("Incorrect breadth or blocked share")
    groups = df.groupby(["market", "gaps"])
    if set(groups.groups) != {(m, g) for m in markets for g in (False, True)}:
        raise ValueError("Missing timing panel")
    for _, group in groups:
        if (group.entry.iloc[1:].to_numpy() < group.exit.iloc[:-1].to_numpy()).any():
            raise ValueError("Overlapping or repeated monthly returns")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("us_zip", "nse_dir", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.us_zip, args.nse_dir, args.destination)
