"""同日账户的配对收益诊断。年化差均为新减旧的对数收益差，单位为小数。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compare(old: pd.Series, new: pd.Series) -> dict:
    """收盘净值期初为 1。按原路径剔除自然年，不重算交易，首尾年按实际覆盖期计。

    将每日对数差按月累加，以真实连续六个月为块，有放回地抽取 4000 条等月数路径。
    区块可跨年，不连接样本首尾。按每条路径实际交易日数年化并取 95% 百分位区间。
    """
    if not isinstance(old, pd.Series) or not isinstance(new, pd.Series):
        raise TypeError("Expected two Series of closing NAVs")
    dates = old.index
    if (not isinstance(dates, pd.DatetimeIndex) or not dates.equals(new.index) or dates.hasnans
            or not dates.is_monotonic_increasing or not dates.normalize().is_unique):
        raise ValueError("Expected one matched close per day in chronological order")
    nav = np.column_stack((old.to_numpy(dtype=float), new.to_numpy(dtype=float)))
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("Expected positive finite NAVs")
    # 首个交易日的收益也计入。先作配对差，避免两个账户被分别重抽。
    delta = np.diff(np.log(nav[:, 1])-np.log(nav[:, 0]), prepend=0.)
    monthly = pd.Series(delta, index=dates.tz_localize(None).to_period("M")).groupby(level=0).agg(["sum", "size"])
    n = len(monthly)
    if n < 6 or (np.diff(monthly.index.asi8) != 1).any():
        raise ValueError("Need six or more consecutive months without gaps")
    starts = np.random.default_rng(33).integers(n-5, size=(4000, (n+5)//6))
    pick = (starts[:, :, None]+np.arange(6)).reshape(4000, -1)[:, :n]
    gain, days = monthly["sum"].to_numpy(), monthly["size"].to_numpy()
    sims = 252*gain[pick].sum(1)/days[pick].sum(1)
    lo, hi = np.quantile(sims, [.025, .975])
    year = monthly["sum"].groupby(monthly.index.year).sum()
    total = float(year.sum())
    return dict(months=n, annual_log_gap=252*total/len(delta), block6_low=float(lo), block6_high=float(hi),
                years=len(year), year_wins=int((year > 1e-12).sum()), worst_year=int(year.idxmin()),
                worst_year_log_gap=float(year.min()), omit_year_count=len(year) if len(year) > 1 else 0,
                omit_year_wins=int(((total-year) > 1e-12).sum()))
