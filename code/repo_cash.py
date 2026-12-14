"""空闲现金的逆回购模拟。与股票、基金买卖共用同一笔资金，不向券商借款。

T 日成交，M 是 T 加期限自然日当日或之后的首个交易日。实占天数是 M 与 T 的下一
交易日之间的自然日差。按实占天数和 365 日计息。假定 M 开盘前本息可用于证券交易，
延迟压力情形再等一个交易日。整十万元出借，单笔不超过一亿元，全期使用较严格的下单规模。
按作业固定成本收出借本金的万分之五，到期返还本金不重复收费。资金只在到账时计收益，不复投利息。
https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20170519_4313753.shtml
https://www.sse.com.cn/lawandrules/sselawsrules2025/bond/trading/currency/c/c_20250606_10781048.shtml
https://www.xyzq.com.cn/xysec/info/article/23256702
https://www.xyzq.com.cn/xysec/service/11301
https://www.sse.com.cn/disclosure/announcement/general/c/c_20200127_4991582.shtml
"""
from __future__ import annotations

from trading_cost import RATE

import numpy as np
import pandas as pd

from repo_inputs import TERMS

FEES = np.full(len(TERMS), RATE)
LOT = 100_000
CEILING = 100_000_000


def calendar(dates):
    """月初及十五日之后前两天预留给建仓和补买。每半个月的最后一天也留空。"""
    half = (dates.year*24+dates.month*2+(dates.day > 15).astype(int)).to_numpy()
    starts = np.r_[True, half[1:] != half[:-1]]
    index = np.arange(len(dates))
    rank = index-np.maximum.accumulate(np.where(starts, index, 0))
    return half, rank >= 2


def horizon(stamps, j):
    """stamps 为自然日整数，返回日期能否确定、到期位置和实际计息天数。"""
    end = np.searchsorted(stamps, stamps[j]+np.asarray(TERMS))
    ok = end+1 < len(stamps)
    end = np.where(ok, end, j)
    return ok, end, stamps[end+1]-stamps[j+1]


def plans(days, opening, overnight=False):
    """只在预定日历上比较各个期限，择期只看过去 20 个交易日的开盘报价。"""
    if (not days.is_unique or not days.is_monotonic_increasing or days.hasnans
            or opening.shape != (len(days), len(TERMS)) or np.isinf(opening).any() or (opening <= 0).any()):
        raise ValueError("Misaligned schedule or invalid repo quote")
    stamps = days.to_numpy("datetime64[D]").astype(int)
    # 春节开市延后在休市期间公布。1 月 23 日及以前的申报不能预知延期。
    old = days.union(pd.DatetimeIndex(["2020-01-31"])) if days[0] < pd.Timestamp("2020-01-31") < days[-1] else days
    planned = old.to_numpy("datetime64[D]").astype(int)
    flags, usable = calendar(days)
    prior, _ = calendar(old)
    expected = pd.DataFrame(opening).shift(1).rolling(20, min_periods=15).quantile(.25).to_numpy()
    periods = []
    for j in range(len(days)-1):
        if not usable[j] or days[j] < pd.Timestamp("2018-01-01"):
            continue
        labels, schedule = (prior, planned) if days[j] < pd.Timestamp("2020-01-27") else (flags, stamps)
        ok, end, span = horizon(schedule, j)
        ok &= labels[end+1] == labels[j]
        forecast = expected[j]/36500-FEES/np.maximum(1, span)
        good = ok & (span > 0) & np.isfinite(forecast) & (forecast > 0)
        if overnight:
            good[1:] = False
        if not good.any():
            continue
        k = int(np.argmax(np.where(good, forecast, -np.inf)))
        # 此处才使用实际结算日期。即使后来假期改变，也不回头改期限。
        actual, dates, interest = horizon(stamps, j)
        if not actual[k] or interest[k] <= 0:
            raise ValueError("Cannot settle selected term")
        periods.append((j, k, int(dates[k]), int(interest[k]), forecast[k]))
    return periods


def sweep(mark, days, quotes, plan, capital, stress="open"):
    """所有资金金额为人民币元，nav 保持股票账本的初始单位。开盘仅作模拟成交代理。"""
    if (stress not in ("open", "low", "late", "thin") or capital <= 0 or not np.isfinite(capital)
            or not mark.index.is_unique or not mark.index.is_monotonic_increasing or not len(mark)
            or not mark.index.isin(days).all()):
        raise ValueError("Unexpected cash experiment")
    ix = mark.index.get_indexer(days)
    if not np.array_equal(days[(days >= mark.index[0]) & (days <= mark.index[-1])], mark.index):
        raise ValueError("Incomplete stock calendar")
    fee, gain, locked = np.zeros((3, len(mark)))
    cash = mark.cash_before.to_numpy()*capital
    reserved = mark.reserved.to_numpy()*capital
    np.testing.assert_allclose(cash, np.r_[capital, mark.cash.to_numpy()[:-1]*capital], rtol=0, atol=.01)
    blocked = np.any(mark[["sold", "bought", "reserved"]].to_numpy() > 1e-12, axis=1)
    release, prior, balance = -1, -1, 0.
    price = quotes["low" if stress == "low" else "open"]
    records = []
    for j, k, end, span, forecast in plan:
        if not prior < j < end < len(days) or not 0 <= k < len(TERMS) or span <= 0:
            raise ValueError("Invalid or unordered repo plan")
        prior = j
        if j < release or ix[j] < 0:
            continue
        # 所有方案共用同一张期限计划。只有资金确实可用时，才允许再借出本金。
        i = ix[j]
        available = cash[i]+min(0., balance)
        principal = np.floor(min(CEILING, available/(1+FEES[k]))/LOT)*LOT
        if stress == "thin":
            principal = np.floor(principal*.5/LOT)*LOT
        if principal <= 0 or not np.isfinite(price[j, k]):
            continue
        release = end+int(stress == "late")
        if release >= len(days) or ix[release] < 0:
            raise ValueError("Unsettled principal at account end")
        m = ix[release]
        if blocked[i:m].any():
            raise ArithmeticError("Repo occupies stock order cash")
        paid = principal*FEES[k]
        receipt = principal*price[j, k]/36500*span
        locked[i:m] += principal
        fee[i] += paid
        gain[m] += receipt
        # 仅在上笔回款后才会再次读取 balance，不提前使用到期收益。
        balance += receipt-paid
        records.append((days[j], days[end], days[release], TERMS[k], span, price[j, k],
                        principal, paid, receipt, forecast))
    realized = (gain-fee).cumsum()
    free = cash+realized-locked-reserved
    close = mark.cash.to_numpy()*capital+realized-locked
    if (free < -.01).any() or (close < -.01).any() or locked[-1] != 0:
        raise ArithmeticError("Negative or committed cash")
    account = pd.DataFrame(dict(date=mark.index, base_nav=mark.nav, nav=mark.nav+realized/capital,
                                locked=locked, fee=fee, interest=gain, free=free, closing_cash=close))
    trades = pd.DataFrame(records, columns=["date", "maturity", "available", "term", "days", "quote",
                                           "principal", "fee", "interest", "expected_per_day"])
    return account.reset_index(drop=True), trades
