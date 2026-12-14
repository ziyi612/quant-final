"""可选的收盘成交压力模型。仅削减已由原撮合器准许的股票成交，基金保持原规则。

每日实际交易量与当日价格边界只在收盘撮合时使用。同日的成交量不能用于推算开盘成交，
因此第二笔也等到收盘。对照另设只延后、不限量的账户。成交还需符合原来的 20 日均额
及两天共用额度。以当日未复权股价换算股数，模拟整手和不足一手时一次性退出，
普通股按百股、科创板按至少两百股。保留原连续复权份额，拆股及红利再投资后只作近似。
当日成交量属于全天，集合竞价份额和排队位置未知。压力假设不是逐笔成交证明。

离线表只保留固定场景撮合时实际查询的证券日、百股价值、1% 容量与限价标记。
每次先由策略和撮合器生成待成交数量，此后才查询。查询范围不能用于选股。
若更改策略或计算环境导致出现其他委托，需使用完整行情重算。

交易规则参考
https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml
https://investor.szse.cn/knowledge/t20230308_599142.html
"""
from __future__ import annotations

from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
import pandas as pd

import market_snapshot as source


@dataclass(frozen=True)
class Tape:
    days: pd.DatetimeIndex
    codes: np.ndarray
    values: np.ndarray
    used: np.ndarray | None = None

    def __post_init__(self):
        if (len(self.days) == 0 or not self.days.is_monotonic_increasing or not self.days.is_unique
                or self.days.hasnans or not pd.Index(self.codes).is_unique
                or self.values.shape != (4, len(self.days), len(self.codes))
                or (self.used is not None and (self.used.shape != self.values.shape[1:] or self.used.dtype != bool))):
            raise ValueError("Inconsistent daily liquidity inputs")

    def lookup(self, i, j):
        if self.used is not None:
            self.used[i, j] = True
        return convert(self.values[:, i, j])


def convert(observations):
    close, floor, cap, size = observations.astype(float)
    valid = ((close > 0.) & (floor > 0.) & (cap > floor) & (size > 0.)
             & (close >= floor-.001) & (close <= cap+.001)
             & np.isfinite([close, floor, cap, size]).all(0))
    # 原始交易量单位为手，换算为股。上下限边缘都保留 0.001 元的误差余量。
    return (np.where(valid, close, 1.), np.where(valid, 100.*size, 0.),
            valid & (close < cap-.001), valid & (close > floor+.001))


FILE = "closing_capacity.npz"


def pack(tape, dest):
    """仅记录固定实验在成交阶段请求过的证券日。未保存策略、持仓、委托金额或成交结果。"""
    if tape.used is None or not tape.used.any():
        raise ValueError("No observed closing requests")
    i, j = np.nonzero(tape.used)
    close, shares, buy, sell = convert(tape.values[:, i, j])
    # 百股价值和日成交量 1% 的收盘价值。两列都用原报价精度转换。
    lot = np.where(shares > 0., close*100., 0.)
    limit = shares*close/100.
    flags = buy.astype(np.uint8)+2*sell.astype(np.uint8)
    dates, row = np.unique(i, return_inverse=True)
    cols, col = np.unique(j, return_inverse=True)
    idx = row*len(cols)+col
    np.savez_compressed(dest, days=tape.days[dates].to_numpy("datetime64[D]"), codes=tape.codes[cols],
                        index=idx.astype(np.uint32), lot=lot, limit=limit, flags=flags)


@dataclass(frozen=True)
class Sparse:
    days: pd.DatetimeIndex
    codes: np.ndarray
    index: np.ndarray
    lot: np.ndarray
    limit: np.ndarray
    flags: np.ndarray

    def __post_init__(self):
        if (not len(self.days) or self.days.hasnans or not self.days.is_unique
                or not self.days.is_monotonic_increasing or self.days[-1] >= pd.Timestamp("2026-01-01")
                or not pd.Index(self.codes).is_unique or len(self.index) == 0
                or self.index.ndim != 1 or self.index.dtype != np.uint32
                or not (self.index[1:] > self.index[:-1]).all()
                or self.index[-1] >= len(self.days)*len(self.codes)
                or not self.index.shape == self.lot.shape == self.limit.shape == self.flags.shape
                or not np.isfinite([self.lot, self.limit]).all() or (self.lot < 0.).any() or (self.limit < 0.).any()
                or not np.array_equal(self.lot > 0., self.limit > 0.)
                or self.flags.dtype != np.uint8 or (self.flags > 3).any() or self.flags[self.lot == 0.].any()):
            raise ValueError("Inconsistent settlement input")

    def lookup(self, i, j):
        # 表中没有的记录会中止复验，不能当成停牌或放行交易。
        i = np.asarray(i)
        if ((i.ndim and i.shape != j.shape) or not np.issubdtype(i.dtype, np.integer)
                or j.ndim != 1 or not np.issubdtype(j.dtype, np.integer)
                or (len(j) and ((i < 0).any() or (i >= len(self.days)).any()
                                 or (j < 0).any() or (j >= len(self.codes)).any()))):
            raise ValueError("Invalid row or column in settlement input")
        key = i.astype(np.int64)*len(self.codes)+j
        where = np.searchsorted(self.index, key)
        if (where >= len(self.index)).any() or not np.array_equal(self.index[where], key):
            raise ValueError("Uncovered auction. Repeat with the complete source archive.")
        flags = self.flags[where]
        close = np.where(self.lot[where] > 0., self.lot[where]/100., 1.)
        size = (self.limit[where]/close).astype(np.float32).astype(float)
        return close, size*100., flags & 1 != 0, flags & 2 != 0


def read(data, filename=FILE):
    with np.load(data/filename, allow_pickle=False) as z:
        return Sparse(pd.DatetimeIndex(z["days"]), z["codes"], z["index"], z["lot"], z["limit"], z["flags"])


def load(cache, fetch=False, *, record=False):
    with ZipFile(source.CAPITAL.local(cache, fetch)) as src:
        all_days = source.calendar(src)
        days = all_days[all_days < "2026-01-01"]
        codes = np.array(sorted(k.split("/")[2] for k in src.namelist() if k.endswith("/total_mv.day.bin")))
        fields = ("close", "down_limit", "up_limit", "volume")
        values = np.empty((len(fields), len(days), len(codes)), dtype=np.float32)
        for j, code in enumerate(codes):
            for k, key in enumerate(fields):
                values[k, :, j] = source.column(src, code, key, len(all_days))[:len(days)]
    return Tape(days, codes, values, np.zeros(values.shape[1:], dtype=bool) if record else None)


def round_lots(goal, volume, owned, star, *, sell):
    """输入为实际股数。部分卖出也按整手，完整卖出可包含剩余零股。"""
    if (not goal.shape == volume.shape == owned.shape == star.shape or goal.ndim != 1 or star.dtype != bool
            or not np.isfinite([goal, volume, owned]).all() or (goal < 0.).any()
            or (volume < 0.).any() or (owned < -1.e-7).any()):
        raise ValueError("Invalid executable quantities")
    allowed = np.minimum(goal, volume)
    if sell:
        allowed = np.minimum(allowed, np.maximum(owned, 0.))
    rounded = np.where(star, np.where(allowed >= 200., np.floor(allowed), 0.), np.floor(allowed/100.)*100.)
    if sell:
        complete = (owned > 0.) & (allowed >= owned-1.e-7)
        rounded = np.where(complete, allowed, rounded)
    return np.minimum(rounded, goal)


class Auction:
    close_only = True

    def __init__(self, tape, fraction):
        if fraction is not None and (not np.isfinite(fraction) or not 0. < fraction <= 1.):
            raise ValueError("Invalid daily volume fraction")
        self.tape, self.fraction = tape, fraction
        self.events = []
        self.last = -1

    def start(self, b, spec, cfg, mode):
        if self.last >= 0 or mode != "next_close" or spec["initial_capital"] <= 0.:
            raise ValueError("Auction requires independent closing fills")
        self.capital = spec["initial_capital"]
        self.days = b.dates
        self.n = len(b.codes)-2
        self.ix = self.tape.days.get_indexer(self.days)
        self.columns = pd.Index(self.tape.codes).get_indexer(b.codes[:-2])
        self.star = np.char.startswith(b.codes[:-2], "688") | np.char.startswith(b.codes[:-2], "689")

    def apply(self, i, stage, price, buy, sell, held):
        if (not self.last < i < len(self.days) or stage not in ("first", "next_close", "between")
                or price.shape != (self.n+2,) or not price.shape == buy.shape == sell.shape == held.shape
                or (buy < 0.).any() or (sell < 0.).any() or (sell > held+1.e-10).any()
                or ((buy > 0.) & (sell > 0.)).any() or not np.isfinite([buy, sell, held, price]).all()):
            raise ValueError("Invalid closing order")
        self.last = i
        j = np.flatnonzero((buy+sell)[:self.n] > 0.)
        if len(j) and (self.ix[i] < 0 or (price[j] <= 0.).any() or (self.columns[j] < 0).any()):
            raise ValueError("Uncovered stock or date. Use the complete archive for new scenarios.")
        close, volume, can_buy, can_sell = self.tape.lookup(self.ix[i], self.columns[j])
        valid = volume > 0.
        per_unit = price[j]*self.capital/close
        request = (buy[j]+sell[j])*per_unit
        participation = np.divide(request, volume, out=np.zeros_like(volume), where=volume > 0)
        result = [buy.copy(), sell.copy()]
        if self.fraction is not None:
            for side, passed in enumerate((can_buy, can_sell)):
                limit = np.where(passed, self.fraction*volume, 0.)
                order = result[side]
                shares = round_lots(order[j]*per_unit, limit, held[j]*per_unit, self.star[j], sell=bool(side))
                order[j] = np.minimum(order[j], shares/per_unit)
        actual = result[0][j]+result[1][j]
        filled = np.divide(actual*per_unit, volume, out=np.zeros_like(volume), where=volume > 0)
        if (np.any(result[0] > buy) or np.any(result[1] > sell)
                or (self.fraction is not None and (filled > self.fraction+1e-9).any())):
            raise ArithmeticError("Daily liquidity or prior quantity exceeded")
        self.events.append(dict(date=self.days[i], stage=stage, requested=len(j),
                                missing=int((~valid).sum()), clipped=int((actual < buy[j]+sell[j]-1.e-12).sum()),
                                above_five_pct=int((participation > .05+1.e-9).sum()),
                                peak_requested=float(participation.max(initial=0.)),
                                peak_filled=float(filled.max(initial=0.)),
                                requested_buy=buy[j]@price[j], requested_sell=sell[j]@price[j],
                                buy_cut=(buy[j]-result[0][j])@price[j], sell_cut=(sell[j]-result[1][j])@price[j]))
        return tuple(result)
