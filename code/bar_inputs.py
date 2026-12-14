"""在连续竞价期间逐段执行已定量的委托。原始数据版本同 closing_window。

离线仅保留触及证券日在盘前已知的参考价格、风险警示状态以及各五分钟区间的最高价、
最低价和成交股数。无交易区间用零值，交易间断后须重新观察。价格以分计。
复权映射使用此前最后有效收盘与本日已生效的除权因子，不用执行日收盘价反推股数。
盘前状态按当日证券标志代理。额外的报价数据只供盘后结算使用。
五分钟累计成交量与日线可能不同，分时上限只相对该分时数据源成立。禁止用当日全天
总量校正日内已发送的订单。独立逐笔对照见 tick_session.py 和 standing_ticks.py。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import closing_window
import extension_inputs as source
from market_snapshot import Archive
import snapshot_forward


FILE = "bar_capacity.npz"
FIELDS = ("high", "low", "volume")


def reference(cache, days, codes, fetch):
    """取得前收的本日除权参考价和当日风险警示标志。"""
    where = [("date", ">=", pd.Timestamp("2021-01-01")), ("date", "<=", days[-1])]
    keys = ["stock_code", "date"]
    quotes = source.read_sources(cache, "daily", fetch, where, keys+["close", "volume"])
    status = source.read_sources(cache, "valuation", fetch, where, keys+["is_st"])
    if (not quotes[keys].equals(status[keys]) or quotes.duplicated(keys).any()
            or status.loc[status.date >= days[0], "is_st"].isna().any()):
        raise ValueError("Mismatched daily labels")
    calendar = pd.DatetimeIndex(quotes.date.unique()).sort_values()
    if not calendar[calendar >= days[0]].equals(days):
        raise ValueError("Markets have inconsistent trading days")
    mark = quotes.close.where(quotes.volume > 0.)
    quotes["close"], quotes["st"] = mark, status.is_st.map({True: 1, False: 0}).fillna(-1).astype(np.int8)
    values = quotes.pivot(index="date", columns="stock_code", values=["close", "st"])
    close = values.close.reindex(index=calendar, columns=codes).to_numpy(float)
    st = values.st.reindex(index=days, columns=codes).fillna(-1).to_numpy(np.int8)
    adj = source.read_sources(cache, "adj_factor", fetch)
    early = adj[adj.ex_date < calendar[0]].sort_values("ex_date").drop_duplicates("stock_code", keep="last")
    adj = pd.concat([early.assign(ex_date=calendar[0]-pd.Timedelta(days=1)), adj[adj.ex_date >= calendar[0]]])
    factors = adj.pivot(index="ex_date", columns="stock_code", values="back_factor").reindex(columns=codes)
    factors = factors.reindex(calendar.union(factors.index)).ffill().reindex(calendar).fillna(1.).to_numpy()
    prev, _ = source.observe(close, factors, close > 0.)
    prev = np.rint(prev[-len(days):]*100.)
    return np.where((st >= 0) & np.isfinite(prev), prev, 0).astype(np.int32), st == 1


def batches(cache, year, dates, codes, fetch, *, values=False):
    """逐块校验原始记录。可同时读取金额供均价敏感性检验使用。"""
    import pyarrow.parquet as pq
    url = source.BASE+f"5min_clean/year={year}/part-0.parquet"
    src = Archive(url, *closing_window.ARCHIVES[year]).local(cache/f"closing-{year}", fetch)
    path = pq.ParquetFile(src)
    columns = ["stock_code", "datetime", *FIELDS]+(["amount"] if values else [])
    for batch in path.iter_batches(500_000, columns=columns, use_threads=False):
        labels = batch.column("stock_code").dictionary_encode()
        cols = codes.get_indexer(labels.dictionary.to_numpy(zero_copy_only=False))[labels.indices.to_numpy()]
        time = batch.column("datetime").to_numpy()
        day = time.astype("datetime64[D]")
        offset = time-day
        minute = offset.astype("timedelta64[m]").astype(int)
        ix = np.where(minute <= 690, (minute-575)//5, 24+(minute-785)//5)
        rows = dates.get_indexer(pd.DatetimeIndex(day))
        hi, lo, size = (batch.column(k).to_numpy() for k in FIELDS)
        if ((rows < 0).any() or (minute % 5 != 0).any() or not (offset == minute.astype("timedelta64[m]")).all()
                or not (((575 <= minute) & (minute <= 690)) | ((785 <= minute) & (minute <= 900))).all()
                or not np.isfinite([hi, lo, size]).all() or (hi < lo).any() or (lo < .01).any()
                or (size < 0).any() or (size % 1 != 0).any() or (size >= 2**32).any()):
            raise ValueError("Invalid bar data")
        keep = cols >= 0
        key = ((rows[keep]*len(codes)+cols[keep])*48+ix[keep])
        if np.unique(key).size != len(key):
            raise ValueError("Duplicate intraday stock quote")
        amount = batch.column("amount").to_numpy(zero_copy_only=False)[keep] if values else None
        yield key, np.rint(hi[keep]*100.), np.rint(lo[keep]*100.), size[keep], amount


def intervals(cache, year, dates, codes, fetch):
    """还原每天 48 根五分钟线。相同时间出现重复记录时报错。"""
    raw = np.zeros((len(dates)*len(codes)*48, 3), np.uint32)
    for key, high, low, volume, _ in batches(cache, year, dates, codes, fetch):
        if raw[key, 0].any():
            raise ValueError("Duplicate intraday stock quote")
        raw[key] = np.column_stack([high, low, volume])
    return raw.reshape(-1, 48, 3)


@dataclass(frozen=True)
class Tape:
    dates: pd.DatetimeIndex
    codes: np.ndarray
    previous: np.ndarray
    st: np.ndarray
    bars: np.ndarray
    index: np.ndarray | None = None
    used: np.ndarray | None = None

    def __post_init__(self):
        total = len(self.dates)*len(self.codes)
        n = total if self.index is None else len(self.index)
        if (not 0 < n <= total < 2**32 or not self.dates.is_monotonic_increasing or not self.dates.is_unique
                or self.dates.hasnans or not pd.Index(self.codes).is_unique
                or not self.previous.shape == self.st.shape == (n,) or (self.previous < 0).any()
                or self.previous.dtype != np.int32 or self.st.dtype != bool
                or self.bars.shape != (n, 48, 3) or self.bars.dtype != np.uint32
                or (self.index is not None and (self.index.shape != (n,) or self.index.dtype != np.uint32
                    or self.index[-1] >= total or not (self.index[1:] > self.index[:-1]).all() or self.used is not None))
                or (self.used is not None and (self.used.shape != (n,) or self.used.dtype != bool))):
            raise ValueError("Inconsistent bar table")

    def locate(self, i, j):
        if (not isinstance(i, (int, np.integer)) or j.ndim != 1 or not np.issubdtype(j.dtype, np.integer)
                or (len(j) and (not 0 <= i < len(self.dates) or j.min() < 0 or j.max() >= len(self.codes)))):
            raise ValueError("Missing bar index")
        key = np.int64(i)*len(self.codes)+j.astype(np.int64)
        if self.index is not None:
            loc = np.searchsorted(self.index, key)
            if (loc >= len(self.index)).any() or not np.array_equal(self.index[loc], key):
                raise ValueError("Uncovered orders. Replay with complete intraday data.")
            key = loc
        if self.used is not None:
            self.used[key] = True
        return key

    def lookup(self, i, j):
        key = self.locate(i, j)
        return self.previous[key], self.st[key], self.bars[key]


def load(data, cache, fetch=False, record=False):
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as z:
        names = z["codes"]
    codes = pd.Index([c[:6] for c in names])
    cal = source.read_sources(cache, "trade_calendar", fetch)
    days = pd.DatetimeIndex(cal.loc[cal.is_trading_day & cal.date.between("2022-01-01", source.END), "date"])
    if not codes.is_unique or len(days) != 1196 or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Invalid security identifiers or calendar")
    prev, st = reference(cache, days, codes, fetch)
    bars = np.empty((prev.size, 48, 3), np.uint32)
    for year in closing_window.ARCHIVES:
        ids = np.flatnonzero(days.year == year)
        part = intervals(cache, year, days[ids], codes, fetch)
        bars[ids[0]*len(codes):(ids[-1]+1)*len(codes)] = part
        print(year, len(part), flush=True)
        del part
    used = np.zeros(prev.size, bool) if record else None
    return Tape(days, names, prev.ravel(), st.ravel(), bars, used=used)


def pack(tape, dest):
    if tape.used is None or not tape.used.any():
        raise ValueError("No orders were recorded")
    where = np.flatnonzero(tape.used)
    i, j = np.divmod(where, len(tape.codes))
    dates, row = np.unique(i, return_inverse=True)
    cols, col = np.unique(j, return_inverse=True)
    values = tape.bars[where]
    np.savez_compressed(dest, dates=tape.dates[dates].to_numpy("datetime64[D]"), codes=tape.codes[cols],
                        index=(row*len(cols)+col).astype(np.uint32), previous=tape.previous[where], st=tape.st[where],
                        high=values[:, :, 0], low=values[:, :, 1], volume=values[:, :, 2])



def locations(tape, dates, codes):
    if tape.index is None:
        raise ValueError("Require a sparse source")
    i, j = np.divmod(tape.index.astype(np.int64), len(tape.codes))
    rows, columns = dates.get_indexer(tape.dates), pd.Index(codes).get_indexer(tape.codes)
    if (rows < 0).any() or (columns < 0).any():
        raise ValueError("Missing dates or codes in intraday archive")
    return rows[i]*len(codes)+columns[j]


def supplement(full, existing, dest):
    """重放额外账户时不复制主表证券日，先核对两个输入源的行情完全一致。"""
    if full.used is None:
        raise ValueError("Orders not recorded")
    idx = locations(existing, full.dates, full.codes)
    for key in ("previous", "st", "bars"):
        np.testing.assert_array_equal(getattr(full, key)[idx], getattr(existing, key))
    keep = full.used.copy()
    keep[idx] = False
    pack(Tape(full.dates, full.codes, full.previous, full.st, full.bars, used=keep), dest)


def combine(first, second):
    dates = first.dates.union(second.dates).sort_values()
    codes = np.union1d(first.codes, second.codes)
    if len(dates)*len(codes) >= 2**32:
        raise ValueError("Too many stock days")
    source = (first, second)
    keys = np.concatenate([locations(t, dates, codes) for t in source])
    order = np.argsort(keys)
    vectors = [np.concatenate([getattr(t, field) for t in source])[order] for field in ("previous", "st", "bars")]
    return Tape(dates, codes, *vectors, index=keys[order].astype(np.uint32))


def read(data, filename=FILE):
    with np.load(data/filename, allow_pickle=False) as src:
        bars = np.stack([src[k] for k in FIELDS], axis=2)
        return Tape(pd.DatetimeIndex(src["dates"]), src["codes"], src["previous"], src["st"], bars, src["index"])
