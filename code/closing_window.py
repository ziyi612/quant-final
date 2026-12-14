"""按五分钟行情核对收盘时段的撮合容量。参见 window_study.py。

来源与版本见 extension_inputs.py。沪深收盘集合竞价为 14:57 至 15:00，行情的末根
五分钟线还包含之前两分钟。把整根线的成交量用于收盘撮合仍可能过于乐观。日线、
分钟线的缺失和不同供应商的报价偏差也可能使交易受阻。以下仅作容量压力测试。
https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml
https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf#page=7

day 为有日线的全天成交股数。matched 也按全天成交股数，但只保留末根报价与日线
收盘一致的记录。last 将 matched 的成交量换为末根股数。分时合计若超过全天股数，
按比例缩小末根，不向上补量。收盘价格、成交量和两种行情是否吻合只在收盘结算时
可用。与 auction_capacity 一样，压缩表只含固定试验申请结算的证券日，每次访问
缺少记录都会报错。策略不能根据表中出现的代码和日期决定持仓。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import extension_inputs as source
from market_snapshot import Archive


FILE = "last_five.npz"
VIEWS = ("day", "matched", "last")
ARCHIVES = {
    2022: (760547146, "192fac7fc2e61e5c5cd19057c5cd2e8b644918d6b846c3f6905f1b110ef6910f"),
    2023: (779343730, "19ab4ddd903f2a90288a5a9677d7d7167aff3cadb723f235d0962c94e627306b"),
    2024: (789776520, "dd16f018cc60331afa174ce27a3b0ca0f0f7b3c236c02b180e213d3247d68c58"),
    2025: (797955250, "baeed6b924c818c3eda31a6994d1dd33e3ed2dd5acd0d38f64573d20c185fe51"),
    2026: (862185659, "397b26f0a2cdbb0e75b316bd44a8adb053d1b4a6e0f3854998a0848d5e847a08"),
}


def blocks(parquet, batch_size=500_000):
    """分块累计每只股票每天的股数，并单独取时间戳 15:00 的最后一根。"""
    fields = ["stock_code", "datetime", "close", "volume"]
    for batch in parquet.iter_batches(batch_size, columns=fields, use_threads=False):
        symbols = batch.column("stock_code").dictionary_encode()
        code = symbols.indices.to_numpy()
        time = batch.column("datetime").to_numpy()
        dates = time.astype("datetime64[D]")
        offset = time-dates
        minutes = offset.astype("timedelta64[m]").astype(int)
        price, volume = (batch.column(k).to_numpy() for k in ("close", "volume"))
        if (not np.isfinite([price, volume]).all() or (price <= 0.).any() or (volume < 0.).any()
                or (volume % 1 != 0).any() or np.isnat(time).any()
                or not (offset == minutes.astype("timedelta64[m]")).all() or (minutes % 5 != 0).any()
                or not (((575 <= minutes) & (minutes <= 690)) | ((785 <= minutes) & (minutes <= 900))).all()):
            raise ValueError("Invalid five-minute interval or quote")
        edges = np.r_[0, np.flatnonzero((dates[1:] != dates[:-1]) | (code[1:] != code[:-1]))+1]
        closing = minutes == 900
        yield pd.DataFrame(dict(stock_code=symbols.dictionary.to_numpy(zero_copy_only=False)[code[edges]],
                                date=dates[edges], bars=np.diff(np.r_[edges, len(code)]),
                                final=np.add.reduceat(closing.astype(int), edges),
                                last=np.add.reduceat(price*closing, edges),
                                lots=np.add.reduceat(volume*closing, edges),
                                total=np.add.reduceat(volume, edges)))


def observations(cache, year, fetch):
    import pyarrow.parquet as pq
    url = source.BASE+f"5min_clean/year={year}/part-0.parquet"
    path = Archive(url, *ARCHIVES[year]).local(cache/f"closing-{year}", fetch)
    raw = pd.concat(blocks(pq.ParquetFile(path)), ignore_index=True)
    keys = ["stock_code", "date"]
    grouped = raw.groupby(keys, as_index=False, sort=False).sum()
    daily = source.read_sources(cache, "daily", fetch, [("date", ">=", pd.Timestamp(year, 1, 1)),
                                ("date", "<", pd.Timestamp(year+1, 1, 1))], keys+["close", "volume"])
    return daily[daily.volume > 0].merge(grouped, on=keys, how="left", validate="1:1")


def quantities(x):
    """一手的口径由原撮合器处理。这里用人民币分和实际股数，缺失分钟线只影响后两组。"""
    if (x.empty or not np.isfinite(x[["close", "volume"]]).all().all() or (x.close <= 0.).any()
            or (x.volume <= 0.).any() or (x.volume % 1 != 0).any() or x.bars.gt(48).any()
            or (x.final > 1).any() or x.total.lt(x.lots).any() or x.lots.lt(0.).any()):
        raise ValueError("Invalid daily or intraday settlement record")
    cents = np.rint(x.close.to_numpy()*100)
    if (cents < 1).any() or (cents >= 2**32).any():
        raise ValueError("Invalid closing price")
    aligned = ((x.final == 1) & ((x["last"]-x.close).abs() < .001) & (x.lots > 0.)
               & (x.lots <= x.volume) & (x.total >= x.lots))
    size = x.lots*np.minimum(1., x.volume/x.total.where(x.total > 0.))
    final = np.floor(size.where(aligned, 0.).to_numpy())
    return cents.astype(np.uint32), x.volume.to_numpy(np.int64), final.astype(np.int64)


@dataclass(frozen=True)
class Table:
    days: pd.DatetimeIndex
    codes: np.ndarray
    cents: np.ndarray
    full: np.ndarray
    last: np.ndarray
    index: np.ndarray | None = None
    used: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.days)*len(self.codes)
        ix = self.index
        if (not n or n >= 2**32 or not self.days.is_unique or not self.days.is_monotonic_increasing
                or self.days.hasnans or self.days[0].year < 2022 or self.days[-1] > source.END
                or self.codes.ndim != 1 or not pd.Index(self.codes).is_unique
                or (ix is not None and (ix.dtype != np.uint32 or ix.ndim != 1 or not len(ix)
                    or ix[-1] >= n or not (ix[1:] > ix[:-1]).all() or self.used is not None))
                or (self.used is not None and (self.used.dtype != bool or self.used.shape != (n,)))
                or not self.cents.shape == self.full.shape == self.last.shape == (n if ix is None else len(ix),)
                or self.cents.dtype != np.uint32 or self.full.dtype != np.int64 or self.last.dtype != np.int64
                or (self.last < 0).any() or (self.last > self.full).any()
                or not np.array_equal(self.cents == 0, self.full == 0)):
            raise ValueError("Invalid closing capacity input")

    def view(self, name):
        if name not in VIEWS:
            raise ValueError("Unexpected closing window")
        return Window(self.days, self.codes, self, name)


@dataclass(frozen=True)
class Window:
    days: pd.DatetimeIndex
    codes: np.ndarray
    table: Table
    name: str

    def lookup(self, i, j):
        if (not isinstance(i, (int, np.integer)) or not np.issubdtype(j.dtype, np.integer) or j.ndim != 1
                or (len(j) and (not 0 <= i < len(self.days) or j.min() < 0 or j.max() >= len(self.codes)))):
            raise ValueError("Missing day or code")
        key = np.int64(i)*len(self.codes)+j.astype(np.int64)
        t = self.table
        if t.used is not None:
            t.used[key] = True
        if t.index is not None:
            k = np.searchsorted(t.index, key)
            if (k >= len(t.index)).any() or not np.array_equal(t.index[k], key):
                raise ValueError("Uncovered closing request. Replay from the raw archives.")
            key = k
        size = t.full[key] if self.name == "day" else t.last[key]
        if self.name == "matched":
            size = np.where(size > 0, t.full[key], 0)
        valid = size > 0
        return np.where(valid, t.cents[key]/100., 1.), size.astype(float), valid, valid


def load(data, cache, fetch=False, record=False):
    import snapshot_forward
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as prior:
        codes = prior["codes"]
    lookup = pd.Index([c[:6] for c in codes])
    if not lookup.is_unique:
        raise ValueError("Ambiguous security code")
    calendars, parts = [], []
    for year in ARCHIVES:
        rows = observations(cache, year, fetch)
        days = pd.DatetimeIndex(rows.date.unique()).sort_values()
        calendars.append(days)
        rows = rows[rows.stock_code.isin(lookup)]
        keys = days.get_indexer(rows.date)*len(codes)+lookup.get_indexer(rows.stock_code)
        part = []
        for values in quantities(rows):
            a = np.zeros(len(days)*len(codes), values.dtype)
            a[keys] = values
            part.append(a)
        parts.append(part)
        print(year, len(rows), int((part[2] > 0).sum()), flush=True)
    days = calendars[0].append(calendars[1:])
    if len(days) != 1196 or days[0] != pd.Timestamp("2022-01-04") or days[-1] != source.END:
        raise ValueError("Incomplete closing calendar")
    used = np.zeros(len(days)*len(codes), bool) if record else None
    return Table(days, codes, *(np.concatenate(arrays) for arrays in zip(*parts, strict=True)), used=used)


def pack(table, dest):
    if table.used is None or not table.used.any():
        raise ValueError("Missing original closing requests")
    idx = np.flatnonzero(table.used)
    i, j = np.divmod(idx, len(table.codes))
    dates, row = np.unique(i, return_inverse=True)
    cols, col = np.unique(j, return_inverse=True)
    np.savez_compressed(dest, days=table.days[dates].to_numpy("datetime64[D]"), codes=table.codes[cols],
                        index=(row*len(cols)+col).astype(np.uint32), cents=table.cents[idx],
                        full=table.full[idx], last=table.last[idx])


def read(data):
    with np.load(data/FILE, allow_pickle=False) as src:
        return Table(pd.DatetimeIndex(src["days"]), src["codes"], src["cents"], src["full"], src["last"],
                     index=src["index"])
