"""只读的外部复验输入，原始数据不进入作业仓库。

https://github.com/noblechang/a-share-data/releases/tag/FREE_DATA_v0
https://huggingface.co/datasets/joshuaxql/qlib_data/tree/ee0fa6b2299cb5e927d2df491888c84f6c9c027a
https://github.com/joshuaxql/qlib/blob/001b5cd18393564de96af0125e3b689448e332a4/docs/pit.md

使用两个固定版本的公开快照。BaoStock 快照含原始股票日线与行业历史，另一个快照
来自 Tushare，含逐日市值、涨跌停价与分公告日的财务数据。版本及公告日检查不能
消除历史修订风险。按需加 --fetch，下载约 1.8 GB，需要 pyarrow，无需安装 Qlib。
压缩包固定校验后只读取所需成员，不向文件系统展开。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile
from tempfile import NamedTemporaryFile
import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Archive:
    url: str
    length: int
    digest: str

    def local(self, cache: Path, fetch: bool) -> Path:
        item = cache/self.url.split("/")[-1]
        if item.is_file():
            with item.open("rb") as src:
                if item.stat().st_size != self.length or hashlib.file_digest(src, "sha256").hexdigest() != self.digest:
                    raise ValueError(f"Wrong data version or damaged file: {item}")
            return item
        if not fetch:
            raise FileNotFoundError(f"Missing {item}. Use --fetch to download this snapshot.")
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as dst:
            partial = Path(dst.name)
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(self.url, timeout=120) as src, partial.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    if dst.tell()+len(chunk) > self.length:
                        raise ValueError("Unexpected archive length")
                    digest.update(chunk)
                    dst.write(chunk)
                if dst.tell() != self.length or digest.hexdigest() != self.digest:
                    raise ValueError("Download failed snapshot check")
            if item.exists():
                return self.local(cache, False)
            partial.rename(item)
            return item
        finally:
            partial.unlink(missing_ok=True)


BARS = Archive("https://github.com/noblechang/a-share-data/releases/download/FREE_DATA_v0/a-share-raw-v0.tar",
               927546368, "9e5d9d7386f695f5b255b4d44adb435aec410c5df4276f8db44be111deed0d35")
CAPITAL = Archive("https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/"
                  "ee0fa6b2299cb5e927d2df491888c84f6c9c027a/cn_data.zip",
                  883089271, "50d6fbb35634eb858f0e665e4811cbcbdcaccfba1d1e0084e8b7227deae17757")
BARS_FIELDS = "pctChg tradestatus isST close preclose open high low amount volume turn".split()
HEADER = struct.Struct("<8sII16sQ32s")
RECORD = np.dtype([("field", "<u4"), ("date", "<u4"), ("period", "<u4"),
                   ("value", "<f8"), ("next", "<u8")])


def table(archive, path, columns=None):
    import pyarrow.parquet as pq
    member = path if isinstance(path, tarfile.TarInfo) else archive.getmember(path)
    if not member.isfile() or not 0 < member.size <= 110_000_000:
        raise ValueError("Unexpected snapshot entry")
    with archive.extractfile(member) as stream:
        raw = stream.read()
    if len(raw) != member.size:
        raise ValueError("Incomplete parquet")
    return pq.read_table(io.BytesIO(raw), columns=columns, use_threads=False)


def symbol(code):
    if len(code) != 9 or code[-3:] not in (".SH", ".SZ") or not code[:6].isdigit():
        raise ValueError("Invalid mainland ticker")
    return code[-2:].lower()+"."+code[:6]


def trading_days(archive, start):
    c = table(archive, "raw/trade_calendar/trade_calendar.parquet").to_pandas()
    days = pd.DatetimeIndex(c.loc[c.is_trading_day == "1", "calendar_date"], name="date")
    if not days.is_unique or not days.is_monotonic_increasing or days.hasnans:
        raise ValueError("Invalid session calendar")
    return days[days >= start]


def bars(archive, days, codes, *, fields=BARS_FIELDS):
    """只选择样本内的股票。没有成交的日期保留原停牌标记。"""
    if (not days.is_unique or not days.is_monotonic_increasing or days.hasnans or len(days) == 0
            or len(codes) != len(set(codes))):
        raise ValueError("Misaligned price request")
    if not fields or len(set(fields)) != len(fields) or not set(fields).issubset(BARS_FIELDS):
        raise ValueError("Unsupported daily fields")
    result = np.full((len(fields), len(days), len(codes)), np.nan)
    first, last = str(days[0].date()), str(days[-1].date())
    lookup = {s: j for j, s in enumerate(days.strftime("%Y-%m-%d"))}
    members = {m.name: m for m in archive if m.isfile() and m.name.startswith("raw/bars_daily/")}
    for j, code in enumerate(codes):
        ticker = symbol(code)
        venue = "SSE" if ticker.startswith("sh.") else "SZSE"
        path = f"raw/bars_daily/CN_{venue}_{code[:6]}.parquet"
        t = table(archive, members[path], ["date", "code", "adjustflag", *fields])
        if not t.num_rows or t.column("date")[-1].as_py() < first:
            continue
        # 文件逐日有序。取首尾下标后先切片，避免把十六年的文本转成数值。
        dates = t.column("date").to_numpy()
        lo, hi = np.searchsorted(dates, first), np.searchsorted(dates, last, side="right")
        if lo == hi:
            continue
        batch = t.slice(lo, hi-lo).to_pandas(use_threads=False)
        if (not batch.code.eq(ticker).all() or not batch.adjustflag.eq("3").all()
                or not batch.date.is_unique or not batch.date.is_monotonic_increasing):
            raise ValueError(f"Invalid price history for {code}")
        ix = [lookup[d] for d in batch.date]
        result[:, ix, j] = batch[list(fields)].replace({"": np.nan}).to_numpy(float).T
    return result


def price_history(cache, fetch, start, codes):
    with tarfile.open(BARS.local(cache, fetch), mode="r:") as src:
        days = trading_days(src, start)
        return days, bars(src, days, codes)


def read_reports(payload):
    """校验第二版单股财务记录，再按报告期及公告日读取，不把后续修订倒填。"""
    if len(payload) < HEADER.size:
        raise ValueError("Missing financial header")
    magic, version, width, _, count, digest = HEADER.unpack_from(payload)
    data = memoryview(payload)[HEADER.size:]
    if (magic != b"QLPITD2\0" or version != 2 or width != RECORD.itemsize or count*width != len(data)
            or hashlib.sha256(data).digest() != digest):
        raise ValueError("Invalid financial data header or checksum")
    return np.frombuffer(data, dtype=RECORD)


def lookup(archive, key):
    raw = json.loads(archive.read("cn_data/financial/fields.json"))
    if raw["format_version"] != 2 or raw["byte_order"] != "little":
        raise ValueError("Unsupported financial catalog")
    result, = [int(f) for f, v in raw["fields"].items() if v["name"] == key and v["frequency"] == "quarterly"]
    return result


def calendar(archive):
    days = pd.DatetimeIndex(archive.read("cn_data/calendars/day.txt").decode().splitlines(), name="date")
    if days.hasnans or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Invalid market value calendar")
    return days


def column(archive, code, key, count):
    symbol(code)
    raw = archive.read(f"cn_data/features/{code}/{key}.day.bin")
    channel = np.frombuffer(raw, dtype="<f4")
    if (not len(channel) or not np.isfinite(channel[0]) or channel[0] % 1 != 0 or channel[0] < 0
            or int(channel[0])+len(channel)-1 > count or np.isinf(channel).any()):
        raise ValueError("Invalid market observation offset")
    values = np.full(count, np.nan)
    start = int(channel[0])
    values[start:start+len(channel)-1] = channel[1:]
    return values
