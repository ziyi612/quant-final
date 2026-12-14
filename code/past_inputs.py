"""在开发期及较早的两年内独立核实分时成交。原始版本如下。
https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/tree/ba589a11534825044fe5a6b84838f50ba8d8d188
股票的未复权价格、股数与成交额，交易所本地时间。用 minute_inputs 同一组时段，
日线前收参考价与风险警示来自 market_snapshot。缺少分钟记录不成交，均价无效用不利价。
当日完整成交量只在事后诊断中使用。不能证明两套历史数据来自不同的底层行情供应商。

只重建有可能下单的证券。在常规和错日历的所有信号日分别按原有净收益分数排序，
每个市场取前 150 个，合并所有日期。原名单和候补一共最多 300 个，任一市场至多一半。
旧持仓排序只有正向调整，因此从空仓出发，任何新进入的证券必在这份并集中。
并集不替代选股范围。打包标识只用来定位行情，评分时仍使用原全市场截面。
来源清单保存原站路径所需的代码、完整字节数与 SHA256，合计约 28 GB。
重建指令见 past_study.py。盘后检查结果不进入离线回放。
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import re
import tarfile

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
import depth_inputs
import market_snapshot
import minute_check
import minute_inputs


START, END = "2015-01-01", "2021-12-31"
FILE = "past_sources.npz"
DIGEST = "39f371d0f3e6639fba0f151ef19a2f349360dce0898edacae437f6b51c60a3da"
BASE = ("https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/resolve/"
        "ba589a11534825044fe5a6b84838f50ba8d8d188/data/stock_1m/")
CAPACITY = "past_capacity.npz"


def candidates(book, *, lookback=None):
    (market, primary, interim, forecasts, _), _ = book[0]
    group = book[2]
    cut = market.dates.searchsorted(pd.Timestamp(END), side="right")
    selected = set()
    for signal in list(primary)+list(interim):
        if lookback is None:
            if signal.execute_index >= cut:
                continue
        elif signal.execute_index < cut or signal.index-lookback+1 >= cut:
            # 跨档只订阅仍会用到前段记录的信号。按交易日数计算，可跨越多个自然年。
            continue
        score = forecasts[signal.index].scores["net"][:-2]
        eligible = np.flatnonzero(signal.eligible[:-2])
        if not np.isfinite(score[eligible]).all() or not np.isin(group[eligible], [0, 1, 2]).all():
            raise ValueError("Unknown venue or missing net forecast")
        ranked = eligible[np.argsort(-score[eligible], kind="stable")]
        for k in range(3):
            selected.update(market.codes[ranked[group[ranked] == k][:150]])
    return selected


def manifest(path, digest_expected, count, total):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest_expected:
        raise ValueError("Unknown historical source manifest")
    with np.load(path, allow_pickle=False) as z:
        names, length, digest = z["names"], z["length"], z["digest"]
    if (len(names) != count or not (names[1:] > names[:-1]).all() or not names.shape == length.shape == digest.shape
            or not ((length > 0) & (length < 100_000_000)).all() or length.sum() != total
            or any(not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", x) for x in names)
            or any(not re.fullmatch("[a-f0-9]{64}", x) for x in digest)):
        raise ValueError("Invalid instrument metadata")
    archives = [market_snapshot.Archive(BASE+t[-2:]+"/"+t[:6]+".parquet", int(size), str(key))
                for t, size, key in zip(names, length, digest, strict=True)]
    return names, archives


def sources(data):
    return manifest(data/FILE, DIGEST, 2951, 28_003_871_068)


def security(path, days, code):
    import pyarrow.parquet as pq
    fields = ["symbol", "exchange", "timestamp", "high", "low", "volume", "turnover"]
    where = [("timestamp", ">=", datetime(2015, 1, 1)), ("timestamp", "<", datetime(2022, 1, 1))]
    frame = pq.read_table(path, columns=fields, filters=where, use_threads=False).combine_chunks()
    if frame.num_rows and (frame.column("exchange").unique().to_pylist() != [code[-2:]]
                           or frame.column("symbol").unique().to_pylist() != [code[:6]]):
        raise ValueError("Unexpected historical identifier")
    raw = frame.drop_columns(["exchange"]).rename_columns(
        ["stock_code", "datetime", "high", "low", "volume", "amount"])
    return minute_inputs.aggregate(days, pd.Index([code[:6]]), raw.to_batches(max_chunksize=500000))


def reference(cache, names, fetch):
    with tarfile.open(minute_inputs.daily_archive(cache, fetch), mode="r:") as raw:
        days = market_snapshot.trading_days(raw, START)
        days = days[days <= END]
        price, risk, volume = market_snapshot.bars(raw, days, names, fields=("preclose", "isST", "volume"))
    shape = (len(days), len(names))
    prev, flag = minute_inputs.restore(np.zeros(shape, np.int32), np.zeros(shape, bool), price, risk)
    if (len(days) != 1705 or np.isinf(volume).any() or (volume < 0).any()
            or (volume[np.isfinite(volume)] % 1 != 0).any()):
        raise ValueError("Unexpected daily totals")
    return days, prev, flag, np.nan_to_num(volume).astype(np.int64)


def coverage(days, names, totals, reference):
    rows = []
    for yr in days.year.unique():
        for venue in ("SH", "SZ"):
            key = np.ix_(days.year == yr, np.char.endswith(names, "."+venue))
            daily = reference[key].ravel()
            minute = totals[key].ravel()
            rows.append(dict(year=yr, market=venue, **minute_check.quality(daily, minute)))
    return pd.DataFrame(rows)


def build(data, cache, fetch=False, record=False):
    names, archives = sources(data)
    days, prev, st, daily = reference(cache, names, fetch)
    bars = np.empty((*prev.shape, 48, 3), np.uint32)
    prices = np.empty((*prev.shape, 48), np.uint16)
    totals = np.empty_like(daily)
    for j, (code, entry) in enumerate(zip(names, archives, strict=True)):
        path = entry.local(cache/code[-2:], fetch)
        bars[:, j], prices[:, j], totals[:, j] = security(path, days, code)
        if (j+1) % 100 == 0 or j+1 == len(names):
            print(j+1, "instruments", flush=True)
    raw = coverage(days, names, totals, daily)
    used = np.zeros(prev.size, bool) if record else None
    tape = bar_inputs.Tape(days, names, prev.ravel(), st.ravel(), bars.reshape(-1, 48, 3), used=used)
    lots = depth_inputs.batches(tape.previous, tape.st, tape.bars, names, days)
    seen = np.zeros(prev.size, bool) if record else None
    table = depth_inputs.Capacity(days, names, tape.previous, lots, used=seen)
    return bar_average.Pricing(tape, prices.reshape(-1, 48)), table, raw


PARTS = (("past_2016_2017.npz", 2016), ("past_2018_2019.npz", 2018), ("past_2020_2021.npz", 2020))
PRICES = "past_prices.npz"


def pack(market, data):
    from dataclasses import replace
    tape = market.tape
    if tape.used is None or market.used is None or not market.used.any() or (market.used & ~tape.used).any():
        raise ValueError("Unrecorded historical quotes")
    saved = np.zeros_like(tape.used)
    for filename, year in PARTS:
        subset = (tape.dates.year >= year) & (tape.dates.year < year+2)
        used = tape.used & np.repeat(subset, len(tape.codes))
        minute_inputs.compress(replace(tape, used=used), data/filename)
        saved |= used
    if not np.array_equal(saved, tape.used):
        raise ArithmeticError("Unpacked trading period")
    minute_inputs.write_prices(market, market.used, data/PRICES)


def read(data):
    from functools import reduce
    bars = [minute_inputs.expand(data/name) for name, _ in PARTS]
    for tape, (_, year) in zip(bars, PARTS, strict=True):
        if tape.dates.year.min() != year or tape.dates.year.max() != year+1:
            raise ValueError("Unexpected historical period")
    tape = reduce(bar_inputs.combine, bars)
    values = np.full((len(tape.index), 48), bar_average.UNAVAILABLE, np.uint16)
    bar_average.append_prices(tape, values, data/PRICES)
    return bar_average.Pricing(tape, values)
