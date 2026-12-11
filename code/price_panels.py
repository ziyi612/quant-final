"""独立价格检验，无须读取原有策略行情。仅在本地需要附加复验时生成。

python code/price_panels.py <缓存目录> <输出目录> [--fetch]
缓存是 YYYYMMDD.parquet 日线，需 pyarrow。--fetch 从公开快照补齐缺失文件，需 requests。
行情 https://huggingface.co/datasets/feilongfl/stock_tushare_daily
字段 https://tushare.pro/document/2?doc_id=27
上市日期 https://www.bse.cn/service/code_mapping.html
price_calendar.npz 含交易日及北交所存量股在开市后才上市的 170 个旧代码和上市日。
沪深样本期 1998 至 2003 年，北交所自 2021 年 11 月 15 日起，止于 2025 年 8 月 15 日。
.BJ 有挂牌前的新三板报价，须先剔除。源中六个 920 试点代码已追溯，试点股都在开市时上市。
开市日只有 78 只可见，历史名单可能缺少转板或退市公司。不能据此排除幸存者偏差。
本模块只核验价量机制。缺少逐日 ST 和完整退市状态，缺报价统一视为当日不能交易。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

REPO = "feilongfl/stock_tushare_daily"
REVISION = "25f9f4c0ec9413488f772a21e1720ec73aadc21c"
RAW_SHA = "a58e6616c1fe65c6eed5a89138aff33d73374a90f244bde2b20750ca0563cca7"
CALENDAR_SHA = "e92fe774377d01a3fea8af1743607a1fdb05118c37de383203545bc06c552d5c"
SCOPE = {"early_sh": ("SH", 1442, 774), "early_sz": ("SZ", 1442, 503), "bj": ("BJ", 912, 271)}
PANEL_SHA = {
    "early_sh": "692e3cb80e0aa85c911e13a3ae362024b9ad2e188eab3596e388b08c00a9b4b0",
    "early_sz": "073ceddcbcd7daea873996713fe5f2a29b4bfcc07eb2f17bb17adbbb746cf6e0",
    "bj": "30ab2abeb9aa6a1821cb7efa3a795429486436dd32c1bcfe13649aba03cc5442",
}
OHLC = ("open", "high", "low", "close")


def fingerprint(codes, raw, amount):
    h = hashlib.sha256()
    for v, dt in zip((codes, raw, amount), ("<U9", "<u2", "<i8"), strict=True):
        h.update(v.astype(dt, copy=False).tobytes())
    return h.hexdigest()


def calendar(data):
    path = Path(data)/"price_calendar.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CALENDAR_SHA:
        raise ValueError("Unexpected listing dates or source calendar")
    with np.load(path, allow_pickle=False) as x:
        return x["dates"], dict(zip(x["codes"], x["listed"], strict=True))


def price_inputs(data, market):
    """四价为相对除权前收的倍数。成交额单位千元。缺报日四价与成交额为空，仅 marks 延续。"""
    exchange, n, m = SCOPE[market]
    days, listed = calendar(data)
    days = days[(days >= 20211115) if market == "bj" else (days <= 20031231)]
    path = Path(data)/(market+".npz")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Rebuild with python code/price_panels.py CACHE DATA --fetch")
    with np.load(path, allow_pickle=False) as x:
        codes, raw, amount = x["codes"], x["bars"], x["amount"]
    if (len(days) != n or codes.shape != (m,) or not np.array_equal(codes, np.unique(codes))
            or codes.dtype.kind != "U" or not all(len(c) == 9 and c[:6].isdigit() and c.endswith("."+exchange) for c in codes)
            or raw.shape != (5, m, n) or amount.shape != (m, n)
            or raw.dtype != np.uint16 or amount.dtype != np.int64):
        raise ValueError("Invalid dimensions or symbols")
    if fingerprint(codes, raw, amount) != PANEL_SHA[market]:
        raise ValueError("Panel digest does not match the archived input")
    if market == "bj":
        first = np.array([listed.get(c[:6], 20211115) for c in codes])
        if ((amount > 0) & (days[None, :] < first[:, None])).any():
            raise ValueError("Quote before exchange listing")
    if ((raw > 0) != (amount > 0)[None]).any() or (amount < 0).any() or not amount.any(axis=1).all():
        raise ValueError("Inconsistent prices or amounts")
    if ((raw[1] < np.maximum(raw[0], raw[3])).any() or (raw[2] > np.minimum(raw[0], raw[3])).any()):
        raise ValueError("Invalid high/low")
    trade = amount.T > 0
    base = np.where(trade, raw[4].T, np.nan)
    ratios = {k: raw[i].T/base for i, k in enumerate(OHLC)}
    marks = np.cumprod(np.where(trade, ratios["close"], 1.), axis=0)
    marks[~np.maximum.accumulate(trade, axis=0)] = np.nan
    return dict(dates=pd.DatetimeIndex(pd.to_datetime(days.astype(str), format="%Y%m%d")),
                codes=codes, amount=np.where(trade, amount.T/10000, np.nan), marks=marks, **ratios)


def download(cache, days):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import requests

    cache.mkdir(exist_ok=True, parents=True)
    workers = threading.local()

    def one(d):
        path = cache/f"{d}.parquet"
        if path.exists():
            return
        if not hasattr(workers, "session"):
            workers.session = requests.Session()
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path.name}"
        for step in range(4):
            try:
                response = workers.session.get(url, timeout=(12, 35))
                response.raise_for_status()
                body = response.content
                if not body.startswith(b"PAR1") or not body.endswith(b"PAR1"):
                    raise ValueError("Expected parquet")
                with TemporaryDirectory(dir=cache) as folder:
                    tmp = Path(folder)/path.name
                    tmp.write_bytes(body)
                    tmp.replace(path)
                return
            except (requests.RequestException, ValueError):
                if step == 3:
                    raise
                time.sleep(2**step)

    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(one, days):
            pass


def encode(frame, days):
    codes, j = np.unique(frame.ts_code.to_numpy(dtype=str), return_inverse=True)
    i = np.searchsorted(days, frame.day.to_numpy())
    if (i >= len(days)).any() or not np.array_equal(days[i], frame.day.to_numpy()):
        raise ValueError("Date outside the trading calendar")
    if frame.duplicated(["ts_code", "day"]).any():
        raise ValueError("Duplicate ticker-day")
    values = frame[[*OHLC, "pre_close"]].to_numpy().T * 100
    amounts = frame.amount.to_numpy() * 10000
    if (not np.isfinite(values).all() or not np.isfinite(amounts).all() or (values <= 0).any()
            or (values > 65535).any() or (amounts <= 0).any() or not (frame.vol > 0).all()
            or np.max(abs(values-np.rint(values))) > 1e-6 or np.max(abs(amounts-np.rint(amounts))) > 1e-4):
        raise ValueError("Unexpected price precision or volume")
    if ((values[1] < np.maximum(values[0], values[3])).any()
            or (values[2] > np.minimum(values[0], values[3])).any()):
        raise ValueError("Invalid high/low")
    # 用公分母保存四个相对价，避免把相等的价差舍入成不同的数值。
    prices = np.rint(values).astype(np.uint16)
    prices //= np.gcd.reduce(prices, axis=0)
    bars = np.zeros((5, len(codes), len(days)), dtype=np.uint16)
    bars[:, j, i] = prices
    amount = np.zeros((len(codes), len(days)), dtype=np.int64)
    amount[j, i] = np.rint(amounts).astype(np.int64)
    return dict(codes=codes, bars=bars, amount=amount)


def pack(cache, data):
    import pyarrow.parquet as pq

    days, listed = calendar(data)
    checksum = hashlib.sha256()
    for day in days:
        path = cache/f"{day}.parquet"
        checksum.update(path.name.encode("ascii"))
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
    if checksum.hexdigest() != RAW_SHA:
        raise ValueError("Daily files differ from the pinned release")
    for early in (True, False):
        dates = days[days <= 20031231] if early else days[days >= 20211115]
        rows = []
        for d in dates:
            with pq.ParquetFile(cache/f"{d}.parquet") as file:
                df = file.read(use_threads=False).to_pandas()
            if not df.trade_date.eq(str(d)).all():
                raise ValueError("A trade date differs from its file name")
            rows.append(df if early else df[df.ts_code.str.endswith(".BJ")].copy())
        panel = pd.concat(rows, ignore_index=True)
        panel["day"] = panel.trade_date.astype(int)
        if early:
            # 两只更名股票的旧、新代码行情在快照中完全重复，只保留当时有效的代码。
            for old, alias in (("000022.SZ", "001872.SZ"), ("000043.SZ", "001914.SZ")):
                def observations(symbol):
                    return panel.loc[panel.ts_code == symbol].drop(columns="ts_code").reset_index(drop=True)
                if not observations(old).equals(observations(alias)):
                    raise ValueError("Alias quotes differ")
                panel = panel[panel.ts_code != alias]
        else:
            panel = panel[panel.day >= panel.ts_code.str[:6].map(listed).fillna(20211115)]
        for name in (("early_sh", "early_sz") if early else ("bj",)):
            block = panel[panel.ts_code.str.endswith("."+SCOPE[name][0])]
            arrays = encode(block, dates)
            if fingerprint(arrays["codes"], arrays["bars"], arrays["amount"]) != PANEL_SHA[name]:
                raise ValueError("Unexpected derived prices")
            with TemporaryDirectory(dir=data) as folder:
                tmp = Path(folder)/(name+".npz")
                np.savez_compressed(tmp, **arrays)
                tmp.replace(data/tmp.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        download(args.cache, calendar(args.data)[0])
    pack(args.cache, args.data)
