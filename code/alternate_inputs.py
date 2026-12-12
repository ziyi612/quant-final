"""易方达黄金 ETF、国泰上证 10 年期国债 ETF，独立于原两只基金的替代标的。

有权使用行情时，在仓库根目录运行 python code/alternate_inputs.py CACHE data --fetch
已有原始缓存可去掉 --fetch。随项目的 alternate.npz 只保留相对价格、权益、日历和历史额度分档。
使用东方财富未复权开收盘与成交额，后复权价仅核对权益处理。与腾讯日线相比，两只基金各有
5 个开盘和 6 个收盘报价差异，报价统一取前者。两源均未提供 2018-08-17 国债基金的日线，
当天以上个收盘估值且不交易，20 日窗口缺记录则不分配成交额度。报价不能保证实际成交。

两只基金首次份额折算都在上市前。黄金在 2025-09-19 登记后合并，09-22 除权。
从除权当日起按公告的合并比例统一至旧份额单位，不模拟每户的零碎份额进位。
国债现金权益单列，按场内登记、除息和发放日期处理。
https://static.cninfo.com.cn/finalpage/2013-12-11/63364590.PDF#page=3
https://static.cninfo.com.cn/finalpage/2013-12-11/63363647.PDF
https://static.cninfo.com.cn/finalpage/2025-09-16/1224659380.PDF
https://static.cninfo.com.cn/finalpage/2025-09-22/1224672814.PDF
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-30/511260_20250930_LZ9A.pdf
https://static.cninfo.com.cn/finalpage/2018-03-27/1204581947.PDF#page=7
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-18/511260_20250918_HDYX.pdf
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-12-23/511260_20251223_ZED8.pdf
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import funds

SYMBOLS = ("159934.SZ", "511260.SH")
LISTING = {"159934": ("2013-12-16", 2931), "511260": ("2017-08-24", 2028)}
GAP = "2018-08-17"
EX_DATE = "2025-09-22"
MERGER = .948126035
CASH = (("2025-09-22", "2025-09-23", "2025-09-26", 1.36),
        ("2025-12-25", "2025-12-26", "2025-12-31", .833))
DIGEST = {
    ("159934", 0): "227d44da4aa2e6f82272cacc670102eb3470a6a2a1fe44bb75aede55dceba792",
    ("159934", 2): "526574cb1e1105928d957f4108eb0d47dff1d2906b296758861d1f8fc7c34403",
    ("511260", 0): "7f0c9413cfc9eeb73141e6f717904191d4e32335ece19bbbaee5bed62404d8f4",
    ("511260", 2): "7bc9a90e123d340714842628da7f64e63b97149708d6ebe7392ecb2cafa3378f",
}


def _parse(raw, code, flag):
    data = json.loads(raw)["data"]
    rows = [line.split(",")[:7] for line in data["klines"]]
    digest = hashlib.sha256("\n".join(",".join(r) for r in rows).encode("ascii")).hexdigest()
    if data["code"] != code or data["market"] != int(code == "511260") or digest != DIGEST[code, flag]:
        raise ValueError("Unexpected source, date range or quote revision")
    z = pd.DataFrame(rows, columns=["day", "open", "close", "high", "low", "volume_lot", "amount"])
    z = z.set_index(pd.to_datetime(z.pop("day"))).astype(float)
    first, count = LISTING[code]
    if (len(z) != count or z.index[0] != pd.Timestamp(first) or z.index[-1] != pd.Timestamp("2025-12-31")
            or z.index.has_duplicates or not z.index.is_monotonic_increasing
            or not np.isfinite(z.to_numpy()).all() or not (z > 0).all().all()
            or (z[["open", "close"]].max(axis=1) > z.high).any()
            or (z[["open", "close"]].min(axis=1) < z.low).any()):
        raise ValueError("Invalid market observations")
    return z


def _source(cache, code, flag, fetch):
    path = Path(cache)/f"em_{code}_{flag}.json"
    if path.is_file() or not fetch:
        return _parse(path.read_bytes(), code, flag)
    query = (f"/api/qt/stock/kline/get?secid={int(code == '511260')}.{code}&klt=101"
             f"&fqt={flag}&beg=20130101&end=20251231&fields1=f1,f2,f3,f4,f5,f6"
             "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
    for prefix in ("", "2.", "97."):
        req = Request("https://"+prefix+"push2his.eastmoney.com"+query,
                      headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"})
        try:
            with urlopen(req, timeout=20) as r:
                raw = r.read()
        except OSError:
            if prefix == "97.":
                raise
            continue
        frame = _parse(raw, code, flag)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return frame


def load(cache, *, fetch=False):
    """返回以真实交易日为索引的未复权行情，另附每份现金权益和当日份额换算系数。"""
    result = {}
    for code in LISTING:
        x = _source(cache, code, 0, fetch)
        h = _source(cache, code, 2, fetch)
        if (not x.index.equals(h.index) or (x.amount+.5 < (x.volume_lot-.51)*100*x.low).any()
                or (x.amount-.5 > (x.volume_lot+.51)*100*x.high).any()):
            raise ValueError("Inconsistent fund dates or volume")
        x["traded"] = (x.amount > 0) & (x.volume_lot > 0)
        x["dividend"], x["payment"], x["ratio"] = 0., pd.NaT, 1.
        if code == "159934":
            x.loc[EX_DATE, "ratio"] = MERGER
        else:
            for record, ex, payment, cash in CASH:
                i, j, k = x.index.get_indexer(pd.to_datetime([record, ex, payment]))
                if i < 0 or i+1 != j or j >= k:
                    raise ValueError("Bad cash dates")
                x.loc[ex, "dividend"] = cash
                x.loc[ex, "payment"] = pd.Timestamp(payment)
        for key in ("open", "close", "high", "low"):
            diff = h[key]-x[key]*x.ratio.cumprod()-x.dividend.cumsum()
            if (diff.abs() > .00051).any():
                raise ValueError("Inconsistent cash or share adjustment")
        result[code] = x
    return result


def _relative(x, dates):
    """份额合并在除权日同时修正开收盘。无日线时只延用估值。"""
    quotes = x.reindex(dates)
    current = quotes.close.ffill()
    prior = current.shift(1)
    z = pd.DataFrame(index=dates)
    z["price_return"] = current*quotes.ratio.fillna(1.)/prior-1
    z["opening"] = quotes.open*quotes.ratio/prior
    z["income"] = quotes.dividend/prior
    z["adv_millions"] = np.floor(quotes.amount.rolling(20).mean()/1_000_000)
    z["wait"] = 0
    paid = quotes.dividend.gt(0)
    if not paid.equals(quotes.payment.notna()):
        raise ValueError("Missing payment or distribution")
    if paid.any():
        z.loc[paid, "wait"] = dates.get_indexer(quotes.payment[paid])-dates.get_indexer(dates[paid])
    return z.fillna(0.)


def pack(data, raw, destination):
    date = funds.calendar(data)
    out = {"dates": date.to_numpy("datetime64[D]"), "symbols": np.asarray(SYMBOLS)}
    frames = []
    for code, (first, _) in LISTING.items():
        x = raw[code]
        observed = date >= first
        if code == "511260":
            observed &= date != GAP
        if (not date[observed].equals(x.index) or not x.traded.all()
                or not (x[["open", "close", "amount", "ratio"]] > 0).all().all() or not x.dividend.ge(0).all()):
            raise ValueError("Inconsistent observations")
        frames.append(_relative(x, date))
    for key in frames[0]:
        out[key] = np.column_stack([f[key] for f in frames])
    np.savez_compressed(destination, **out)


def read(data, path=None):
    date = funds.calendar(data)
    keys = ("price_return", "opening", "income", "wait", "adv_millions")
    with np.load(data/"alternate.npz" if path is None else path, allow_pickle=False) as f:
        if (set(f.files) != set(keys+("dates", "symbols")) or not pd.DatetimeIndex(f["dates"]).equals(date)
                or not np.array_equal(f["symbols"], SYMBOLS)):
            raise ValueError("Inconsistent alternate fund cache")
        arrays = [f[k] for k in keys]
    if any(a.shape != (len(date), 2) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Missing values or columns in fund cache")
    growth, op, inc, wait, adv = arrays
    active = np.column_stack([date >= start for start, _ in LISTING.values()])
    active[date == GAP, 1] = False
    later = active & (active.cumsum(0) > 1)
    complete = pd.DataFrame(active).rolling(20).sum().eq(20).to_numpy()
    expected_wait = np.zeros_like(wait)
    for record, ex, pay, value in CASH:
        i, j, k = date.get_indexer(pd.to_datetime([record, ex, pay]))
        if i < 0 or j != i+1 or k <= j:
            raise ValueError("Missing payment session")
        expected_wait[j, 1] = k-j
    if ((growth <= -1).any() or (growth[~later] != 0).any() or (op[later] <= 0).any()
            or (op[~later] != 0).any() or (inc < 0).any() or not np.array_equal(inc > 0, expected_wait > 0)
            or not np.array_equal(wait, expected_wait) or (adv < 0).any()
            or (adv != np.floor(adv)).any() or (adv[~complete] != 0).any()):
        raise ValueError("Invalid alternate fund data")
    price = np.cumprod(1+growth, axis=0)
    units = inc*np.vstack([np.ones(2), price[:-1]])
    series = funds.Series(date, price, op, units, wait.astype(int), adv*1000., growth+inc, active)
    series.symbols = SYMBOLS
    return series


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/"alternate.npz"
        pack(args.data, load(args.cache, fetch=args.fetch), path)
        read(args.data, path)
        path.replace(args.data/"alternate.npz")
