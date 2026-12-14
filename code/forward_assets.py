"""沪市两只基金与五种回购期限的补充输入。原始日线只在本地缓存。

运行 python code/forward_assets.py CACHE --fetch 校验并重建。ETF 开盘价、收盘价和
成交量须与第二个行情源一致。复权变化日期核对分红，权益及到账独立记账。现金分配见
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-20/511010_20260320_Y87H.pdf
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-22/511010_20260622_0EYP.pdf
https://fundf10.eastmoney.com/fhsp_511010.html
https://fundf10.eastmoney.com/fhsp_518880.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import funds
import repo_cash
import repo_inputs


FILE = "forward_assets.npz"
END = pd.Timestamp("2026-09-24")
DISTRIBUTIONS = (("2026-03-25", "2026-03-30", .5715),
                 ("2026-06-25", "2026-06-30", .8144),
                 ("2026-09-18", "2026-09-23", .6204))
DIGESTS = {
    "em0_511010": "03604ebe6c71e67e0b3fa70978dce3ef8c8777cdad1d577aba661796ca61b5e9",
    "em2_511010": "d4bfc59c23762d61c5e802bf3d5ae506eecdffe37856bb2dbb75ac2ef901c606",
    "em0_518880": "945e47174710905f636029e404d8d4c7d3bfd84cd5e6e504103886d35dbb1476",
    "em2_518880": "945e47174710905f636029e404d8d4c7d3bfd84cd5e6e504103886d35dbb1476",
    "qq_204001": "148885cf493b492ee146f220ac76856e51ec48b49d2adcf2ba4c9f455d7f8521",
    "qq_204002": "cd290e84bca9f243a39ad786a2e911a1d03c5a8634fe4a57f9423cf63e419c56",
    "qq_204003": "6169612d7a93f015931bdc4701f44d47ae8a8fdf319654bda41ab8757e114465",
    "qq_204004": "7dba5aeb3983a7b199f751a4a075d06fd7caafcea30c676967a4bdce98ed6dbc",
    "qq_204007": "83abb3baa989718382b3650fb2ea04c47db830777c43c3c6ac96a04cce490f8d",
    "qq_511010": "6f2dcac38e052debad2755c8a7491dc58cc6065cffe59602eca62093229449cb",
    "qq_518880": "7786b42a9f86f532359b2288b4a42cbd315d74d8f8c21745e2fc814615c2e230",
}


def prices(cache, kind, code, fetch, *, stamp="20260930", count=424, digests=DIGESTS, last=END):
    key = kind+"_"+code
    target = cache/(key+"_"+stamp+".json")
    source_end = pd.Timestamp(stamp).date()
    if kind == "qq":
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh{code},day,2025-01-01,{source_end},600,"
        referer = "https://gu.qq.com/"
    else:
        url = (f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.{code}&klt=101"
               f"&fqt={kind[-1]}&beg=20250101&end={stamp}&fields1=f1,f2,f3,f4,f5,f6"
               "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
        referer = "https://quote.eastmoney.com/"
    download = fetch and not target.exists()
    if download:
        for attempt in range(4):
            try:
                request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": referer})
                with urlopen(request, timeout=30) as stream:
                    raw = json.loads(stream.read(3_000_000))["data"]
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(attempt+1)
        rows = raw["sh"+code]["day"] if kind == "qq" else [r.split(",")[:7] for r in raw["klines"]]
    else:
        rows = json.loads(target.read_text(encoding="utf8"))
    payload = json.dumps(rows, ensure_ascii=False).encode()
    if len(rows) != count or hashlib.sha256(payload).hexdigest() != digests[key]:
        raise ValueError("Revised or incomplete external input "+key)
    if download:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
    names = "day open close high low volume amount".split()
    x = pd.DataFrame(rows, columns=names[:len(rows[0])])
    x = x.set_index(pd.to_datetime(x.pop("day"))).astype(float)
    if (not x.index.is_unique or not x.index.is_monotonic_increasing or not np.isfinite(x).all().all()
            or not x.gt(0.).all().all() or (x.high < x[["open", "close"]].max(axis=1)).any()
            or (x.low > x[["open", "close"]].min(axis=1)).any()):
        raise ValueError("Invalid prices")
    return x.loc[:last]


def pack(cache, data, fetch=False):
    old = funds.read(data)
    items = []
    for j, code in enumerate(funds.CODES):
        x = prices(cache, "em0", code, fetch)
        y = prices(cache, "em2", code, fetch)
        other = prices(cache, "qq", code, fetch)
        if (not x.index.equals(y.index) or not x.index.equals(other.index)
                or not x[["open", "close", "volume"]].equals(other[["open", "close", "volume"]])):
            raise ValueError("Different ETF sources")
        prior = x.close.shift()
        value = pd.DataFrame(dict(change=x.close/prior-1., opening=x.open/prior,
                                  capacity=np.floor(x.amount.rolling(20).mean()/1.e6)), index=x.index)
        previous = x.index[(x.index < "2026-01-01")][19:]
        ix = old.dates.get_indexer(previous)
        if (ix < 0).any() or not (np.diff(ix) == 1).all():
            raise ValueError("Missing overlap in fund calendar")
        np.testing.assert_allclose(value.loc[previous, "change"], old.price[ix, j]/old.price[ix-1, j]-1.,
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(value.loc[previous, "opening"], old.opening[ix, j], atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(value.loc[previous, "capacity"]*1000, old.adv[ix, j])
        new = value.loc["2026":].copy()
        dist = DISTRIBUTIONS if j == 1 else ()
        observed = (y.close/x.close).pct_change().abs().loc["2026":]
        if list(observed[observed > .0001].index) != [pd.Timestamp(d) for d, _, _ in dist]:
            raise ValueError("Unverified distribution dates")
        new["income"], new["wait"] = 0., 0
        for day, payment, amount in dist:
            new.at[pd.Timestamp(day), "income"] = amount/prior.at[pd.Timestamp(day)]
            new.at[pd.Timestamp(day), "wait"] = int(new.index.get_loc(payment)-new.index.get_loc(day))
        items.append(new)
    days = items[0].index
    repo_days, previous = repo_inputs.read(data)
    opening = []
    for j, code in enumerate(repo_inputs.CODES):
        q = prices(cache, "qq", code, fetch)
        k = q.index[q.index < "2026-01-01"]
        if not q.loc["2026":].index.equals(days):
            raise ValueError("Mismatched extension calendar")
        history = repo_days.get_indexer(k)
        if (history < 0).any() or not (np.diff(history) == 1).all():
            raise ValueError("Missing cash quotes in overlap")
        np.testing.assert_array_equal(q.loc[k, "open"], previous["open"][history, j])
        opening.append(q.loc[days, "open"].to_numpy())
    if not items[1].index.equals(days):
        raise ValueError("Mismatched fund sessions")
    values = {k: np.column_stack([f[k] for f in items]) for k in items[0]}
    np.savez_compressed(data/FILE, days=days.to_numpy("datetime64[D]"), rates=np.column_stack(opening), **values)


def read(data, days, *, overnight):
    old = funds.read(data)
    with np.load(data/FILE, allow_pickle=False) as src:
        extra = pd.DatetimeIndex(src["days"])
        ret, op, cash, wait, cap, rates = (src[k] for k in ("change", "opening", "income", "wait", "capacity", "rates"))
    if (not days.is_unique or not days.is_monotonic_increasing or days.hasnans or len(extra) != 178
            or extra[-1] != END or not days[days >= "2026"].equals(extra)
            or rates.shape != (len(extra), 5) or not (rates > 0).all() or not np.isfinite(rates).all()
            or any(x.shape != (len(extra), 2) or not np.isfinite(x).all() for x in (ret, op, cash, wait, cap))
            or (ret <= -1.).any() or (op <= 0.).any() or (cash < 0.).any() or (cap <= 0.).any()
            or not np.array_equal(wait > 0, cash > 0) or not np.issubdtype(wait.dtype, np.integer)
            or wait.min() < 0 or (wait+np.arange(len(extra))[:, None] >= len(extra)).any()
            or cash[:, 0].any() or not extra[cash[:, 1] > 0].equals(pd.to_datetime([x[0] for x in DISTRIBUTIONS]))):
        raise ValueError("Invalid extension for cash and funds")
    for date, payment, _ in DISTRIBUTIONS:
        i = extra.get_loc(date)
        if extra[i+wait[i, 1]] != pd.Timestamp(payment):
            raise ValueError("Unexpected bond ETF distribution date")
    observed = old.align(days[days < "2026"])
    price = observed.price[-1]*(1.+ret).cumprod(axis=0)
    income = cash*np.vstack([observed.price[-1], price[:-1]])
    series = funds.Series(days, np.vstack([observed.price, price]), np.vstack([observed.opening, op]),
                          np.vstack([observed.income, income]), np.vstack([observed.wait, wait]),
                          np.vstack([observed.adv, cap*1000]), np.vstack([observed.returns, ret+cash]),
                          np.vstack([observed.traded, np.ones_like(ret, bool)]))
    repo_days, past = repo_inputs.read(data)
    ix = repo_days.get_indexer(observed.dates)
    if (ix < 0).any():
        raise ValueError("Missing repo history")
    quotes = {"open": np.vstack([past["open"][ix], rates])}
    return series, (days, quotes, repo_cash.plans(days, quotes["open"], overnight=overnight))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pack(args.cache, args.data, args.fetch)
