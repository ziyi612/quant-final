"""核对 2013—2025 在沪上市的基金日线。缓存来自东方财富，未复权成交，单列现金分配。

在有权使用相应行情时运行 python code/etf_inputs.py CACHE --fetch
缺失文件才会下载。离线使用 load(CACHE) 。缓存仅作本地核对，不随代码分发。
核对上市日期和现金分配的资料如下。
https://www.sse.com.cn/disclosure/fund/announcement/c/2014-03-30/518880_2013_n.pdf#page=5
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-02-14/511010_20250214_OPD5.pdf#page=1
https://fundf10.eastmoney.com/fhsp_511010.html
https://fundf10.eastmoney.com/fhsp_518880.html
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-09-18/511010_20250918_FU3S.pdf
https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-12-23/511010_20251223_0M89.pdf

两只产品仅上市前有份额折算。逐日记录可交易只表示有价、有量、有额，不保证收盘成交。
东方财富与腾讯相比，黄金和国债分别有 6、7 个收盘价不同，未择优换源。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


LISTING = {"518880": ("2013-07-29", 3024), "511010": ("2013-03-25", 3106)}
# 权益登记日、除息日、现金红利发放日、每份金额（元）
CASH = (
    ("2013-05-31", "2013-06-03", "2013-06-07", .28),
    ("2015-10-08", "2015-10-09", "2015-10-14", 1.),
    ("2025-09-22", "2025-09-23", "2025-09-26", 1.45),
    ("2025-12-25", "2025-12-26", "2025-12-31", .6542),
)
GOLD = "3e6d0d420ebc66071c4ef9f5f09ec8557f569b748e8ae04e815d0d92a3bf9149"
HASH = {
    ("518880", 0): GOLD,
    ("518880", 2): GOLD,
    ("511010", 0): "236646f1f4ee31fbbc57b5e2cfca11490594b995bae686b006271105bbaed919",
    ("511010", 2): "776f528c675c6c86f394049f4093e811d1e49df5600414457266308ca238e4fc",
}


def _parse(raw, code, adjustment):
    data = json.loads(raw)["data"]
    rows = [line.split(",")[:7] for line in data["klines"]]
    digest = hashlib.sha256("\n".join(",".join(row) for row in rows).encode("ascii")).hexdigest()
    if data["code"] != code or data["market"] != 1 or digest != HASH[code, adjustment]:
        raise ValueError(f"Unexpected ETF input or source revision for {code}, adjustment {adjustment}")
    x = pd.DataFrame(rows, columns=["day", "open", "close", "high", "low", "volume_lot", "amount"])
    x["day"] = pd.to_datetime(x.day)
    x = x.set_index("day").astype(float)
    dates = x.index
    first, count = LISTING[code]
    if (len(x) != count or dates[0] != pd.Timestamp(first) or dates[-1] != pd.Timestamp("2025-12-31")
            or dates.has_duplicates or not dates.is_monotonic_increasing
            or not np.isfinite(x.to_numpy()).all() or not (x > 0).all().all()
            or (x[["open", "close"]].max(axis=1) > x.high).any()
            or (x[["open", "close"]].min(axis=1) < x.low).any()):
        raise ValueError("Invalid ETF calendar or bar")
    return x


def _read(cache, code, adjustment, fetch):
    path = Path(cache)/f"em_{code}_{adjustment}.json"
    if path.is_file() or not fetch:
        return _parse(path.read_bytes(), code, adjustment)
    url = (f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.{code}&klt=101"
           f"&fqt={adjustment}&beg=20130101&end=20251231&fields1=f1,f2,f3,f4,f5,f6"
           "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"})
    with urlopen(request, timeout=30) as response:
        raw = response.read()
    bars = _parse(raw, code, adjustment)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return bars


def load(cache, *, fetch=False):
    """每日未复权开收盘价（元）、成交量（手）、金额（元）。除息当日记录每份应收和到账日期。"""
    result = {}
    for code in LISTING:
        x = _read(cache, code, 0, fetch)
        adjusted = _read(cache, code, 2, fetch)
        if not adjusted.index.equals(x.index):
            raise ValueError("Mismatched ETF dates")
        # 报价成交量按百份取整，放宽半手，成交金额按元取整。
        if ((x.amount+.5 < (x.volume_lot-.51)*100*x.low).any()
                or (x.amount-.5 > (x.volume_lot+.51)*100*x.high).any()):
            raise ValueError("Inconsistent ETF volume or amount")
        x["traded"] = (x.volume_lot > 0) & (x.amount > 0) & (x.close > 0) & (x.open > 0)
        x["dividend"] = 0.
        x["payment"] = pd.NaT
        if code == "511010":
            for record, ex, pay, dividend in CASH:
                i, j, k = x.index.get_indexer(pd.to_datetime([record, ex, pay]))
                if i < 0 or j != i+1 or k <= j:
                    raise ValueError("Invalid dividend dates")
                x.loc[ex, "dividend"] = dividend
                x.loc[ex, "payment"] = pd.Timestamp(pay)
        # 后复权仅核对分红日和累计除息额，价格保留至厘。下单和估值仍用未复权报价。
        if (np.abs(adjusted.close-x.close-x.dividend.cumsum()) > .00051).any():
            raise ValueError("ETF corporate actions are inconsistent with reported prices")
        result[code] = x
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for name, data in load(args.cache, fetch=args.fetch).items():
        print(name, len(data), int(data.traded.sum()), data.dividend.sum())
