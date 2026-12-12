"""上交所 1、2、3、4 和 7 天国债回购报价，腾讯公开日线的固定快照。

在有权获取相应行情时运行 python code/repo_inputs.py CACHE --fetch
已有缓存可省略 --fetch。离线输入只保留 2017 年末起必要的开盘和最低报价。本地原始缓存只保存 day 数组，不保存接口返回的实时行情或其他数据。
open、close、high、low 按百分数报价，数值 3.00 对应年利率 3%。volume 为腾讯原始量字段，
只核查是否正数，不视为可成交金额。各期限独立保留缺报，缺报价当天不成交，不跨期限或日期补齐。
2019-07-19 GC004 日高 1000.1 为有报道的异常成交，原值保留。收盘价是成交量加权口径，
不能据此假定收盘时可以同价成交。2017-05-22 为计息规则变更首日，旧规则报价也保留在原始快照中。
https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20170519_4313753.shtml
https://www.sse.com.cn/aboutus/mediacenter/conference/c/c_20170414_4274257.shtml
https://www.sse.com.cn/assortment/bonds/repo/repoinfo/basic/index.shtml?BOND_CODE=204001
https://www.yicai.com/news/100266713.html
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


TERMS = (1, 2, 3, 4, 7)
CODES = tuple(f"204{n:03d}" for n in TERMS)
CHECKS = {
    "204001": (2095, "e67b98611dac194adf5ffe389e247084945bcf849b6e756746c763db22dec38a"),
    "204002": (2097, "3cdbd1c034cda4fde8d7ebf0faf948dc60823e6aabc27ca009d663ad3ead59e5"),
    "204003": (2096, "a6bf8d987aa2caaed4c92c53d47cd0b42b293f98f1618cc2ff41242e60c4141a"),
    "204004": (2096, "5c9d4904980c11b9d2493cd39913551688d3d35c1335cdee77c7a9226ef06458"),
    "204007": (2098, "046e28504bd0dde37ee8a0473263ecdf2f6046d5e6b51b874dc933b162a584ed"),
}
CALENDAR = "e3b341f9d889acb67226df498ed600f0c2d36874b32fc56635f6f21bd9fc1c11"


def _rows(cache, code, year, fetch):
    first = "2017-05-01" if year == 2017 else f"{year}-01-01"
    last = f"{min(year+1, 2025)}-12-31"
    path = Path(cache)/f"qq_{code}_{year}.json"
    download = fetch and not path.exists()
    if download:
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh{code},day,{first},{last},600,"
        req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"})
        with urlopen(req, timeout=25) as response:
            rows = json.load(response)["data"]["sh"+code]["day"]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or any(len(row) != 6 or not first <= row[0] <= last for row in rows):
        raise ValueError("Unexpected date or fields in "+path.name)
    if download:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def load(cache, fetch=False):
    """按六位代码返回各自的有效行，保留报价百分数和原始量字段。"""
    result = {}
    for code in CODES:
        rows = [row for year in range(2017, 2026, 2) for row in _rows(cache, code, year, fetch)]
        digest = hashlib.sha256("\n".join(",".join(r) for r in rows).encode("ascii")).hexdigest()
        if (len(rows), digest) != CHECKS[code]:
            raise ValueError("Unexpected Tencent quote revision for "+code)
        x = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
        x = x.set_index(pd.to_datetime(x.pop("date"))).astype(float)
        if (not x.index.is_monotonic_increasing or not x.index.is_unique or not np.isfinite(x.to_numpy()).all()
                or x.index[0] != pd.Timestamp("2017-05-02") or x.index[-1] != pd.Timestamp("2025-12-31")
                or (x <= 0).any().any() or (x[["open", "close"]].max(axis=1) > x.high).any()
                or (x[["open", "close"]].min(axis=1) < x.low).any()):
            raise ValueError("Invalid repo history for "+code)
        result[code] = x
    return result


def check_calendar(quotes, days):
    sessions = days[(days >= "2017-05-01") & (days <= "2025-12-31")]
    digest = hashlib.sha256(sessions.to_numpy("datetime64[D]").tobytes()).hexdigest()
    if digest != CALENDAR or set(quotes) != set(CODES):
        raise ValueError("Unexpected Shanghai calendar or terms")
    gaps = {}
    for code, frame in quotes.items():
        if not frame.index.isin(sessions).all():
            raise ValueError("Unexpected trading session for "+code)
        gaps[code] = sessions.difference(frame.index)
    return gaps


def pack(cache, data, target, fetch=False):
    quotes = load(cache, fetch=fetch)
    with np.load(data/"market.npz", allow_pickle=False) as f:
        dates = pd.DatetimeIndex(f["dates"])
    check_calendar(quotes, dates)
    # 首个可用调仓月是 2018-01。保留此前 20 个交易日做预估。
    first = dates.searchsorted(pd.Timestamp("2018-01-01"))-20
    dates = dates[first:dates.searchsorted(pd.Timestamp("2026-01-01"))]
    arr = {key: np.column_stack([quotes[c][key].reindex(dates) for c in CODES]) for key in ("open", "low")}
    np.savez_compressed(target, dates=dates.to_numpy("datetime64[D]"), terms=np.array(TERMS), **arr)


def read(data):
    path = data/"repo_rates.npz"
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"dates", "terms", "open", "low"} or not np.array_equal(f["terms"], TERMS):
            raise ValueError("Unexpected repo cache")
        dates = f["dates"]
        quotes = {k: f[k] for k in ("open", "low")}
    if (dates.dtype != "datetime64[D]" or dates.ndim != 1 or len(dates) != 1962
            or np.isnat(dates).any() or (np.diff(dates).astype(int) <= 0).any()
            or dates[20] != np.datetime64("2018-01-02") or dates[-1] != np.datetime64("2025-12-31")):
        raise ValueError("Invalid cash session dates")
    for a in quotes.values():
        if a.shape != (len(dates), len(TERMS)) or np.isinf(a).any() or (a <= 0).any():
            raise ValueError("Invalid cash rates")
    if (not np.array_equal(np.isnan(quotes["open"]), np.isnan(quotes["low"]))
            or (quotes["low"] > quotes["open"]).any()):
        raise ValueError("Inconsistent repo quotations")
    return pd.DatetimeIndex(dates), quotes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data_dir) as folder:
        directory = Path(folder)
        pack(args.cache, args.data_dir, directory/"repo_rates.npz", args.fetch)
        read(directory)
        (directory/"repo_rates.npz").replace(args.data_dir/"repo_rates.npz")
