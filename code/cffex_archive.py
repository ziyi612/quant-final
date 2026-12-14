"""中金所公开月度历史文件的只读解析。原文件保存在用户指定的缓存目录。

每个月只读取校验值与本次研究相同的版本，压缩包中的 CSV 直接在内存中解析。
下载可用 --fetch 选项开启。历史站点使用 HTTP，核对散列值是为复现同一份文件，
不能证明原始内容的真实性。另核对结算衔接、股市交易日、交割价和到期收益。
"""
from __future__ import annotations

import hashlib
from io import BytesIO
import re
import time
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


URL = "http://www.cffex.com.cn/sj/historysj/{0}/zip/{0}.zip"
COLS = "合约代码,今开盘,最高价,最低价,成交量,成交金额,持仓量,持仓变化,今收盘,今结算,前结算"
MONTHS = pd.period_range("2010-04", "2025-12", freq="M").strftime("%Y%m")


def check(raw, digest):
    if len(raw) > 10_000_000 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Historical data checksum mismatch")


def source(directory, ym, digest, fetch):
    if re.fullmatch(r"[0-9]{6}", ym):
        url = URL.format(ym)
        target = directory/(ym+".zip")
    elif re.fullmatch(r"[0-9]{8}", ym):
        url = f"http://www.cffex.com.cn/sj/hqsj/rtj/{ym[:6]}/{ym[6:]}/{ym}_1.csv"
        target = directory/(ym+"_1.csv")
    else:
        raise ValueError("Invalid archive date")
    if target.is_file():
        raw = target.read_bytes()
        check(raw, digest)
        return raw
    if not fetch:
        raise FileNotFoundError(target)
    for trial in range(3):
        try:
            with urlopen(url, timeout=30) as stream:
                raw = stream.read(10_000_001)
            check(raw, digest)
            break
        except (OSError, ValueError) as e:
            if trial == 2:
                raise OSError("Failed to retrieve "+ym) from e
            time.sleep(trial+1)
    directory.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
    time.sleep(.5)
    return raw


def csv_rows(raw, date, *, puts):
    rows = []
    lines = raw.decode("gb18030").splitlines()
    if not lines or not lines[0].startswith(COLS+","):
        raise ValueError("Unexpected fields for "+date)
    for line in lines[1:]:
        code = line.partition(",")[0].strip()
        is_future = re.fullmatch(r"I[FCM][0-9]{4}", code)
        if not is_future and not (puts and re.fullmatch(r"[IM]O[0-9]{4}-P-[0-9]+", code)):
            continue
        fields = line.split(",")
        if len(fields) < 11:
            raise ValueError("Incomplete contract row")
        rows.append((date, code, *(fields[j].strip() or "nan" for j in (2, 3, 4, 6, 8, 9, 10))))
    return rows


def parse(raw, ym, *, puts):
    """提取指数期货与看跌期权的必需列，不解压到文件系统。"""
    days, rows = set(), []
    with ZipFile(BytesIO(raw)) as z:
        if (not 1 <= len(z.infolist()) <= 31 or sum(f.file_size for f in z.infolist()) > 50_000_000
                or not re.fullmatch("[0-9]{6}", ym)):
            raise ValueError("Unexpected ZIP layout")
        for name in sorted(z.namelist()):
            date = name[:8]
            if not re.fullmatch(ym+r"[0-9]{2}_1\.csv", name) or date in days:
                raise ValueError("Unexpected archive member "+name)
            days.add(date)
            rows.extend(csv_rows(z.read(name), date, puts=puts))
    if {r[0] for r in rows} != days:
        raise ValueError("Missing daily index futures")
    return rows


def table(rows):
    x = pd.DataFrame(rows, columns=["date", "code", "high", "low", "volume", "open_interest",
                                     "close", "settle", "previous"])
    x["date"] = pd.to_datetime(x.date, format="%Y%m%d")
    for key in x.columns[2:]:
        x[key] = x[key].replace({"null": "nan", "--": "nan"}).astype(float)
    x = x.sort_values(["date", "code"]).reset_index(drop=True)
    x["symbol"] = x.code.str[:2]
    x["delivery"] = x.code.str[2:6]
    x["strike"] = x.code.str[9:].replace("", "0").astype(int)
    return x


def maturities(days):
    """第三个星期五休市时，取之后第一个已发生的交易日。"""
    if not len(days) or days.hasnans or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Invalid session dates")
    month = days.to_period("M")
    first = month.to_timestamp()
    friday = first+pd.to_timedelta((4-first.dayofweek) % 7+14, unit="D")
    # 若输入从交割周之后开始，不能把首条记录误作顺延日。
    return days[(days >= friday) & np.r_[days[0] == friday[0], days[:-1] < friday[1:]]]


def validate(x, days, *, puts):
    dates = pd.DatetimeIndex(x.date.unique())
    index = x[x.strike == 0]
    count = index.groupby("date").symbol.value_counts().unstack(fill_value=0)
    if (not dates.equals(days) or not dates.is_monotonic_increasing
            or x.duplicated(["date", "code"]).any() or not count.index.equals(days)
            or "IF" not in count or not count["IF"].eq(4).all() or not count.isin([0, 4]).all().all()
            or not index.close.between(index.low, index.high).all()
            or not np.isfinite(x[["close", "settle", "volume", "previous", "open_interest"]]).all().all()
            or not (x[["settle", "volume", "open_interest"]] >= 0).all().all()
            or not x.volume.mod(1.).eq(0).all() or not (index.settle > 0.).all()):
        raise ValueError("Incomplete contract history")
    previous = x.groupby("code", sort=False).settle.shift()
    if not (previous.isna() | previous.eq(x.previous)).all():
        raise ArithmeticError("Daily settlement not reconciled")
    end = maturities(days)
    last = index[index.date.isin(end) & (index.delivery == index.date.dt.strftime("%y%m"))]
    if not last.open_interest.eq(0.).all():
        raise ArithmeticError("Open interest after delivery")
    if puts:
        opts = x[x.strike > 0]
        expiries = opts[opts.date.isin(end) & (opts.delivery == opts.date.dt.strftime("%y%m"))]
        futures = last.assign(symbol=last.symbol.map({"IF": "IO", "IM": "MO"}))
        keys = ["date", "symbol", "delivery"]
        audit = expiries.merge(futures[keys+["settle"]], on=keys, how="left", validate="many_to_one")
        if (not len(audit) or not audit.open_interest.eq(0.).all() or audit.settle_y.isna().any()
                or set(audit.symbol) != {"IO", "MO"}):
            raise ArithmeticError("Missing option settlement")
        np.testing.assert_allclose(audit.settle_x, np.maximum(audit.strike-audit.settle_y, 0.),
                                   rtol=0., atol=1.e-8)


def load(data, directory, days, *, puts=False, fetch=False):
    """仅获取要求的整月范围，股票交易日给出独立的日历检查。"""
    with np.load(data/"cffex_manifest.npz", allow_pickle=False) as meta:
        months, hashes = meta["months"], meta["sha256"]
        if (not np.array_equal(months, MONTHS) or hashes.shape != months.shape
                or not all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)):
            raise ValueError("Invalid input manifest")
    rows = []
    if not len(days) or days.hasnans or not days.is_monotonic_increasing or not days.is_unique:
        raise ValueError("Invalid trading sessions")
    first, last = days[0].strftime("%Y%m"), days[-1].strftime("%Y%m")
    if first < months[0] or last > months[-1]:
        raise ValueError("Dates outside exchange archive")
    for month, digest in zip(months, hashes, strict=True):
        if first <= month <= last:
            raw = source(directory, month, digest, fetch)
            rows.extend(parse(raw, month, puts=puts))
    x = table(rows)
    x = x[x.date.between(days[0], days[-1])].reset_index(drop=True)
    validate(x, days, puts=puts)
    return x
