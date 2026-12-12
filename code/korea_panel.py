"""韩国 KOSPI 日线，供仓位检验。数据集用于本地重建仓位压力样本。
Oh InQueue, KOSPI Price Data, v1 (CC0 1.0)
https://www.kaggle.com/datasets/gomjellie/kospi-price-data
https://api.kaggle.com/v1/datasets/download/gomjellie/kospi-price-data?datasetVersionNumber=1
不含可靠的退市名录，样本具有幸存者偏差。复权依赖原数据提供者，
成交额为 Close × Volume 的近似值。排除 OHLC 自相矛盾的日线。
从 2007-03-05 起，避开 2007-03-02 及以前全市场缺报。仅保留完整月份至 2017-06。
"""
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVE = "f2ea07cbeee842bf2d3e399dc2e492d74fb6eaafd59613a00c8e572f02827e40"
CALENDAR = "39c0a298e5261a5b3683935ec1248ec6e5d68adf613a3f3d65fef7e7c42e7843"


def inputs(zip_path):
    """复用原指数日期并补齐缺日，与 exchange_calendars 4.13.4 XKRX 逐日相符。"""
    if sha256(Path(zip_path).read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Expected KOSPI Price Data v1")
    with ZipFile(zip_path) as z:
        index = pd.read_csv(z.open("kospi/kospi.csv"), usecols=["Date"])
        extra = pd.to_datetime(["2009-11-19", "2010-06-16", "2010-11-02", "2011-02-15",
                                "2011-10-10", "2016-06-29", "2017-01-02", "2017-06-30"])
        days = pd.DatetimeIndex(index.Date)
        days = days[(days >= "2007-03-05") & (days <= "2017-06-30")].union(extra)
        if sha256(days.to_numpy("datetime64[D]").tobytes()).hexdigest() != CALENDAR:
            raise ValueError("Unexpected XKRX sessions")
        dates = days.strftime("%Y-%m-%d").to_numpy()
        codes, prices, amounts = [], [], []
        for name in sorted(z.namelist()):
            if not re.fullmatch(r"kospi/[0-9]{6}\.csv", name) or z.getinfo(name).file_size == 3:
                continue
            data = pd.read_csv(z.open(name), index_col="Date", dtype={"Date": str})
            bars = data.reindex(dates).to_numpy(dtype=float)
            o, h, l, c, adj, vol = bars.T
            ok = (np.isfinite(bars).all(1) & (bars > 0).all(1)
                  & (l <= o) & (o <= h) & (l <= c) & (c <= h))
            codes.append(Path(name).stem)
            prices.append(np.where(ok, adj, np.nan))
            amounts.append(np.where(ok, c * vol / 1000., np.nan))
    marks = pd.DataFrame(np.column_stack(prices)).ffill().to_numpy()
    amount = np.column_stack(amounts)
    if (np.isfinite(amount).sum(1) < 25).any():
        raise ValueError("Too few XKRX quotes")
    return dict(dates=days, codes=np.asarray(codes), marks=marks, amount=amount)


def pack(zip_path, destination):
    """仅保留交易日、原始代码、复权估值和估算成交额（千韩元）。"""
    data = inputs(zip_path)
    data["dates"] = data["dates"].to_numpy("datetime64[D]")
    np.savez_compressed(destination, **data)


def load(path):
    path = Path(path)
    with np.load(path/"korea.npz" if path.is_dir() else path, allow_pickle=False) as f:
        if set(f.files) != {"dates", "codes", "marks", "amount"}:
            raise ValueError("Unexpected Korean panel fields")
        days, codes = f["dates"], f["codes"]
        marks, amount = f["marks"], f["amount"]
    if (days.dtype != "datetime64[D]" or days.ndim != 1
            or sha256(days.tobytes()).hexdigest() != CALENDAR or codes.shape != (765,)
            or codes.dtype.kind != "U" or len(np.unique(codes)) != len(codes)
            or not all(re.fullmatch(r"[0-9]{6}", code) for code in codes)
            or marks.shape != (len(days), len(codes)) or amount.shape != marks.shape
            or np.isinf(marks).any() or np.isinf(amount).any()
            or (marks <= 0).any() or (amount <= 0).any()
            or ((amount > 0).sum(1) < 25).any()
            or not np.array_equal(np.isfinite(marks), np.maximum.accumulate(amount > 0, axis=0))
            or not np.array_equal(marks[1:], np.where(amount[1:] > 0, marks[1:], marks[:-1]),
                                  equal_nan=True)):
        raise ValueError("Invalid Korean dates, codes, quotes or marks")
    return dict(dates=pd.DatetimeIndex(days), codes=codes, marks=marks, amount=amount)


def _schedule(days):
    """月末信号与下月 15 日或之前最后交易日。两次各用两个收盘。"""
    from market_data import month_ends

    ends = month_ends(days)
    ends = ends[(days[ends] >= "2008-03-31") & (days[ends] <= "2017-04-30")]
    months = pd.period_range("2008-04", "2017-05", freq="M")
    mid = days.searchsorted(months.to_timestamp()+pd.Timedelta(days=14), side="right")-1
    order = np.column_stack([ends, mid]).ravel()
    if (len(ends) != 110 or ends[0] < 252 or np.any(np.diff(order) < 2)
            or order[-1]+2 >= len(days) or not days[ends].to_period("M").equals(months-1)
            or not days[mid].to_period("M").equals(months)
            or any(not days[order+k].to_period("M").equals(months.repeat(2)) for k in (1, 2))):
        raise ValueError("Overlapping or incomplete Korean execution dates")
    return order


def _inputs(prices, amounts, strict):
    """先按原口径筛流动性，再叠加严格检查，避免重复剔除最低两成。"""
    import global_check
    import regime
    import stability
    from breadth import budgets, describe_market

    ids, state = global_check.past(prices, amounts[1:], False)
    if state is None:
        raise ValueError("Insufficient Korean history")
    if strict:
        p = prices[:, ids]
        ok = (amounts[0, ids] > 0) & (np.abs(p[1:]/p[:-1]-1) <= .301).all(0)
        ids = ids[ok]
        if len(ids) < 25:
            raise ValueError("Insufficient strict Korean history")
        p = prices[:, ids]
        uniform = np.ones(len(ids))
        _, long = stability.signal_rule(p, uniform, np.zeros(len(ids)))
        short = regime.short_votes(p[-22:], uniform)["confirmed_all"]
        base = regime.exposure(long["confirmed"], short)
        ordered = budgets(base, **describe_market(p[-64:]))["ordered"]
    else:
        ordered = budgets(*state)["ordered"]
    recent = amounts[-20:]
    adv = np.where((recent > 0).all(0), (np.median if strict else np.mean)(recent, axis=0), 0.)
    return ids, ordered, adv


def _signal(i, date, prices, amounts, strict):
    from adaptive import Forecast, centered_rank
    from links import overlay
    from research import Signal

    ids, ordered, adv = _inputs(prices, amounts, strict)
    n = prices.shape[1]
    eligible = np.zeros(n, dtype=bool)
    eligible[ids] = True
    raw = np.zeros((n, 4))
    raw[ids, 2] = prices[-22, ids]/prices[0, ids]-1
    # 旧仓也需要可用的冲击成本估计。上市前的估值不参与波动率计算。
    returns = prices[-63:]/prices[-64:-1]-1
    vol = pd.DataFrame(returns).std(ddof=1).fillna(0.).to_numpy()
    raw[:, 3] = -vol
    scores = np.zeros(n)
    scores[ids] = (centered_rank(-vol[ids])+centered_rank(raw[ids, 2])+overlay(prices[:, ids]))/3
    s = Signal(i, date, i+1, eligible, np.zeros_like(raw), adv, raw, vol)
    return s, Forecast({"tilt": scores, "pressure": scores.copy()}, {}, np.nan), ordered


def prepare(path, strict=False):
    """只构造输入。收盘补单用 next_close，国内涨跌停过滤应关闭。

    2007 年及 2008 年初存在多起相邻价格尺度突变，复牌也可能存在断点。
    strict 另要求 253 天有报价且相邻复权涨跌幅绝对值不超过 30.1%，
    仅影响当时可选名单及仓位计算。原始估值和持仓后发生的异常均保留。
    """
    from market_data import Bundle, auction_bands

    data = load(path)
    days, prices, amount = data["dates"], data["marks"], data["amount"]
    codes = np.char.add(data["codes"], ".KR")
    if any(mask.any() for mask in auction_bands(codes)):
        raise ValueError("Unexpected domestic board code")
    marks = np.nan_to_num(prices, nan=0.)
    traded = (amount > 0).astype(np.uint8)
    frames = {name: pd.DataFrame(x, index=days, columns=codes)
              for name, x in dict(close=marks, vol=traded, amount=amount,
                                  is_st=np.zeros_like(traded), adj_factor=np.ones_like(traded)).items()}
    nat = np.full(len(codes), np.datetime64("NaT", "D"))
    b = Bundle(frames, days, codes, frames["close"], marks, nat, nat.copy(), {},
               pd.Series(index=days, dtype=float), [])
    signals, fs, px, stats = [], {}, {}, []
    for index in _schedule(days):
        i = int(index)
        s, fs[i], ordered = _signal(i, days[i], prices[i-252:i+1], amount[i-252:i+1], strict)
        signals.append(s)
        stats.append(dict(signal_date=s.date, ordered=ordered))
        px[days[i+2]] = (np.full(len(codes), np.nan), traded[i+2].copy())
    return b, signals[::2], signals[1::2], fs, px, pd.DataFrame(stats).set_index("signal_date")
