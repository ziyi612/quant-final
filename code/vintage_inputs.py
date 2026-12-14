"""用另一份日线修复过短的深市历史，独立检查历史估值口径。见 vintage_study。

只读既有 5412 个代码，保留终止日及其损失处理。原存档首次报价偏晚的证券按
market_snapshot 的日线补到首条原记录前。原来的相对涨跌和此后的成交记录不动。
缺失段的市值、估值使用 snapshot_forward 的当时可用信息，原来有足够历史后沿用
原字段。对照另把所有股票估值切换到同一新来源。每种输入均重新生成股票池和分数，
在入池发生变化时重算持仓成本分布。历史修订、源数据口径差别和退市记录仍是限制。
不假定 2024 年以前所有证券都有同等质量的记录。没有按收益或日期选择补齐对象。

从已有原档重建时执行 python code/vintage_inputs.py CACHE --pack。
外部版本及校验值在 market_snapshot。需 pyarrow，只有指定 --fetch 才会下载。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

import extra_mid
import fourth
import market_snapshot as ms
import ownership
import persistence
import pressure
import research
import sh_recent
import snapshot_forward as snapshot
import stock_forward
import unified


FILE = "vintage.npz"
CALENDARS = ("regular", "jitter")
VARIANTS = ("guarded", "coverage", "published")
START = pd.Timestamp("2020-01-01")


def axes(data):
    with np.load(data/"resilience_regular.npz", allow_pickle=False) as src:
        days = pd.DatetimeIndex(src["dates"])
        names = src["codes"]
        primary = pd.DatetimeIndex(src["regular_days"])
    with np.load(data/"jitter.npz", allow_pickle=False) as src:
        shift = pd.DatetimeIndex(src["jitter_days"])
    dates = primary.union(shift)
    when = days.get_indexer(dates)
    if (len(names) != 5412 or not pd.Index(names).is_unique or not days.is_unique or not days.is_monotonic_increasing
            or not dates.is_unique or dates.hasnans or (when < 0).any() or (when+2 >= len(days)).any()):
        raise ValueError("Unexpected coverage calendar")
    return days, names, dates[days[when+1] >= START]


def financial(cache, fetch, codes, dates):
    """读取比窗口早两年以上的季度数据，复用与后续账户相同的历史财报公式。"""
    first = 2017
    with ZipFile(ms.CAPITAL.local(cache, fetch)) as src:
        sessions = ms.calendar(src)
        low, high = sessions.searchsorted([pd.Timestamp(first, 1, 1), pd.Timestamp(2026, 1, 1)])
        s = sessions[low:high]
        fields = [ms.lookup(src, key) for key in ("bps", "q_eps")]
        values = np.empty((2, len(s), len(codes)), np.float32)
        reports = []
        for j, code in enumerate(codes):
            for k, key in enumerate(("total_mv", "close")):
                values[k, :, j] = ms.column(src, code, key, len(sessions))[low:high]
            r = ms.read_reports(src.read(f"cn_data/financial/{code}/pit.data"))
            a = r[(r["period"] >= first*100+1) & (r["date"] <= 20251231) & np.isin(r["field"], fields)]
            if len(a):
                reports.append(pd.DataFrame(dict(ticker=code, date=a["date"], period=a["period"],
                                                 field=a["field"], value=a["value"])))
    return ratios(s, codes, *values, pd.concat(reports, ignore_index=True), fields, dates)


def ratios(days, codes, mv, close, reports, fields, dates):
    x, y, audit = snapshot.valuations(days, codes, mv, close, reports, fields, dates)
    pos = days.get_indexer(dates)
    return dict(values=np.array([mv[pos], x[pos], y[pos]], np.float32),
                last_known=audit.last_known.to_numpy("datetime64[D]"))


def recover(data, days, codes, dates, raw):
    """按原记录以前是否已有成交选取缺口，绝不由该证券事后涨跌决定。"""
    if raw.shape != (len(ms.BARS_FIELDS), len(days), len(codes)):
        raise ValueError("Unaligned market archive")
    starts = np.zeros(len(codes), int)
    lookup = pd.Index(codes)
    for path in ("transfer.npz", "chinext.npz"):
        with np.load(data/path, allow_pickle=False) as src:
            index = lookup.get_indexer(src["codes"])
            if (index < 0).any() or not pd.Index(index).is_unique:
                raise ValueError("Unknown stock in daily history")
            starts[index] = src["first"]
    gaps = np.flatnonzero(((np.arange(len(days))[:, None] < starts) & (raw[9] > 0.)).any(0))
    if not len(gaps):
        raise ValueError("No prior quotes to recover")
    pct, status, st, close, prev, opening, high, low, amount, volume, _ = raw[:, :, gaps]
    use = (status == 1.) & (volume > 0.)
    if (not np.isin(st[use], [0., 1.]).all() or not ((amount[use] > 0.) & (close[use] > 0.)
            & (prev[use] > 0.) & (opening[use] > 0.)).all() or ((volume > 0.) & ~use).any()):
        raise ValueError("Invalid status, turnover or price in recovered history")
    first = np.argmax(use, axis=0)
    if not (first < starts[gaps]).all():
        raise ValueError("Earlier trading not observed")
    loc = days.get_indexer(dates)
    returns = np.where(use, pct/100., 0.)
    scaled = np.rint(returns*1.e8)
    if (np.abs(returns*1.e8-scaled).max() > 1.e-5 or not np.isfinite(scaled).all() or (returns <= -1.).any()
            or np.abs(scaled).max() > np.iinfo(np.int32).max):
        raise ValueError("Invalid earlier returns")
    flag = np.where(use, np.where(st == 1., 3, 1), 0).astype(np.uint8)
    adv = pd.DataFrame(np.where(use, amount/1000., np.nan)).rolling(20, min_periods=20).mean().to_numpy()
    base = np.where(use, prev, np.nan)
    sell = pressure.screens((opening-close)/base, (high-low)/base, loc)
    return dict(recovered=codes[gaps], prior=starts[gaps], first=first, returns=scaled.astype(np.int32),
                flags=flag, adv=adv[loc], pressure=sell, opening=opening[loc+2]/base[loc+2])


def validate(pack, days, codes, dates, *, complete=True):
    n, d, k = len(pack["recovered"]), len(days), len(dates)
    rows = pd.Index(codes).get_indexer(pack["recovered"])
    a, b = pack["first"], pack["prior"]
    if (not np.array_equal(pack["names"], codes) or not pd.DatetimeIndex(pack["days"]).equals(days)
            or not pd.DatetimeIndex(pack["dates"]).equals(dates) or (rows < 0).any() or not n
            or not np.all(np.diff(rows) > 0) or a.shape != b.shape or a.shape != (n,)
            or not ((0 <= a) & (a < b) & (b < d)).all() or not np.equal(pack["flags"][a, np.arange(n)] % 2, 1).all()
            or not (pd.DatetimeIndex(pack["last_known"]) < dates).all()
            or pack["values"].shape != (3, k, len(codes)) or pack["returns"].shape != (d, n)
            or pack["flags"].shape != (d, n) or pack["flags"].dtype != np.uint8
            or pack["returns"].dtype != np.int32 or (pack["returns"] <= -100_000_000).any()
            or not np.isin(pack["flags"], [0, 1, 3]).all()
            or not np.all(pack["returns"][pack["flags"] == 0] == 0)
            or pack["pressure"].shape != (k, 2, n) or pack["opening"].shape != (k, n)
            or pack["adv"].shape != (k, n)
            or any(np.isinf(pack[name]).any() for name in ("adv", "pressure", "opening", "values"))
            or any((pack[name] <= 0.).any() for name in ("adv", "opening", "values"))):
        raise ValueError("Corrupt point-in-time market data")
    if complete:
        profiles = pack["profiles"]
        if (profiles.shape != (len(CALENDARS), len(VARIANTS)-1, 3, k, len(ownership.FIELDS))
                or not ((profiles >= 0.) & (profiles <= 1.)).all()):
            raise ValueError("Invalid resampled turnover profiles")


def original(data, calendar, market):
    """信号当期的估值及原始成交状态，月中日期使用月中表。"""
    if calendar == "regular":
        (b, ss, _, px), _, _ = persistence.setup(data, market)
        if market == "sh":
            b, ss, px = sh_recent.correct(data, b, ss, px)
        first = pressure.read(data, market, b, ss)
        other, mid, prices, second = extra_mid.combined(data, market)
        if market == "sh":
            other, mid, prices = sh_recent.correct(data, other, mid, prices)
        if (not b.dates.equals(other.dates) or not np.array_equal(b.codes, other.codes)
                or not np.array_equal(b.marks, other.marks) or not np.array_equal(b.out, other.out, equal_nan=True)):
            raise ValueError("Incompatible daily and interim quotes")
        ix = np.array([s.index for s in mid])
        for name in ("pe_ttm", "pb", "total_mv", "vol", "is_st"):
            positions = np.r_[ix, ix+1] if name in ("vol", "is_st") else ix
            b.frames[name].iloc[positions] = other.frames[name].iloc[positions].to_numpy()
        quotes = {**px, **prices}
        scores = {s.index: x for s, x in zip(ss+mid, np.concatenate([first, second]), strict=True)}
        with np.load(data/"ownership.npz", allow_pickle=False) as src:
            own = pd.DataFrame(src[market], index=pd.DatetimeIndex(src[market+"_dates"]), columns=ownership.FIELDS)
    elif calendar == "jitter":
        with np.load(data/"jitter.npz", allow_pickle=False) as src:
            key = market+"_"
            cols = {k[len(key):]: src[k] for k in src.files if k.startswith(key)}
        b, ss, quotes = fourth._build(data, market, cols, variant=calendar)
        mid = []
        scores = {s.index: x for s, x in zip(ss, cols["pressure"], strict=True)}
        own = pd.DataFrame(cols["profiles"], index=pd.DatetimeIndex(cols["days"]), columns=ownership.FIELDS)
    else:
        raise ValueError("Unknown source calendar")
    main = [s for s in ss if b.dates[s.execute_index] >= START]
    interim = [s for s in mid if b.dates[s.execute_index] >= START]
    schedule = sorted(main+interim, key=lambda s: s.index)
    ix = np.array([s.index for s in schedule])
    if len(schedule) not in (72, 144) or not np.isin(b.dates[ix], own.index).all():
        raise ValueError("Incomplete signal history")
    return b, schedule, {s.index for s in main}, quotes, np.stack([scores[i] for i in ix]), own.loc[b.dates[ix]]


def splice(marks, first, prior, returns):
    """旧档案从 1 起算。在首次观测前补齐收益，之后的价格只乘以此前已知的基数。"""
    i = np.arange(len(marks))[:, None]
    if (marks.shape != returns.shape or first.shape != prior.shape or first.shape != marks.shape[1:]
            or not np.isfinite(marks).all() or (marks < 0.).any() or (returns <= -100_000_000).any()
            or not ((first >= 0) & (first < prior) & (prior < len(marks))).all()
            or np.any((i < prior) & (marks > 0.)) or not (marks[prior, np.arange(len(prior))] > 0.).all()):
        raise ValueError("Mismatched historical coverage")
    earlier = (i >= first) & (i < prior)
    base = np.cumprod(1.+np.where(earlier, returns/1.e8, 0.), axis=0)
    return np.where(earlier, base, marks*base)


def coverage(original, pack):
    """只补原记录前的行情。信息不够的信号继续排除，已存在的收盘保留原涨跌。"""
    b, signals, primary, px, pressure_x, own = original
    mapping = pd.Index(b.codes).get_indexer(pack["recovered"])
    present = np.flatnonzero(mapping >= 0)
    if not len(present):
        return original
    ids = mapping[present]
    days = b.dates
    prior, first = pack["prior"][present], pack["first"][present]
    if not np.array_equal(b.ipo[ids], days[prior].to_numpy("datetime64[D]")):
        raise ValueError("Expected initial quote date from original index")
    marks, ipo = b.marks.copy(), b.ipo.copy()
    repaired = splice(marks[:, ids], first, prior, pack["returns"][:, present])
    marks[:, ids] = repaired
    ipo[ids] = days[first].to_numpy(dtype="datetime64[D]")
    active = np.arange(len(days))[:, None] < prior
    flag = pack["flags"][:, present]
    corrected = dict(close=np.where(repaired > 0., repaired, np.nan), vol=flag > 0, is_st=flag == 3)
    frames = dict(b.frames)
    for name, values in corrected.items():
        frame = b.frames[name].copy()
        old = frame.iloc[:, ids].to_numpy()
        # 先前的相对价格也随基数整体变动，交易开关只替换缺口。
        frame.iloc[:, ids] = values if name == "close" else np.where(active, values, old)
        frames[name] = frame
    for name in ("total_mv", "pb", "pe_ttm"):
        frames[name] = b.frames[name].copy()
    fresh = replace(b, ipo=ipo, marks=marks, frames=frames,
                    adjusted=pd.DataFrame(np.where(marks > 0., marks, np.nan), index=days, columns=b.codes))
    columns = pd.Index(pack["names"]).get_indexer(b.codes[ids])
    loc = pd.DatetimeIndex(pack["dates"]).get_indexer([s.date for s in signals])
    if (loc < 0).any() or (columns < 0).any():
        raise ValueError("Missing coverage date or security")
    p = pd.DataFrame(repaired).where(repaired > 0.)
    trend = (p.shift(21)/p.shift(252)-1.).to_numpy()
    vol = p.pct_change(fill_method=None).rolling(63, min_periods=50).std(ddof=1).to_numpy()
    quotes, revised = {}, []
    sell = pressure_x.copy()
    for k, s in enumerate(signals):
        i, row, day = s.index, loc[k], days[s.index+2]
        need = (i-prior < 252) | (s.date.to_datetime64() < b.ipo[ids]+np.timedelta64(365, "D"))
        for j, name in enumerate(("total_mv", "pb", "pe_ttm")):
            if need.any():
                frames[name].iloc[i, ids[need]] = pack["values"][j, row, columns[need]]
        adv, raw = s.adv.copy(), s.raw.copy()
        adv[ids[need]] = pack["adv"][row, present[need]]
        mv, pb = (frames[name].iloc[i, ids].to_numpy() for name in ("total_mv", "pb"))
        raw[ids, 0] = np.divide(1., pb, out=np.full(len(ids), np.nan), where=pb > 0.)
        raw[ids, 1] = -np.log(np.where(mv > 0., mv, np.nan))
        raw[ids, 2], raw[ids, 3] = trend[i], -vol[i]
        count = np.where(s.eligible, 252, 0)
        count[ids] = np.minimum(i-first+1, 252)
        new = research.signal_from_raw(fresh, i, raw, adv, count, research.DEFAULT_CONFIG)
        if not np.isin(np.flatnonzero(new.eligible ^ s.eligible), ids).all():
            raise ArithmeticError("Coverage correction changed unrelated eligibility")
        revised.append(new)
        sell[k][:, ids[need]] = pack["pressure"][row][:, present[need]]
        old, status = unified.auction(b, day, px[day])
        old, status = old.copy(), status.copy()
        replace_px = i+2 < prior
        old[ids[replace_px]] = pack["opening"][row, present[replace_px]]
        status[ids[replace_px]] = flag[i+2, replace_px]
        quotes[day] = old, status
    return fresh, revised, primary, quotes, sell, own


def published(covered, pack):
    """同一份价格和日历，换用逐日市值与披露时间匹配的市净率、市盈率。"""
    b, signals, primary, px, press, own = covered
    loc = pd.DatetimeIndex(pack["dates"]).get_indexer([s.date for s in signals])
    cols = pd.Index(pack["names"]).get_indexer(b.codes)
    if (loc < 0).any() or (cols < 0).any():
        raise ValueError("Missing publication data")
    ix = np.array([s.index for s in signals])
    mv, pb, pe = pack["values"][:, loc][:, :, cols].astype(float)
    frames = dict(b.frames)
    for key, value in (("total_mv", mv), ("pb", pb), ("pe_ttm", pe)):
        frames[key] = pd.DataFrame(value, index=b.dates[ix], columns=b.codes).reindex(b.dates)
    book = replace(b, frames=frames)
    counts = b.frames["close"].notna().rolling(252, min_periods=1).sum().to_numpy()
    revised = []
    for k, s in enumerate(signals):
        raw = s.raw.copy()
        raw[:, 0] = np.divide(1., pb[k], out=np.full(len(cols), np.nan), where=pb[k] > 0.)
        raw[:, 1] = -np.log(np.where(mv[k] > 0., mv[k], np.nan))
        revised.append(research.signal_from_raw(book, s.index, raw, s.adv, counts[s.index], research.DEFAULT_CONFIG))
    return book, revised, primary, px, press, own


def variants(base, pack):
    yield base
    new = coverage(base, pack)
    yield new
    yield published(new, pack)


def profile(source, old, daily):
    """同一合格名单保持原估计。名单变更时以历史 253 日的逐日换手率重算。"""
    b, signals, _, _, _, own = source
    if daily.shape != (3, len(b.dates), len(b.codes)):
        raise ValueError("Wrong turnover history")
    volume, turn, status = daily
    result = own.to_numpy(copy=True)
    for k, (s, ref) in enumerate(zip(signals, old, strict=True)):
        if s.date != ref.date or s.index < 252:
            raise ValueError("Shifted cohort")
        if not np.array_equal(s.eligible, ref.eligible):
            ids = np.flatnonzero(s.eligible)
            span = slice(s.index-252, s.index+1)
            active = (volume[span, ids] > 0) & (status[span, ids] == 1.)
            result[k] = ownership.estimate(b.marks[span, ids], turn[span, ids], active)
    return result


def add_profiles(data, pack, raw):
    rows = np.full((len(CALENDARS), len(VARIANTS)-1, 3, len(pack["dates"]), len(ownership.FIELDS)), .5)
    for j, market in enumerate(unified.MARKETS):
        for k, calendar in enumerate(CALENDARS):
            base = original(data, calendar, market)
            cols = pd.Index(pack["names"]).get_indexer(base[0].codes)
            ix = pd.DatetimeIndex(pack["dates"]).get_indexer([s.date for s in base[1]])
            if (cols < 0).any() or (ix < 0).any():
                raise ValueError("Missing turnover input")
            actual = np.stack([raw[z][:, cols] for z in (9, 10, 1)])
            for v, item in enumerate(variants(base, pack)):
                if v:
                    rows[k, v-1, j, ix] = profile(item, base[1], actual)
            print(calendar, market, len(ix), flush=True)
            del item, base, actual
    return rows


def build(data, cache, fetch=False):
    days, names, dates = axes(data)
    inputs = financial(cache, fetch, names, dates)
    with tarfile.open(ms.BARS.local(cache, fetch), mode="r:") as archive:
        raw = ms.bars(archive, days, names)
    pack = dict(names=names, days=days.to_numpy("datetime64[D]"), dates=dates.to_numpy("datetime64[D]"),
                **inputs, **recover(data, days, names, dates, raw))
    validate(pack, days, names, dates, complete=False)
    pack["profiles"] = add_profiles(data, pack, raw)
    validate(pack, days, names, dates)
    return pack


def read(data):
    with np.load(data/FILE, allow_pickle=False) as src:
        pack = dict(src)
    validate(pack, *axes(data))
    return pack


def score(source, profile):
    b, signals, primary, quotes, pressure_x, _ = source
    (_, _, _, forecasts, _), state = stock_forward.market_panel(b, signals, quotes, pressure_x, profile)
    main = [s for s in signals if s.index in primary]
    mid = [s for s in signals if s.index not in primary]
    return (b, main, mid, forecasts, quotes), state


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    options = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        values = build(options.data, options.cache, options.fetch)
        if options.pack:
            np.savez_compressed(options.data/FILE, **values)
        saved = read(options.data)
        for key, v in values.items():
            np.testing.assert_array_equal(saved[key], v)
        print(len(values["dates"]), len(values["recovered"]))
