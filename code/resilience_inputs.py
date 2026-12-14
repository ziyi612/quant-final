"""重建逐日交易约束与选股用的量价统计量。回测只读压缩的数值表。

python code/fourth.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data --variant eighth
python code/fourth.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data --variant late
python code/resilience_inputs.py bars.sqlite financial.sqlite data
日线取不复权价和股数，交易额以元计，换手率以百分数计。账户估值仍由原程序处理。
"""
from __future__ import annotations

import argparse
import warnings
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import disclosures
import fourth
import neighbors
import ownership
import unified as u
import unified_study
from continuation import readonly
from market_data import dated_rows

GROUPS = {"regular": ("regular", "eighth", "fourth", "late"), "archive": ("archive",), "crisis": ("crisis",)}
SOURCES = {key: name for name, keys in GROUPS.items() for key in keys}
SOURCES["sixth"] = SOURCES["jitter"] = "regular"


def markets(sample):
    return u.MARKETS[:2] if sample == "crisis" else u.MARKETS


def _early(data, market):
    """早期沪深两市保留原始历史证券并集。按实际挂牌及退出日决定是否可交易。"""
    panels, q = ownership.sources(data, market)
    raw = ownership.read(data, market, q)
    b, main, mid, fs, px = panels[0]
    end = pd.Timestamp("2010-12-31")
    stop = b.dates.get_loc(end)+1
    n = sum(b.dates[s.execute_index] <= end for s in main)
    main, mid = main[:n], mid[:n]
    days = sorted(s.date for s in main+mid)
    b = replace(b, dates=b.dates[:stop], marks=b.marks[:stop], adjusted=b.adjusted.iloc[:stop],
                frames={k: a.iloc[:stop] for k, a in b.frames.items()}, benchmark=b.benchmark.iloc[:stop])
    panel = (b, main, mid, {s.index: fs[s.index] for s in main+mid}, {t: v for t, v in px.items() if t <= end})
    return neighbors.enrich([panel], q.loc[days], all_signals=True)[0][0], q.loc[days], raw.loc[days]


def load(data, sample):
    if sample == "crisis":
        return [_early(data, m) for m in markets(sample)]
    if sample in ("eighth", "late", "sixth", "jitter"):
        items = []
        for m in markets(sample):
            p, q = fourth.inputs(data, m, variant=sample)
            raw = fourth.profiles(data, m, q, path=data/(sample+".npz"))
            items.append((neighbors.enrich(p, q, all_signals=True)[0][0], q, raw))
        return items
    if sample not in SOURCES:
        raise ValueError("Unknown calendar")
    return unified_study.load(data, sample)


def panel(entries, sample):
    return u.merge([e[0] for e in entries], markets=markets(sample))


def extract(bars, dates, codes):
    sql = ("SELECT date,high,low,close,amount,turn,volume,isST FROM daily_bars "
           "WHERE code=? AND adjustflag='3' AND date BETWEEN ? AND ? AND tradestatus=1 AND volume>0 "
           "ORDER BY date")
    lookup = {str(day.date()): j for j, day in enumerate(dates)}
    if not len(dates) or max(lookup) >= "2026":
        raise ValueError("Invalid extraction period")
    fields = np.full((7, len(dates), len(codes)), np.nan, dtype=np.float32)
    with closing(readonly(bars)) as db:
        for j, code in enumerate(codes):
            symbol = code[-2:].lower()+"."+code[:6]
            rows = dated_rows(db, sql, symbol, min(lookup), max(lookup))
            if not rows:
                continue
            indices = np.array([lookup[t[0]] for t in rows])
            if (np.diff(indices) <= 0).any():
                raise ValueError("Duplicate time series")
            fields[:, indices, j] = np.asarray([t[1:] for t in rows], dtype=np.float32).T
    return fields


def trading(raw):
    """成交额缺任一日就不给新增交易额度。日均额以十万元为单位向下取整。"""
    amount, volume, st = raw[3], raw[5], raw[6]
    live = (volume > 0) & np.isin(st, [0, 1])
    status = np.where(live, np.where(st == 1, 3, 1), 0).astype(np.uint8)
    valid = np.where(live & np.isfinite(amount) & (amount > 0), amount, np.nan)
    adv = pd.DataFrame(valid).rolling(20, min_periods=20).mean().fillna(0.).to_numpy()
    # 下调一个 float32 单位的误差界，避免原始金额存单精度后向上取整。
    blocks = np.floor(adv*(1-np.finfo(np.float32).eps)/100_000).clip(0, 65535)
    return status, blocks.astype(np.uint16)


def indicators(prices, data, size):
    """振幅相关、流通市值折价、放量反应、收盘位置和成交金额。"""
    if (prices.shape != (64, len(size)) or data.shape != (7, 63, len(size))
            or not np.isfinite(prices).all() or (prices <= 0).any() or not np.isfinite(size).all()):
        raise ValueError("Invalid signal history")
    high, low, close, amount, turn, volume, _ = data.astype(float)
    r = np.diff(np.log(prices), axis=0)
    relative = r-np.median(r, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        spread = np.where((close > 0) & (high >= low) & (low > 0), (high-low)/close, np.nan)
        cov = np.nanmean((relative-relative.mean(0))*(spread-np.nanmean(spread, axis=0)), axis=0)
        divisor = np.nanstd(spread, axis=0)*relative.std(0)
        attention = np.divide(-cov, divisor, out=np.full_like(cov, np.nan), where=divisor > 0)
        float_mv = np.where((turn > 0) & (volume > 0) & (close > 0), (100*volume/turn)*1e-4*close, np.nan)
        supply = -np.nanmedian(np.log(float_mv[-5:]), axis=0)-size
        # 取相对成交量突然放大时的价格反应和收盘相对成交均价的差距。
        valid = (amount > 0) & (turn > 0) & (volume > 0) & (close > 0) & (low > 0) & (high >= low)
        amount = np.where(valid, amount, np.nan)
        vwap = amount/volume
        good = (vwap >= low*.99) & (vwap <= high*1.01) & (high > low)
        position = np.where(good, (vwap-close)/(high-low), np.nan)
        reaction = -np.nanmean(np.log(amount[-21:]/amount[-22:-1])*relative[-21:], axis=0)
        scale = relative.std(axis=0)
        impulse = np.divide(reaction, scale, out=np.full_like(scale, np.nan), where=scale > 0)
        location = np.nanmean(position[-21:], axis=0)
        turnover = -np.log(np.nanmedian(amount, axis=0))
    result = np.array([attention, supply, impulse, location, turnover], dtype=np.float32)
    result[~np.isfinite(result)] = np.nan
    return result


def encode(values):
    """各量价指标只用相对顺序，存两倍均秩以无损保存并列关系，0 表示缺失。"""
    if values.ndim != 2 or values.shape[1] >= 32768 or np.isinf(values).any():
        raise ValueError("Invalid feature matrix")
    return np.nan_to_num(2*rankdata(values, axis=1, nan_policy="omit")).astype(np.uint16)


def signals(raw, dates, codes, p):
    b, main, mid = p[:3]
    signals = sorted(main+mid, key=lambda s: s.index)
    ix = pd.Index(codes).get_indexer(b.codes)
    if not dates[:len(b.dates)].equals(b.dates) or (ix < 0).any():
        raise ValueError("Unaligned signal extraction")
    values = np.zeros((len(signals), 5, len(ix)), dtype=np.uint16)
    for j, s in enumerate(signals):
        ids = np.flatnonzero(s.eligible)
        t = s.index
        x = indicators(b.marks[t-63:t+1, ids], raw[:, t-62:t+1, :][:, :, ix[ids]], s.raw[ids, 1])
        values[j][:, ids] = encode(x)
    return dict(values=values, days=b.dates[[s.index for s in signals]].to_numpy("datetime64[D]"),
                codes=np.asarray(b.codes, dtype="U9"))


def write_sample(source, dates, codes, raw, get_panel, destination):
    status, volume = trading(raw)
    result = dict(status=status, capacity=volume, dates=dates.to_numpy("datetime64[D]"),
                  codes=np.asarray(codes, dtype="U9"))
    for key in GROUPS[source]:
        items = signals(raw, dates, codes, get_panel(key))
        result.update({key+"_"+k: v for k, v in items.items()})
    np.savez_compressed(destination/("resilience_"+source+".npz"), **result)


@dataclass(frozen=True)
class Inputs:
    status: np.ndarray
    capacity: np.ndarray
    features: dict
    coverage: pd.DataFrame
    secondary: dict | None = None


def read(data, sample, p, reports):
    b, main, mid = p[:3]
    ss = sorted(main+mid, key=lambda s: s.index)
    dates = pd.DatetimeIndex([s.date for s in ss])
    with np.load(data/("resilience_"+SOURCES[sample]+".npz"), allow_pickle=False) as f:
        days, codes = pd.DatetimeIndex(f["dates"]), pd.Index(f["codes"])
        cols = codes.get_indexer(b.codes)
        flag, volume = f["status"], f["capacity"]
        if sample in ("sixth", "jitter"):
            with np.load(data/(sample+".npz"), allow_pickle=False) as single:
                # 只读取所需的三项量价排名，其余两列沿用 0 编码为缺失。
                tape = np.zeros((len(dates), 5, len(cols)), dtype=np.uint16)
                observed = single[sample+"_flow"]
                if observed.dtype != np.uint16 or observed.shape != (len(dates), 3, len(cols)):
                    raise ValueError("Invalid flow indicators")
                tape[:, [0, 2, 3]] = observed
                symbols, calendar = single[sample+"_codes"], single[sample+"_days"]
        else:
            tape = f[sample+"_values"]
            symbols, calendar = f[sample+"_codes"], f[sample+"_days"]
        if (not days.is_unique or not days.is_monotonic_increasing or days[-1].year > 2025 or
                not days[:len(b.dates)].equals(b.dates) or (cols < 0).any() or not codes.is_unique or
                not np.array_equal(symbols, b.codes) or not dates.equals(pd.DatetimeIndex(calendar)) or
                not dates.equals(b.dates[[s.index for s in ss]]) or not dates.is_unique or
                tape.shape != (len(dates), 5, len(cols)) or tape.dtype != np.uint16 or
                flag.shape != (len(days), len(codes)) or flag.shape != volume.shape or
                volume.dtype != np.uint16 or flag.dtype != np.uint8 or not np.isin(flag, [0, 1, 3]).all() or
                (volume[flag == 0] > 0).any() or (volume[:19] > 0).any()):
            raise ValueError("Incorrect stock identities, dates or trading inputs")
        status = flag[:len(b.dates), cols]
        capacity = volume[:len(b.dates), cols]
    change, _, working, operating, stamps = disclosures.snapshots(reports, dates, b.codes, with_quality=True)
    features, secondary, rows = {}, {}, []
    for j, s in enumerate(ss):
        ids = np.flatnonzero(s.eligible)
        if (tape[j][:, ~s.eligible] != 0).any() or tape[j].max() > 2*len(ids):
            raise ValueError("Feature outside the point-in-time universe")
        raw = tape[j][:, ids].astype(float)
        raw[raw == 0] = np.nan
        matrix = np.column_stack((raw[:2].T, change[j, ids]))
        capital = np.exp(-s.raw[ids, 1])*1e4
        secondary[s.index] = np.column_stack((raw[2:].T, working[j, ids], operating[j, ids]/capital))
        features[s.index] = matrix
        recent = stamps[j, ids]
        used = recent[~np.isnat(recent)]
        distance = (np.datetime64(s.date.date())-used).astype(int)
        rows.append(dict(signal_date=s.date, eligible=len(ids), attention=np.isfinite(matrix[:, 0]).sum(),
                         supply=np.isfinite(matrix[:, 1]).sum(), profit=np.isfinite(change[j, ids]).sum(),
                         reports=len(used), working=np.isfinite(working[j, ids]).sum(),
                         operating=np.isfinite(operating[j, ids]).sum(),
                         minimum_lag_days=int(distance.min()) if len(used) else -1))
    return Inputs(status, capacity, features, pd.DataFrame(rows), secondary)


def pack(bars, financial, data):
    def build(sample):
        return panel(load(data, sample), sample)[0]

    universe = set()
    with TemporaryDirectory(dir=data) as temporary:
        folder = Path(temporary)
        for source in GROUPS:
            p = build(source)
            b = p[0]
            universe.update(b.codes)
            raw = extract(bars, b.dates, b.codes)
            write_sample(source, b.dates, b.codes, raw, lambda k: p if k == source else build(k), folder)
            del raw, b, p
        disclosures.pack(financial, sorted(universe), folder/disclosures.FILE)
        for file in folder.glob("*.npz"):
            file.replace(data/file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(args.bars, args.financial, args.data)
