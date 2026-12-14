"""沪深与创业板的异日复验输入。默认第 4 个交易日，截止 2021 年 12 月。
python code/fourth.py bars.sqlite financial.sqlite raw_dir pe_ttm_sh.csv data

2016 年 2 月至 2021 年 12 月共 71 个按月信号，第五日收盘首次撮合，第六日开盘补买。
另加 --variant eighth 时每月第 8 个交易日取信号，截止 2025 年 12 月，第 9、10 个交易日成交。
另加 --variant late 时每月 15 日后第 3 个交易日取信号，截止 2025 年 12 月，后两天成交。
另加 --variant sixth 时每月第 6 个交易日取信号，复用 regular 的每日状态和额度。
另加 --variant jitter 以年月的 SHA256 选择第 2、3、5、7、9、10 个交易日之一，
不按后续表现或当月收益改选日期。它与其他调仓日仍然共享价格和发行人。
两个新日历只保留所需的振幅、放量反应和收盘位置三个量价指标的秩。
原 71 个信号日与月末、月中、月初或月末倒数第四日的历史安排均错开。8 个月的成交日
与其观察或成交日有重叠。股票和每日估值路径复用旧样本，
不能用来证明独立新市场或新时间段的表现。原始公告与复权数据的事后修订风险仍在。
沪市沿用课程估值和原成交状态，另应用两段风险警示校正。深市使用当时已公告股本。
仅缓存这些异日计算不可缺少的截面、开盘相对价、交易状态、压力与持仓成本估计量。
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import breadth
import ownership
import pressure
import pressure_study as ps
import research
import sh_recent
import sh_status
from continuation import readonly
from market_data import MONTHLY, describe, load_bundle, sha256
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays

FILE = "fourth.npz"
FIRST, LAST = "2016-02-01", "2021-12-31"
CALENDARS = {"fourth": (LAST, 71, 0, 3), "eighth": ("2025-12-31", 119, 0, 7),
             "late": ("2025-12-31", 119, 15, 2), "sixth": ("2025-12-31", 119, 0, 5),
             "jitter": ("2025-12-31", 119, 0, None)}
SOURCES = {"sh": "market.npz", "sz": "transfer.npz", "chinext": "chinext.npz"}


def months(days, *, variant="fourth"):
    last, count, skip, offset = CALENDARS[variant]
    starts = pd.date_range(FIRST, last, freq="MS")
    if variant == "jitter":
        choices = np.array([2, 3, 5, 7, 9, 10])
        month_hashes = [hashlib.sha256(d.strftime("%Y-%m").encode("ascii")).digest() for d in starts]
        offset = choices[[int.from_bytes(h, "big") % len(choices) for h in month_hashes]]-1
    indices = days.searchsorted(starts+pd.Timedelta(days=skip))+offset
    if (days.has_duplicates or not days.is_monotonic_increasing or len(indices) != count
            or indices[0] < 252 or indices[-1]+2 >= len(days) or days[-1] != pd.Timestamp(last)
            or any(not days[indices+k].to_period("M").equals(starts.to_period("M")) for k in range(3))):
        raise ValueError("Missing alternate decision or execution session")
    return indices


def sample(data, market, *, variant="fourth"):
    with np.load(data/"market.npz", allow_pickle=False) as f:
        dates = f["dates"]
        n = dates.searchsorted(np.datetime64(CALENDARS[variant][0]), side="right")
        benchmark = f["benchmark"][:n]
    path = data/SOURCES[market]
    with np.load(path, allow_pickle=False) as f:
        if market == "chinext":
            if f["calendar_sha256"].item() != calendar_hash(dates):
                raise ValueError("Mismatched ChiNext calendar")
        elif not np.array_equal(f["dates"], dates):
            raise ValueError("Inconsistent daily session index")
        if market == "sh":
            keep = f["ipo"] <= dates[n-1]
            orig = dict(codes=f["codes"][keep])
        else:
            keep = f["first"] < n
            orig = dict(codes=f["codes"][keep], first=f["first"][keep],
                        last=np.minimum(f["last"][keep], n-1), returns_e8=f["returns_e8"][keep, :n])
    return path, dates[:n], benchmark, orig


def extract(bars, financial, raw, pe, data, market, *, variant="fourth"):
    source, calendar, _, orig = sample(data, market, variant=variant)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates, variant=variant)
    codes = orig["codes"]
    exchange = "sh" if market == "sh" else "sz"
    if market == "sh":
        values = {}
        for field in MONTHLY:
            path = pe if field == "pe_ttm" else raw/f"{field}_sh.csv"
            frame = pd.read_csv(path, index_col=0, parse_dates=True, nrows=len(dates))
            if not frame.index.equals(dates) or frame.columns.has_duplicates:
                raise ValueError("Invalid Shanghai valuation table")
            values[field] = frame.loc[dates[ix], codes].to_numpy(dtype=float).T
    else:
        values = extract_arrays(bars, financial, dates, symbols=["sz."+code[:6] for code in codes],
                                start=FIRST, signal_indices=ix)
        for field, expected in orig.items():
            if not np.array_equal(values.pop(field), expected):
                raise ValueError("Mismatched daily data "+field)
        values.pop("dates")
        values.pop("opening")
    with closing(readonly(bars)) as conn:
        values["second_open"], status = get_openings(conn, exchange, codes, dates[ix+2])
        if market != "sh":
            values["second_status"] = status
        values["pressure"] = pressure.extract(conn, dates, codes, ix)
    values["days"] = calendar[ix]
    values["source_sha256"] = np.array(sha256(source))
    return values


def _build(data, market, x, *, variant="fourth"):
    source, calendar, benchmark, orig = sample(data, market, variant=variant)
    dates = pd.DatetimeIndex(calendar)
    ix = months(dates, variant=variant)
    if x["source_sha256"].item() != sha256(source) or not np.array_equal(x["days"], calendar[ix]):
        raise ValueError("Incorrect daily file or alternate dates")
    cfg = dict(research.DEFAULT_CONFIG, data_dir=data, backtest_start=FIRST, backtest_end=str(dates[-1].date()))
    if market == "sh":
        b, adv = load_bundle(cfg), None
        keep = b.ipo <= calendar[-1]
        b.codes, b.ipo, b.out = b.codes[keep], b.ipo[keep], b.out[keep]
        if not np.array_equal(b.codes, orig["codes"]) or not b.dates.equals(dates):
            raise ValueError("Inconsistent Shanghai calendar or universe")
        b.out[b.out > calendar[-1]] = np.datetime64("NaT")
        b.names = {}
        b.adjusted, b.marks = b.adjusted.iloc[:, keep], b.marks[:, keep]
        b.frames = {k: v.iloc[:, keep] for k, v in b.frames.items() if k not in MONTHLY}
        shape = (len(ix), len(b.codes))
        for field in MONTHLY:
            values = x[field].T
            if values.shape != shape or np.isinf(values).any():
                raise ValueError("Invalid Shanghai valuation")
            b.frames[field] = pd.DataFrame(values, index=dates[ix], columns=b.codes).reindex(b.dates)
        op = x["second_open"]
        if op.shape != shape or np.isinf(op).any() or (op <= 0).any():
            raise ValueError("Invalid Shanghai supplemental openings")
        px = {day: (v, None) for day, v in zip(dates[ix+2], op, strict=True)}
        b, _, px = sh_status.correct(data, b, [], px)
        # 仅应用截至各自终点的状态差值，列顺序与绑定的 market.npz 相同。
        i = dates.get_loc(pd.Timestamp(sh_recent.FIRST))
        delta = sh_recent.read(data)[keep, :len(dates)-i].T
        st = b.frames["is_st"].copy()
        st.iloc[i:] = st.iloc[i:].to_numpy()+delta
        b.frames["is_st"] = st
        b.manifest.append(describe(data/"sh_recent.npz"))
    else:
        daily = dict(x, **orig, dates=calendar, opening=np.full_like(x["adv20"], np.nan))
        b, adv, _ = from_arrays(daily, calendar, benchmark, source, chinext=market == "chinext",
                                start=FIRST, signal_indices=ix)
        px = growth_auctions(daily, dates, start=FIRST, signal_indices=ix)
    ss = research.build_signals(b, cfg, adv20=adv, signal_indices=ix)
    if ([s.index for s in ss] != ix.tolist() or any(not s.eligible.any() for s in ss)
            or set(px) != set(dates[ix+2])):
        raise ValueError("Missing alternate universe or opening")
    return b, ss, px


def add_profiles(bars, data, market, x, *, variant="fourth"):
    b, ss, _ = _build(data, market, x, variant=variant)
    with closing(readonly(bars)) as conn:
        traded, turn = ownership.raw(conn, b)
    rows = ownership.records(b, ss, [], traded, turn)
    x["profiles"] = np.asarray([row[1:] for row in rows])


def pack(bars, financial, raw, pe, data, destination, *, variant="fourth"):
    result = {}
    for market in SOURCES:
        x = extract(bars, financial, raw, pe, data, market, variant=variant)
        add_profiles(bars, data, market, x, variant=variant)
        result.update({market+"_"+k: v for k, v in x.items()})
    if variant in ("sixth", "jitter"):
        import resilience_inputs as ri
        import unified

        # 原板块函数先各自构造当天合格池，合并后才能计算跨市场秩。
        panels = []
        for market in SOURCES:
            prefix = market+"_"
            x = {k[len(prefix):]: v for k, v in result.items() if k.startswith(prefix)}
            b, ss, px = _build(data, market, x, variant=variant)
            fs, _ = ps.signals(b, ss, x["pressure"])
            panels.append((b, ss, [], fs, px))
        panel, _ = unified.merge(panels)
        b = panel[0]
        raw = ri.extract(bars, b.dates, b.codes)
        z = ri.signals(raw, b.dates, b.codes, panel)
        result.update({variant+"_days": z["days"], variant+"_codes": z["codes"],
                       variant+"_flow": z["values"][:, [0, 2, 3]]})
        if variant == "jitter":
            import cost_basis
            result["jitter_values"] = cost_basis.signals(raw, b.dates, b.codes, panel)["values"]
    np.savez_compressed(destination, **result)


def inputs(data, market, path=None, *, variant="fourth"):
    if variant not in CALENDARS:
        raise ValueError("Unknown session calendar")
    path = data/(variant+".npz") if path is None else path
    prefix = market+"_"
    with np.load(path, allow_pickle=False) as src:
        x = {k[len(prefix):]: src[k] for k in src.files if k.startswith(prefix)}
    b, ss, px = _build(data, market, x, variant=variant)
    if np.isinf(x["pressure"]).any():
        raise ValueError("Infinite pressure feature")
    b.manifest.append(describe(path))
    fs, rows = ps.signals(b, ss, x["pressure"])
    q = breadth.augment(b, ss, rows).set_index("signal_date")
    if not q.index.equals(b.dates[[s.index for s in ss]]):
        raise ValueError("Inconsistent alternate session index")
    return [(b, ss, [], fs, px)], q


def profiles(data, market, q, path=None):
    with np.load(data/FILE if path is None else path, allow_pickle=False) as src:
        days = src[market+"_days"]
        x = src[market+"_profiles"]
    if (not np.array_equal(days, q.index.to_numpy()) or not q.index.is_unique
            or x.shape != (len(q), len(ownership.FIELDS)) or not np.isfinite(x).all()
            or (x < 0).any() or (x > 1).any()):
        raise ValueError("Unaligned alternate turnover profile")
    return pd.DataFrame(x, index=q.index, columns=ownership.FIELDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "raw", "pe", "data"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--variant", choices=CALENDARS, default="fourth")
    args = parser.parse_args()
    name = args.variant+".npz"
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/name
        pack(args.bars, args.financial, args.raw, args.pe, args.data, path, variant=args.variant)
        path.replace(args.data/name)
