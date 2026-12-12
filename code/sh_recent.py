"""沪市日线的第二种风险警示口径。保留原课程成交开关，先复用 2015–2020 年校正。

2021–2025 年限原有状态非空的股票日，改用 Baostock 当天明确的 isST 值。
该来源也可能有修订。四个有成交量但源库 tradestatus 为零的观测保留课程成交标志。
使用前先核对标的、日期、日线哈希及差异值，重算选股资格和截面标准分。
python code/sh_recent.py bars.sqlite data
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import research as r
import sh_status
from continuation import readonly
from market_data import dated_rows, describe, sha256

FIRST, LAST = "2021-01-04", "2025-12-31"
DISPUTED = {("688065.SH", "2023-06-15"), ("600647.SH", "2024-06-13"),
            ("600766.SH", "2024-06-13"), ("603133.SH", "2024-06-13")}
DELTA_SHA = "4794b9c51cce18b9c2a93147233381bd9bdc8011b863a6b1b059db125af733cb"


def baseline(data):
    with np.load(data/"market.npz", allow_pickle=False) as src:
        days = src["dates"]
        keep = (days >= np.datetime64(FIRST)) & (days <= np.datetime64(LAST))
        return days[keep], src["codes"], src["is_st"][:, keep], src["vol"][:, keep]


def validate(delta):
    if (delta.shape != (2392, 1212) or delta.dtype != np.int8
            or hashlib.sha256(delta.tobytes()).hexdigest() != DELTA_SHA):
        raise ValueError("Historical Shanghai daily ST differences changed")


def extract(bars, data):
    days, codes, old, volume = baseline(data)
    lookup = {str(day): i for i, day in enumerate(days)}
    vendor = np.full_like(old, -1)
    traded = np.zeros_like(volume)
    query = ("SELECT date,isST,tradestatus,volume FROM daily_bars WHERE code=? AND adjustflag='3' "
             "AND date BETWEEN ? AND ? ORDER BY date")
    with closing(readonly(bars)) as db:
        for j, code in enumerate(codes):
            rows = dated_rows(db, query, "sh."+code[:6], FIRST, LAST)
            ix = [lookup[d] for d, *_ in rows]
            if len(set(ix)) != len(rows) or any(st not in (0, 1) for _, st, *_ in rows):
                raise ValueError("Missing or duplicate Shanghai stock status")
            vendor[j, ix] = [st for _, st, *_ in rows]
            traded[j, ix] = [t == 1 and (v or 0) > 0 for _, _, t, v in rows]
    disputed = {(str(codes[j]), str(days[i])) for j, i in np.argwhere(volume != traded)}
    if (disputed != DISPUTED or (traded & ~volume).any() or (volume & (old < 0)).any()
            or ((old >= 0) & (vendor < 0)).any()):
        raise ValueError("Daily trading flags or status coverage changed")
    delta = np.where(old >= 0, vendor-old, 0).astype(np.int8)
    validate(delta)
    return delta


def read(data):
    with np.load(data/"sh_recent.npz", allow_pickle=False) as src:
        if src["market_sha256"].item() != sha256(data/"market.npz"):
            raise ValueError("Incompatible Shanghai course data")
        delta = src["delta"]
    validate(delta)
    return delta


def correct(data, b, ss, px):
    """从未修订输入出发。选股和两次成交读取同一份当日状态，旧对照使用独立对象。"""
    b, ss, px = sh_status.correct(data, b, ss, px)
    if b.dates[-1] < pd.Timestamp(FIRST):
        return b, ss, px
    days, codes, base, _ = baseline(data)
    ix = b.dates.get_indexer(pd.DatetimeIndex(days))
    if not np.array_equal(codes, b.codes) or (ix < 0).any():
        raise ValueError("Misaligned Shanghai calendar or codes")
    st = b.frames["is_st"].copy()
    before = st.iloc[ix].to_numpy()
    if not np.array_equal(before, np.where(base.T < 0, np.nan, base.T), equal_nan=True):
        raise ValueError("Expected unmodified 2021–2025 Shanghai status")
    st.iloc[ix] = before+read(data).T
    b = replace(b, frames=dict(b.frames, is_st=st), manifest=b.manifest+[describe(data/"sh_recent.npz")])
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=str(b.dates[ss[0].execute_index].date()),
               backtest_end=str(b.dates[-1].date()))
    indices = np.array([s.index for s in ss])
    fresh = r.build_signals(b, cfg, signal_indices=indices)
    if [s.index for s in fresh] != indices.tolist() or any(not s.eligible.any() for s in fresh):
        raise ValueError("Missing or empty Shanghai signals after ST change")
    return b, fresh, px


def audit(data):
    """分别列示原表覆盖的全部股票日和其中有量股票日。新增与撤销只代表两个来源的差异。"""
    days, _, old, vol = baseline(data)
    delta = read(data)
    records = []
    years = pd.DatetimeIndex(days).year
    for year in np.unique(years):
        for scope, mask in (("covered", old >= 0), ("traded", vol)):
            active = mask & (years == year)[None, :]
            diff = active & (delta != 0)
            records.append(dict(year=year, scope=scope, observations=int(active.sum()),
                                changed_securities=int(diff.any(axis=1).sum()), changed=int(diff.sum()),
                                added=int((active & (delta == 1)).sum()), removed=int((active & (delta == -1)).sum()),
                                old_st=int(old[active].sum()), revised_st=int((old+delta)[active].sum())))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/"sh_recent.npz"
        np.savez_compressed(path, delta=extract(args.bars, args.data),
                            market_sha256=np.array(sha256(args.data/"market.npz")))
        path.replace(args.data/path.name)
    print(audit(args.data).to_string(index=False))
