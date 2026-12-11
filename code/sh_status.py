"""校正课程沪市日线在 2015 至 2020 年缺失的风险警示标志。

原表这六年没有一个正标记。只使用日线库当日明确标记的状态，保留停牌限制，
不修改源宽表和原命令。2015 年前生效的代码变更由 dated_rows 按生效日处理。
python code/sh_status.py bars.sqlite data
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
from continuation import readonly
from market_data import dated_rows, describe, sha256

FIRST, LAST = "2015-01-05", "2020-12-31"
MASK_SHA256 = "a53a40f66d9c2463c90c648b8239956a39b7161be118783090420416c5eb1bc1"


def extract(bars, data):
    path = data/"market.npz"
    with np.load(path, allow_pickle=False) as source:
        days = source["dates"]
        days = days[days <= np.datetime64(LAST)]
        codes = source["codes"]
        old = source["is_st"][:, :len(days)]
        vol = source["vol"][:, :len(days)]
    lookup = {str(d): i for i, d in enumerate(days)}
    status = np.full(old.shape, -1, dtype=np.int8)
    traded = np.zeros(old.shape, dtype=bool)
    sql = ("SELECT date,isST,tradestatus,volume FROM daily_bars WHERE code=? AND adjustflag='3' "
           "AND date BETWEEN ? AND ? ORDER BY date")
    with closing(readonly(bars)) as db:
        for j, code in enumerate(codes):
            rows = dated_rows(db, sql, "sh."+code[:6], FIRST, LAST)
            if rows:
                ids = [lookup[d] for d, *_ in rows]
                if len(set(ids)) != len(ids) or any(st not in (0, 1) for _, st, *_ in rows):
                    raise ValueError("Missing or duplicate daily status")
                status[j, ids] = [st for _, st, *_ in rows]
                traded[j, ids] = [t == 1 and (v or 0) > 0 for _, _, t, v in rows]
    if (len(days) != 1462 or str(days[0]) != FIRST or str(days[-1]) != LAST
            or not np.array_equal(vol, traded) or not np.isin(old, (-1, 0)).all()
            or ((old == 0) & (status < 0)).any() or (vol & (old < 0)).any()):
        raise ValueError("Daily calendar, quote coverage or trading status changed")
    # 可交易行的成交标志与源库完全一致。原表未覆盖且不能成交的单元不补写。
    return (status == 1) & (old == 0)


def validate(mask):
    if (mask.dtype != bool or mask.shape != (2392, 1462)
            or hashlib.sha256(mask.tobytes()).hexdigest() != MASK_SHA256):
        raise ValueError("Unexpected historical ST mask")


def pack(bars, data, destination):
    mask = extract(bars, data)
    validate(mask)
    np.savez_compressed(destination, mask=mask, market_sha256=np.array(sha256(data/"market.npz")))


def correct(data, b, ss, px):
    """只适用于课程沪市输入的完整日历或截至 2017 年底的前缀，返回独立信号及行情对象。"""
    path = data/"sh_status.npz"
    with np.load(path, allow_pickle=False) as src:
        mask = src["mask"]
        if src["market_sha256"].item() != sha256(data/"market.npz"):
            raise ValueError("ST correction bound to a different course file")
    validate(mask)
    with np.load(data/"market.npz", allow_pickle=False) as src:
        dates = src["dates"]
        codes = src["codes"]
        keep = src["ipo"] <= b.dates[-1].to_datetime64()
    if (not np.array_equal(b.dates.to_numpy("datetime64[D]"), dates[:len(b.dates)])
            or not np.array_equal(codes[keep], b.codes) or not b.frames["is_st"].index.equals(b.dates)
            or not b.frames["is_st"].columns.equals(pd.Index(b.codes))
            or any(flags is not None for _, flags in px.values())):
        raise ValueError("Misaligned Shanghai status or auction input")
    n = min(len(b.dates), mask.shape[1])
    active = mask[keep, :n].T
    st = b.frames["is_st"].copy()
    before = st.iloc[:n].to_numpy()
    if (before[active] != 0).any():
        raise ValueError("Cannot overwrite an existing ST flag or missing observation")
    st.iloc[:n] = np.where(active, 1, before)
    # 两次成交均从同一份状态取限幅。信号只剔除当日已知的风险警示股，再重算横截面。
    signals = []
    for s in ss:
        if s.date != b.dates[s.index]:
            raise ValueError("Misaligned Shanghai signal")
        if s.index < n and (active[s.index] & s.eligible).any():
            eligible = s.eligible & ~active[s.index]
            s = replace(s, eligible=eligible, z=r.preprocess(s.raw, eligible, r.DEFAULT_CONFIG))
        signals.append(s)
    return replace(b, frames=dict(b.frames, is_st=st), manifest=b.manifest+[describe(path)]), signals, px


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/"sh_status.npz"
        pack(args.bars, args.data, path)
        path.replace(args.data/path.name)
