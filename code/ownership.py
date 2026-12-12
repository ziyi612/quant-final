"""由日换手率估算不同持有期的浮盈占比，用于调整股票仓位。

只估算成交成本分布，无法识别账户、机构或真实持仓。参考 Grinblatt 与 Han 的成本估计思路
https://www.nber.org/papers/w8734 。这里按每天的换手率估算旧持仓未被替换的概率，
比较新旧两组的成本与现价，和21 个交易日前的旧持仓盈利比例。持有期按交易日计。
python code/ownership.py bars.sqlite data
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from continuation import readonly
from market_data import dated_rows

FIELDS = ("recent", "old", "prior_old")


def estimate(marks, turnover, traded):
    """输入含信号日的 253 天。turnover 以百分数计，不能使用仅有调仓日的成交标志。"""
    if (marks.ndim != 2 or marks.shape != turnover.shape or marks.shape != traded.shape
            or len(marks) != 253 or traded.dtype != bool or (marks <= 0).any()
            or not np.isfinite(marks).all() or np.any(traded & (turnover < 0))):
        raise ValueError("Invalid price history, turnover or trading state")
    active = (turnover >= 0) & np.isfinite(turnover) & traded
    intensity = np.where(active, turnover*.01, 0.).astype(float)
    # 当天同一股可能多次转手。t 日买入且后续不再转手的权重为两个存续概率之差。
    survive = np.exp(-np.cumsum(intensity[::-1], axis=0))[::-1]
    weights = np.diff(np.vstack((survive, np.ones_like(survive[:1]))), axis=0)
    usable = (weights.sum(0) > .5) & (active.sum(0) >= 126)
    if not usable.any():
        raise ValueError("No usable daily turnover history")

    def winners(w, profit):
        mass = w.sum(0)
        use = usable & (mass > .01)
        if not use.any():
            return .5
        share = (w*(.5+.5*np.sign(profit))).sum(0)/np.maximum(mass, 1e-8)
        return float(share[use].mean())

    relative = marks[-1]-marks
    recent = winners(weights[-5:], relative[-5:])
    old = winners(weights[:-21], relative[:-21])
    before = winners(weights[:-21], marks[-22]-marks[:-21])
    return recent, old, before


def budgets(q, profiles, start):
    """每账户冷启动。过去六次观察的减仓幅度之和仅限制回补幅度，不是真实资金。"""
    if not profiles.index.equals(q.index) or list(profiles) != list(FIELDS):
        raise ValueError("Unaligned ownership measurements")
    if (not q.index.is_monotonic_increasing or not q.index.is_unique
            or not profiles.ge(0).all().all() or not profiles.le(1).all().all()
            or not q.ordered.between(.25, 1).all() or start not in q.index):
        raise ValueError("Invalid budget inputs")
    x = profiles.loc[start:]
    base = q.ordered.loc[start:]
    weak = (1-2*x.recent).clip(lower=0)
    loss = (x.prior_old-x.old).clip(lower=0)
    protected = (base-.75*loss*weak).clip(lower=.25)
    request = (base+.75*(2*x.recent-1).clip(lower=0)*(1-2*x.old).clip(lower=0)).clip(upper=1)
    cut = base-protected
    limit = cut.shift().rolling(6, min_periods=1).sum().fillna(0.)
    restore = np.minimum(request-base, limit)
    return pd.DataFrame(dict(neighbors=base, defensive=protected, recovery=request, unbounded=request-cut,
                             ownership=base+restore-cut, cut=cut, limit=limit, restored=restore))


def sources(data, group):
    import intramonth
    import neighbors
    import inventory
    if group == "archive":
        return neighbors.archived(data)
    if group.endswith("_tenth"):
        base, _, q, *_ = next(inventory.outside(data, group.split("_")[0]))
        return base, q
    return intramonth.setup(data, group)


def raw(db, b):
    first, last = str(b.dates[0].date()), str(b.dates[-1].date())
    if last >= "2026":
        raise ValueError("Unexpected future data")
    positions = {str(t.date()): i for i, t in enumerate(b.dates)}
    traded = np.zeros_like(b.marks, dtype=bool)
    turns = np.full_like(b.marks, np.nan, dtype=np.float32)
    query = ("SELECT date,tradestatus,volume,turn FROM daily_bars WHERE code=? AND adjustflag='3' "
             "AND date BETWEEN ? AND ? ORDER BY date")
    for j, c in enumerate(b.codes):
        lines = dated_rows(db, query, c[-2:].lower()+"."+c[:6], first, last)
        ix = [positions[row[0]] for row in lines]
        if len(set(ix)) != len(ix):
            raise ValueError("Duplicate daily turnover")
        traded[ix, j] = [status == 1 and (vol or 0) > 0 for _, status, vol, _ in lines]
        turns[ix, j] = [v for _, _, _, v in lines]
    return traded, turns


def records(b, main, mid, traded, turns):
    if turns.shape != b.marks.shape or turns.shape != traded.shape:
        raise ValueError("Unexpected stock panel")
    for s in (*main, *mid):
        if s.index < 252 or b.dates[s.index] != s.date or s.date >= pd.Timestamp("2026-01-01"):
            raise ValueError("Mismatched turnover horizon")
        span = slice(s.index-252, s.index+1)
        ids = np.flatnonzero(s.eligible)
        yield (s.date, *estimate(b.marks[span, ids], turns[span, ids], traded[span, ids]))


GROUPS = ("sh", "sz", "chinext", "archive", "sh_tenth", "sz_tenth")


def pack(source, data, destination):
    arrays = {}
    with closing(readonly(source)) as db:
        for name in GROUPS:
            panels, q = sources(data, name)
            rows = []
            for b, main, mid, *_ in panels:
                rows.extend(records(b, main, mid, *raw(db, b)))
            table = pd.DataFrame(rows, columns=["date", *FIELDS]).set_index("date").sort_index()
            if not table.index.equals(q.index):
                raise ValueError("Incomplete observations")
            arrays[name] = table.to_numpy()
            arrays[name+"_dates"] = q.index.to_numpy("datetime64[D]")
            print(name, len(rows), flush=True)
    np.savez_compressed(destination, **arrays)


def read(data, group, q):
    with np.load(data/"ownership.npz", allow_pickle=False) as f:
        keys = {g+suffix for g in GROUPS for suffix in ("", "_dates")}
        if group not in GROUPS or set(f.files) != keys:
            raise ValueError("Invalid ownership archive")
        values, days = f[group], f[group+"_dates"]
    if (days.dtype != "datetime64[D]" or not pd.DatetimeIndex(days).equals(q.index)
            or values.shape != (len(days), len(FIELDS)) or q.index.max() >= pd.Timestamp("2026-01-01")
            or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1):
        raise ValueError("Invalid cohort statistics")
    return pd.DataFrame(values, index=q.index, columns=FIELDS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        path = Path(directory)/"ownership.npz"
        pack(args.source, args.data, path)
        path.replace(args.data/path.name)
