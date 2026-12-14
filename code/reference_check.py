"""检验旧分时输入覆盖的缺口。python code/reference_check.py CACHE

以旧版本下单前查询过的所有股票日期为固定范围。对原始日线没有盘前参考价的记录，
核对另一版本当时的前收价和风险标志，再独立读取交易状态与成交量，仅作事后核实。
原始文件、版本和开关见 minute_inputs、market_snapshot。按证券日计数，多次查询只计一次。
没有参考价不代表休市，不能因当日有成交就预设委托可以执行。
加 --replay 对 32 组两日委托分别使用原参考价、修复后的参考价。其余输入与 minute_study
相同，重走所有交易。结果中包含持仓、可用现金和后续费用的连带变化。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

import bar_average
from breadth_study import save
import market_snapshot as archive
import minute_inputs
import order_window
import snapshot_forward


def missing(tape):
    absent = np.flatnonzero(tape.previous == 0)
    row, col = np.divmod(tape.index[absent], len(tape.codes))
    if not len(absent) or not (tape.dates[row] <= snapshot_forward.END).all():
        raise ValueError("Missing quotes outside the historical snapshot")
    return pd.DataFrame(dict(date=tape.dates[row], name=tape.codes[col],
                             intraday=tape.bars[absent, :, 2].sum(1, dtype=np.int64)))


def audit(records, prev, st, active, size):
    before = np.zeros(len(records), np.int32)
    price, risk = minute_inputs.restore(before, before > 0, prev, st)
    if records.duplicated(["date", "name"]).any() or not price.shape == active.shape == size.shape:
        raise ValueError("Duplicate or unaligned reference data")
    return records.assign(reference=price, available=price > 0, flagged=risk,
                          trading=(active == 1) & (size > 0.))


def scenarios(data, cache, fetch):
    """同一天的前收参考价和风险标记是这里唯一改变的输入。"""
    from dataclasses import replace
    import bar_inputs
    import window_study
    original = minute_inputs.load(data, cache, fetch)
    dates, names, codes = minute_inputs.universe(data, cache, fetch)
    positions = dates.get_indexer(original.tape.dates)
    if (positions < 0).any() or not np.array_equal(names, original.tape.codes):
        raise ValueError("Incompatible replay dates")
    previous, status = bar_inputs.reference(cache, dates, codes, fetch)
    old = replace(original.tape, previous=previous[positions].ravel(), st=status[positions].ravel())
    earlier = bar_average.Pricing(old, original.values)
    rows = []
    for book, plan, job in window_study.histories(data):
        for method, level in order_window.SCENARIOS:
            for ref, m in (("old", earlier), ("direct", original)):
                prices = m if method == "average" else None
                _, overview, _, _ = order_window.trial(book, plan, job, m.tape, level, "guarded", prices)
                rows.append(dict(**overview, window=method, reference=ref))
    return pd.DataFrame(rows)


def run(data, cache, output, *, fetch=False, replay=False):
    tape = bar_average.read(data, extra=order_window.SUPPLEMENT).tape
    records = missing(tape)
    names = np.unique(records.name)
    path = minute_inputs.daily_archive(cache, fetch)
    with tarfile.open(path, mode="r:") as raw:
        days = archive.trading_days(raw, records.date.min())
        days = days[days <= records.date.max()]
        if not records.date.isin(days).all():
            raise ValueError("Incomplete original trade calendar")
        extra = archive.bars(raw, days, names, fields=("preclose", "isST", "tradestatus", "volume"))
    i, j = days.get_indexer(records.date), pd.Index(names).get_indexer(records.name)
    detail = audit(records, *extra[:, i, j])
    annual = detail.groupby(detail.date.dt.year).agg(missing=("date", "size"), stocks=("name", "nunique"),
        restored=("available", "sum"), flagged=("flagged", "sum"), traded=("trading", "sum"))
    daily_rows = tape.index//len(tape.codes)
    annual["queried"] = pd.Series(tape.dates[daily_rows].year).value_counts().reindex(annual.index)
    results = dict(detail=detail, coverage=annual.rename_axis("year").reset_index())
    if replay:
        results["replay"] = scenarios(data, cache, fetch)
    save(results, output)
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_reference_check")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, fetch=args.fetch, replay=args.replay)
