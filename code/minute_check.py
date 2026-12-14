"""事后核查分钟与逐笔数据，绝不按全日总量调整早盘委托。

python code/minute_check.py CACHE 可复核沪深研究池按日股数，也核对旧五分钟精简包中
同一批证券日，分母为日线有成交的一侧，包括分钟数据缺失记录。早期分钟源的股数
可能按百股取整。within_lot 表示差不超过 100 股且两边都有正成交量。另按 688 等
以 68 起始的代码和其他代码报告，保留原始单位，不按日线补全或校正分钟价量。
加 --ticks 复核最近十五个可能下单日的逐笔连续成交和五分钟分段，报告股数与高低价
完全一致的段数。两侧均不含开收盘集合竞价、盘后成交，分时边界见 minute_inputs、
tick_session。加 --depth 单独核对后续全部 49 天，逐笔总量、两次集合竞价、连续交易与
日线核对，逐笔重算所有离线退出额度。此模式需先按 depth_study 重建退出额度或使用精简包。
本版两种来源有 26 个证券日总量不同，25 个逐笔总量较低，另一个仅有开盘竞价。
输出 differences.csv 单列并警告，核实过的差异明细用散列锁定。新增差异、连续成交量
超过日线或时段无法勾稽会中断核验。下载缺失的原始版本时加 --fetch。各月散列和原站路径见 minute_inputs。
原快照范围内另用 market_snapshot 的日线补足已退出证券。两边都有数值时要求恰好相等。
这些数据不送入下单或盘中成交函数。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
from breadth_study import save
import call_sizes
import extension_inputs
import minute_inputs
import order_window
import standing_ticks
import tick_session


def daily_volumes(cache, days, codes, fetch):
    fields = ["stock_code", "date", "volume"]
    limits = [("date", ">=", days[0]), ("date", "<=", days[-1])]
    source = extension_inputs.read_sources(cache, "daily", fetch, limits, fields)
    selected = source[source.stock_code.isin(codes)]
    if (selected.duplicated(fields[:2]).any() or not selected.date.isin(days).all()
            or np.isinf(selected.volume).any() or (selected.volume < 0).any()):
        raise ValueError("Invalid daily labels")
    x = selected.pivot(index="date", columns="stock_code", values="volume").reindex(index=days, columns=codes)
    volumes = x.fillna(0.).to_numpy(float)
    if (volumes % 1 != 0).any():
        raise ValueError("Nonintegral daily volumes")
    return volumes.astype(np.int64)


def supplement(cache, dates, names, recent, fetch=False):
    import tarfile
    import market_snapshot as archive
    prior = dates <= minute_inputs.snapshot_forward.END
    with tarfile.open(minute_inputs.daily_archive(cache, fetch), mode="r:") as raw:
        full, = archive.bars(raw, dates[prior], names, fields=("volume",))
    if (np.isinf(full).any() or (full < 0).any() or (full[np.isfinite(full)] % 1 != 0).any()
            or (np.isfinite(full) & (recent[prior] > 0) & (full != recent[prior])).any()):
        raise ValueError("Conflicting historical daily volumes")
    restored = recent.copy()
    restored[prior] = np.where(np.isfinite(full), full, restored[prior]).astype(np.int64)
    by_year = pd.DataFrame(dict(year=dates.year, original=(recent > 0).sum(1), combined=(restored > 0).sum(1),
                                filled=((restored > 0) & (recent == 0)).sum(1)))
    return restored, by_year.groupby("year", as_index=False).sum()


def quality(reference, observed):
    if (reference.ndim != 1 or reference.shape != observed.shape or not np.isfinite([reference, observed]).all()
            or (reference < 0).any() or (observed < 0).any()):
        raise ValueError("Inconsistent day totals")
    live = reference > 0
    a, b = reference[live].astype(float), observed[live].astype(float)
    ratio = b/a
    return dict(active=int(live.sum()), missing=int((b == 0).sum()), extra=int(((observed > 0) & ~live).sum()),
                exact=int((a == b).sum()), within_lot=int(((np.abs(a-b) <= 100.) & (b > 0.)).sum()),
                over_101=int((ratio > 1.01).sum()), under_99=int((ratio < .99).sum()),
                times_100=int((b == 100.*a).sum()), max_ratio=float(ratio.max()) if len(ratio) else np.nan)


def continuous(reference, observed):
    if (reference.shape != observed.shape or reference.ndim != 3 or reference.shape[1:] != (48, 3)
            or reference.dtype != np.uint32 or observed.dtype != np.uint32):
        raise ValueError("Unaligned intraday inputs")
    real = reference[:, :, 2].astype(np.int64)
    raw = observed[:, :, 2].astype(np.int64)
    active = real > 0
    return dict(tick_total=int(real.sum()), minute_total=int(raw.sum()), bars=int(active.sum()),
                volume_equal=int((active & (real == raw)).sum()), extra=int(((raw > 0) & ~active).sum()),
                equal=int((active & (reference == observed).all(2)).sum()),
                abs_error=int(np.abs(raw-real).sum()))


def old_tape(data, days, names):
    sparse = bar_average.read(data, extra=order_window.SUPPLEMENT).tape
    loc = bar_inputs.locations(sparse, days, names)
    volume = np.full(len(days)*len(names), -1, np.int64)
    volume[loc] = sparse.bars[:, :, 2].sum(axis=1, dtype=np.int64)
    return volume.reshape(len(days), len(names))


def audit(dates, names, daily, prior, months, ticks=None):
    star = np.char.startswith(names, "68")
    rows, matched, checks = [], [], []
    if (not daily.shape == prior.shape == (len(dates), len(names)) or dates.has_duplicates
            or not dates.is_monotonic_increasing or not star.any() or star.all()):
        raise ValueError("Unaligned audit dates or markets")
    labels = dates.strftime("%Y%m")
    for month in labels.unique():
        ix = np.flatnonzero(labels == month)
        quotes, totals = months(month, dates[ix])
        if totals.shape != (len(names)*len(ix),) or quotes.shape != (len(totals), 48, 3):
            raise ValueError("Unaligned monthly inputs")
        ref = daily[ix].ravel()
        old = prior[ix].ravel()
        subset = old >= 0
        for label, values in (("minute", totals), ("five", old)):
            matched.append(dict(month=month, source=label, keys=int(subset.sum()), **quality(ref[subset], values[subset])))
        for label, subset in (("68", star), ("other", ~star)):
            use = np.tile(subset, len(ix))
            rows.append(dict(month=month, board=label, **quality(ref[use], totals[use])))
        if ticks is not None:
            for j, date in enumerate(dates[ix]):
                if date not in standing_ticks.DATES:
                    continue
                intraday = ticks(date)
                selection = quotes[j*len(names):(j+1)*len(names)]
                for label, use in (("68", star), ("other", ~star)):
                    checks.append(dict(date=date, board=label, **continuous(intraday[use], selection[use])))
        print(month, "checked", len(ref), flush=True)
    tables = dict(all_days=pd.DataFrame(rows), comparable=pd.DataFrame(matched))
    if ticks is not None:
        if len(checks) != 2*len(standing_ticks.DATES):
            raise ValueError("Missing tick days")
        tables["continuous"] = pd.DataFrame(checks)
    return tables


def counts_report(reference, quotes, counts):
    n = len(reference)
    if (reference.shape != (n,) or counts.shape != (n, 4) or quotes.shape != (n, 48, 3)
            or counts.dtype != np.int64 or quotes.dtype != np.uint32 or reference.dtype != np.int64
            or (reference < 0).any() or (counts < 0).any()):
        raise ValueError("Invalid realized volume records")
    regular, opening, closing, outside = counts.T
    continuous = quotes[:, :, 2].sum(axis=1, dtype=np.int64)
    different = regular != reference
    error = continuous+opening+closing != regular
    return dict(active=int((reference > 0).sum()), mismatched=int(different.sum()), unclassified=int(error.sum()),
                continuous=int(continuous.sum()), opening=int(opening.sum()), closing=int(closing.sum()),
                outside=int(outside.sum()), day_total=int(reference.sum()))


# 仅标识这一版原始档案的差异明细，不作为交易信号或价格校正依据。
DIFFERENCE_SHA256 = "718dc9c1372b40b06c75819b865129bc9256288123582bbc7ec4ebc03388f372"
FIELDS = ("date", "name", "daily", "regular", "opening", "closing", "outside")


def differences(day, names, reference, counts, wanted):
    used = set(wanted)
    return [(str(day.date()), str(names[j]), int(reference[j]), *map(int, counts[j]), j in used)
            for j in np.flatnonzero(counts[:, 0] != reference)]


def reconcile(records, missing):
    if missing:
        raise ArithmeticError("Unclassified tick volume")
    if not records:
        return
    rows = sorted(r[:-1] for r in records)
    raw = "".join(",".join(map(str, row))+"\n" for row in rows).encode("ascii")
    if any(r[3]-r[4]-r[5] > r[2] for r in rows):
        raise ArithmeticError("Continuous trading volume exceeds daily reference")
    if hashlib.sha256(raw).hexdigest() != DIFFERENCE_SHA256:
        raise ArithmeticError("Unreviewed tick volume differences")
    warnings.warn(f"Daily and tick volumes differ for {len(rows)} stock-days, see differences.csv",
                  RuntimeWarning, stacklevel=2)


def check_depth(data, cache, output, *, fetch=False):
    import depth_inputs
    dates, names, codes = minute_inputs.universe(data, cache, fetch)
    days = dates[dates > minute_inputs.snapshot_forward.END]
    parts = depth_inputs.sources(data, days)
    recent = daily_volumes(cache, days, codes, fetch)
    # 前收参考价仍需要前面的历史日，不能仅用截取的最后一段。
    prev, st = bar_inputs.reference(cache, dates, codes, fetch)
    pack = depth_inputs.read(data)
    if pack.index is None or not dates.equals(pack.days):
        raise ValueError("Expected the sparse capacity pack")
    ix, jx = np.divmod(pack.index, len(pack.names))
    cols = pd.Index(names).get_indexer(pack.names)
    if (cols < 0).any():
        raise ValueError("Missing security")
    records, conflicts = [], []
    for k, (day, row) in enumerate(zip(days, dates.get_indexer(days), strict=True)):
        counts = np.zeros((len(names), 4), np.int64)
        q, _ = tick_session.aggregate(codes, depth_inputs.files(cache, day, parts, fetch), counts=counts)
        detail = counts_report(recent[k], q, counts)
        total = depth_inputs.batches(prev[row], st[row], q, names, days[k:k+1])
        use = ix == row
        wanted = cols[jx[use]]
        conflicts.extend(differences(day, names, recent[k], counts, wanted))
        np.testing.assert_array_equal(prev[row, wanted], pack.previous[use])
        np.testing.assert_array_equal(total[wanted], pack.lots[use])
        records.append(dict(date=day, new=day not in standing_ticks.DATES, packed=int(use.sum()), **detail))
        print(day.date(), detail["mismatched"], detail["unclassified"], flush=True)
    table = pd.DataFrame(records)
    tables = dict(sessions=table)
    if conflicts:
        tables["differences"] = pd.DataFrame(conflicts, columns=(*FIELDS, "packed"))
    save(tables, output)
    reconcile(conflicts, table.unclassified.sum())
    return table


def run(data, cache, output, *, fetch=False, ticks=False):
    days, names, codes = minute_inputs.universe(data, cache, fetch)
    daily, coverage = supplement(cache, days, names, daily_volumes(cache, days, codes, fetch), fetch)
    prior = old_tape(data, days, names)

    def months(tag, dates):
        bars, _, raw = minute_inputs.month(cache, tag, dates, codes, fetch)
        return bars, raw

    def tick(date):
        return tick_session.aggregate(codes, call_sizes.files(cache, fetch, date))[0]

    tables = audit(days, names, daily, prior, months, tick if ticks else None)
    tables["coverage"] = coverage
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ticks", action="store_true")
    mode.add_argument("--depth", action="store_true")
    args = parser.parse_args()
    if args.depth:
        check_depth(args.data, args.cache, args.output or root/"results_depth_check", fetch=args.fetch)
    else:
        run(args.data, args.cache, args.output or root/"results_minute_check", fetch=args.fetch, ticks=args.ticks)
