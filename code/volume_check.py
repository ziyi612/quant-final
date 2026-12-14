"""从原始日线核对证券日成交量。输出只用于数据核查，绝不参与当日发单或成交。

python code/volume_check.py CACHE 读取打包的五分钟行情与 extension_inputs 的日线原档。
按年份及独立行情文件报告差异。每个文件只含相应实验另需的证券日，一行未必真的成交。
ratio 定义为五分钟股数之和除以日线股数，双方均有成交的记录才比较。
有出入时不能靠全日比例倒推早盘可成交量。

加 --ticks 另核查 standing_ticks 的十五个交易日，股票范围取 new_sessions 的全部代码。
从逐笔总量扣除盘后交易，另核对连续竞价股数与打包的可复算部分。此项使用全部逐笔原档，
需数十 GB 空间。需要从公共行情源下载缺少的原档时显式指定 --fetch。来源和版本同
extension_inputs.py 与 call_sizes.py。以上数据校验不能确定可获得的成交比例。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
from breadth_study import save
import call_sizes as calls
import extension_inputs as source
import order_window
import paced
import snapshot_forward
import standing_ticks


KEY = ["date", "stock_code"]


def totals(tape):
    i, j = np.divmod(tape.index, len(tape.codes))
    symbols = pd.Index([c[:6] for c in tape.codes])
    if not symbols.is_unique:
        raise ValueError("Ambiguous symbol")
    return pd.DataFrame(dict(date=tape.dates[i], stock_code=symbols[j],
                             shares=tape.bars[:, :, 2].sum(1, dtype=np.int64)))


def report(volumes):
    positive = volumes.volume.gt(0.)
    traded = volumes.shares.gt(0)
    use = positive & traded
    if (not use.any() or (volumes.volume < 0.).any() or (volumes.shares < 0.).any()
            or not np.isfinite(volumes.shares).all() or np.isinf(volumes.volume).any()):
        raise ValueError("Invalid or unmatched volumes")
    ratio = (volumes.shares[use]/volumes.volume[use]).to_numpy()
    return dict(records=len(volumes), no_day=int((~positive).sum()), no_bars=int((~traded).sum()),
                bars_only=int((~positive & traded).sum()), day_only=int((positive & ~traded).sum()),
                comparable=len(ratio), min_ratio=ratio.min(), median_ratio=np.median(ratio), max_ratio=ratio.max(),
                under_99=int((ratio < .99).sum()), over_101=int((ratio > 1.01).sum()), over_110=int((ratio > 1.10).sum()))


def audit_ticks(data, cache, fetch):
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as z:
        codes = pd.Index([name[:6] for name in z["codes"]])
    dates = standing_ticks.DATES
    daily = source.read_sources(cache, "daily", fetch, [("date", "in", dates.tolist())], KEY+["volume"])
    raw = pd.concat(calls.prints(cache, fetch, dates), ignore_index=True)
    ticks = totals(standing_ticks.read(data).tape)
    x = daily[daily.stock_code.isin(codes) & daily.volume.gt(0.)].merge(raw, on=KEY, how="left", validate="1:1")
    x = x.merge(ticks, on=KEY, how="left", validate="1:1")
    active = x.total-x.outside
    x["matches"] = active.eq(x.volume)
    x["same_bars"] = x.shares.eq(active-x.open_size-x.close_size)
    summary = x.groupby("date").agg(active=("volume", "size"), reported=("total", "count"),
                                   outside=("outside", "sum"), day_match=("matches", "sum"),
                                   in_pack=("shares", "count"), pack_match=("same_bars", "sum"))
    if not summary.index.equals(dates):
        raise ValueError("Missing tick sessions")
    return summary.reset_index()


def run(data, cache, output, *, fetch=False, ticks=False):
    files = [bar_inputs.FILE, paced.tranches.FILE, paced.FILE, bar_average.QUOTES, order_window.SUPPLEMENT[1]]
    packed = pd.concat([totals(bar_inputs.read(data, k)).assign(source=k) for k in files], ignore_index=True)
    if packed.duplicated(KEY).any():
        raise ValueError("Repeated security or date in incremental bars")
    results = []
    for year, frame in packed.groupby(packed.date.dt.year):
        where = [("date", ">=", frame.date.min()), ("date", "<=", frame.date.max())]
        daily = source.read_sources(cache, "daily", fetch, where, KEY+["volume"])
        matched = frame.merge(daily, on=KEY, how="left", validate="1:1")
        for name, subset in matched.groupby("source"):
            results.append(dict(year=year, source=name, **report(subset)))
    tables = {"bars": pd.DataFrame(results)}
    if ticks:
        tables["ticks"] = audit_ticks(data, cache, fetch)
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_volume_check")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--ticks", action="store_true")
    args = parser.parse_args()
    run(args.data, args.cache, args.output, fetch=args.fetch, ticks=args.ticks)
