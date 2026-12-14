"""单独检查最后五分钟成交股数能否代表收盘成交。python code/closing_print.py。

来源与固定版本同 extension_inputs.py。另用该版本的 bars_1m，股数按来源的 volume。
只取 15:00 一条报价，价格与日线收盘相符且有成交，成交量不得超过当日总量。若全日
分钟量之和大于日线，按比例下调。再取与上次五分钟估计中的较小者。最后一分钟的记录
仍可能包括延迟上报，不代表能获得的真实集合竞价成交量。没有逐笔队列或自身冲击。

基准为 window_study 的最后五分钟限额。三个账户的前 178 天保持不变，只在后续 49 个
交易日改用不同容量独立撮合。matched 保留也有 15:00 可比记录的五分钟容量，print
使用上述收紧后的容量。以最后五分钟交易量、最后一分钟交易量的 1%、5% 作压力对比。
不同账户复算实际库存、资金和下一期订单。未用新数据回填交易信号，也未重新选参。

python code/closing_print.py CACHE --pack 可从原始报价重建。加 --fetch 下载缺失输入。
--source-check 单独按数据提供方变化抽查 2022 年 1 月、2024 年 12 月及 2026 年 9 至 12 月
的时间戳、日成交量与收盘口径。原档不随项目发布。离线只补充新试验实际请求的证券日。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import closing_window as closing
import extension_inputs as source
from market_snapshot import Archive
import resilience_study as base
import window_study as study


FILE = "closing_print.npz"
ARCHIVE = {
    "202201": (423079673, "74883a5c93e7838cef98eee24ec6d6c7cc2f03d7414a3a52d091e4de0d97e058"),
    "202412": (549970527, "10703cb9e45fca9a15983ed558704817743a7f01d634b2575dfe1d2a3cd560ef"),
    "202609": (690255553, "00fa6d9d1e522c764742923907a980b887dfca348c07c162af96307c3803fff1"),
    "202610": (560560098, "1adac8d6237f4c5113b7b705176911920d46d0e153b72d3cb56d3677a17f7556"),
    "202611": (643973244, "a240f28c55d931467a0978cfbbee6cdd2a9dc6cec91d8cad15e6f20a0a05a66a"),
    "202612": (139001875, "721e7ad7001e3f76ef63b2b7e9dd8931c7fc0ecba0cb1543b30c41618b0ff0eb"),
}
RECENT = ("202609", "202610", "202611", "202612")


def minute_blocks(path):
    fields = ["stock_code", "datetime", "close", "volume", "high", "low"]
    for batch in path.iter_batches(350_000, columns=fields, use_threads=False):
        labels = batch.column("stock_code").dictionary_encode()
        code = labels.indices.to_numpy()
        times = batch.column("datetime").to_numpy()
        days = times.astype("datetime64[D]")
        offset = times-days
        minutes = offset.astype("timedelta64[m]").astype(int)
        price, volume, high, low = (batch.column(k).to_numpy() for k in fields[2:])
        if (np.isnat(times).any() or not (offset == minutes.astype("timedelta64[m]")).all()
                or not np.isfinite(volume).all() or (volume < 0.).any() or (np.abs(volume-np.rint(volume)) > 1.e-7).any()):
            raise ValueError("Invalid trade size or timestamp")
        # 原档由手换成股时留有浮点误差。只接受距整数股不超过千万分之一的值。
        volume = np.rint(volume)
        edges = np.r_[0, np.flatnonzero((days[1:] != days[:-1]) | (code[1:] != code[:-1]))+1]
        last = minutes == 900
        observed = last & (volume > 0.) & np.isfinite(price) & (price > 0.)
        flat = observed & (np.abs(high-low) < .001)
        yield pd.DataFrame(dict(stock_code=labels.dictionary.to_numpy(zero_copy_only=False)[code[edges]],
                                date=days[edges], count=np.add.reduceat(last.astype(int), edges),
                                at_close=np.add.reduceat(np.where(observed, price, 0.), edges),
                                turnover=np.add.reduceat(volume, edges),
                                shares=np.add.reduceat(np.where(observed, volume, 0.), edges),
                                flat=np.add.reduceat(flat.astype(int), edges)))


def minute(cache, month, fetch):
    import pyarrow.parquet as pq
    path = f"bars_1m/year={month[:4]}/month={month[4:]}/part-0.parquet"
    src = Archive(source.BASE+path, *ARCHIVE[month]).local(cache/("minute-"+month), fetch)
    x = pd.concat(minute_blocks(pq.ParquetFile(src)), ignore_index=True)
    data = x.groupby(["stock_code", "date"], as_index=False, sort=False).sum()
    if data["count"].gt(1).any() or not data.date.dt.strftime("%Y%m").eq(month).all():
        raise ValueError("Misaligned or duplicate final minute")
    return data


def limit(cents, daily, five, price, shares, total):
    """全日与末笔成交股数一致性检查。不能用后一分钟修复遗漏的五分钟行情。"""
    if (not cents.shape == daily.shape == five.shape == price.shape == shares.shape == total.shape
            or not np.isfinite([cents, daily, five, price, shares, total]).all()
            or (daily < 0).any() or (five < 0).any() or (five > daily).any()
            or (shares < 0.).any() or (shares > total).any() or (shares % 1 != 0.).any()):
        raise ValueError("Invalid final quotation")
    use = (np.abs(cents*.01-price) < .001) & (shares > 0.) & (shares <= daily) & (five > 0)
    factor = np.divide(daily, total, where=total > 0., out=np.zeros_like(total, dtype=float))
    amount = np.floor(shares*np.minimum(1., factor))
    return np.where(use, np.minimum(amount, five), 0.).astype(np.int64)


def profile(five, data):
    symbols = pd.Index([c[:6] for c in five.codes])
    rows = five.days.get_indexer(data.date)
    cols = symbols.get_indexer(data.stock_code)
    ok = (rows >= 0) & (cols >= 0)
    keys = rows[ok]*len(symbols)+cols[ok]
    if five.index is not None or len(keys) != len(np.unique(keys)):
        raise ValueError("Need unique data and full price history")
    cents, daily, bar = (x[keys] for x in (five.cents, five.full, five.last))
    price, shares, total, flat = (data.loc[ok, x].to_numpy() for x in ("at_close", "shares", "turnover", "flat"))
    final = limit(cents, daily, bar, price, shares, total)
    quoted = daily > 0.
    valid = final > 0.
    metrics = dict(stock_days=int(quoted.sum()), comparable=int(valid.sum()), positive_five=int((bar > 0.).sum()),
                   positive_print=int((shares[quoted] > 0.).sum()), flat_print=int(flat[valid].sum()),
                   above_five=int((shares[valid] > bar[valid]).sum()),
                   daily_within_lot=int((np.abs(total[quoted]-daily[quoted]) <= 100.).sum()))
    if valid.any():
        metrics.update(median_print_to_five=np.median(final[valid]/bar[valid]),
                       median_print_to_day=np.median(final[valid]/daily[valid]))
    return keys, final, metrics


def subset(five, final):
    """只保留分界后的估值和容量，用 Table.full 表示原来最后五分钟股数上限。"""
    day = five.days > study.snap.END
    part = slice(five.days.searchsorted(study.snap.END, side="right")*len(five.codes), None)
    if five.index is not None or len(five.days[day]) != 49 or final.shape != five.cents.shape:
        raise ValueError("Unexpected continuation quote history")
    bar = five.last[part]
    cents = np.where(bar > 0, five.cents[part], np.uint32(0))
    return closing.Table(five.days[day], five.codes, cents, bar, final[part], used=np.zeros(len(bar), bool))


def inputs(data, cache, fetch, check):
    five = closing.load(data, cache, fetch)
    final = np.zeros_like(five.last)
    diagnostics = []
    for month in (ARCHIVE if check else RECENT):
        keys, shares, detail = profile(five, minute(cache, month, fetch))
        final[keys] = shares
        diagnostics.append(dict(month=month, **detail))
        print(month, detail, flush=True)
    return subset(five, final), pd.DataFrame(diagnostics)


def read(data):
    with np.load(data/FILE, allow_pickle=False) as z:
        tail = closing.Table(pd.DatetimeIndex(z["days"]), z["codes"], z["cents"], z["full"], z["last"],
                             index=z["index"])
    if tail.days[0] <= study.snap.END or tail.days[-1] > source.END:
        raise ValueError("Overlapping final-minute inputs")
    return tail


class Window:
    def __init__(self, earlier, later):
        if later.days[0] <= study.snap.END:
            raise ValueError("Early switch or overlapping settlement dates")
        self.days = earlier.days.union(later.days).sort_values()
        self.codes = np.union1d(earlier.codes, later.codes)
        self.after = self.days > study.snap.END
        self.views = earlier, later
        self.rows = [view.days.get_indexer(self.days) for view in self.views]
        self.columns = [pd.Index(view.codes).get_indexer(self.codes) for view in self.views]

    def lookup(self, i, j):
        if ((not 0 <= i < len(self.days) and len(j)) or (len(j) and (j.min() < 0 or j.max() >= len(self.codes)))):
            raise ValueError("Missing settlement quotes")
        k = int(self.after[i])
        return self.views[k].lookup(self.rows[k][i], self.columns[k][j])


def compare(data, tail, output):
    prior = closing.read(data).view("last")
    records, daily, orders = [], [], []
    for book, plan, job in study.forward(data):
        for level in ("five", "one"):
            original = None
            for window, market in (("last", prior), ("matched", Window(prior, tail.view("matched"))),
                                   ("print", Window(prior, tail.view("last")))):
                d, stats, logs, pending = study.execution.trial(*book, market, plan, job, level, "guarded")
                if len(d) != 227 or d.index[177] != study.snap.END or d.index[-1] != source.END:
                    raise ArithmeticError("Incomplete final-minute account")
                first = d.iloc[:178]
                old = logs[logs.date <= study.snap.END]
                if original is None:
                    original = first, old
                pd.testing.assert_frame_equal(first, original[0], check_exact=True)
                pd.testing.assert_frame_equal(old, original[1], check_exact=True)
                if (logs.peak_filled > study.execution.LEVELS[level]+1.e-9).any():
                    raise ArithmeticError("Excess closing capacity")
                after = logs[logs.date > study.snap.END]
                record = dict(window=window, level=level, capital=job[3], cost_bps=job[4], severe=job[5])
                rates = {s+"_cut": after[s+"_cut"].sum()/max(1.e-12, after["requested_"+s].sum())
                         for s in ("buy", "sell")}
                tail_stats = study.period(d, 178)
                if after.empty or tail_stats["days"] != 49 or any(not 0. <= x <= 1.+1.e-9 for x in rates.values()):
                    raise ArithmeticError("Missing closing executions")
                records.append(dict(**record, **tail_stats, **rates, trades=len(after), total=stats["total_return"],
                                    before=(first.nav+first.interest).iat[-1]))
                daily.append(d.reset_index().assign(**record))
                orders.append(logs.assign(window=window))
            print("closing print", *job[3:], level, flush=True)
    result = dict(review=pd.DataFrame(records), daily=pd.concat(daily, ignore_index=True),
                  orders=pd.concat(orders, ignore_index=True))
    keys = ["window", "level", "capital", "cost_bps", "severe"]
    if (len(records) != 6*len(list(study.jobs("extension"))) or result["review"].duplicated(keys).any()
            or any(result[k].duplicated(keys+["date"]).any() for k in ("daily", "orders"))):
        raise ArithmeticError("Missing final-minute cases")
    base.save(result, output)
    return result


def run(data, cache, output, fetch=False, pack=False, check=False):
    if cache is None:
        if fetch or pack or check:
            raise ValueError("Supply the source cache directory")
        tail = read(data)
    else:
        tail, details = inputs(data, cache, fetch, check)
        base.save({"coverage": details}, output)
    result = compare(data, tail, output)
    if pack:
        closing.pack(tail, data/FILE)
    return result


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--source-check", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--data", type=Path, default=here/"data")
    parser.add_argument("--output", type=Path, default=here/"results_print")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack, args.source_check)
