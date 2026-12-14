"""用逐笔记录独立重建盘中成交区间，和 auction_study 的同一账户起点核对。

python code/tick_session.py 离线复算。python code/tick_session.py CACHE --pack 可从
call_sizes 中的逐笔存档和 bar_inputs 中的盘前参考价重建。可加 --fetch。
逐笔按本地时钟分五分钟汇总，上午从 09:30 开始，下午从 13:00 开始，14:57 停止。
不合入两次集合竞价和盘后交易。分段左闭右开，11:30:00 记入上午最后一段。
两段开市后的第一根只观察。用前一完整段与本段股数中较小者测试 1% 或 5% 的参与率，
同时测试区间最差价及按不利方向取整的成交量加权均价。未使用分时供应商的价格或成交量。

前 178 天照原模型结算，基金交易时间不变。后续股票依次尝试首日、次日盘中成交，
次日买入仅可使用前一日已经到账的现金，资金与数量限制同 bar_execution。
开盘竞价限制和盘中执行的影响，须从各自重新成交的持仓比较。劣价情景只涉及每段价格，
不对排队顺序、冲击、报价消失、券商延迟、基金成交或未来收益作保证。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import auction_study as audit
import bar_average as average
import bar_execution
import bar_inputs as bars
import call_sizes as calls
import resilience_study as base
import window_study as study


FILE = "continuous.npz"


def intervals(t):
    """返回 0 至 47，盘外及竞价返回 -1。"""
    if t.ndim != 1 or t.dtype.kind not in "iu" or (t < 0).any() or (t >= 86400).any():
        raise ValueError("Invalid tick timestamps")
    t = t.astype(np.int64)
    morning = (t >= 34200) & (t <= 41400)
    afternoon = (t >= 46800) & (t < 53820)
    return np.where(morning, np.minimum((t-34200)//300, 23),
                    np.where(afternoon, 24+(t-46800)//300, -1))


def aggregate(symbols, partitions, *, counts=None):
    """按分片和批次累计各区间的股数、成交金额与高低价。"""
    if not symbols.is_unique:
        raise ValueError("Repeated security identifiers")
    if counts is not None and (counts.shape != (len(symbols), 4) or counts.dtype != np.int64 or counts.any()):
        raise ValueError("Need empty audit columns for daily, opening, closing and outside totals")
    count = len(symbols)*48
    high = np.zeros(count, np.int64)
    low = np.full(count, np.iinfo(np.int64).max, np.int64)
    size = np.zeros(count, np.int64)
    cash = np.zeros(count, np.int64)
    fields = ["ticker", "time_s", "price_x10000", "volume"]
    for prefix, path in partitions:
        for batch in path.iter_batches(400_000, columns=fields, use_threads=False):
            if any(batch.column(k).null_count for k in fields):
                raise ValueError("Missing transaction field")
            code = batch.column("ticker").dictionary_encode()
            labels = code.dictionary.to_numpy(zero_copy_only=False)
            if any(not label.startswith(prefix) for label in labels):
                raise ValueError("Mismatched stock prefix")
            cols = symbols.get_indexer(labels)[code.indices.to_numpy()]
            t, price, volume = (batch.column(k).to_numpy() for k in fields[1:])
            slot = intervals(t)
            if counts is not None:
                # 独立累计每只证券的全天、两次竞价和盘外股数，不参与分段成交模拟。
                selected = cols >= 0
                col, times, size_day = cols[selected], t[selected], volume[selected]
                if (size_day <= 0).any():
                    raise ValueError("Invalid daily trade size")
                if len(col):
                    head = np.r_[0, np.flatnonzero(col[1:] != col[:-1])+1]
                    outside = (times < calls.OPEN) | (times > calls.CLOSE)
                    for j, mask in enumerate((~outside, times == calls.OPEN, times == calls.CLOSE, outside)):
                        np.add.at(counts[:, j], col[head], np.add.reduceat(size_day*mask, head, dtype=np.int64))
            valid = (cols >= 0) & (slot >= 0)
            if not valid.any():
                continue
            pos = (cols[valid]*48+slot[valid]).astype(np.int64)
            p, v = price[valid], volume[valid]
            if (p <= 0).any() or (p % 100).any() or (v <= 0).any():
                raise ValueError("Invalid trade price or size")
            p = p//100
            edges = np.r_[0, np.flatnonzero(pos[1:] != pos[:-1])+1]
            i = pos[edges]
            np.maximum.at(high, i, np.maximum.reduceat(p, edges))
            np.minimum.at(low, i, np.minimum.reduceat(p, edges))
            np.add.at(size, i, np.add.reduceat(v, edges))
            np.add.at(cash, i, np.add.reduceat(p*v, edges))
    mask = size > 0
    low[~mask] = 0
    if (size >= 2**32).any() or (size < 0).any() or (cash < low*size).any() or (cash > high*size).any():
        raise ValueError("Invalid aggregate prices or totals")
    prices = np.zeros(count, np.uint16)
    prices[mask] = average.encode(high[mask], low[mask], size[mask], cash[mask]/100.)
    if (prices[mask] == 0).any():
        raise ArithmeticError("Value-weighted quotation out of range")
    array = np.stack((high, low, size), axis=1).astype(np.uint32)
    return array.reshape(-1, 48, 3), prices.reshape(-1, 48)


def references(cache, fetch, codes, sessions=calls.SESSIONS):
    dates = study.additions.read_sources(cache, "trade_calendar", fetch)
    days = pd.DatetimeIndex(dates.loc[dates.is_trading_day & dates.date.between("2022-01-01", study.additions.END),
                                      "date"])
    ix = days.get_indexer(sessions)
    if (ix < 0).any():
        raise ValueError("Incomplete trading calendar")
    previous, st = bars.reference(cache, days, codes, fetch)
    return previous[ix].ravel(), st[ix].ravel()


def inputs(data, cache, fetch, sessions=calls.SESSIONS):
    with np.load(data/study.snap.FILE, allow_pickle=False) as z:
        codes = z["codes"]
    symbols = pd.Index([c[:6] for c in codes])
    previous, st = references(cache, fetch, symbols, sessions)
    quotes, prices = [], []
    for day in sessions:
        q, p = aggregate(symbols, calls.files(cache, fetch, day))
        quotes.append(q)
        prices.append(p)
        print(day.date(), "intraday shares", q[:, :, 2].sum(), flush=True)
    tape = bars.Tape(sessions, codes, previous, st, np.concatenate(quotes), used=np.zeros(len(st), bool))
    return average.Pricing(tape, np.concatenate(prices))


def pack(market, dest):
    tape = market.tape
    if tape.used is None or not tape.used.any():
        raise ValueError("No quote requests")
    ix = np.flatnonzero(tape.used)
    i, j = np.divmod(ix, len(tape.codes))
    cols, c = np.unique(j, return_inverse=True)
    np.savez_compressed(dest, codes=tape.codes[cols], index=(i*len(cols)+c).astype(np.uint32),
                        previous=tape.previous[ix], st=tape.st[ix], quotes=tape.bars[ix],
                        prices=market.values[ix])


def read(data, filename=FILE, sessions=calls.SESSIONS):
    with np.load(data/filename, allow_pickle=False) as z:
        tape = bars.Tape(sessions, z["codes"], z["previous"], z["st"], z["quotes"], index=z["index"])
        values = z["prices"]
    if not np.array_equal(values > 0, tape.bars[:, :, 2] > 0):
        raise ValueError("Misaligned intraday prices and volumes")
    return average.Pricing(tape, values)


class Continuous(bar_execution.Session):
    """次日基金保留原撮合时间。股票次日订单仍在前一收盘定量，全天只执行一次。"""
    close_only = False
    full_stock_session = True

    def start(self, b, spec, cfg, mode):
        self.active_from = b.dates.searchsorted(study.snap.END, side="right")
        self.fund_mode = mode
        super().start(b, spec, cfg, "next_close")

    def match_equity(self, i, stage, *args):
        if i < self.active_from or stage not in ("first", self.fund_mode, "between"):
            raise ValueError("Unexpected stock or fund timing")
        return super().match_equity(i, "next_close" if stage == self.fund_mode else stage, *args)


def compare(data, pricing, output):
    rows, targets, events, daily = [], [], [], []
    for book, plan, job in study.forward(data, overnight=False):
        nominal, scheduled, _ = audit.trial(book, plan, job, None)
        for level in ("five", "one"):
            for method in ("adverse", "average"):
                tag = dict(method=method, level=level, capital=job[3], cost_bps=job[4], severe=job[5])
                value = pricing if method == "average" else None
                pricing.reset()
                venue = Continuous(pricing.tape, audit.LEVELS[level], last=False, pricing=value)
                d, orders, progress = audit.trial(book, plan, job, venue)
                pd.testing.assert_frame_equal(nominal.iloc[:178], d.iloc[:178], check_exact=True)
                pd.testing.assert_frame_equal(scheduled[scheduled.completion <= study.snap.END],
                                              orders[orders.completion <= study.snap.END], check_exact=True)
                log = pd.DataFrame(venue.events)
                if (not pd.DatetimeIndex(log.date).equals(calls.SESSIONS)
                        or (log.peak_filled > audit.LEVELS[level]+1.e-9).any()
                        or (value is not None and (pricing.missing or pricing.count != log.filled_bars.sum()))):
                    raise ArithmeticError("Invalid intraday order or price")
                rows.append(dict(**tag, **study.period(d, 178), pending2=progress.pending2.mean(),
                                 buy2=progress.buy2.mean(), requested=log.requested.sum(),
                                 missing=log.missing.sum(), clipped=log.clipped.sum(),
                                 before=(d.nav+d.interest).iat[177]))
                targets.append(progress.assign(**tag))
                daily.append(d.reset_index().assign(**tag))
                events.append(log.assign(**tag))
                print(method, level, *job[3:], flush=True)
    result = dict(review=pd.DataFrame(rows), daily=pd.concat(daily, ignore_index=True),
                  events=pd.concat(events, ignore_index=True), progress=pd.concat(targets, ignore_index=True))
    keys = ["method", *audit.KEY]
    if (len(rows) != 4*len(list(study.jobs("extension"))) or result["review"].duplicated(keys).any()
            or any(result[k].duplicated(keys+[field]).any()
                   for k, field in [("daily", "date"), ("events", "date"), ("progress", "signal_date")])):
        raise ArithmeticError("Incomplete session replay")
    base.save(result, output)
    return result


def run(data, cache, output, fetch=False, rebuild=False):
    if cache is None and (fetch or rebuild):
        raise ValueError("A source cache is required")
    pricing = read(data) if cache is None else inputs(data, cache, fetch)
    result = compare(data, pricing, output)
    if rebuild:
        pack(pricing, data/FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_continuous")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack)
