"""延续相同的 178 日账户，对后 49 日所有可能发生委托的十五个交易日用逐笔成交核实。

python code/standing_ticks.py 使用离线输入。原始重建须先按 tick_session.py 的说明
重建最初六天的精简输入，再执行 python code/standing_ticks.py CACHE --pack。
加 --fetch 可下载缺少的行情。增加的九天按既定三次调仓后的第三至第五个交易日确定。
同一批日期的日线和其他分时版本已使用过，不能视为新的收益样本。

沿用 order_window 的四种期限、两种价格和两档参与率。为隔离订单期限，四组的首次
分时结算均从 9 月 24 日之后开始。此前用原来收盘及次日开盘的股票规则，严苛组
次日收盘。两只基金规则不变。全期用隔夜逆回购，避免需要补单时现金被多日回购锁定。
有委托时不出借现金。股票成交仍按 tick_session 汇总的连续竞价量、盘前参考价和整手
约束，不含开收盘集合竞价。每日收盘后根据当天结果决定第二天的可用现金和股票库存。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
import call_sizes as calls
import order_window as study
import resilience_study as base
import tick_session as ticks
import window_study as window


FILE = "standing_ticks.npz"
DATES = calls.SESSIONS.union(calls.LATER).sort_values()
KEY = ["rule", "method", "level", "capital", "cost_bps", "severe"]


def pack(pricing, data):
    existing = ticks.read(data)
    t = pricing.tape
    if not t.dates.equals(DATES) or t.used is None:
        raise ValueError("Missing continuous-session inputs")
    prior = bar_inputs.locations(existing.tape, DATES, t.codes)
    for k in ("previous", "st", "bars"):
        np.testing.assert_array_equal(getattr(existing.tape, k), getattr(t, k)[prior])
    np.testing.assert_array_equal(existing.values, pricing.values[prior])
    used = t.used.copy()
    used[prior] = False
    ticks.pack(bar_average.Pricing(replace(t, used=used), pricing.values), data/FILE)


def read(data):
    prior, more = ticks.read(data), ticks.read(data, FILE, DATES)
    tape = bar_inputs.combine(prior.tape, more.tape)
    where = np.concatenate([bar_inputs.locations(p.tape, tape.dates, tape.codes) for p in (prior, more)])
    values = np.concatenate([prior.values, more.values])[np.argsort(where)]
    return bar_average.Pricing(tape, values)


def account(book, plan, job, venue, rule):
    pool, table, groups, state, inputs = book
    _, start, end, capital, fee, severe = job
    cls = study.Proceeds if rule == "proceeds" else study.Remainder
    tracker = cls(inputs, venue, rule in ("week", "proceeds"))
    daily, orders, extra = window.study.original(pool, table, groups, state, start, end, capital, fee, severe,
                                                 plan, True, auction=venue, sales=tracker)
    log = pd.DataFrame(venue.events)
    paired = tracker.paired(pool[0][0].dates)
    recent = paired[paired.signal_date > window.snap.END]
    again = log.stage == "between"
    if (len(daily) != 227 or daily.index[177] != window.snap.END or daily.index[-1] != window.additions.END
            or daily.cash.min() < -1.e-10 or (orders.risk_excess > 1.e-10).any()
            or (orders.max_participation > (.025 if severe else .05)+1.e-10).any()
            or not pd.DatetimeIndex(log.date[~again]).equals(calls.SESSIONS)
            or not log.date[again].isin(calls.LATER).all() or again.sum() != len(extra)
            or not log.date.is_unique or not log.date.is_monotonic_increasing
            or len(recent) != 3 or (recent.buy5 > recent.buy2+1.e-9).any()
            or (log.peak_filled > venue.fraction+1.e-9).any()):
        raise ArithmeticError("Invalid standing-order replay")
    np.testing.assert_allclose(daily.cash, daily.cash.shift(fill_value=1.)+daily.sold-daily.bought-daily.trading_cost,
                               rtol=0., atol=1.e-10)
    np.testing.assert_allclose(daily.nav, daily.stock+daily.cash+daily.gold+daily.bond+daily.entitlement.cumsum(),
                               rtol=0., atol=1.e-10)
    for k, field in [("cash_paid", "bought"), ("cash_received", "sold")]:
        np.testing.assert_allclose(log.loc[again, k], daily.loc[log.date[again], field], rtol=0., atol=1.e-10)
    return daily, log, recent


def compare(data, pricing, output):
    stats, paths, logs, targets = [], [], [], []
    for book, plan, job in window.forward(data):
        days = book[0][0][0].dates
        for i in days.get_indexer(calls.SESSIONS[::2]):
            if i < 0 or not days[i+2:i+5].isin(calls.LATER).all():
                raise ValueError("Misaligned completion calendar")
        prefix = None
        for method, level in study.SCENARIOS:
            for rule in study.RULES:
                tag = dict(method=method, level=level, rule=rule, capital=job[3], cost_bps=job[4], severe=job[5])
                value = pricing if method == "average" else None
                pricing.reset()
                venue = ticks.Continuous(pricing.tape, study.execution.LEVELS[level], last=False,
                                         retry_sales=rule != "guarded", pricing=value)
                d, log, queued = account(book, plan, job, venue, rule)
                if prefix is None:
                    prefix = d.iloc[:178]
                pd.testing.assert_frame_equal(prefix, d.iloc[:178], check_exact=True)
                if value is not None and (pricing.missing or pricing.count != log.filled_bars.sum()):
                    raise ArithmeticError("Missing transaction price")
                summaries = {k: queued[k].mean() for k in ("pending2", "pending5", "buy2", "buy5")}
                stats.append(dict(**tag, **window.period(d, 178), **summaries,
                                  before=(d.nav+d.interest).iat[177], extra=int(log.stage.eq("between").sum()),
                                  fixed5_over=int((queued.fixed5 > 1.e-4).sum()),
                                  recent5_over=int((queued.recent5 > 1.e-4).sum())))
                paths.append(d.reset_index().assign(**tag))
                logs.append(log.assign(**tag))
                targets.append(queued.assign(**tag))
            print(method, level, *job[3:], flush=True)
    result = dict(review=pd.DataFrame(stats), daily=pd.concat(paths, ignore_index=True),
                  events=pd.concat(logs, ignore_index=True), progress=pd.concat(targets, ignore_index=True))
    if (len(stats) != 16*len(list(window.jobs("extension"))) or result["review"].duplicated(KEY).any()
            or any(result[k].duplicated(KEY+[field]).any()
                   for k, field in [("daily", "date"), ("events", "date"), ("progress", "signal_date")])):
        raise ArithmeticError("Duplicate or incomplete standing orders")
    base.save(result, output)
    return result


def run(data, cache, output, fetch=False, rebuild=False):
    if cache is None and (fetch or rebuild):
        raise ValueError("A source archive directory is required")
    pricing = read(data) if cache is None else ticks.inputs(data, cache, fetch, sessions=DATES)
    result = compare(data, pricing, output)
    if rebuild:
        pack(pricing, data)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_standing")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack)
