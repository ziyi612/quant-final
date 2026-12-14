"""按逐笔竞价总量核对原账户计划的可执行性。python code/auction_study.py。

沿用 extension_study 的股票、两只基金、逆回购与三套成本条件。前 178 天不变。
从分界日后的首次交易开始，逐笔限量情景只在原模型认定可成交的股票上再检查
同一时刻实际有多少股成交。第一天收盘，第二天开盘，严苛情景第二天也在收盘。
nominal 仅审计不拦截，whole 用整场成交量作为极乐观的容量压力对照，five 和 one
分别按竞价成交量的 5% 和 1% 再向下取整。above_total 仅统计有竞价但委托股数
超过整场成交量的记录，无对应成交另列 missing。订单也可能改变市场总量和价格。
同一买入目标可重复报两天，因此单日被削减的委托额不能相加解释为未完成的目标。
progress 单独比较每次两日结束后的实际库存与原本目标股数，单位为信号日净值比例。
库存按复权份额近似，真实队列、延迟、冲击、基金竞价和券商可报数量仍不确定。

原始逐笔数据来源及版本见 call_sizes.py。python code/auction_study.py CACHE --pack
重建，可加 --fetch 下载固定版本。--source-check 另将 15:00 分钟记录与逐笔成交合计
比较，仅作诊断。只检查有委托的六个交易日。这段数据已看过，不能作为独立选参依据。
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import auction_capacity
import call_sizes as calls
import closing_print
import exit_budget as budget
import resilience_study as base
import rotation
import window_study as study


LEVELS = {"nominal": None, "whole": 1., "five": .05, "one": .01}
KEY = ["level", "capital", "cost_bps", "severe"]


class Collection:
    """只用本次竞价的成交量。沿用按股数限量和整手处理的原撮合器。"""
    close_only = False

    def __init__(self, tapes, fraction):
        self.auctions = [auction_capacity.Auction(t.view("last"), fraction) for t in tapes]
        if len(self.auctions) != 2:
            raise ValueError("Both opening and closing auctions are required")
        self.events = []
        self.dates = None

    def start(self, b, spec, cfg, mode):
        if self.dates is not None or mode not in ("next_open", "next_close"):
            raise ValueError("Inconsistent auction schedule")
        self.dates, self.mode, self.last = b.dates, mode, -1
        for venue in self.auctions:
            venue.start(b, spec, cfg, "next_close")

    def apply(self, i, stage, price, buy, sell, held):
        if not self.last < i < len(self.dates) or stage not in ("first", self.mode):
            raise ValueError("Out-of-order auction")
        self.last = i
        if self.dates[i] <= study.snap.END:
            return buy, sell
        morning = stage == "next_open"
        venue = self.auctions[0 if morning else 1]
        # 无开盘价的未报单代码允许留空，实际申报中不允许非正、缺失或无穷的价格。
        if ((~np.isfinite(price) | (price <= 0.)) & (buy+sell > 0.)).any():
            raise ValueError("Missing auction price for live order")
        marks = np.where(np.isfinite(price), price, 0.)
        order = venue.apply(i, "next_close" if morning else stage, marks, buy, sell, held)
        j = np.flatnonzero((buy+sell)[:venue.n] > 0.)
        raw, size, _, _ = venue.tape.lookup(venue.ix[i], venue.columns[j])
        notional = (buy[j]+sell[j])*marks[j]
        capacity = raw*size/venue.capital
        exceeds = (size > 0.) & (notional > capacity*(1.+1.e-9))
        self.events.append(dict(venue.events[-1], stage=stage, above_total=int(exceeds.sum()),
                                missing_value=notional[size == 0.].sum(),
                                over_capacity=np.maximum(notional-capacity, 0.).sum()))
        return order


class Progress:
    def __init__(self):
        self.goals = []

    def set_goal(self, i, units, cash, mark, target):
        nav = units@mark+cash
        if nav <= 0. or ((target > 0.) & (mark <= 0.)).any():
            raise ValueError("Invalid target valuation")
        wanted = np.divide(nav*target, mark, out=np.zeros_like(target), where=mark > 0.)
        self.goals.append((i, nav, units[:-2].copy(), wanted[:-2]))

    def measure(self, b, daily, shares):
        rows = []
        for i, nav, before, desired in self.goals:
            if b.dates[i] <= study.snap.END:
                continue
            j = daily.index.get_loc(b.dates[i+2])
            value = b.marks[i+2, :-2]/nav
            after = shares[j+1][:-2]
            sell, buy = before > desired, before < desired
            left = np.where(sell, np.maximum(after-desired, 0.), 0.)@value
            missed = np.where(buy, np.maximum(desired-after, 0.), 0.)@value
            rows.append(dict(signal_date=b.dates[i], completion=b.dates[i+2], pending2=left, buy2=missed,
                             aim_sell=np.maximum(before-desired, 0.)@value,
                             aim_buy=np.maximum(desired-before, 0.)@value))
        result = pd.DataFrame(rows)
        if (len(rows) != 3 or not pd.DatetimeIndex(result.completion).equals(calls.SESSIONS[1::2])
                or (result.pending2 > result.aim_sell+1.e-10).any() or (result.buy2 > result.aim_buy+1.e-10).any()):
            raise ArithmeticError("Invalid closing inventory")
        return result


def trial(book, plan, job, venue):
    _, start, end, capital, fee, severe = job
    pool, table, group, state, inputs = book
    tracker = Progress()
    ledger = budget.Ledger(pool, table, inputs, capital, fee, severe, "guarded", tracker)
    ledger.enabled = (True, True)
    d, orders = rotation.account(pool, group, state, start, end, capital, fee, severe, plan, model="net",
                                 joint=ledger, buy_policy=ledger.reserve, auction=venue)
    if (len(d) != 227 or d.index[177] != study.snap.END or d.index[-1] != study.additions.END
            or (d.cash < -1.e-10).any() or (orders.risk_excess > 1.e-10).any()
            or orders.max_participation.max() > (.025 if severe else .05)+1.e-10):
        raise ArithmeticError("Incomplete or inconsistent forward replay")
    np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost,
                               rtol=0., atol=1.e-10)
    np.testing.assert_allclose(d.nav, d.cash+d.stock+d.gold+d.bond+d.entitlement.cumsum(),
                               rtol=0., atol=1.e-10)
    d["holdings_sha256"] = [hashlib.sha256(np.ascontiguousarray(u, dtype="<f8").tobytes()).hexdigest()
                     for u in ledger.shares[1:]]
    progress = tracker.measure(pool[0][0], d, ledger.shares)
    return d, orders, progress


def compare(data, tapes, output):
    summaries, paths, logs, targets = [], [], [], []
    for book, plan, job in study.forward(data, overnight=False):
        original = None
        for level, fraction in LEVELS.items():
            tag = dict(level=level, capital=job[3], cost_bps=job[4], severe=job[5])
            venue = Collection(tapes, fraction)
            d, orders, progress = trial(book, plan, job, venue)
            prefix = d.iloc[:178], orders[orders.completion <= study.snap.END]
            if original is None:
                original = prefix
            for a, b in zip(prefix, original, strict=True):
                pd.testing.assert_frame_equal(a, b, check_exact=True)
            events = pd.DataFrame(venue.events)
            if (not pd.DatetimeIndex(events.date).equals(calls.SESSIONS)
                    or (fraction is not None and (events.peak_filled > fraction+1.e-9).any())):
                raise ArithmeticError("Mismatched auction or participation")
            summaries.append(dict(**tag, **study.period(d, 178), pending2=progress.pending2.mean(),
                                  buy2=progress.buy2.mean(), requested=events.requested.sum(),
                                  missing=events.missing.sum(), above_five_pct=events.above_five_pct.sum(),
                                  above_total=events.above_total.sum(),
                                  excess_value_share=events.over_capacity.sum()/max(
                                      1.e-12, events.requested_buy.sum()+events.requested_sell.sum()),
                                  clipped=events.clipped.sum(), before=(d.nav+d.interest).iat[177]))
            targets.append(progress.assign(**tag))
            logs.append(events.assign(**tag))
            paths.append(d.reset_index().assign(**tag))
            print("auction", level, *job[3:], flush=True)
    result = dict(review=pd.DataFrame(summaries), daily=pd.concat(paths, ignore_index=True),
                  events=pd.concat(logs, ignore_index=True), progress=pd.concat(targets, ignore_index=True))
    if (len(summaries) != len(list(study.jobs("extension")))*len(LEVELS) or result["review"].duplicated(KEY).any()
            or any(result[k].duplicated(KEY+[field]).any()
                   for k, field in [("daily", "date"), ("events", "date"), ("progress", "signal_date")])):
        raise ArithmeticError("Incorrect number of auction trials")
    base.save(result, output)
    return result


def run(data, cache, output, fetch=False, pack=False, check=False):
    if cache is None:
        if fetch or pack or check:
            raise ValueError("Specify the full data cache to rebuild")
        tapes = calls.read(data)
    else:
        with np.load(data/study.snap.FILE, allow_pickle=False) as z:
            codes = z["codes"]
        minute = None
        if check:
            minute = pd.concat([closing_print.minute(cache, month, fetch) for month in closing_print.RECENT[1:]])
        tapes, coverage = calls.inputs(cache, codes, calls.prints(cache, fetch), fetch, minute)
        base.save(dict(coverage=coverage), output)
    result = compare(data, tapes, output)
    if pack:
        calls.pack(tapes, data/calls.FILE)
    return result


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--source-check", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=here/"data")
    parser.add_argument("--output", type=Path, default=here/"results_auctions")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack, args.source_check)
