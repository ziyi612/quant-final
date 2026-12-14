"""只买校准结束后才出现的证券代码。运行 python code/new_listings.py。

比较 2022 至 2025 年的统一账户、股票净收益优化、联合风险预算和成交前保护。
保留 2020 和 2021 年作新证券的上市、历史预热和流动性观察期。每笔订单只用
当时合格的股票。候选中剔除在旧校准期间交易过或曾经入选过合格股票池的代码。禁用旧股只影响选股，市场状态和横截面分数仍用全市场。
部分来源的上市时间取首次有效行情。代码不能严格代表独立公司，样本有新股风格
偏差，年月仍与开发者看过的行情重叠。这里检验换一批证券后能否延续，不检验新年份。

另用 auction_guard 的价格边界复验常规月末订单。月中和基金订单保留原撮合。
额外表格仅用于描述敏感性，未参与模型选择或 family_review 的同时区间计算。
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import auction_guard
import funds
import guarded
import joint
import net_portfolio as net
import resilience_inputs as ri
import resilience_study as base
import rotation_study as ledger
import unified as u
import unified_study as us

START, END = "2022-01-01", "2025-12-31"


def previously_seen(panel):
    b, main, mid, *_ = panel
    dates = b.dates < net.FREEZE
    traded = (b.frames["vol"].to_numpy()[dates] > 0).any(0)
    for s in main+mid:
        if s.date < net.FREEZE:
            traded |= s.eligible
    return set(b.codes[traded])


def admission(b, old):
    if b.ipo.shape != b.codes.shape or len(set(b.codes)) != len(b.codes):
        raise ValueError("Invalid listing metadata")
    return (b.ipo >= net.FREEZE.to_datetime64()) & ~np.isin(b.codes, list(old))


def boundaries(data, entries):
    books = []
    for name, entry in zip(u.MARKETS, entries, strict=True):
        b, main, _, _, px = entry[0]
        checked, _ = auction_guard.guard(data, name, b, main, px)
        books.append(checked.restrictions)
    if any(book.keys() != books[0].keys() for book in books):
        raise ValueError("Misaligned auction restrictions")
    merged = {}
    for date in books[0]:
        flags = [book[date] for book in books]
        if len({first for first, _ in flags}) != 1:
            raise ValueError("Inconsistent session type")
        merged[date] = flags[0][0], np.concatenate([v for _, v in flags])
    return merged


def constrain(panel, members, restrictions=None):
    b, main, mid, fs, px = panel
    if members.dtype != bool or members.shape != b.codes.shape:
        raise ValueError("Missing listing membership")

    def restrict(s):
        return replace(s, eligible=members & s.eligible)

    if restrictions is not None:
        b = copy(b)

        def allow(date, side, possible):
            if date not in restrictions:
                return possible
            first, flags = restrictions[date]
            if (side not in auction_guard.BITS or first != (side in ("buy", "sell"))
                    or len(possible)-len(flags) not in (0, 2) or possible.dtype != bool):
                raise ValueError("Bad trading permissions")
            mask = possible.copy()
            mask[:len(flags)] &= (flags & auction_guard.BITS[side]) == 0
            return mask

        b.restrict_auction = allow
    return b, list(map(restrict, main)), list(map(restrict, mid)), fs, px


def order_summary(records, regular):
    columns = ["signal_date", "date", "completion", "selected", "max_participation", "turnover", *u.MARKETS]
    mid = ~records.signal_date.isin([s.date for s in regular])
    if "mid" in records and not records.mid.equals(mid):
        raise ValueError("Unmatched regular and intramonth orders")
    return records[columns].assign(mid=mid)


def validate_accounts(results):
    expected = [(method, rule, *case) for method in ("standard", "rounded")
                for rule in ("unified", "net", "joint", "guarded") for case in base.cases("review")]
    fields = ["auction", "rule", "capital", "cost_bps", "severe"]
    if sorted(results[fields].itertuples(index=False, name=None)) != sorted(expected):
        raise ValueError("Missing matched portfolios")


def evaluate(data, entries, old, history):
    panel, group = ri.panel(entries, "regular")
    old.update(previously_seen(panel))
    panel = u.global_scores(panel)
    history.append(net.historical(panel))
    members = admission(panel[0], old)
    dates = [s for s in panel[1]+panel[2] if pd.Timestamp(START) <= panel[0].dates[s.execute_index] <= pd.Timestamp(END)]
    counts = pd.DataFrame([dict(signal_date=s.date, **{m: int((s.eligible & members & (group == k)).sum())
                           for k, m in enumerate(u.MARKETS)}) for s in dates]).sort_values("signal_date")
    if not members.any() or (counts[list(u.MARKETS)].sum(axis=1) == 0).any():
        raise ValueError("Insufficient new stocks")
    state = u.consensus(panel, [u.state(e, START) for e in entries], cautious=True)
    selected, table = net.prepare(panel, pd.concat(history, ignore_index=True))
    quotes = funds.append(selected, funds.read(data))
    ticks = boundaries(data, entries)
    rates = base.cash_plans(data)[0]
    accounts, days, orders, drift = [], [], [], []
    for method, masks in (("standard", None), ("rounded", ticks)):
        reference = constrain(panel, members, masks)
        stocks = constrain(selected, members, masks)
        both = constrain(quotes[0], np.r_[members, False, False], masks), quotes[1]
        for capital, fee, severe in base.cases("review"):
            args = table, group, state, START, END, capital, fee, severe, rates
            original = us.account(reference, state, capital, fee, START, END, severe, rates, group)
            paths = {"unified": original, "net": net.account(stocks, *args), "joint": joint.account(both, *args),
                     "guarded": guarded.account(both, *args)}
            for rule, (path, records) in paths.items():
                key = dict(auction=method, rule=rule, capital=capital, cost_bps=fee, severe=severe)
                if (not path.index.equals(original[0].index) or path.index[-1] != pd.Timestamp(END)
                        or path.cash.min() < -1.e-10 or not (records.signal_date < records.date).all()
                        or not (records.date < records.completion).all()
                        or (records.max_participation > (.025 if severe else .05)+1.e-10).any()):
                    raise ArithmeticError("Bad new-stock execution")
                accounts.append(dict(**key, **ledger.describe(path, capital)))
                days.append(path[["nav", "cash", "bought", "sold", "trading_cost", "interest"]].reset_index().assign(**key))
                orders.append(order_summary(records, panel[1]).assign(**key))
                if rule in ("joint", "guarded"):
                    fields = ["signal_date", "completion", "risk_excess", "post_trade_excess", "drift_above_one_bp"]
                    drift.append(records[fields].assign(**key))
            print("New listings", method, capital, fee, flush=True)
    results = pd.DataFrame(accounts)
    validate_accounts(results)
    daily = pd.concat(days, ignore_index=True)
    base.check_costs(daily)
    info = dict(stock_codes=int(members.sum()), eligible_codes=int(np.logical_or.reduce(
        [s.eligible & members for s in dates]).sum()), old_codes=int(len(old)), freeze=str(net.FREEZE.date()),
        start=START, end=END, shared_market_signals=True, independent_time=False, prior_prices_seen=True)
    return dict(accounts=results, coverage=counts, daily=daily,
                scheduled=pd.concat(orders, ignore_index=True), drift=pd.concat(drift, ignore_index=True)), info


def study(data, output):
    old, history = set(), []
    for period in ("crisis", "archive"):
        panel = u.global_scores(ri.panel(ri.load(data, period), period)[0])
        old.update(previously_seen(panel))
        history.append(net.historical(panel))
        del panel
    tables, info = evaluate(data, ri.load(data, "regular"), old, history)
    base.save(tables, output)
    base.research.write_json(output/"validation.json", info)
    print(info)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=project/"results_listings")
    opts = cli.parse_args()
    study(project/"data", opts.output_dir)
