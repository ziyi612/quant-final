"""检验信号对行情缺口及估值来源的敏感性。运行 python code/vintage_study.py。

用 2020 至 2025 年的两个下单日历。guarded 沿用日线研究的原始记录，coverage
补齐早期有成交的缺口，published 在此基础上统一使用按公告日匹配的估值。在每种
口径下单独重算入池、市场内外打分、广度、持仓成本、实际持仓和成交，不调整收益
系数、筛选参数、调仓日或费用。成交仅使用原日线研究的规则。样本是已复用的历史，
不表示提供新增的样本外收益。区间按 flow_study 处理，不把同一路径视为多个独立样本。
加 --primary 仅跑常规日历、一亿元、每笔 5 基点的六年账户。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

import balanced_study as study
from breadth_study import save
import flow_study as flow
import funds
import net_portfolio as net
import stock_forward
import unified
import vintage_inputs as inputs


def gaps(pack):
    days = pd.DatetimeIndex(pack["days"])
    missing = np.arange(len(days))[:, None] < pack["prior"]
    return pd.DataFrame(dict(code=pack["recovered"], first=days[pack["first"]], old_first=days[pack["prior"]],
                             restored=(missing & (pack["flags"] > 0)).sum(0)))


def sources(data, pack, calendar):
    c = inputs.CALENDARS.index(calendar)
    records = []
    parts = {name: [] for name in inputs.VARIANTS}
    for j, market in enumerate(unified.MARKETS):
        base = inputs.original(data, calendar, market)
        ix = pd.DatetimeIndex(pack["dates"]).get_indexer([s.date for s in base[1]])
        if (ix < 0).any():
            raise ValueError("Missing signal date")
        for v, source in enumerate(inputs.variants(base, pack)):
            name = inputs.VARIANTS[v]
            profiles = base[-1].to_numpy() if v == 0 else pack["profiles"][c, v-1, j, ix]
            pair, info = inputs.score(source, profiles)
            for s, ref in zip(source[1], base[1], strict=True):
                records.append(dict(calendar=calendar, market=market, rule=name, signal_date=s.date,
                                    eligible=int(s.eligible.sum()), added=int((s.eligible & ~ref.eligible).sum()),
                                    removed=int((~s.eligible & ref.eligible).sum())))
            b = pair[0]
            frames = {k: b.frames[k] for k in ("close", "vol", "adj_factor", "is_st")}
            parts[name].append(((replace(b, frames=frames), *pair[1:]), info))
        del source, base, b, pair, info
    return parts, pd.DataFrame(records)


def simulate(book, job, rule):
    pool, table, group, profiles, rates = book
    name, start, end, capital, fee, severe = job
    state = study.consensus(pool[0], profiles, start)
    enabled = {"no_gold": (False, True), "no_etf": (False, False)}.get(name, True)
    d, trades, _ = study.original(pool, table, group, state, start, end, capital, fee, severe, rates, enabled)
    days = pool[0][0].dates
    flow.validate(d, trades, job, days[days.searchsorted(pd.Timestamp(end), side="right")-1])
    key = dict(sample=name, start=start, end=end, capital=capital, cost_bps=fee, severe=severe, rule=rule)
    row = dict(**key, **study.ledger.describe(d, capital), small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
               two_fraction=d.small_two.sum()/max(d.stock.sum(), 1.e-12), orders=len(trades),
               breaches=int(trades.drift_above_one_bp.sum()))
    fields = ["nav", "interest", "stock", "gold", "bond", "cash", "bought", "sold", "trading_cost",
              "entitlement", "small", "small_two"]
    return row, d[fields].rename_axis("date").reset_index().assign(**key)


def jobs(calendar, primary):
    for job in flow.jobs(calendar):
        if job[0] != "development" and (not primary or (job[0], *job[3:]) == ("frozen", 100_000_000, BPS, False)):
            yield job


def run(data, output, primary=False):
    pack = inputs.read(data)
    old, _ = stock_forward.histories(data)
    series = funds.read(data)
    accounts, daily, universe = [], [], []
    for calendar in (inputs.CALENDARS[:1] if primary else inputs.CALENDARS):
        parts, diagnostic = sources(data, pack, calendar)
        universe.append(diagnostic)
        rates = study.base.cash_plans(data)[0] if calendar == "regular" else None
        for name in inputs.VARIANTS:
            entries = parts.pop(name)
            panel, group = unified.merge([pair for pair, _ in entries])
            profiles = [info for _, info in entries]
            del entries
            prepared, table = net.prepare(unified.global_scores(panel), old)
            pool = funds.append(prepared, series)
            del panel, prepared
            for job in jobs(calendar, primary):
                row, path = simulate((pool, table, group, profiles, rates), job, name)
                accounts.append(row)
                daily.append(path)
            print(calendar, name, len(accounts), flush=True)
            del pool
    combined = pd.concat(daily, ignore_index=True)
    intervals = flow.intervals(combined, rules=inputs.VARIANTS[1:])
    tables = dict(accounts=pd.DataFrame(accounts), daily=combined, intervals=intervals,
                  universe=pd.concat(universe, ignore_index=True), restored=gaps(pack))
    save(tables, output)
    return tables


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--primary", action="store_true")
    options = parser.parse_args()
    destination = "results_vintage_primary" if options.primary else "results_vintage"
    with threadpool_limits(limits=1, user_api="blas"):
        run(options.data, options.output or root/destination, options.primary)
