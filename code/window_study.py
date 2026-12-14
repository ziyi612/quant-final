"""收盘交易是否有足够容量。运行 python code/window_study.py。

用 python code/window_study.py CACHE --fetch --pack 重建数据，另需 pyarrow。
若已有 extension_inputs 的行情缓存可用同一目录。只通过收盘后结算接口取成交量。
日线涨跌停筛选、原有订单最高股数与金额、佣金冲击、整手和隔夜逆回购一律保留。
三种模型的报价、成交量和口径见 closing_window。成交量上限分别为 5% 和 1%。
第一、二次交易均使用收盘价。close 对照只延后第二笔，不按实际交易量削减。

2022 至 2025 年原日历与错日历均从现金重新开始，2026 年也从现金开始并另列最后
49 日的累计表现。2026 年资料已看过，不能再当作独立留出。没有按结果训练或选参。
guarded、exit_budget 和 elastic 的目标规则见 elastic.py。completion 只给 guarded
增加有限期补买与持续卖出，combined 将相同执行规则加到 elastic。所有补单受原预算、
未成交股数和最新风控约束。每个账户独立迭代，成交变少也可能导致更高的现金占比。
pending5 和 buy5 是按第 2 日净值标价的剩余股数，不是损失或占委托总量的比例。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import check_costs

import numpy as np
import pandas as pd

import balanced_study as study
import closing_window as closing
import elastic
import execution_study as execution
import exit_budget as budget
import extension_inputs as additions
import extension_study as extension
import funds
import net_portfolio as net
import repo_cash
import risk_watch as watch
import snapshot_forward as snap
import stock_forward as stock


RULES = (*elastic.RULES, "completion", "combined")
SCENARIOS = (("day", "close"), *((v, k) for v in closing.VIEWS for k in ("five", "one")))
KEY = ["sample", "capital", "cost_bps", "severe", "window", "level", "rule"]


def jobs(sample):
    if sample == "extension":
        for case in study.base.cases("frozen"):
            yield sample, "2026-01-01", str(additions.END.date()), *case
    else:
        for job in study.jobs(sample, rule="elastic"):
            if job[0] in ("review", "jitter_review"):
                yield job


def histories(data):
    # 只截取复算所需的两个日历，前序样本用于复现原股票预测。
    for book, series, plans, example, _ in watch.books(data):
        if example[0] not in ("review", "jitter_frozen"):
            continue
        sample = "regular" if example[0] == "review" else "jitter"
        panel, table, groups, inputs, profiles = book
        pool = funds.append(panel, series)
        state = study.consensus(panel, profiles, "2022-01-01")
        for job in jobs(sample):
            yield (pool, table, groups, state, inputs), plans[1] if plans else None, job
        del pool, panel, table, inputs, profiles, book
    yield from forward(data)


def forward(data, *, overnight=True):
    """按完整的 2026 年历史运行，每次都从零持仓独立开始。"""
    history, _ = stock.histories(data)
    book, _ = snap.load(data)
    past, extra = extension.load(data, snap.FILE), extension.load(data, additions.FILE)
    panel, profiles, inputs = extension.extend(book, past, extra)
    prepared, table = net.prepare(panel, history)
    state = study.consensus(panel, profiles, "2026-01-01")
    days = panel[0].dates
    series, rates = extension.instruments(data, days, extra)
    pool = funds.append(prepared, series)
    plan = rates
    if overnight:
        quotes = rates[1]
        cut = days.searchsorted(snap.END, side="right")
        before = repo_cash.plans(days[:cut], quotes["open"][:cut], overnight=True)
        after = [x for x in repo_cash.plans(days, quotes["open"], overnight=True) if x[0] >= cut]
        plan = (days, quotes, before+after)
    for job in jobs("extension"):
        yield (pool, table, book[1], state, inputs), plan, job


def inventory(book, job, rule):
    pool, table, groups, _, inputs = book
    b, _, _, fs, _ = pool[0]
    _, _, _, cap, fee, tight = job
    args = (fs, table, cap, fee, inputs, b.codes, b.dates, tight)
    if rule in ("elastic", "combined"):
        return elastic.Equity(*args, groups)
    if rule == "exit_budget":
        return budget.Equity(*args, rule)
    if rule not in ("guarded", "completion", "marginal"):
        raise ValueError("Unexpected inventory policy")
    return None


def period(daily, start=0):
    w = np.r_[1., daily.nav+daily.interest][start:]
    if (len(w) < 2 or not (w > 0.).all() or not np.isfinite(w).all()
            or not daily.index.is_monotonic_increasing or not daily.index.is_unique):
        raise ValueError("Incomplete wealth series")
    r = w[1:]/w[:-1]-1.
    return dict(days=len(r), cumulative=w[-1]/w[0]-1., drawdown=(w/np.maximum.accumulate(w)-1.).min(),
                tail=-np.sort(r)[:int(np.ceil(.05*len(r)))].mean(), stock=(daily.stock.iloc[start:]/w[1:]).mean())


def compare(book, plan, job, table, *, scenarios=SCENARIOS, rules=RULES, builder=None, capture=None):
    rows, orders, pending, daily, latest = [], [], [], [], []
    for name, level in scenarios:
        tape = table.view(name) if builder is None else None
        for rule in rules:
            policy = inventory(book, job, rule)
            venue = None if builder is None else builder(table, name, level)
            d, stats, logs, queued = execution.trial(*book, tape, plan, job, level, rule, inventory=policy,
                                                     complete=rule == "combined", venue=venue, explain=capture is not None)
            stats["window"] = name
            tag = {k: stats[k] for k in KEY}
            if capture is not None:
                capture(tag, d)
            full = period(d)
            np.testing.assert_allclose([full["cumulative"], full["drawdown"], full["tail"], full["stock"]],
                                       [stats["total_return"], stats["max_drawdown"], stats["worst_5pct_loss"],
                                        stats["equity_weight"]], rtol=0., atol=1.e-10)
            rows.append(stats)
            orders.append(logs.assign(window=name))
            pending.append(queued.assign(window=name))
            daily.append(d.reset_index().assign(**tag))
            if job[0] == "extension":
                if len(d) != 227 or d.index[177] != snap.END or d.index[-1] != additions.END:
                    raise ValueError("Invalid follow-up boundary")
                latest.append(dict(**tag, **period(d, 178)))
        print(job[0], *job[3:], name, level, flush=True)
    return dict(accounts=pd.DataFrame(rows), orders=pd.concat(orders), pending=pd.concat(pending),
                daily=pd.concat(daily), latest=pd.DataFrame(latest))


def finish(parts, output, *, scenarios=SCENARIOS, rules=RULES, accounts=None):
    tables = {k: pd.concat([p[k] for p in parts if not p[k].empty], ignore_index=True) for k in parts[0]}
    if accounts is None:
        accounts = [j for sample in ("regular", "jitter", "extension") for j in jobs(sample)]
    cases = [(j[0], *j[3:], w, k, r) for j in accounts for w, k in scenarios for r in rules]
    for name, x in tables.items():
        field = {"orders": ["date"], "daily": ["date"], "pending": ["signal_date"]}.get(name, [])
        expected = [t for t in cases if name != "latest" or t[0] == "extension"]
        if (x.duplicated(KEY+field).any() or x.isna().any().any()
                or sorted(x[KEY].drop_duplicates().itertuples(index=False, name=None)) != sorted(expected)):
            raise ArithmeticError("Incomplete closing-window evidence in "+name)
    check_costs(tables["daily"])
    a = tables["accounts"]
    for level, cap in execution.LEVELS.items():
        x = a[a.level == level]
        if (cap is None and x.clipped.any()) or (cap is not None and (x.peak_filled > cap+1.e-9).any()):
            raise ArithmeticError("Closing capacity exceeded")
    if any(j[0] == "extension" for j in accounts) and not tables["latest"].days.eq(49).all():
        raise ArithmeticError("Incomplete follow-up tests")
    study.base.save(tables, output)
    return tables


def run(data, cache, output, fetch=False, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply a cache directory with --fetch or --pack")
    table = closing.read(data) if cache is None else closing.load(data, cache, fetch, pack)
    parts = [compare(book, plan, job, table) for book, plan, job in histories(data)]
    result = finish(parts, output)
    if pack:
        closing.pack(table, data/closing.FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_window")
    opts = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opts.data, opts.cache, opts.output, opts.fetch, opts.pack)
