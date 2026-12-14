"""三个独立出资、按月轮流更新的股票和基金账户。python code/tranches.py。

沿用 staggered.py 的隔离资金思路，扩展到三板、股票基金共用账户和逐段限量撮合。
月末、第六个交易日、15 日后第三个交易日三个信号各分配约三分之一的总本金。
以元为单位取整，余数留给第三份。
保留总本金对应的选股名额，避免把资金规模和选股只数绑在一起。子账户均为从零
开始的完整股票、ETF 和现金账户，只在每月相应的信号后连续两天执行，禁用额外
的月中信号。各自撮合、计费、管理现金和残余库存。到期不在子账户间再平衡。
验证每次下单日没有重合，因此同一天不能让两笔交易重复用同一股票的容量。

guarded 保留原月中机制，monthly、sixth 和 late 分别用全本金按单一月度日历复算。
split 才是资金合并后的结果。迟启动的子账户此前只持无息现金。合并时按各自初始本金
加权累计财富，不对收益率、夏普或回撤直接取平均。有效股票只数在同一证券跨账户
合并后再按实际市值算。市值组以各子账户最近一次信号的合格池为准。
original 沿用原撮合，盘中与尾盘使用 bar_study 的分时规则。所有组只用隔夜回购，
提前排除各自两次委托日，防止按月末指定的期限与其他交易日冲突。
单独在 execution.csv 记录分时成交受限的两种账户。无分时限额的 original 没有同口径的削减比例。
不让分账新增杠杆或抬高单日参与率，不保证出现极端行情时组合风险一定降低。

数据和日历已在此前研究中使用。固定使用没有交易日重叠的三种日历，不按收益选日。
python code/tranches.py CACHE --fetch --pack 可在 bar_study 已打包后重建增量报价。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

import balanced_study as study
import bar_inputs
import bar_study
import execution_study as execution
import funds
import net_portfolio as net
import resilience_inputs as ri
import rotation
import unified


CLOCKS = ("monthly", "sixth", "late")
INPUTS = ("regular", "sixth", "late")
FILE = "staggered_capacity.npz"
KEY = ["sample", "capital", "cost_bps", "severe", "window", "level"]


def cases():
    for cap, fee, severe in study.base.cases("frozen"):
        yield ("frozen", cap, fee, severe, "original", "base")
        yield ("review", cap, fee, severe, "original", "base")
        for window, level in bar_study.SCENARIOS:
            yield ("review", cap, fee, severe, window, level)


def seed(capital):
    if not isinstance(capital, (int, np.integer)) or capital < 3:
        raise ValueError("Need three separately funded sleeves")
    amount = capital//3
    return amount, amount, capital-2*amount


def ensure_independent(schedules):
    if len(schedules) != 3:
        raise ValueError("Expected three schedules")
    dates = []
    months = None
    for x in schedules:
        a, b, c = (pd.DatetimeIndex(x[k]) for k in ("signal_date", "date", "completion"))
        period = b.to_period("M")
        if (not len(x) or not a.is_monotonic_increasing or not a.is_unique or not (a < b).all()
                or not (b < c).all() or not period.is_unique or not c.to_period("M").equals(period)
                or (months is not None and not months.equals(period))):
            raise ValueError("Missing monthly trades or incompatible time order")
        months = period
        dates.extend(b)
        dates.extend(c)
    if len(set(dates)) != len(dates):
        raise ValueError("Multiple accounts using the same session capacity")


@dataclass
class Account:
    path: pd.DataFrame
    schedule: pd.DataFrame
    stocks: csr_matrix
    logs: pd.DataFrame
    capital: int


class Portfolio(study.Reference):
    def append(self, units):
        if not self.units:
            self.sparse = []
        self.sparse.append(csr_matrix(units[:-2].reshape(1, -1)))
        super().append(units)

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        self.sparse.append(csr_matrix(final[0][:-2].reshape(1, -1)))


def account(book, plan, case, mode, tape, *, part=None):
    sample, total, fee, severe, window, level = case
    cap = total if part is None else part
    begin = "2020-01-01" if sample == "frozen" else "2022-01-01"
    pool, table, group, state, inputs = book
    (b, main, mid, fs, quotes), series = pool
    if mode != "guarded":
        pool = (b, main, [], fs, quotes), series
    control = Portfolio(series, fs, table, cap, fee, True, severe)
    control.marks, control.equity.n = b.marks, unified.count(total)
    venue = None if window == "original" else bar_study.venue(tape, window, level)
    pending = execution.Tracker(inputs, venue, False)
    control.sales, cash = pending, plan[1]
    d, t = rotation.account(pool, group, state, begin, "2025-12-31", cap, fee, severe, cash, model="net",
                            joint=control, buy_policy=control.reserve, between=pending, auction=venue, roster_capital=total)
    control.measure(b.marks, d, t)
    d["small"] = np.asarray(control.positions)[:, 1]
    ix = b.dates.get_indexer(d.index)
    units = vstack(control.sparse[1:], format="csr")
    rows, cols = units.nonzero()
    units.data *= b.marks[ix[rows], cols]
    if ((ix < 0).any() or (np.diff(ix) != 1).any() or d.cash.min() < -1.e-10
            or (t.risk_excess > 1.e-10).any() or (t.selected > unified.count(total)).any()
            or t.max_participation.max() > (.025 if severe else .05)+1.e-10 or (units.data < 0.).any()):
        raise ArithmeticError("Invalid account or stock budget")
    np.testing.assert_allclose(units.sum(axis=1).A1, d.stock, rtol=0., atol=1.e-10)
    logs = pd.DataFrame() if venue is None else pd.DataFrame(venue.events)
    if venue is not None:
        if (len(logs) != 2*len(t) or logs.peak_filled.max() > venue.fraction+1.e-9 or not logs.date.is_unique
                or len(pending.audit(b.dates, t, severe))):
            raise ArithmeticError("Extra or overlapping executions")
    return Account(d, t, units, logs, cap)


def audit(d, stocks):
    if (not len(d) or not d.index.is_unique or not d.index.is_monotonic_increasing
            or d.isna().any().any() or d.cash.min() < -1.e-10 or (d.stock < -1.e-10).any()
            or (d.small > d.stock+1.e-10).any() or (d.small < -1.e-10).any()):
        raise ArithmeticError("Unfunded or inconsistent account")
    np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(d.nav, d.cash+d.stock+d.gold+d.bond+d.entitlement.cumsum(), rtol=0., atol=1.e-10)
    np.testing.assert_allclose(stocks.sum(axis=1).A1, d.stock, rtol=0., atol=1.e-10)
    second = stocks.multiply(stocks).sum(axis=1).A1
    effective = np.divide(d.stock.to_numpy()**2, second, out=np.zeros_like(second), where=second > 1.e-20)
    return d.assign(effective_stocks=effective)


def combine(accounts, dates, total):
    ensure_independent([a.schedule for a in accounts])
    if (any(a.capital <= 0 for a in accounts) or sum(a.capital for a in accounts) != total
            or not dates.is_monotonic_increasing or not dates.is_unique):
        raise ValueError("Inconsistent funding or calendar")
    weights, wealth = [], []
    for a in accounts:
        n = len(dates)-len(a.path)
        if (n < 0 or not a.path.index.equals(dates[n:]) or not a.path.columns.equals(accounts[0].path.columns)
                or a.stocks.shape != (len(a.path), accounts[0].stocks.shape[1])):
            raise ValueError("Misaligned stock history")
        x = a.path.reindex(dates, fill_value=0.)
        x.loc[dates[:n], ["nav", "cash"]] = 1.
        weight = a.capital/total
        wealth.append(weight*x)
        empty = csr_matrix((n, a.stocks.shape[1]))
        weights.append(weight*vstack([empty, a.stocks], format="csr"))
    return audit(sum(wealth), sum(weights))


def prepare(data):
    calibration = []
    series, reports = funds.read(data), study.disclosures.read(data)
    tickers = None
    for sample in ("crisis", "archive", *INPUTS):
        entries = ri.load(data, sample)
        panel, groups = ri.panel(entries, sample)
        profiles = [item[1:] for item in entries]
        del entries
        panel = unified.global_scores(panel)
        if sample not in ("sixth", "late"):
            calibration.append(net.historical(panel))
        if sample in ("crisis", "archive"):
            del panel
            continue
        inputs = ri.read(data, sample, panel, reports)
        prepared, table = net.prepare(panel, pd.concat(calibration, ignore_index=True))
        pool = funds.append(prepared, series)
        if tickers is not None and not np.array_equal(tickers, panel[0].codes):
            raise ArithmeticError("Stock code order changed between schedules")
        tickers = panel[0].codes
        yield sample, pool, table, groups, profiles, inputs
        del panel, pool, prepared, inputs, profiles


def finish(accounts, output):
    daily, summary, schedules, comparisons, fills = [], [], [], [], []
    if set(accounts) != set(cases()):
        raise ValueError("Missing account setting")
    for case, by in accounts.items():
        tag = dict(zip(KEY, case, strict=True))
        total = tag["capital"]
        dates = by["guarded"].path.index
        if set(by) != {"guarded", *CLOCKS, *("part_"+c for c in CLOCKS)}:
            raise ValueError("Missing sleeve")
        merged = [by["part_"+c] for c in CLOCKS]
        paths = {"split": combine(merged, dates, total)}
        for name, a in by.items():
            if name == "guarded" or name in CLOCKS:
                x = a.path.reindex(dates, fill_value=0.)
                n = len(dates)-len(a.path)
                if n < 0 or not dates[n:].equals(a.path.index):
                    raise ValueError("Incomplete benchmark")
                x.loc[dates[:n], ["nav", "cash"]] = 1.
                positions = vstack([csr_matrix((n, a.stocks.shape[1])), a.stocks], format="csr")
                paths[name] = audit(x, positions)
            t = a.schedule[["signal_date", "date", "completion", "selected", "stock_target", "turnover",
                            "max_participation", "risk_excess", "post_trade_excess"]]
            schedules.append(t.assign(**tag, rule=name, funded=a.capital))
        for name, d in paths.items():
            rows = merged if name == "split" else [by[name]]
            record = dict(**tag, rule=name, **study.ledger.describe(d, total),
                          effective_stocks=d.effective_stocks.mean(),
                          small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12))
            if tag["window"] != "original":
                logs = pd.concat([a.logs.assign(amount=a.capital) for a in rows])
                if logs.date.duplicated().any():
                    raise ArithmeticError("Same day used twice")
                metric = dict(**tag, rule=name)
                for side in ("buy", "sell"):
                    requested = logs["requested_"+side]@logs.amount
                    metric["share_"+side+"_cut"] = (logs[side+"_cut"]@logs.amount)/max(1.e-12, requested)
                fills.append(metric)
            summary.append(record)
            daily.append(d.reset_index().assign(**tag, rule=name))
            if name != "split":
                diff = study.base.compare(d, paths["split"], total)
                comparisons.append(dict(**tag, reference=name, **diff))
    tables = dict(accounts=pd.DataFrame(summary), daily=pd.concat(daily, ignore_index=True),
                  comparisons=pd.DataFrame(comparisons), scheduled=pd.concat(schedules, ignore_index=True),
                  execution=pd.DataFrame(fills))
    if (len(summary) != 5*len(accounts) or len(comparisons) != 4*len(accounts)
            or len(fills) != 5*sum(case[4] != "original" for case in accounts)
            or tables["execution"].duplicated(KEY+["rule"]).any()
            or tables["daily"].duplicated(KEY+["rule", "date"]).any()
            or tables["scheduled"].duplicated(KEY+["rule", "date"]).any()):
        raise ArithmeticError("Incomplete funding comparison")
    study.base.save(tables, output)
    return tables


def run(data, cache, output, fetch=False, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply source directory with --fetch or --pack")
    if cache is None:
        tape = bar_inputs.combine(bar_inputs.read(data), bar_inputs.read(data, FILE))
    else:
        tape = bar_inputs.load(data, cache, fetch, pack)
    accounts = {case: {} for case in cases()}
    plans = study.base.cash_plans(data)
    for i, (sample, pool, table, group, profiles, inputs) in enumerate(prepare(data)):
        mode = CLOCKS[i]
        for case in accounts:
            start = "2020-01-01" if case[0] == "frozen" else "2022-01-01"
            state = study.consensus(pool[0], profiles, start)
            book = pool, table, group, state, inputs
            if sample == "regular":
                accounts[case]["guarded"] = account(book, plans, case, "guarded", tape)
            accounts[case][mode] = account(book, plans, case, mode, tape)
            accounts[case]["part_"+mode] = account(book, plans, case, mode, tape, part=seed(case[1])[i])
            print(mode, *case, flush=True)
        del book, pool, profiles, inputs
    result = finish(accounts, output)
    if pack:
        bar_inputs.supplement(tape, bar_inputs.read(data), data/FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_staggered")
    opts = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opts.data, opts.cache, opts.output, opts.fetch, opts.pack)
