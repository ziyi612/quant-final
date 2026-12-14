"""不改原股票与 ETF 交易的现金调度及保护实验。离线运行 python run.py --funded。

先复算 Guarded 的 2020 至 2025 年账户和独立的 2026 年账户。两个时期分别有三种
本金与成本设置。额外一日逆回购的排期、利率门槛、原日历还原和五种压力见 cash_dates。
每一组都保留原回购方案的对照。在延迟回款实验中，对照也延迟全部回购回款。
cash 全部保留新增净利息。保护组最多只花截至前一天已经收到的新增净利息，并再留
一次最大隔夜回购费用。不动用原利息、分红、交割所得或未到期收益，不卖出期权。
在模拟的到期与成交条件下每笔新增逆回购净收入非负，且所有新增本金均在期末前解锁。
按日扣费会有资金波动，期权浮盈也可能回吐，不能由此保证回撤或风险调整收益改善。
与全部新增净利息留作现金的差额，才是购买保险本身的收益或成本。

保护的共同冲击信号、订单与对照分别见 tail_pressure 和 income_cover。所有规则沿用
同样的股票交易日历、持仓与黄金资产。不将压力场景当成独立样本。2026 年和原样本
都已用于前期研究。最新 49 日沿用 2026 年已建持仓与保护，不将短期收益折算成年率。

也可在 python run.py --order-window 后执行 python code/cash_protection.py --intraday，
改用普通日历的两日分段账户。排除未配置回购的错日历和月内临时交易，资金时间线
不适用这些情形。--intraday 可给出其他相同列名、日期和规则的分时复算结果目录。
python code/cash_protection.py --intraday results_depth --holdings depth --output results_depth_funded
按分时退出量控制持仓并沿用两日委托。只选两个交易日的账户，不借用后面几天可能补单的现金。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import cash_dates
import funds
import income_cover as cover
import option_cover
import option_extension
import risk_watch
import tail_pressure
import window_study as window


def book_cases(data):
    """独立重建基础账户，避免依赖本机上次运行生成的文件。"""
    series_flags = None
    for book, series, plans, job, _ in risk_watch.books(data):
        if job[0] != "frozen":
            continue
        panel, table, group, inputs, profiles = book
        if series_flags is None:
            series_flags = tail_pressure.observations(panel).all_shock
        state = risk_watch.study.consensus(panel, profiles, job[1])
        yield (funds.append(panel, series), table, group, state, inputs), plans[0], job, series_flags
        if job[-1]:
            break
    flags = None
    for book, plan, job in window.forward(data, overnight=False):
        if flags is None:
            flags = tail_pressure.observations(book[0][0]).all_shock
        yield book, plan, job, flags


def nominal(data):
    for book, plan, job, flags in book_cases(data):
        prepared, table, group, state, _ = book
        label, start, end, capital, fee, severe = job
        path, orders, _ = risk_watch.study.original(prepared, table, group, state, start, end, capital, fee,
                                                    severe, plan, True)
        if not (orders.risk_excess <= 1.e-10).all() or orders.drift_above_one_bp.isna().any():
            raise ArithmeticError("Unapproved positions")
        dates = pd.DatetimeIndex(orders.date).union(orders.completion).sort_values()
        yield (label, "daily", "model", capital, fee, severe), path, dates, flags.loc[path.index]


HOLDINGS = ("guarded", "elastic", "reserve", "depth")


def intraday(data, source, holdings="guarded"):
    if holdings not in HOLDINGS:
        raise ValueError("Expected a two-day execution rule")
    daily = pd.read_csv(source/"daily.csv", parse_dates=["date"])
    orders = pd.read_csv(source/"orders.csv", parse_dates=["date"])

    def subset(x):
        return x[x.rule.eq(holdings) & x["sample"].isin(["review", "extension"])]

    queue = subset(orders).groupby(cover.KEY)
    for sample, group in subset(daily).groupby("sample"):
        kind = "regular" if sample == "review" else "extension"
        flags = tail_pressure.source(data, kind).all_shock
        for key, part in group.groupby(cover.KEY):
            path = part.set_index("date")
            events = queue.get_group(key)
            if (len(events) % 2 or not events.stage.iloc[::2].eq("first").all()
                    or not events.stage.iloc[1::2].eq("next_close").all()):
                raise ValueError("Unsupported order schedule")
            yield key, path, pd.DatetimeIndex(events.date), flags.loc[path.index]


def schedule(path, orders, expected, capital):
    if (not path.index.equals(expected) or orders.has_duplicates
            or not orders.is_monotonic_increasing or not orders.isin(path.index).all() or not len(orders)
            or len(orders) % 2 or not np.all(np.diff(path.index.get_indexer(orders))[::2] == 1)):
        raise ValueError("Missing daily records, unaligned dates or incomplete two-day mandate")
    half, after_two = cash_dates.repo.calendar(path.index)
    indices = path.index.get_indexer(orders)
    # 只支持半月开头的连续两天。漏掉整月调仓或跨半月的补单会使空档假设失效。
    begins = np.r_[True, half[1:] != half[:-1]]
    if (after_two[indices].any() or not begins[indices[::2]].all()
            or not np.array_equal(half[indices[::2]], half[indices[1::2]])
            or not path.index[begins & (path.index.day <= 15)].isin(orders[::2]).all()):
        raise ValueError("Orders do not follow the regular schedule")
    cover.account_flow(path, capital)
    return path.index.isin(orders)


def audit(path, orders, flags, expected, capital):
    if not path.index.equals(flags.index):
        raise ValueError("Misaligned warning calendar")
    return schedule(path, orders, expected, capital), tail_pressure.active(flags, 0)


def controls(path, capital, calendar, blocked, intraday_only):
    for late in (False, True):
        base = cash_dates.original(path, capital, calendar, blocked, intraday=intraday_only, late=late)
        old = path.assign(interest=base.nav-base.base_nav)
        for stress in cash_dates.SCENARIOS:
            if (stress in ("late", "joint")) == late:
                ledger, requests = cash_dates.increments(path, base, capital, calendar, blocked, stress)
                yield stress, old, ledger, requests


def score(wealth, original, tag, log, extra, start=0):
    stats = cover.describe(wealth, start)
    before = cover.describe(original, start)
    delta = extra.iat[-1]-(extra.iat[start-1] if start else 0.)
    effect = 0. if log is None else log.pnl.iat[-1]-(log.pnl.iat[start-1] if start else 0.)
    paid = 0. if log is None else log.paid.iloc[start:].sum()
    credit = 0. if log is None else log.credited.iloc[start:].sum()
    prior = 0. if log is None or not start else log.mark.iat[start-1]
    end = 0. if log is None else log.mark.iat[-1]
    if abs(effect-(credit-paid+end-prior)) > 1.e-4 or (not start and delta+effect < -.01):
        raise ArithmeticError("Unreconciled insurance or released cash")
    joint = (stats["total_return"] > before["total_return"] and stats["sharpe_rf0"] > before["sharpe_rf0"]
             and stats["max_drawdown"] >= before["max_drawdown"] and stats["worst_5pct_loss"] <= before["worst_5pct_loss"])
    return dict(**tag, **stats, **{"base_"+k: v for k, v in before.items() if k != "days"},
                interest_gain=delta, paid=paid, credited=credit, opening_mark=prior, end_mark=end,
                insurance_effect=effect, net_effect=effect+delta, joint=joint)


def verify_log(log, base, ledger, capital):
    cumulative = log.paid.cumsum()
    difference = (log.wealth-base)*capital
    np.testing.assert_allclose(difference, ledger.surplus+log.pnl, rtol=0., atol=.001)
    if ((ledger.free-cumulative < -.01).any() or (ledger.closing-cumulative < -.01).any()
            or (cumulative > ledger.surplus.clip(lower=0.)+.01).any()
            or (difference < -cash_dates.repo.CEILING*cash_dates.FEE-.01).any()):
        raise ArithmeticError("Protection uses resources of original portfolio")


def run(data, output, *, source=None, cases=None, holdings="guarded"):
    if holdings not in HOLDINGS or (holdings != "guarded" and (source is None or cases is not None)):
        raise ValueError("Need the intraday ledger for a change of holdings")
    calendar = cash_dates.calendars(data)
    markets = {False: option_cover.load(data), True: option_extension.load(data)}
    chains, seen = {}, set()
    scores, latest, logs, orders = [], [], [], []
    if cases is None:
        cases = nominal(data) if source is None else intraday(data, source, holdings)
    for key, path, queue, flags in cases:
        sample, method, level, capital, fee, severe = key
        future, bars = sample == "extension", method != "daily"
        expected = markets[future]["IO"].index
        if sample == "review":
            expected = expected[expected >= "2022-01-01"]
        if (key in seen or (bars != (source is not None))
                or sample not in (("review", "extension") if bars else ("frozen", "extension"))
                or (method, level) not in (("daily", "model"), ("average", "one"), ("average", "five"),
                                           ("adverse", "one"), ("adverse", "five"))
                or (capital, fee, severe) not in option_cover.study.base.cases("frozen")):
            raise ValueError("Invalid comparison account")
        seen.add(key)
        blocked, alarm = audit(path, queue, flags, expected, capital)
        for stress, old, ledger, requests in controls(path, capital, calendar[future, bars], blocked, bars):
            tag = dict(zip(cover.KEY, key, strict=True), stress=stress)
            if holdings != "guarded":
                tag["holdings"] = holdings
            orders.append(requests.assign(**tag))
            original = old.nav+old.interest
            cash = original+ledger.surplus/capital
            traces = ledger.assign(base=original, cash=cash, alarm=alarm, committed=blocked)

            def record(label, wealth, log=None):
                case = dict(**tag, rule=label)
                scores.append(score(wealth, original, case, log, ledger.surplus))
                if future:
                    latest.append(score(wealth, original, case, log, ledger.surplus, 178))
                traces[label] = wealth

            record("cash", cash)
            for product in cover.INDICES:
                if (sample, product) not in chains:
                    chains[sample, product] = cover.chain(markets[future], expected, product)
                stream = chains[sample, product]
                for timing in cover.TERMS:
                    for adverse in (False, True):
                        label = product+"_"+timing+("_adverse" if adverse else "")
                        log = cover.protect(old, stream, alarm, capital, timing, adverse, surplus=ledger.surplus)
                        verify_log(log, original, ledger, capital)
                        record(label, log.wealth, log)
            logs.append(traces.reset_index().assign(**tag))
        print(*key, flush=True)
    tables = dict(accounts=pd.DataFrame(scores), latest=pd.DataFrame(latest),
                  daily=pd.concat(logs, ignore_index=True), orders=pd.concat(orders, ignore_index=True))
    n = len(list(option_cover.study.base.cases("frozen")))*(2 if source is None else 8)
    identity = cover.KEY+["stress"]
    if (len(seen) != n or len(scores) != n*45 or len(latest) != n*45//2
            or any(x.duplicated(identity+[("rule" if k in ("accounts", "latest") else "date")]).any()
                   for k, x in tables.items())):
        raise ArithmeticError("Incomplete funded comparison")
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--intraday", type=Path, nargs="?", const=root/"results_order_window")
    parser.add_argument("--holdings", choices=HOLDINGS, default="guarded")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = root/("results_funded" if args.intraday is None else "results_funded_bars")
    if args.holdings != "guarded":
        if args.intraday is None:
            parser.error("--holdings needs --intraday with the two-day portfolio ledger")
        dest = root/("results_"+args.holdings+"_funded")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output or dest, source=args.intraday, holdings=args.holdings)
