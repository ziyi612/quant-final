"""风险预报能否变成更安全的实际持仓。运行 python run.py --risk-action。

以 --past、--depth 的两日方案为起点。使用相同的实际申报限额、出清压力、整手、
两种分时计价、两种参与率、交易费用和隔夜逆回购。close 只按日线风险预报减仓，
intraday 再用盘中共同涨跌，但同样在收盘后才决策。两者只能在原两笔交易以外发出卖单。
减仓规则见 risk_action。年度、股票、黄金配置均不是模型的目标标签。

分别从 2020 年初、2022 年初、2026 年初以现金重开账户。2026 年截至 9 月 24 日，
不使用其余逐笔日期。另对原日历一亿元本金、5 基点费用去掉黄金，两个报价及参与率
均重做交易与风险控制。归因按 portfolio_attribution，period_log 为期间对数收益，
drawdown_log 为峰至谷对数跌幅，tail_mean 为最差 5% 交易日算术平均。未售占比按
所有包含完整五日的清仓起点统计，分母为起点可交易资产。未成交委托不影响实际库存。
不同起点、日历与场景不是独立样本。联合区间只描述本次固定规则，未涵盖既往研究选择。

从原档重建补充输入先按 response_inputs 的说明准备基础数据。然后分别执行
python code/risk_orders.py --early EARLY --pack 和 --recent RECENT --pack。
显式加 --fetch 下载缺少的档案。离线运行不需要原始缓存或联网。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

import balanced_study as study
import bar_execution
from breadth_study import save
import common_risk
import depth_study as depth
from family_review import simultaneous
import flow_study
import order_window
import past_study
import portfolio_attribution
import response_inputs
import risk_action
import risk_path
import snapshot_forward
import window_study


RULES = ("guarded", "close", "intraday", "depth", "depth_close", "depth_intraday")
PAIRS = (("guarded", "depth"), ("guarded", "close"), ("guarded", "intraday"), ("close", "intraday"),
         ("depth", "depth_close"), ("depth", "depth_intraday"), ("depth_close", "depth_intraday"),
         ("guarded", "depth_intraday"))
KEY = ["sample", "capital", "cost_bps", "severe", "window", "level", "funds"]


def forecasts(data):
    days, moves, _ = risk_path.read(data)
    return common_risk.forecast(days, moves, common_risk.fit(days, moves))


def shorten(job):
    name, start, end, *rest = job
    if name == "extension":
        return "follow", start, str(snapshot_forward.END.date()), *rest
    return job


def variants(job):
    yield "both"
    if job[0] in ("bridge", "review", "follow") and job[3:5] == (100_000_000, BPS):
        yield "no_gold"


def cases(period):
    if period == "early":
        source = [job for job in past_study.accounts() if job[0].endswith("bridge")]
    elif period == "recent":
        source = [shorten(job) for calendar in ("regular", "jitter", "extension")
                  for job in window_study.jobs(calendar)]
    else:
        raise ValueError("Unexpected period")
    for job in source:
        for method, level in order_window.SCENARIOS:
            for mode in variants(job):
                yield (job[0], *job[3:], method, level, mode)


def simulate(book, plan, job, market, capacity, archive, method, level, mode, rule):
    if rule not in RULES or mode not in tuple(variants(job)) or (method, level) not in order_window.SCENARIOS:
        raise ValueError("Unknown response comparison")
    pool, table, groups, state, inputs = book
    b = pool[0][0]
    name, start, end, capital, fee, severe = job
    desk = depth.exit_depth.Desk(capacity, b, inputs, level, severe)
    allocation = "depth" if rule.startswith("depth") else "guarded"
    inventory = depth.inventory(book, job, desk, allocation)
    prices = market if method == "average" else None
    venue = bar_execution.Session(market.tape, order_window.execution.LEVELS[level], last=False, pricing=prices,
                                  cents=True)
    if prices is not None:
        prices.reset()
    response = None
    if rule != allocation:
        source = rule.removeprefix("depth_")
        response = risk_action.Continuous(inputs, b.dates, archive, source, auction=venue)
    openings = []
    enabled = (False, True) if mode == "no_gold" else True
    d, t, e = study.original(pool, table, groups, state, start, end, capital, fee, severe, plan, enabled,
                             auction=venue, inventory=inventory, sales=response, explain=True,
                             on_openings=lambda _, units: openings.append(units))
    pnl = portfolio_attribution.summary(d.attrs.pop("attribution"))
    full = pnl.measure.eq("annual_log")
    pnl.loc[full, ["total", *portfolio_attribution.LEGS]] *= len(d)/252.
    pnl.loc[full, "measure"] = "period_log"
    latest = b.dates[b.dates.searchsorted(end, side="right")-1]
    flow_study.validate(d, t, job, latest)
    trades = pd.DataFrame(venue.events)
    if (len(openings) != 1 or len(trades) != 2*len(t)+len(e) or not trades.date.is_unique
            or not trades.date.is_monotonic_increasing or (trades.peak_filled > venue.fraction+1.e-10).any()
            or (prices is not None and prices.count != trades.filled_bars.sum())
            or (mode == "no_gold" and d.gold.abs().max() > 1.e-10)
            or (trades.stage.eq("between") & trades.cash_paid.gt(1.e-10)).any()
            or d.index[-1] > archive[0][-1]):
        raise ArithmeticError("Inconsistent response schedule, budget or execution")
    exits = desk.exits(d, openings[0], b, capital)
    five = exits.dropna(subset=["day5"])
    if len(five) != len(d)-5:
        raise ValueError("Incomplete liquidation checks")
    key = dict(sample=name, capital=capital, cost_bps=fee, severe=severe, window=method, level=level, funds=mode,
               rule=rule)
    stats = study.ledger.describe(d, capital)
    if name == "follow":
        stats = {k: v for k, v in stats.items() if "annualized" not in k and not k.endswith("_rf0")}
    stats.update(extra=len(e), regular=len(t), breaches=int(t.drift_above_one_bp.sum()),
                 defensive_sales=0. if e.empty else e.sold.sum(), mean_unsold=five.day5.mean(),
                 peak_unsold=five.day5.max(), unsold_share=five.day5.sum()/max(five.equity.sum(), 1.e-12),
                 small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
                 two_fraction=d.small_two.sum()/max(d.stock.sum(), 1.e-12))
    report = "follow" if name == "follow" else "accounts"
    columns = ["nav", "interest", "stock", "gold", "bond", "cash", "bought", "sold", "trading_cost",
               "entitlement", "small", "small_two"]
    result = {report: pd.DataFrame([dict(**key, **stats)]), "attribution": pnl.assign(**key),
              "daily": d[columns].rename_axis("date").reset_index().assign(**key)}
    if response is not None:
        checks = pd.DataFrame(response.checks)
        submitted = checks.loc[checks.ordered, "earliest"]
        if (checks.empty or not checks.signal_date.lt(checks.earliest).all() or not checks.signal_date.is_unique
                or not pd.DatetimeIndex(submitted).equals(pd.DatetimeIndex(trades.loc[trades.stage == "between", "date"]))
                or len(submitted) != len(e)):
            raise ArithmeticError("Risk order issued before its forecast")
        checks["sold"] = 0.
        if len(e):
            checks.loc[checks.ordered, "sold"] = e.sold.to_numpy()
            np.testing.assert_allclose(d.loc[e.date, "sold"], e.sold, rtol=0., atol=1.e-10)
        result["checks"] = checks.assign(**key)
    return result


def trials(data, period, market, capacity, archive):
    source = past_study if period == "early" else window_study
    for book, plan, original in source.histories(data):
        if original[0].endswith("development"):
            continue
        job = shorten(original)
        for method, level in order_window.SCENARIOS:
            for mode in variants(job):
                for rule in RULES:
                    yield simulate(book, plan, job, market, capacity, archive, method, level, mode, rule)
            print(job[0], *job[3:], method, level, flush=True)


def bounds(daily, *, repetitions=20_000):
    rows = []
    for period, start, stop in (("bridge", 2020, 2021), ("review", 2022, 2025)):
        members = daily[daily["sample"].str.removeprefix("jitter_").eq(period)]
        if members.empty:
            continue
        labels, values, sizes = [], [], []
        for tag, curves in members.groupby(KEY):
            wide = curves.assign(wealth=curves.nav+curves.interest).pivot(index="date", columns="rule", values="wealth")
            months = wide.index.to_period("M")
            if (not months.unique().equals(pd.period_range(str(start)+"-01", str(stop)+"-12", freq="M"))
                    or not (wide.to_numpy() > 0).all() or not np.isfinite(wide).all().all() or set(wide) != set(RULES)):
                raise ValueError("Unmatched wealth paths")
            change = np.log(wide/wide.shift(fill_value=1.))
            totals = change.groupby(months).sum()
            length = change.groupby(months).size()
            for a, b in PAIRS:
                delta = totals[b]-totals[a]
                annual = delta.groupby(delta.index.year).sum()
                labels.append(dict(**dict(zip(KEY, tag, strict=True)), reference=a, alternative=b,
                                   positive_years=int((annual > 0).sum()), years=len(annual)))
                values.append(delta.to_numpy())
                sizes.append(length.to_numpy())
        point, low, high = simultaneous(np.column_stack(values), np.column_stack(sizes),
                                        repetitions=repetitions, families=2)
        rows.extend(dict(**k, annual_log_change=p, lower=a, upper=b)
                    for k, p, a, b in zip(labels, point, low, high, strict=True))
    return pd.DataFrame(rows)


def differences(accounts):
    rows = []
    for key, matched in accounts.groupby(KEY):
        before = matched.set_index("rule")
        for a, b in PAIRS:
            columns = ["total_return", "max_drawdown", "worst_5pct_loss", "equity_weight", "small_fraction",
                       "gold_weight", "mean_turnover", "mean_unsold", "peak_unsold", "unsold_share"]
            if "annualized_return" in accounts:
                columns.extend(["annualized_return", "sharpe_rf0"])
            diffs = {field: before.at[b, field]-before.at[a, field] for field in columns}
            safer = diffs["max_drawdown"] >= 0. and diffs["worst_5pct_loss"] <= 0.
            gain = diffs["total_return"] > 0. and diffs.get("sharpe_rf0", 1.) > 0.
            rows.append(dict(**dict(zip(KEY, key, strict=True)), reference=a, alternative=b, **diffs,
                             financial=safer and gain))
    return pd.DataFrame(rows)


def finish(items, output, periods):
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in items.items()}
    expected = {key+(arm,) for period in periods for key in cases(period) for arm in RULES}
    check = pd.concat([tables[k] for k in ("accounts", "follow") if k in tables], ignore_index=True)
    cols = KEY+["rule"]
    if (set(check[cols].itertuples(index=False, name=None)) != expected or len(check) != len(expected)
            or len(tables["attribution"]) != 3*len(expected)
            or tables["daily"].duplicated(cols+["date"]).any() or tables["checks"].duplicated(cols+["index"]).any()):
        raise ArithmeticError("Incomplete response experiments")
    a = tables["attribution"]
    matched = a[a.measure.eq("period_log")].merge(check, on=cols, validate="1:1")
    np.testing.assert_allclose(np.expm1(matched.total), matched.total_return, atol=1.e-10, rtol=1.e-10)
    tables["intervals"] = bounds(tables["daily"])
    tables["changes"] = differences(tables["accounts"])
    if "follow" in tables:
        tables["follow_changes"] = differences(tables["follow"])
    save(tables, output)
    return tables


def run(data, output, *, sources=None, pack=False, fetch=False):
    if not sources and (pack or fetch):
        raise ValueError("Specify raw market data")
    if not sources:
        sources = {"early": None, "recent": None}
    archive, items = forecasts(data), {}
    for period, cache in sources.items():
        market, capacity = (response_inputs.read(data, period) if cache is None else
                            response_inputs.raw(data, cache, fetch, period=period, record=pack))
        for tables in trials(data, period, market, capacity, archive):
            for name, frame in tables.items():
                items.setdefault(name, []).append(frame)
        if pack:
            response_inputs.pack(data, period, market, capacity)
        del market, capacity
    return finish(items, output, sources)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--early", type=Path)
    parser.add_argument("--recent", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    sources = {k: getattr(args, k) for k in response_inputs.FILES if getattr(args, k) is not None}
    suffix = "_"+next(iter(sources)) if len(sources) == 1 else ""
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output or root/("results_risk_action"+suffix), sources=sources,
            fetch=args.fetch, pack=args.pack)
