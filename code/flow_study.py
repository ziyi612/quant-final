"""用同一股票池、风险政策、费用和撮合比较原评分与盘中统计量修正。python run.py --flow。

新增预测的训练期为 2016 至 2019 年。2019 年按当时标签滚动估计作为开发期检查，
之后固定训练样本。另列 2020–2021、2022–2025、2020–2025、换日历及去基金的复验。
2026 年截至 9 月 24 日，单列累计值，不将不足一年的变化外推。不同期间均从现金重开。
guarded 继续用原评分的完整历史，不因本次研究修改。错日历和每月第六日不计逆回购。
日期后移会更换原打分输入。月中并非每次都交易，预测误差统计涵盖全部例行观察日。

estimates 只用新特征的训练结果。signals 是估计覆盖率，evaluation 则使用事后到期收益。
单位预测增量的斜率为截面修正值除以自身均方根与相对收益的乘积均值，非账户收益。
相同长度的复验在每组内按半年区块同步重抽两万次，同时区间近似覆盖本次各时期、
各费率和日历的年化对数收益差。不能校正此前探索或保证后续表现。日线成交确有局限，
另用 --past、--depth 检查事前卖出容量。此处使用全体合格股的日线撮合，不能混用结果。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import check_costs

import numpy as np
import pandas as pd

import balanced_study as study
from breadth_study import save
import extension_study
import family_review
import flow_alpha as alpha
import flow_inputs
import funds
import net_portfolio as net
import resilience_inputs as ri
import snapshot_forward as snap
import stock_forward
import unified


PERIODS = {
    "regular": (("development", "2019-01-01", "2019-12-31"),
                ("bridge", "2020-01-01", "2021-12-31"), ("review", "2022-01-01", "2025-12-31"),
                ("frozen", "2020-01-01", "2025-12-31"), ("prior", "2020-01-01", "2023-12-31"),
                ("no_gold", "2020-01-01", "2025-12-31"), ("no_etf", "2020-01-01", "2025-12-31")),
    "jitter": (("jitter_bridge", "2020-01-01", "2021-12-31"),
               ("jitter_review", "2022-01-01", "2025-12-31"), ("jitter_frozen", "2020-01-01", "2025-12-31")),
    "sixth": (("sixth_review", "2022-01-01", "2025-12-31"),),
    "follow": (("follow", "2026-01-01", str(snap.END.date())),),
}


def source(data, calendar, old):
    if calendar == "follow":
        original, current = snap.load(data)
        panel, profiles = current[:2]
        group = original[1]
        series, rates = extension_study.instruments(data, panel[0].dates, None)
    else:
        entries = ri.load(data, calendar)
        panel, group = ri.panel(entries, calendar)
        profiles = [e[1:] for e in entries]
        del entries
        panel = unified.global_scores(panel)
        series = funds.read(data)
        rates = study.base.cash_plans(data)[0] if calendar == "regular" else None
    prepared, table = net.prepare(panel, old)
    return funds.append(prepared, series), table, group, profiles, rates


def train(data, old, archive):
    history = []
    for calendar in ("regular", "jitter"):
        pool, _, group, _, _ = source(data, calendar, old)
        history.extend(alpha.historical(pool[0], group, archive, calendar))
        del pool
    return history


def forecast(book, calendar, history, archive):
    pool, table, group, profiles, rates = book
    periods = PERIODS[calendar]
    start, end = min(t[1] for t in periods), max(t[2] for t in periods)
    revised, coverage, fit = alpha.augment(pool[0], group, archive, history, start, end)
    measures = alpha.measure(pool[0], revised, start, end)
    if (not fit.last_label.lt(fit.cutoff).all() or not fit.last_label.lt(net.FREEZE).all()
            or not fit.source_fold.ne(fit.target_fold).all() or not coverage.revised.le(coverage.agreed).all()
            or not coverage.agreed.le(coverage.observed).all() or not coverage.observed.le(coverage.eligible).all()
            or coverage.duplicated(["signal_date", "fold"]).any() or not measures.signal_date.lt(measures.maturity).all()):
        raise ArithmeticError("Inconsistent calibration or coverage")
    checks = dict(signals=coverage.assign(calendar=calendar), estimates=fit,
                  evaluation=measures.assign(calendar=calendar))
    return (revised, pool[1]), checks


def jobs(calendar):
    for period in PERIODS[calendar]:
        name = period[0]
        cases = study.base.cases("frozen" if calendar == "follow" else name)
        for case in cases:
            yield (*period, *case)


def validate(path, orders, job, last):
    name, _, _, _, _, severe = job
    check_costs(path, severe)
    if (path.index[-1] != last or (orders.risk_excess > 1.e-10).any()
            or (orders.max_participation > (.025 if severe else .05)+1.e-10).any()
            or not (orders.signal_date < orders.date).all() or not (orders.date < orders.completion).all()
            or orders.completion.max() > last or path.cash.min() < -1.e-10
            or (path.small < -1.e-10).any() or (path.small_two > path.stock+1.e-10).any()
            or (name in ("no_gold", "no_etf") and path.gold.max() > 1.e-10)
            or (name == "no_etf" and path.bond.max() > 1.e-10)):
        raise ArithmeticError("Invalid holdings, schedule or risk limit")
    np.testing.assert_allclose(path.cash, path.cash.shift(fill_value=1.)+path.sold-path.bought-path.trading_cost,
                               rtol=0., atol=1.e-10)
    np.testing.assert_allclose(path.nav, path.stock+path.gold+path.bond+path.cash+path.entitlement.cumsum(),
                               rtol=0., atol=1.e-10)


def compare(book, variant, job):
    return compare_rules(book, {"flow": variant}, job)


def compare_rules(book, variants, job):
    if not variants or "guarded" in variants:
        raise ValueError("Need alternatives to the original portfolio")
    pool, table, group, profiles, rates = book
    panel = pool[0]
    name, start, end, capital, fee, severe = job
    state = study.consensus(panel, profiles, start)
    enabled = {"no_gold": (False, True), "no_etf": (False, False)}.get(name, True)
    key = dict(sample=name, start=start, end=end, capital=capital, cost_bps=fee, severe=severe)
    days = panel[0].dates
    last = days[days.searchsorted(pd.Timestamp(end), side="right")-1]
    rows, daily, values = [], [], []
    for rule, selection in {"guarded": pool, **variants}.items():
        d, t, _ = study.original(selection, table, group, state, start, end, capital, fee, severe, rates, enabled)
        validate(d, t, job, last)
        metrics = study.ledger.describe(d, capital)
        if name == "follow":
            metrics = {k: v for k, v in metrics.items() if "annualized" not in k and not k.endswith("_rf0")}
        rows.append(dict(**key, rule=rule, **metrics, small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
                         two_fraction=d.small_two.sum()/max(d.stock.sum(), 1.e-12), orders=len(t),
                         breaches=int(t.drift_above_one_bp.sum())))
        values.append(d)
        fields = ["nav", "interest", "stock", "gold", "bond", "cash", "bought", "sold", "trading_cost",
                  "entitlement", "small", "small_two"]
        daily.append(d[fields].rename_axis("date").reset_index().assign(**key, rule=rule))
    if any(not values[0].index.equals(path.index) for path in values[1:]):
        raise ArithmeticError("Unpaired execution dates")
    tag = "follow" if name == "follow" else "accounts"
    tables = {tag: pd.DataFrame(rows), "daily": pd.concat(daily, ignore_index=True)}
    if name != "follow":
        changes = []
        for rule, d in zip(variants, values[1:], strict=True):
            tag = {} if tuple(variants) == ("flow",) else {"rule": rule}
            changes.append(dict(**key, **tag, **study.base.compare(values[0], d, capital)))
        tables["comparisons"] = pd.DataFrame(changes)
    return tables


def intervals(daily, *, repetitions=20_000, rules=("flow",)):
    if not len(rules) or len(set(rules)) != len(rules) or "guarded" in rules:
        raise ValueError("Invalid comparison labels")
    result = []
    keep = daily[~daily["sample"].isin(["development", "follow"])]
    periods = keep.groupby(["start", "end"], sort=True)
    keys = ["sample", "capital", "cost_bps", "severe"]
    for (start, end), period in periods:
        gaps, lengths, records = [], [], []
        wanted = pd.period_range(start, end, freq="M")
        for job, pair in period.groupby(keys, sort=True):
            wealth = pair.assign(total=pair.nav+pair.interest).pivot(index="date", columns="rule", values="total")
            if (set(wealth) != {"guarded", *rules} or not (wealth.to_numpy() > 0).all()
                    or not np.isfinite(wealth).all().all()):
                raise ArithmeticError("Invalid pair of accounts")
            for rule in rules:
                ratio = np.log(wealth[rule]/wealth.guarded)
                increments = ratio.diff()
                increments.iloc[0] = ratio.iloc[0]
                by_month = increments.groupby(increments.index.to_period("M"))
                if not by_month.size().index.equals(wanted):
                    raise ArithmeticError("Missing month")
                gaps.append(by_month.sum().to_numpy())
                lengths.append(by_month.size().to_numpy())
                tag = {} if rules == ("flow",) else {"rule": rule}
                records.append(dict(start=start, end=end, **tag, **dict(zip(keys, job, strict=True))))
        point, low, high = family_review.simultaneous(np.column_stack(gaps), np.column_stack(lengths),
                                                     families=periods.ngroups, repetitions=repetitions)
        result.extend(dict(**r, annual_log_gap=p, lower=a, upper=b)
                      for r, p, a, b in zip(records, point, low, high, strict=True))
    return pd.DataFrame(result)


def finish(parts, output):
    names = sorted({k for part in parts for k in part})
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in names}
    tables["estimates"] = tables["estimates"].drop_duplicates(ignore_index=True)
    if tables["estimates"].duplicated(["cutoff", "target_fold", "source", "omit"]).any():
        raise ArithmeticError("Coefficients depend on the evaluation calendar")
    wanted = sorted(job for key in PERIODS for job in jobs(key))
    cols = ["sample", "start", "end", "capital", "cost_bps", "severe"]
    accounts = pd.concat([tables["accounts"], tables["follow"]], ignore_index=True)
    for name in ("guarded", "flow"):
        if sorted(accounts.loc[accounts.rule.eq(name), cols].itertuples(index=False, name=None)) != wanted:
            raise ValueError("Incomplete set of matched portfolios")
    tables["intervals"] = intervals(tables["daily"])
    save(tables, output)
    return tables


def run(data, output):
    archive = flow_inputs.read(data)
    old, _ = stock_forward.histories(data)
    history = train(data, old, archive)
    parts = []
    for calendar in PERIODS:
        book = source(data, calendar, old)
        variant, checks = forecast(book, calendar, history, archive)
        parts.append(checks)
        for job in jobs(calendar):
            parts.append(compare(book, variant, job))
            print(*job, flush=True)
        del variant, book
    return finish(parts, output)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_flow")
    options = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(options.data, options.output)
