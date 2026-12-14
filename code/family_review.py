"""配对复核。不选股，不调整参数，不改变任何账户。

默认复核早期六项研究。python code/family_review.py --candidates 另对 diversified、
matched、reallocate、expiry、earnings、invariant、losses、swaps、elastic、marginal 与 Guarded 的 80 项比较同时复核。
该模式需先分别运行 run.py 的十项同名选项。
两次复核的检验集合不同，不能把这些区间解释为覆盖所有尝试的完整置信区间。

先在项目根目录分别运行 python run.py 后接 --resilience、--rotation、--crossfit、
--net、--joint 和 --guarded。用默认结果目录时运行 python code/family_review.py 即可。
输出 results_review/comparison.csv、yearly.csv、sensitivity.csv 和 validation.json。
若改过目录，每种方法可用相应的 --名称 路径参数指定，输出由 --output-dir 指定。

先在每条相同起点的账户内作净值对数差，保留第一天、全部交易成本和实际现金收益。
同一期间的所有策略与资金规模同步重抽连续 6 个月的配对差，使用重抽结果的最大绝对
标准化偏差给出同时区间。四个起止区间间按 Bonferroni 分配 5% 的总误差预算。
假定区块近似可交换。区间是有限样本近似，默认覆盖 52 项比较（含 8 项 guarded 与 joint 的配对），
不覆盖此前的因子搜索、研究者反复看过行情、数据版本修订和实盘执行偏差。
删去最好月份或年份只衡量现有净值路径的集中度，未重新运行交易。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import research
from breadth_study import save

RULES = ("resilience", "rotation", "crossfit", "net", "joint", "guarded")
CANDIDATES = ("diversified", "matched", "reallocate", "expiry", "earnings", "invariant", "losses", "swaps", "elastic", "marginal")
PERIODS = {"course": (2018, 2025), "bridge": (2020, 2021), "frozen": (2020, 2025), "review": (2022, 2025)}
COSTS = ((BPS, False), (BPS, True))
METRICS = ("annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss")
REPS = 20000


def simultaneous(log_gap, lengths, *, seed=53, repetitions=REPS, families=len(PERIODS)):
    """同批重抽半年区块。各列可有不同的有效日数，families 是共享误差预算的时期数。"""
    if (log_gap.ndim != 2 or not log_gap.shape[1] or len(log_gap) < 12 or len(log_gap) % 6
            or not np.isfinite(log_gap).all() or lengths.shape not in ((len(log_gap),), log_gap.shape)
            or not isinstance(families, int) or families < 1 or repetitions < 2
            or not np.all(np.isfinite(lengths) & (lengths > 0))):
        raise ValueError("Expected aligned monthly log changes and day counts")
    n = len(log_gap)
    point = 252*log_gap.sum(0)/lengths.sum(0)
    block = np.lib.stride_tricks.sliding_window_view(log_gap, 6, axis=0).sum(2)
    days = np.lib.stride_tricks.sliding_window_view(lengths, 6, axis=0).sum(-1)
    ix = np.random.default_rng(seed).integers(len(block), size=(repetitions, n//6))
    if lengths.ndim == 1:
        sim = 252*block[ix].sum(1)/days[ix].sum(1)[:, None]
    else:
        counts = np.zeros((repetitions, len(block)))
        np.add.at(counts, (np.arange(repetitions)[:, None], ix), 1.)
        sim = 252*(counts@block)/(counts@days)
    se = sim.std(0, ddof=1)
    active = se > 1e-12
    standardized = np.divide(sim-sim.mean(0), se, out=np.zeros_like(sim), where=active)
    critical = np.quantile(np.abs(standardized).max(1), 1-.05/families)
    width = np.where(active, critical*se, 0.)
    return point, point-width, point+width


def wealth(path, rule, period, cost, severe):
    if cost != BPS or not path.cost_bps.eq(BPS).all():
        raise ValueError("Only the fixed trading rate is eligible")
    use = (path.rule.eq(rule) & path["sample"].eq(period) & path.cost_bps.eq(cost)
           & path.severe.eq(severe))
    frame = path.loc[use].set_index("date")
    dates = frame.index
    start, end = PERIODS[period]
    expected = pd.period_range(str(start)+"-01", str(end)+"-12", freq="M")
    if (not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans
            or not dates.to_period("M").unique().equals(expected)
            or not frame.capital.eq(300_000_000 if severe else 100_000_000).all()
            or not frame.trading_cost.ge(0.).all() or not frame.cash.ge(-1e-10).all()):
        raise ValueError("Incomplete or misaligned equity curves")
    nav = frame.nav+frame.interest
    if not np.isfinite(nav).all() or not nav.gt(0.).all():
        raise ValueError("Invalid closing values")
    return nav


def statistics(values):
    r = values/np.r_[1., values[:-1]]-1
    metrics = research.performance(r, r)
    return {key: metrics["daily_cvar95_loss" if key == "worst_5pct_loss" else key] for key in METRICS}


def compare(paths, period, *, candidates=False):
    rows, years, sensitivity, paths_by_fee = [], [], [], {}
    dates = None
    changes = []
    if candidates:
        pairs = [(r, "guarded") for r in CANDIDATES]
    else:
        pairs = [(r, "unified") for r in (RULES[2:] if period == "frozen" else RULES)]
        pairs.append(("guarded", "joint"))
    for rule, reference in pairs:
        source = paths[rule]
        control = paths[reference] if reference == "joint" else source
        for fee, severe in COSTS:
            x = wealth(control, reference, period, fee, severe)
            y = wealth(source, rule, period, fee, severe)
            if dates is None:
                dates = x.index
            if not dates.equals(y.index) or not dates.equals(x.index):
                raise ValueError("Cannot pair different trading days")
            old = paths_by_fee.setdefault((reference, fee, severe), x.to_numpy())
            np.testing.assert_allclose(x.to_numpy(), old, rtol=0, atol=2e-9)
            before, after = statistics(old), statistics(y.to_numpy())
            key = dict(sample=period, rule=rule, reference=reference, cost_bps=fee, severe=severe)
            delta = {k+"_change": after[k]-before[k] for k in METRICS}
            baseline = {"old_"+k: v for k, v in before.items()}
            rows.append(dict(**key, **baseline, **after, **delta))
            gap = np.diff(np.log(y.to_numpy())-np.log(old), prepend=0.)
            changes.append(gap)
            by_month = pd.Series(gap, index=dates.to_period("M")).groupby(level=0).sum()
            by_year = by_month.groupby(by_month.index.year).sum()
            for year, value in by_year.items():
                years.append(dict(**key, year=year, log_gap=value))
            sensitivity.append(dict(**key, years_won=int(by_year.gt(0.).sum()), years=len(by_year),
                                    months_won=int(by_month.gt(0.).sum()), months=len(by_month),
                                    log_gap_without_best_year=gap.sum()-by_year.max(),
                                    log_gap_without_best_two_years=gap.sum()-by_year.nlargest(2).sum(),
                                    log_gap_without_best_two_months=gap.sum()-by_month.nlargest(2).sum(),
                                    log_gap_without_best_ten_days=gap.sum()-np.sort(gap)[-10:].sum()))
    d = pd.DataFrame(np.column_stack(changes), index=dates)
    blocks = d.groupby(dates.to_period("M"))
    delta, low, high = simultaneous(blocks.sum().to_numpy(), blocks.size().to_numpy())
    summary = pd.DataFrame(rows)
    summary["annual_log_gap"] = delta
    summary["family_low"] = low
    summary["family_high"] = high
    return summary, pd.DataFrame(years), pd.DataFrame(sensitivity)


def study(directories, output, *, candidates=False):
    paths = {}
    base = "guarded" if candidates else "unified"
    for rule in CANDIDATES if candidates else RULES:
        table = pd.read_csv(directories[rule]/"daily.csv", parse_dates=["date"])
        paths[rule] = table[table["sample"].isin(PERIODS) & table.rule.isin([rule, base])]
    parts = [compare(paths, p, candidates=candidates) for p in PERIODS]
    tables = {k: pd.concat(frames, ignore_index=True) for k, frames in
              zip(("comparison", "yearly", "sensitivity"), zip(*parts, strict=True), strict=True)}
    summary = tables["comparison"]
    if candidates:
        if len(summary) != len(CANDIDATES)*len(PERIODS)*len(COSTS) or not summary.reference.eq(base).all():
            raise ArithmeticError("Incomplete candidate review")
    elif (len(summary) != ((len(RULES)+1)*len(PERIODS)-2)*len(COSTS)
          or summary.reference.eq("joint").sum() != len(PERIODS)*len(COSTS)):
        raise ArithmeticError("Incomplete study family")
    save(tables, output)
    result = dict(comparisons=len(summary), synchronized_replicates=REPS, block_months=6,
                  positive_band=int(summary.family_low.gt(0.).sum()),
                  uncertain=int((summary.family_low.le(0.) & summary.family_high.ge(0.)).sum()),
                  exploratory=True, covers_historical_search=False)
    research.write_json(output/"validation.json", result)
    print(result)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", action="store_true")
    for name in (*RULES, *CANDIDATES):
        parser.add_argument("--"+name, type=Path, default=project/("results_"+name))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    directory = args.output_dir or project/("results_candidates" if args.candidates else "results_review")
    chosen = CANDIDATES if args.candidates else RULES
    study({name: getattr(args, name) for name in chosen}, directory, candidates=args.candidates)
