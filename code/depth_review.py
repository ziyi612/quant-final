"""合并比较建仓上限与委托期限。先运行 python run.py --past、--depth，再运行本脚本。

每个账户都从原始本金重开，不能把不同长度或起始仓位的净值串成一条曲线。
分别比较年化对数增长差、五日后平均未售比例的下降量。按相同月份同步抽取
连续六个月区块，20,000 次。对 2020 至 2021 年、2022 至 2025 年分别在
72 组比较的两种指标上取最大标准化误差，两个时期各使用 2.5% 误差预算。
在区块可近似交换的假设下，给出联合近似 95% 区间。六个月区块可能重叠，
两年只有四个区块长度，样本很短。区间不涵盖上游策略搜索、数据修订及成交模型误差。
开发期和 2026 年另列，不参与区间估计。

stress 用每对对照账户接下来五日收益最差的 5% 起点。两边用相同的起点。
stock_share 为未售市值占股票总市值，排除单纯缩小股票仓位造成的改善。
span=new 单列五个交易日全部来自新增逐笔的 20 个起点。新增的是可交易量证据，
这些日期的日收益已知，不能据此声称收益通过独立样本外检验。只统计完整五日。
counts 的 financial 要求收益和夏普同时增加、回撤和尾损均不增加。
liquidity 要求平均未售比例严格降低，且高分位、峰值和股票剩余比例均不增加。
同一日期的不同资金规模、报价和参与率是敏感性分析，不能看作独立市场。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import depth_study as depth
from family_review import simultaneous
import order_review
import past_study
import window_study as window


KEY = depth.KEY
PAIR = order_review.PAIR
PERIODS = {"development": "2016-19", "bridge": "2020-21", "review": "2022-25", "extension": "2026"}
INFERENCE = {"bridge": pd.period_range("2020-01", "2021-12", freq="M"),
             "review": pd.period_range("2022-01", "2025-12", freq="M")}


def read(source, jobs):
    scores, curves, pending, exits = [pd.read_csv(source/(name+".csv")) for name in
                                        ("accounts", "daily", "pending", "exits")]
    for frame in (scores, curves, pending):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Missing portfolio observations")
    curves["date"], exits["date"] = pd.to_datetime(curves.date), pd.to_datetime(exits.date)
    scores = scores.set_index(KEY, drop=False)
    expected = {(job[0], *job[3:], method, level, rule)
                for job in jobs for method, level in depth.orders.SCENARIOS for rule in depth.RULES}
    parts = [x.groupby(KEY, sort=False) for x in (curves, pending, exits)]
    if (not scores.index.is_unique or set(scores.index) != expected
            or any(set(g.indices) != expected for g in parts)):
        raise ValueError("Unmatched trading scenarios")
    for key, score in scores.iterrows():
        d, p, x = [g.get_group(key) for g in parts]
        path = d.set_index("date")
        wealth = order_review.verify(score, path, p)
        if not pd.DatetimeIndex(x.date).equals(path.index[:-1]):
            raise ValueError("Incorrect exit dates")
        check = x.set_index("date")
        np.testing.assert_allclose(check.equity, (path.stock/(path.nav-path.receivable-path.uninvested_income)).iloc[:-1],
                                   rtol=1.e-8, atol=1.e-9)
        yield key, wealth, check


def tail(wealth):
    if (not wealth.index.is_unique or not wealth.index.is_monotonic_increasing or len(wealth) <= 5
            or not np.isfinite(wealth).all() or (wealth <= 0.).any()):
        raise ValueError("Invalid reference wealth")
    returns = wealth.to_numpy()[5:]/wealth.to_numpy()[:-5]-1.
    rank = np.argsort(returns, kind="stable")
    count = int(np.ceil(len(rank)*.05))
    return wealth.index[rank[:count]]


def exposure(path):
    x = path.day5
    if (not len(path) or not np.isfinite(x).all() or not np.isfinite(path.equity).all() or (x < 0.).any()
            or (x > path.equity+1.e-9).any()):
        raise ValueError("Incomplete five-day path")
    return dict(mean=x.mean(), p95=x.quantile(.95), peak=x.max(), stock_share=x.sum()/max(1.e-12, path.equity.sum()))


def compare(a, b):
    """所有差异均在相同的起点上计算，正数表示待售金额减少。"""
    left, right = exposure(a), exposure(b)
    if not a.index.equals(b.index):
        raise ValueError("Different liquidation dates")
    changes = {k+"_gain": left[k]-right[k] for k in left}
    return dict(starts=len(a), before=left["mean"], after=right["mean"], **changes,
                improved=changes["mean_gain"] > 0. and min(changes.values()) >= 0.)


def months(wealth_a, wealth_b, before, after, expected):
    if not wealth_a.index.equals(wealth_b.index) or not before.index.equals(after.index):
        raise ValueError("Unaligned account paths")
    delta = (np.log(wealth_b)-np.log(wealth_a)).diff()
    delta.iat[0] = np.log(wealth_b.iat[0])-np.log(wealth_a.iat[0])
    gain = before.day5-after.day5
    if (not gain.index.equals(wealth_a.index[:-5]) or not np.isfinite(delta).all() or not np.isfinite(gain).all()):
        raise ValueError("Unpaired or missing returns")
    stats = []
    for values in (delta, gain):
        group = values.groupby(values.index.to_period("M"))
        if not group.sum().index.equals(expected):
            raise ValueError("Missing paired month")
        stats.append((group.sum().to_numpy(), group.size().to_numpy()))
    return stats


def intervals(pairs, period, *, repetitions=20000):
    labels, values, sizes, factors = [], [], [], []
    expected = INFERENCE[period]
    for tag, changes in pairs:
        if len(changes) != 2:
            raise ValueError("Both return and liquidity changes are required")
        for name, factor, (gap, count) in zip(("annual_log_growth", "unsold_reduction"), (1., 252.), changes,
                                               strict=True):
            labels.append(dict(**tag, metric=name))
            values.append(gap)
            sizes.append(count)
            factors.append(factor)
    amounts, counts, scale = np.column_stack(values), np.column_stack(sizes), np.array(factors)
    if amounts.shape != counts.shape or len(amounts) != len(expected):
        raise ValueError("Inconsistent monthly evidence")
    point, low, high = simultaneous(amounts, counts, repetitions=repetitions, families=len(INFERENCE))
    omitted = []
    for year in expected.year.unique():
        other = expected.year != year
        omitted.append(252*amounts[other].sum(0)/counts[other].sum(0)/scale)
    obs = np.stack(omitted)
    return pd.DataFrame(labels).assign(estimate=point/scale, lower=low/scale, upper=high/scale,
                                        omit_wins=(obs > 0.).sum(0), omissions=len(obs), worst_omit=obs.min(0))


def analyze(source, jobs):
    paths = {key: (wealth, exits) for key, wealth, exits in read(source, jobs)}
    scores = pd.read_csv(source/"accounts.csv")
    flows = pd.concat([x.reset_index() for _, x in paths.values()], ignore_index=True)
    diffs = depth.differences(scores, depth.liquidity(flows))
    diffs["period"] = diffs["sample"].str.removeprefix("jitter_").map(PERIODS)
    sections, blocks = [], {}
    for row in diffs.itertuples(index=False):
        tag = {k: getattr(row, k) for k in PAIR}
        account = tuple(tag[k] for k in KEY[:-1])
        (a, left), (b, right) = [paths[account+(rule,)] for rule in (row.reference, row.alternative)]
        if not a.index.equals(b.index) or not left.index.equals(right.index) or not left.new_days.equals(right.new_days):
            raise ValueError("Unpaired calendar")
        ix = a.index[:-5]
        selections = {"all": ix, "stress": tail(a)}
        if row.sample == "extension":
            selections["new"] = left.index[left.new_days.eq(5)]
        for label, dates in selections.items():
            summary = compare(left.loc[dates], right.loc[dates])
            if label == "all" and summary["improved"] != row.liquidity:
                raise ArithmeticError("Liquidity comparison is inconsistent")
            sections.append(dict(**tag, period=row.period, span=label, **summary))
        period = row.sample.removeprefix("jitter_")
        if period in INFERENCE:
            changes = months(a, b, left.loc[ix], right.loc[ix], INFERENCE[period])
            blocks.setdefault(period, []).append((tag, changes))
    tables = [intervals(block, key) for key, block in blocks.items()]
    return diffs, pd.DataFrame(sections), pd.concat(tables, ignore_index=True)


def run(past, later, output):
    jobs = [job for k in ("regular", "jitter", "extension") for job in window.jobs(k)]
    a = analyze(past, past_study.accounts())
    b = analyze(later, jobs)
    diff, checks, bounds = [pd.concat(items, ignore_index=True) for items in zip(a, b, strict=True)]
    if (len(diff) != 264 or len(bounds) != 288 or not bounds.groupby("metric").size().eq(144).all()
            or diff.duplicated(PAIR).any() or checks.duplicated(PAIR+["span"]).any()
            or bounds.duplicated(PAIR+["metric"]).any()):
        raise ArithmeticError("Incomplete comparison set")
    fields = ["period", "reference", "alternative", "level"]
    counts = diff.assign(higher_return=diff.total_return.gt(0.), higher_sharpe=diff.sharpe_rf0.gt(0.),
                         lower_drawdown=diff.max_drawdown.gt(0.), lower_tail=diff.worst_5pct_loss.lt(0.), cases=1)
    stats = counts.groupby(fields, as_index=False)[["cases", "higher_return", "higher_sharpe", "lower_drawdown",
                                                  "lower_tail", "financial", "liquidity", "joint"]].sum()
    stress = checks.groupby(fields+["span"], as_index=False).agg(cases=("improved", "size"),
        improved=("improved", "sum"), smaller_mean=("mean_gain", lambda x: int((x > 0.).sum())),
        best=("mean_gain", "max"), worst=("mean_gain", "min"))
    tables = dict(counts=stats, intervals=bounds, sections=checks, stress=stress)
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--past", type=Path, default=root/"results_past")
    parser.add_argument("--depth", type=Path, default=root/"results_depth")
    parser.add_argument("--output", type=Path, default=root/"results_depth_review")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.past, args.depth, args.output)
