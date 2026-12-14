"""对分时执行期限和建仓上限的配对检验。默认核对旧版 --order-window。
新版先运行 python run.py --minute 或 --depth，再给本脚本同样的开关。
各自使用不同的同时区间，合并推断需要另做调整。

仅分析已记录路径，不重新选股或下单。原日历与错开两日的日历各自核算有效日数。
在 2022 至 2025 年的 48 个月上，同步抽取 8 个连续半年区块，允许重复，不跨首尾。
用 20,000 次重抽的最大绝对标准化误差计算 年化对数收益差的近似 95% 同时区间。
委托期限 100 项，建仓上限 120 项。区块近似可交换是估计前提。区间只覆盖当次列出的
比较，不覆盖早期方案筛选、
成交模型偏差或未来行情。逐年删除只从现有的每日收益中扣除该年，不消除持仓传递影响。
2026 年为已看过的不足一年样本，另列对照计数，不用于重抽样，也不折成年收益。

summary 按期间和参与率计数。收益、夏普越高越好，回撤与最差 5% 日均损失列统计
严格下降的组数。joint 沿用原实验的口径，要求收益和夏普提高且两项损失均不增加。
建仓上限的 joint 还要求五日后剩余比例的均值下降、95 分位、峰值和股票剩余比例不增加。
fixed、recent 在价格变化后复核风险，见 order_window。它们不参与收益筛选。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
from family_review import simultaneous
import order_window as study
import window_study as window
import rotation_study as ledger


KEY = window.KEY
PAIR = KEY[:-1]+["reference", "alternative"]
MONTHS = pd.period_range("2022-01", "2025-12", freq="M")


def verify(account, path, pending):
    """现金、净值、交易费、残单和风险复核须与同一个账户的摘要一致。"""
    if (not path.index.is_monotonic_increasing or path.index.has_duplicates or path.index.hasnans
            or path.trading_cost.min() < 0. or path.cash.min() < -1.e-10
            or pending.empty or pending.signal_date.duplicated().any() or len(pending) != account.paired):
        raise ValueError("Invalid daily or pending orders")
    np.testing.assert_allclose(path.cash, path.cash.shift(fill_value=1.)-path.bought+path.sold-path.trading_cost,
                               rtol=0., atol=2.e-10)
    np.testing.assert_allclose(path.nav, path.cash+path.stock+path.gold+path.bond+path.entitlement.cumsum(),
                               rtol=0., atol=2.e-10)
    metrics = ledger.describe(path, account.capital)
    for col in ("pending2", "pending5", "buy2", "buy5"):
        metrics[col] = pending[col].mean()
    for col in ("fixed2", "fixed5", "recent2", "recent5"):
        metrics[col+"_over"] = (pending[col] > 1.e-4).sum()
    np.testing.assert_allclose(account[list(metrics)].to_numpy(float), list(metrics.values()),
                               rtol=2.e-9, atol=1.e-9, equal_nan=False)
    return path.nav+path.interest


def monthly(reference, alternative):
    dates = reference.index
    if (not dates.equals(alternative.index) or dates.has_duplicates or not dates.is_monotonic_increasing
            or not dates.to_period("M").unique().equals(MONTHS)):
        raise ValueError("Incomplete or unmatched monthly paths")
    levels = np.column_stack((reference, alternative))
    if not np.all(np.isfinite(levels) & (levels > 0.)):
        raise ValueError("Invalid matched wealth")
    ratio = np.log(levels[:, 1])-np.log(levels[:, 0])
    gap = pd.Series(np.diff(ratio, prepend=0.), index=dates.to_period("M"))
    groups = gap.groupby(level=0, sort=False)
    return groups.sum().to_numpy(), groups.size().to_numpy()


def sensitivity(labels, gaps, days, *, repetitions=20000):
    if len(labels) != gaps.shape[1] or gaps.shape != days.shape or len(gaps) != len(MONTHS):
        raise ValueError("Unmatched pair or monthly observations")
    point, lo, hi = simultaneous(gaps, days, families=1, repetitions=repetitions)
    removed = []
    for year in MONTHS.year.unique():
        mask = MONTHS.year != year
        gap = 252*gaps[mask].sum(0)/days[mask].sum(0)
        removed.append(labels.assign(removed=year, annual_log_gap=gap))
    omissions = pd.concat(removed, ignore_index=True)
    estimates = np.array([x.annual_log_gap.to_numpy() for x in removed])
    intervals = labels.assign(annual_log_gap=point, lower=lo, upper=hi, omit_wins=(estimates > 0.).sum(0),
                              worst_omission=estimates.min(0))
    return dict(intervals=intervals, omissions=omissions)


def summary(changes):
    s = changes.assign(period=np.where(changes["sample"].eq("extension"), "2026", "2022-25"),
                       higher_return=changes.total_return.gt(0.), higher_sharpe=changes.sharpe_rf0.gt(0.),
                       lower_drawdown=changes.max_drawdown.gt(0.), lower_tail=changes.worst_5pct_loss.lt(0.),
                       less_unsold=changes.pending5.lt(0.), less_unbought=changes.buy5.lt(0.),
                       more_fixed=changes.fixed5_over.gt(0.), more_recent=changes.recent5_over.gt(0.), cases=1)
    counts = ["cases", "higher_return", "higher_sharpe", "lower_drawdown", "lower_tail",
              "joint", "less_unsold", "less_unbought", "more_fixed", "more_recent"]
    if "liquidity" in s:
        counts += ["liquidity", "financial"]
    return s.groupby(["period", "reference", "alternative", "level"], as_index=False)[counts].sum()


def run(source, output, *, depth=False):
    def read(name):
        x = pd.read_csv(source/(name+".csv"))
        if x.isna().any().any() or not np.isfinite(x.select_dtypes("number")).all().all():
            raise ValueError("Missing cells in "+name)
        return x

    accounts, daily, pending = map(read, ("accounts", "daily", "pending"))
    daily["date"] = pd.to_datetime(daily.date)
    if depth:
        import depth_study
    rules = depth_study.RULES if depth else study.RULES
    expected = {(j[0], *j[3:], w, k, rule) for part in ("regular", "jitter", "extension")
                for j in window.jobs(part) for w, k in study.SCENARIOS for rule in rules}
    a = accounts.set_index(KEY, drop=False)
    d, p = [x.groupby(KEY, sort=False) for x in (daily, pending)]
    if not a.index.is_unique or set(a.index) != expected or set(d.indices) != expected or set(p.indices) != expected:
        raise ValueError("Incomplete execution experiment")
    paths = {}
    for k, row in a.iterrows():
        curve = d.get_group(k).set_index("date")
        paths[k] = verify(row, curve, p.get_group(k))
    if depth:
        diffs = depth_study.differences(accounts, read("liquidity"))
    else:
        diffs = study.differences(accounts.set_index(KEY[:-1]))
    monthly_gaps = []
    risk = ["fixed5_over", "recent5_over"]
    drift = []
    for key in diffs[PAIR].itertuples(index=False, name=None):
        before, after = [a.loc[key[:-2]+(rule,), risk].to_numpy(int) for rule in key[-2:]]
        drift.append(after-before)
        x, y = [paths[key[:-2]+(rule,)] for rule in key[-2:]]
        if not x.index.equals(y.index):
            raise ValueError("Inconsistent session dates")
        if key[0] == "extension":
            if len(x) != 227 or x.index[177] != window.snap.END or x.index[-1] != window.additions.END:
                raise ValueError("Incomplete later sample")
        else:
            monthly_gaps.append(monthly(x, y))
    labels = diffs.loc[diffs["sample"].ne("extension"), PAIR].reset_index(drop=True)
    tables = sensitivity(labels, *[np.column_stack(z) for z in zip(*monthly_gaps)])
    diffs[risk] = np.array(drift)
    tables["summary"] = summary(diffs)
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--depth", action="store_true")
    mode.add_argument("--minute", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "depth" if args.depth else ("minute" if args.minute else "order_window")
    folder = "order" if name == "order_window" else name
    run(args.source or root/("results_"+name), args.output or root/("results_"+folder+"_review"), depth=args.depth)
