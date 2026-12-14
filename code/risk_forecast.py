"""分别验证市场风险能否识别、何时可采取行动。运行 python run.py --risk-forecast。

从 2016 年 2 月起使用每月固定的两个股票组，不用 2015 年数据拟合风险模型。
资金结果不参与风险预测。输入与损失函数详见 risk_path 和 common_risk。
small、rest 分别为最小市值一组和其余四组。broad 为两组按 1:4 加权，spread 为
前者减后者。后两者不参与估计，却来自相同的证券，不当作独立验证市场。

predictions 在信号日收盘形成，不附带未来标签。evaluation 只含同一复验期内
可完成的五日窗口。first 是最早可改变仓位的交易日，risk_start 是风险起算日，
maturity 是最后一日。QLIKE 差值为参照损失减模型损失，正数表示改善。
high_risk_hits 在复验期内取风险预测最高的 5% 与实际风险最高的 5% 核对，
只用来比较排序，不能作为当时决定是否交易的门槛。相邻日期重叠，命中数不独立。
用同步半年区块重抽两万次，给出各时期、因子和比较的联合近似 95% 区间。
另列 2026 年至快照结束的描述，不用于校准、调参或区间估计。历史结果已知。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import common_risk as risk
from family_review import simultaneous
import risk_path


PERIODS = {"bridge": (2020, 2021), "review": (2022, 2025), "follow": (2026, 2026)}
METHODS = ("year", "quarter", "close", "intraday")
PAIRS = (("year", "close"), ("year", "intraday"), ("quarter", "intraday"), ("close", "intraday"))


def coverage(days, counts):
    items = []
    for year in days.year.unique():
        for k, name in enumerate(risk_path.NAMES):
            total, active, matched, bars = counts[days.year == year, k].sum(0)
            items.append(dict(year=year, factor=name, members=total, active=active, matched=matched,
                              fraction=matched/active, bars=bars, measured=bars/(48*active)))
    return pd.DataFrame(items)


def compare(frame, method):
    realized = frame.realized.to_numpy()
    predicted = frame[method].to_numpy()
    n = int(np.ceil(.05*len(frame)))
    worst = np.argsort(-realized, kind="stable")[:n]
    top = np.argsort(-predicted, kind="stable")[:n]
    hits = np.intersect1d(worst, top)
    return dict(method=method, forecasts=len(predicted), high_risk_days=n, high_risk_hits=len(hits),
                risk_share=realized[top].sum()/max(realized.sum(), 1.e-20),
                predicted_mean=predicted.mean(), observed_mean=realized.mean(),
                mean_qlike=risk.qlike(realized, predicted).mean())


def records(dates, daily, forecasts):
    labels = risk.losses(daily)
    paths, stats, evaluation = [], [], []
    last = len(dates)-risk.HORIZON-1
    for k, name in enumerate(risk.FACTORS):
        p = pd.DataFrame(dict(signal=dates, factor=name, **{t: v[:, k] for t, v in forecasts.items()}))
        paths.append(p)
        realized = p.iloc[:last].assign(first=dates[1:last+1], risk_start=dates[2:last+2],
                                        maturity=dates[risk.HORIZON+1:], realized=labels[:last, k])
        for period, (first, end) in PERIODS.items():
            keep = realized["first"].dt.year.ge(first)
            group = realized[keep & realized.maturity.dt.year.le(end)].assign(sample=period)
            if (group.empty or not group.signal.lt(group["first"]).all()
                    or not group["first"].lt(group.risk_start).all() or not group.risk_start.lt(group.maturity).all()):
                raise ArithmeticError("Risk evaluated before executable action")
            for method in METHODS:
                stats.append(dict(sample=period, factor=name, **compare(group, method)))
            evaluation.append(group)
    return pd.concat(paths, ignore_index=True), pd.concat(evaluation, ignore_index=True), pd.DataFrame(stats)


def uncertainty(evaluation, *, repetitions=20_000):
    result = []
    for sample, (first, stop) in PERIODS.items():
        if sample == "follow":
            continue
        block = evaluation[evaluation["sample"] == sample]
        expected = pd.period_range(str(first)+"-01", str(stop)+"-12", freq="M")
        gaps, counts, labels = [], [], []
        for factor in risk.FACTORS:
            obs = block[block.factor == factor].set_index("first")
            if not obs.index.is_unique or not obs.index.is_monotonic_increasing:
                raise ValueError("Invalid risk prediction dates")
            costs = {k: risk.qlike(obs.realized.to_numpy(), obs[k].to_numpy()) for k in METHODS}
            for before, after in PAIRS:
                difference = pd.Series(costs[before]-costs[after], index=obs.index)
                grouped = difference.groupby(obs.index.to_period("M"))
                if not grouped.size().index.equals(expected):
                    raise ArithmeticError("Missing evaluation month")
                gaps.append(grouped.sum().to_numpy())
                counts.append(grouped.size().to_numpy())
                by_year = difference.groupby(obs.index.year)
                labels.append(dict(sample=sample, factor=factor, reference=before, model=after,
                                   years=by_year.ngroups, wins=int((by_year.mean() > 0.).sum())))
        point, low, high = simultaneous(np.column_stack(gaps), np.column_stack(counts),
                                        families=len(PERIODS)-1, repetitions=repetitions)
        # 复用的函数输出年化值。损失差按每个预报日的平均数报告。
        result.extend(dict(**label, gain=p/252., lower=lo/252., upper=hi/252.)
                      for label, p, lo, hi in zip(labels, point, low, high, strict=True))
    return pd.DataFrame(result)


def estimates(models):
    rows = []
    for m in models:
        names = ("intercept", *risk.COLUMNS)
        rows.extend(dict(model=m.name, omitted=m.omitted, through=m.through, days=m.training_days,
                         term=names[i], estimate=c) for i, c in enumerate(m.coefficient))
    return pd.DataFrame(rows)


def check_timing(days, moves, models, expected):
    """用时间前缀重做整套校准和预测，之后的观测完全不在内存输入中。"""
    audit = []
    for limit in ("2019-12-31", "2021-12-31", "2025-12-31"):
        n = int(days.searchsorted(pd.Timestamp(limit), side="right"))
        reduced = risk.fit(days[:n], moves[:n])
        pd.testing.assert_frame_equal(estimates(models), estimates(reduced), check_exact=True)
        dates, _, predicted = risk.forecast(days[:n], moves[:n], reduced)
        if not dates.equals(expected[0][:len(dates)]) or set(predicted) != set(expected[2]):
            raise ArithmeticError("Incomplete forecast prefix")
        for key in predicted:
            np.testing.assert_array_equal(predicted[key], expected[2][key][:len(dates)])
        audit.append(dict(through=dates[-1], prices=n, dates=len(dates), coefficients=len(estimates(models)),
                          identical=sum(q.size for q in predicted.values())))
    return pd.DataFrame(audit)


def run(data, output):
    days, moves, counts = risk_path.read(data)
    models = risk.fit(days, moves)
    expected = risk.forecast(days, moves, models)
    forecasts, outcomes, score = records(*expected)
    tables = dict(coverage=coverage(days, counts), estimates=estimates(models), predictions=forecasts,
                  evaluation=outcomes, summary=score, intervals=uncertainty(outcomes),
                  timing=check_timing(days, moves, models, expected))
    save(tables, output)
    return tables


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_risk_forecast")
    options = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(options.data, options.output)
