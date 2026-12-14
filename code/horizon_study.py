"""同一排序信号分三个持有阶段。运行 python run.py --horizon。

构造分解时已经观察到开发期规模部分的相对波动较大、其余部分的持续时间不同。
三段均需在 2020 年以前结束，并排除建仓或收益跨越 2015 年的样本。这些限制只用于
新系数，原策略保持原校准。2019 年账户也只使用当时已知的年初历史。三种分项
在留出信号年校准时先删除两边重叠的持仓日期，再对留出年的误差取平均。
年度剔除决定斜率的混合比例，所有观察过的年份都不能再称为独立样本。

guarded 沿用原账户。first 只改分项斜率。horizon 为主要试验，另加入下两段的
持仓价值。without_size 同时移去板块和市值投影。后者仍允许市值影响入池、仓位
和最终持股。选股和金额优化以同一组预测决策，调整惩罚沿用原不确定性尺度。
开发、错日、无黄金、无基金、后续短期和压力账户与 flow_study 日期相同。实际日线
收益和事后预测误差分列。constant_mse 是把原月度斜率不变地延用到各段的比较。分段的相对收益不能相加成为可成交利润。
evaluation 的 newer 仅统计 2020 年以后上市的证券，信号横截面和训练期均不变。
decomposition 逐期给出各项的方差份额和相对收益的截面内积。intervals 同步校正
各项复验的半年分块收益差，不含历次研究的选择。这些对照不改变默认研究参照。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import flow_study as study
import horizon as model
import net_portfolio as net
import resilience_inputs
import rotation
import unified


def history(data):
    slopes, rows = [], []
    for name in ("crisis", "archive", "regular"):
        items = resilience_inputs.load(data, name)
        panel, group = resilience_inputs.panel(items, name)
        panel = unified.global_scores(panel)
        del items
        rows.extend(model.historical(panel, group))
        slopes.append(net.historical(panel))
        del panel
    return rows, pd.concat(slopes, ignore_index=True)


def describe(history):
    records = []
    for row in history:
        for j, col in enumerate(model.LEGS):
            records.append(dict(signal_date=row.date, maturity=row.maturity, calendar=row.calendar, leg=col,
                                names=row.count, variance=row.gram[j], first=row.gain[j, 0],
                                second=row.gain[j, 1], third=row.gain[j, 2]))
    frame = pd.DataFrame(records)
    if (frame.duplicated(["signal_date", "leg"]).any() or frame.maturity.max() >= net.FREEZE
            or not frame.signal_date.lt(frame.maturity).all()):
        raise ArithmeticError("Repeated or future observations")
    np.testing.assert_allclose(frame.groupby("signal_date").variance.sum(), 1., atol=1.e-9, rtol=0.)
    return frame


def estimate(book, calendar, history):
    pool, _, group, _, _ = book
    b, regular, mid, forecasts, _ = pool[0]
    periods = study.PERIODS[calendar]
    start = pd.Timestamp(min(p[1] for p in periods))
    end = pd.Timestamp(max(p[2] for p in periods))
    fitted, inputs, records = {}, {}, []
    for s in sorted(regular+mid, key=lambda o: o.index):
        if not start <= b.dates[s.execute_index] <= end:
            continue
        stop = min(pd.Timestamp(s.date.year, 1, 1), net.FREEZE)
        if stop not in fitted:
            fitted[stop] = model.fit(history, stop)
        coef, rows = fitted[stop]
        ids, x = model.factors(s, group, forecasts[s.index])
        inputs[s.index] = ids, x, coef
        if any(r["last_label"] >= stop or r["cutoff"] > s.date for r in rows):
            raise ArithmeticError("Forecast read an unexpired cohort")
        records.append(dict(signal_date=s.date, cutoff=stop, calendar=calendar, names=len(x),
                            old_sd=forecasts[s.index].scores["net"][ids].std(), first_sd=(x@coef[:, 0]).std(),
                            **dict(zip(model.LEGS, np.mean(x*x, axis=0), strict=True))))
    tables = dict(fits=pd.DataFrame([r for _, rows in fitted.values() for r in rows]), signals=pd.DataFrame(records))
    return inputs, tables


def evaluate(book, inputs, calendar):
    """调用顺序在各账户结束之后。不得据此更新预测器或调仓日期。"""
    b, main, mid, forecasts, _ = book[0][0]
    records = []
    for label, schedule in (("primary", main), ("interim", mid)):
        for s in schedule:
            i = s.index
            if i not in inputs or i+model.LENGTH >= len(b.dates):
                continue
            ids, x, coef = inputs[i]
            actual, forecast = model.outcomes(b, s, ids), x@coef
            old = forecasts[i].scores["net"][ids]
            newer = b.ipo[ids] >= net.FREEZE.to_datetime64()
            for j in range(model.STEPS):
                for name, subset in (("all", np.ones(len(ids), bool)), ("newer", newer)):
                    if subset.sum() < 2:
                        continue
                    a, f, r = old[subset], forecast[subset, j], actual[subset, j]
                    # 对比用原始分数、不更新月度斜率的静态预测。
                    records.append(dict(calendar=calendar, schedule=label, stage=j+1, population=name,
                                        signal_date=s.date, start=b.dates[i+1+j*model.DAYS],
                                        maturity=b.dates[i+1+(j+1)*model.DAYS], names=len(f),
                                        slope=np.mean(rotation.standard(f)*r), mse=np.mean((r-f)**2),
                                        zero_mse=np.mean(r*r), old_slope=np.mean(rotation.standard(a)*r),
                                        constant_mse=np.mean((r-a)**2)))
    return pd.DataFrame(records)


def compare(book, inputs, job):
    pool, _, group, _, _ = book
    _, start, end, capital, fee, _ = job
    b, regular, mid, _, _ = pool[0]
    needed = {s.index for s in regular+mid if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)}
    if not needed or not needed.issubset(inputs):
        raise ValueError("Missing signal for account window")
    used = {i: inputs[i] for i in sorted(needed)}
    options = {rule: (model.update(pool[0], group, used, rule, capital, fee), pool[1])
               for rule in model.RULES[1:]}
    return study.compare_rules(book, options, job)


def section(book, calendar, history):
    inputs, diagnostics = estimate(book, calendar, history)
    yield diagnostics
    for job in study.jobs(calendar):
        yield compare(book, inputs, job)
        print(*job, flush=True)
    yield {"evaluation": evaluate(book, inputs, calendar)}


def finish(parts, output):
    labels = sorted({k for part in parts for k in part})
    frames = {k: pd.concat([part[k] for part in parts if k in part], ignore_index=True) for k in labels}
    fits = frames["fits"].drop_duplicates(ignore_index=True)
    if (fits.duplicated(["cutoff", "stage"]).any() or not fits.last_label.lt(fits.cutoff).all()
            or fits.cutoff.max() > net.FREEZE or (fits.loss_reduction < -1.e-12).any()
            or not fits.weight.between(0., 1.).all()):
        raise ArithmeticError("Calibration depends on calendar or unseen labels")
    frames["fits"] = fits
    jobs = sorted(job for group in study.PERIODS for job in study.jobs(group))
    rows = pd.concat([frames["accounts"], frames["follow"]], ignore_index=True)
    keys = ["sample", "start", "end", "capital", "cost_bps", "severe"]
    if set(rows.rule) != set(model.RULES):
        raise ValueError("Missing a method")
    for rule in model.RULES:
        if sorted(rows.loc[rows.rule.eq(rule), keys].itertuples(index=False, name=None)) != jobs:
            raise ArithmeticError("Incomplete comparison")
    frames["intervals"] = study.intervals(frames["daily"], rules=model.RULES[1:])
    save(frames, output)
    return frames


def run(data, output):
    moments, original = history(data)
    parts = [{"decomposition": describe(moments)}]
    for calendar in study.PERIODS:
        book = study.source(data, calendar, original)
        parts.extend(section(book, calendar, moments))
        del book
    return finish(parts, output)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_horizon")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output)
