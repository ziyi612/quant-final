"""运行 python run.py --crossfit，按证券分组及时间复验学习排序。

旧版与两套新研究均已使用过历史股价。这里的隔离只覆盖新模型的个股收益标签。
2005 至 2010 年只作早期训练，2011 至 2019 年用于开发，2020 年起不再更新模型。
开发比较了三个收益目标，分别使用学习分和与旧压力分等权两种方案。按两期、两档
费用及大资金压力共六个条件，综合年化差、0.1 倍夏普差、回撤改善和 10 倍尾损改善，
均值与最差值各占一半。选中含持有期亏损项的混合评分。开发期仅一个条件四项全胜。

训练的分组按证券代码固定，无法识别换代码或同一控制人。其余风险、现金优先级、ETF、
仓位、调仓触发及交易规则沿用 rotation。三个受限股票池均用全市场当日排序与市场广度。
三组持股不重叠，行情冲击仍然相关。财报有后续修订的可能，日线无法确定真实排队与整手成交。
错日、费用和相邻起点不能计作独立样本。半年块区间没有校正此前的研究筛选。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crossfit as cf
import crossfit_effects as effects
import disclosures
import funds
import resilience_inputs as ri
import resilience_study as base
import rotation
import rotation_study as ledger
import unified as u
import unified_study as us

ORDER = ("crisis", "archive", "regular", "fourth", "eighth", "late")


def restricted(original, prepared, group, common, start, end, capital, rates):
    """同一时点从空仓建账，双方只能使用一个固定股票池。"""
    rows = []
    for n in range(cf.N_GROUPS):
        ref = cf.restrict(original, n)
        trial = cf.restrict(prepared[0], n), prepared[1]
        for fee in (15, 50):
            a, _ = us.account(ref, common, capital, fee, start, end, False, rates, group)
            b, _ = rotation.account(trial, group, common, start, end, capital, fee, False, rates, model="crossfit")
            old, new = ledger.describe(a, capital), ledger.describe(b, capital)
            summary = {prefix+k: values[k] for prefix, values in (("old_", old), ("new_", new))
                       for k in ("annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss",
                                 "mean_turnover")}
            result = base.compare(a, b, capital)
            rows.append(dict(group=n, start=start, end=end, capital=capital, cost_bps=fee, **summary, **result))
    return pd.DataFrame(rows)


def evaluate(data, calendar, entries, reports, plans, series, learner):
    panel, group = ri.panel(entries, calendar)
    inputs = ri.read(data, calendar, panel, reports)
    cases = cf.observe(learner, panel, inputs, calendar)
    if calendar == "crisis":
        return None
    predictions = learner.predict(cases)
    original = u.global_scores(panel)
    selected, scores = cf.score(original, cases, predictions)
    result, checks, prepared = ledger.accounts("crossfit", entries, calendar, group, original, selected,
                                               inputs, plans, series)
    result["forecasts"] = scores.assign(calendar=calendar)
    decomposition = []
    for key, args in checks:
        for rule in ("no_funds", "prior", "learned"):
            model = "crossfit" if rule == "no_funds" else rule
            path, _ = rotation.account(prepared, *args, defensive=rule != "no_funds", model=model)
            decomposition.append(dict(**key, rule=rule, **ledger.describe(path, key["capital"])))
        if key["sample"] == "frozen":
            result["restricted"] = restricted(original, prepared, group, args[1], key["start"], key["end"],
                                              key["capital"], args[-1])
    if decomposition:
        result["ablation"] = pd.DataFrame(decomposition)
    if calendar == "regular":
        result.update(effects.replay(data, original, selected, prepared, checks))
    return result


def audit_models(forecasts, models):
    keys = [(year, group) for year in sorted(forecasts.year.unique()) for group in range(cf.N_GROUPS)]
    if (sorted(zip(models.year, models.excluded)) != keys or not models.months.ge(24).all()
            or not models.last_known.lt(models.boundary).all() or not models.first_known.le(models.last_known).all()
            or not models.boundary.eq(pd.to_datetime(models.year.astype(str)+"-01-01")).all()
            or not models.boundary.le(cf.FREEZE).all()
            or not np.array_equal(forecasts.year, forecasts.signal_date.dt.year.clip(upper=cf.FREEZE.year))
            or not np.array_equal(forecasts.eligible, forecasts[["group0", "group1", "group2"]].sum(axis=1))
            or forecasts.duplicated(["signal_date", "calendar"]).any()):
        raise ValueError("Incorrect training cutoff, group or calendar")
    return dict(models=len(models), last_outcome=str(models.last_known.max().date()),
                training_frozen_before=str(cf.FREEZE.date()), shares_prior_research_prices=True,
                excluded_codes_by_hash=cf.N_GROUPS, crisis_used_for_training=True)


def finish(parts, learner, output):
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True)
              for k in sorted(set().union(*parts))}
    tables["models"] = pd.DataFrame(learner.fits)
    result = base.validation(tables, trial="crossfit")
    ledger.check_positions(tables, "crossfit")
    result.update(audit_models(tables["forecasts"], tables["models"]))
    reference = tables["comparisons"].query("reference == 'unified' and cost_bps == 15")
    effects.check(tables, reference)
    groups = tables["restricted"]
    if sorted(zip(groups.group, groups.cost_bps)) != [(g, k) for g in range(cf.N_GROUPS) for k in (15, 50)]:
        raise ValueError("Missing or duplicate restricted cohorts")
    passed = bool(groups.joint.all())
    result.update(group_cases=len(groups), group_joint=int(groups.joint.sum()), group_pass=passed,
                  promote=result["promote"] and passed)
    base.save(tables, output)
    base.research.write_json(output/"validation.json", result)
    print("Crossfit", result, flush=True)


def study(data, output):
    learner = cf.Learner()
    plans = base.cash_plans(data)
    reports, series = disclosures.read(data), funds.read(data)
    parts = []
    for calendar in ORDER:
        result = evaluate(data, calendar, ri.load(data, calendar), reports, plans, series, learner)
        if result:
            parts.append(result)
    finish(parts, learner, output)
