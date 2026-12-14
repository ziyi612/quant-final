"""在项目根目录运行 python run.py --breadth。标准检验离线运行，截止 2025 年底。

第一轮 combined。在 retention 的基础上用五日、月度、季度的市场上涨比例和波动变化调仓，
旧仓排名缓冲由前 150 放宽至前 175。比较组合与旧版本均使用沪市两段 ST 修订。
每个账户独立从一亿元开始，不借款，不提前花卖出资金，每次两笔合计不超过信号日 ADV 的 5%。
股票停牌、价格限制、订单容量与现金预留可能使实际持仓偏离目标。这里模拟复权份额，
无法保证收盘或开盘成交，未估计最小手数及队列。产品管理费另算，现金利率为零。

references 是 confirmed 和 retention。defense 只限制仓位，rebound 只允许回补，timing 合并两者，
buffer 仅改留仓范围。后四项只在课程期拆解，不进入升版候选。正的 net、matched、sharpe、
drawdown 差和负的 tail、turnover、cost 差表示改善。matched 为事后等波动比较，不能用来下单。
月中和首日自实际入场开始，首月可能不完整。相邻三年窗口重叠。所有国内原样本已反复研究，
包括数十种择时、容量、留仓以及按月训练的线性和非线性预测，重抽样未校正探索次数。
海外三个样本仅检查仓位变化。美国股票历史可能有严重幸存者偏差，ETF 与已用美股时期重叠。
印度资料授权、匿名统计处理及来源见 global_check.py。各样本不能视作相互独立的试验。
第一轮未通过错日与海外仓位检验。复查了连续调整、学习与回补等多种方案后进入第二轮 ordered。
第二轮只在月度上涨不足三分之一、季度不高于月度且周度高于月度时回补。
当月度低于季度时才执行防御上限，其他时候即使波动骤升也可能超过第一轮上限。
保留第一轮原检验，月末前三个交易日及澳大利亚、巴西是第二轮规则确定后的新增数据。
前者与原日收益重叠，后两者缺乏完整历史退市资料。境外只测仓位，不能代表完整组合。
北交所新估值与旧价量配对的附加检验在本地重建后运行 python code/breadth_study.py DATA OUTPUT。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import auction_guard
import breadth
import extra_global
import global_check
import pressure_study as ps
import research as r
import sh_recent
import staggered
from breadth_attribution import decompose
from market_data import describe

MAIN = "combined"
REFERENCES = ("confirmed", "retention")
TRIALS = (MAIN, "ordered")
RULES = (*REFERENCES, *TRIALS)
EXTRA = ("defense", "rebound", "timing", "buffer")


def compare(results, key):
    for name in results:
        if name not in REFERENCES:
            yield from ps.compare_one(results, key, name, REFERENCES)


def stress_cases(data, market, panel, stats):
    b, signals, fs, px = panel
    start, end = ps.p.PERIODS["course"]
    ss = [s for s in signals if start <= str(b.dates[s.execute_index].date()) <= end]
    guarded, px = auction_guard.guard(data, market, b, ss, px)
    rows = []
    for scenario in ("ticks", "delayed", "impact", "tight"):
        results = {}
        tight = scenario == "tight"
        fee = BPS
        mode = "next_close" if tight or scenario == "delayed" else "next_open"
        impact = float(tight or scenario == "impact")
        cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end)
        if tight:
            cfg.update(initial_capital_rmb=300_000_000, capacity_participation=.025)
        for rule in RULES:
            spec, policy, by = breadth.settings(rule, fee, stats)
            spec.update(initial_capital=cfg["initial_capital_rmb"], impact_coefficient=impact,
                        confirmed_exposure={s.index: by[s.date] for s in ss})
            d, t, _ = ps.run_window(guarded, ss, fs, px, spec, cfg, policy, mode=mode)
            if len(d) != 1942 or len(t) != 96 or not np.array_equal(t.signal_date, [s.date for s in ss]):
                raise ValueError("Misaligned execution stress")
            ps.check_bounds(t, policy, cfg)
            ps.check_costs(d, fee, impact)
            result = ps.st.metrics(d, t, cfg, False)
            result["worst_5pct_loss"] = ps.st.loss_tail(d.return_net)
            results[rule] = result, d.set_index("date").return_net
        rows.extend(compare(results, dict(market=market, scenario=scenario, cost_bps=fee)))
    return pd.DataFrame(rows)


def pool(task):
    data, market, kind = task
    panels, q = breadth.setup(data, market, kind)
    accounts, changes, months, days = [], [], [], []
    pieces, tracking, batches = [], [], {}
    if kind == "before_end":
        import before_end
        periods = [(kind, before_end.FIRST, before_end.LAST)]
    elif market == "bj":
        import beijing
        periods = [("bj", beijing.FIRST, beijing.LAST)]
    else:
        periods = list(ps.periods(market, kind))
    for (sample, first, last), fee in product(periods, COSTS):
        key = dict(market=market, sample=sample, start_year=int(first[:4]), cost_bps=fee)
        results = {}
        for rule in RULES+(EXTRA if sample == "course" else ()):
            spec, policy, by = breadth.settings(rule, fee, q)
            trace = [] if sample == "course" and fee == BPS and rule in RULES else None
            if kind == "before_end":
                d, t = ps.midmonth.replay(*panels[0], spec, policy, by, schedule=before_end.months)
            elif kind in ("first", "early_first"):
                d, t = ps.firstday.replay(*panels[0], spec, policy, by, early=kind == "early_first")
            elif kind in ("mid", "fifth"):
                d, t = ps.midmonth.replay(*panels[0], spec, policy, by, early=kind == "fifth")
            else:
                d, t = ps.replay_period(panels, spec, policy, first, last, exposure_by_date=by, trace=trace)
            if trace is not None:
                parts, risk = decompose(panels[-1], d, trace, rule)
                pieces.append(parts.assign(market=market, cost_bps=fee))
                tracking.append(dict(risk, market=market, cost_bps=fee))
                del trace
            if sample in ("course", "past", "mid", "fifth", "before_end") and rule in RULES:
                length = "past" if sample in ("past", "fifth") else "course"
                batches[market, kind, length, fee, rule] = staggered.batch(panels, q, kind, length, fee, rule)
            row = ps.st.account(d, t, False)
            groups = d.groupby(d.date.dt.to_period("M"))
            positive = groups.nav.last() > groups.prior.first()
            if market == "bj":
                row["positive_month_share"] = positive.iloc[:-1].mean()
            elif kind in ("first", "early_first", "mid", "fifth", "before_end"):
                row["positive_month_share"] = positive.iloc[1:].mean()
            results[rule] = row, d.set_index("date").return_net
            accounts.append(dict(key, rule=rule, **row))
            if sample in ("course", "mid", "past", "fifth", "earlier", "first", "archive", "early_first", "bj", "before_end"):
                if not pd.DatetimeIndex(t.date).to_period("M").equals(groups.size().index):
                    raise ValueError("Missing or duplicate order")
                z = t[["signal_date", "date", "completion", "desired", "realized", "turnover",
                       "first_buys", "first_sales", "second_buys", "max_participation"]].copy()
                z["month"] = groups.size().index.to_timestamp().to_numpy()
                z["days"] = groups.size().to_numpy()
                z["net_return"] = (groups.nav.last()/groups.prior.first()-1).to_numpy()
                np.testing.assert_allclose((1+z.net_return).prod(), 1+row["total_return"], rtol=1e-10)
                months.append(z.assign(**key, rule=rule))
                if sample in ("course", "bj"):
                    days.append(d.assign(**key, rule=rule))
        changes.extend(compare(results, key))
    stress = stress_cases(data, market, panels[-1], q) if kind == "regular" else pd.DataFrame()
    print("Completed", market, kind, flush=True)
    return dict(batches=batches, tracking=pd.DataFrame(tracking),
                contributions=pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(),
                accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(changes),
                monthly=pd.concat(months, ignore_index=True), stress=stress,
                daily=pd.concat(days, ignore_index=True) if days else pd.DataFrame(),
                signals=q.reset_index().assign(market=market, calendar=kind))



def external(data, trial, extra=False):
    """仅检查仓位。每月按目标仓位预留买卖各万分之五的费用，受阻情形仍作相同扣减。"""
    x = extra_global.read(data) if extra else global_check.read(data)
    x["target"] = [breadth.budgets(row.base, row.week, row.month, row.quarter, row.v21, row.v63)[trial]
                     for row in x.itertuples()]
    result = []
    for (market, gaps), group in x.groupby(["market", "gaps"]):
        for fee in COSTS:
            info = dict(strategy=trial, market=market, gaps=gaps, cost_bps=fee, start=group.entry.min(), end=group.exit.max(),
                        periods=len(group), altered=int(((group.target-group.base).abs() > 1e-10).sum()),
                        mean_blocked=group.blocked.mean())
            for label in ("base", "target"):
                active = group[label]
                ret = active*(group.ret-2*fee/10000)
                info[label+"_mean"] = ret.mean()
                info[label+"_tail"] = ps.st.loss_tail(ret)
                info[label+"_zero"] = (active*(group.ret_zero-2*fee/10000)).mean()
            for name in ("mean", "tail", "zero"):
                info[name+"_change"] = info["target_"+name]-info["base_"+name]
            result.append(info)
    return pd.DataFrame(result)


def validate_design(compare, stress, cohorts, probes, trial):
    """逐项核对信号池、成本和建仓起点，防止重复结果冒充缺失的样本。"""
    def check(frame, fields, expected):
        actual = list(frame[list(fields)].itertuples(index=False, name=None))
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Missing or repeated comparison for {fields}")

    plans = {(m, k) for m in ps.p.MARKETS for k in ("course", "earlier", "mid", "first", "before_end")}
    plans |= {(m, k) for m in ps.h.MARKETS for k in ("past", "history", "fifth")}
    plans |= {("chinext", "archive"), ("chinext", "early_first")}
    base = {(ref, fee) for ref in REFERENCES for fee in COSTS}
    check(compare[~compare["sample"].eq("launch")], ("reference", "cost_bps", "market", "sample"),
          {(*pair, *p) for pair in base for p in plans})
    check(compare[compare["sample"].eq("launch")], ("reference", "cost_bps", "market", "start_year"),
          {(*pair, m, year) for pair in base for m in ps.p.MARKETS
           for year in range(2017 if m == "chinext" else 2006, 2024)})
    check(cohorts[cohorts.phase.eq("all")], ("reference", "cost_bps"), base)
    check(stress[stress.strategy.eq(trial)], ("reference", "market", "scenario", "cost_bps"),
          {(ref, m, k, BPS) for ref in REFERENCES for m in ps.p.MARKETS
           for k in ("ticks", "delayed", "impact", "tight")})
    markets = global_check.MARKETS + (extra_global.MARKETS if trial == "ordered" else ())
    p = probes[probes.strategy.eq(trial)]
    check(p, ("market", "gaps", "cost_bps"), set(product(markets, (False, True), COSTS)))
    if not p.periods.ge(60).all():
        raise ValueError("Inadequate market coverage")


def assess(compare, cohorts, probes, stress, trial):
    """样本、方向和阈值在读取本轮新市场结果前确定。未过任何一关均不替换原模型。"""
    if trial not in TRIALS:
        raise ValueError("Unknown trial")
    compare = compare[compare.strategy.eq(trial)]
    cohorts = cohorts[cohorts.strategy.eq(trial)]
    validate_design(compare, stress, cohorts, probes, trial)
    z = probes[probes.strategy.eq(trial) & ~probes.gaps & probes.cost_bps.eq(BPS)]
    strict = z[z.market.isin(global_check.MARKETS)]
    if len(strict) != 3 or set(strict.market) != set(global_check.MARKETS):
        raise ValueError("Missing strict tests")
    outside = (strict.mean_change > 0) & (strict.zero_change >= 0) & (strict.tail_change <= 0)
    gates = {"timing_abroad": bool(outside.sum() >= 2)}
    if trial == "ordered":
        new = z[z.market.isin(extra_global.MARKETS)]
        if len(new) != 2 or set(new.market) != set(extra_global.MARKETS):
            raise ValueError("Missing additional markets")
        gates["new_markets"] = bool(((new.mean_change > 0) & (new.zero_change >= 0)
                                     & (new.tail_change <= 0)).all())
    for ref in REFERENCES:
        z = compare[(compare.reference == ref) & (compare.strategy == trial)]
        launch = cohorts[(cohorts.reference == ref) & (cohorts.phase == "all")]
        heavy = stress[stress.reference.eq(ref) & stress.strategy.eq(trial)]
        if len(launch) != len(COSTS) or len(heavy) != 12:
            raise ValueError("Missing stress or launch data")
        for fee in COSTS:
            y = z[z.cost_bps.eq(fee)]
            course = y[y["sample"].eq("course")]
            off = y[y["sample"].isin(["mid", "fifth", "first", "early_first"])]
            old = y[y["sample"].isin(["past", "earlier", "archive"])]
            a = launch[launch.cost_bps.eq(fee)].iloc[0]
            if (len(course), len(off), len(old), a.windows) != (3, 9, 6, 43):
                raise ValueError("Incomplete verification")
            checks = dict(
                course=((course.net_change > 0) & (course.drawdown_change >= 0)
                        & (course.sharpe_change > 0) & (course.tail_change <= 0)).all(),
                launches=(a.net_wins >= 22 and a.sharpe_wins >= 22 and a.drawdown_median >= 0
                          and a.tail_median <= 0 and a.matched_median > 0),
                shifted=((off.net_change > 0).sum() >= 5 and off.drawdown_change.mean() >= 0
                         and off.tail_change.mean() <= 0),
                early=(old.net_change.median() > 0 and old.drawdown_change.median() >= 0
                       and old.tail_change.median() <= 0))
            if trial == "ordered":
                fresh = y[y["sample"].eq("before_end")]
                if len(fresh) != 3:
                    raise ValueError("Missing new calendar")
                checks["before_end"] = ((fresh.net_change > 0).sum() >= 2
                                        and fresh.drawdown_change.mean() >= 0 and fresh.tail_change.mean() <= 0)
            gates.update({f"{ref}_{fee}_{name}": bool(ok) for name, ok in checks.items()})
        gates[ref+"_stress"] = bool((heavy.net_change > 0).sum() >= 7 and heavy.drawdown_change.median() >= 0
                                     and heavy.tail_change.median() <= 0)
    return dict(criteria=gates, timing_abroad_passed=int(outside.sum()), accepted=all(gates.values()))


def diagnostics(months, strategies):
    """同步重采样三个市场的连续月份。另逐年剔除，评估单年及极端月份对结论的影响。"""
    intervals, omissions = [], []
    for sample in ("course", "mid", "before_end", "fifth"):
        part = months[months["sample"].eq(sample)]
        pivot = part.pivot(index="month", columns=["market", "cost_bps", "rule"], values="net_return")
        sizes = part.groupby("month").days
        if (len(pivot) != (131 if sample == "fifth" else 96)
                or not sizes.nunique().eq(1).all() or pivot.isna().any().any()):
            raise ValueError("Unpaired month")
        days = sizes.first().reindex(pivot.index).to_numpy()
        meta, diff = [], []
        for m, fee, ref, strategy in product(sorted(part.market.unique()), COSTS, REFERENCES, strategies):
            key = dict(sample=sample, market=m, cost_bps=fee, reference=ref, strategy=strategy)
            before, after = (np.log1p(pivot[m, fee, name].to_numpy()) for name in (ref, strategy))
            change = after-before
            meta.append(key)
            diff.append(change)
            # 移除已实现的增长，未来持仓仍继承原值，不是另一条可执行的路径。
            periods = {str(y): pivot.index.year == y for y in pivot.index.year.unique()}
            periods["best_two_months"] = np.isin(np.arange(len(pivot)), np.argsort(change)[-2:])
            for label, mask in periods.items():
                scale = ps.g.ANNUAL/days[~mask].sum()
                a, b = np.expm1([before[~mask].sum()*scale, after[~mask].sum()*scale])
                omissions.append(dict(key, omitted=label, before=a, after=b, change=b-a))
        for block in (3, 6, 12):
            z = ps.p.synchronized_intervals(np.column_stack(diff), days, block)
            intervals.append(pd.concat([pd.DataFrame(meta), z], axis=1))
    return pd.concat(intervals, ignore_index=True), pd.DataFrame(omissions)


def save(tables, output, *, allow_empty=()):
    for key, frame in tables.items():
        numeric = frame.select_dtypes("number")
        if ((frame.empty and (key not in allow_empty or not len(frame.columns)))
                or frame.isna().any().any() or not np.isfinite(numeric).all().all()):
            raise ValueError("Incomplete output "+key)
    output.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        r.save_csv(frame, output/(key+".csv"))


def beijing_check(data, output):
    """可选验证。只需第三方北交所本地数据，不向项目写入未授权的个股数据。"""
    tables = pool((data, "bj", "bj"))
    for name in ("stress", "tracking", "contributions", "batches"):
        tables.pop(name)
    if not tables["accounts"].observations.eq(657).all() or not tables["accounts"].rebalances.eq(33).all():
        raise ValueError("Missing Beijing sessions")
    save(tables, output)
    print(tables["comparisons"][["strategy", "reference", "cost_bps", "net_change",
                                 "sharpe_change", "drawdown_change", "tail_change"]].to_string(index=False))


def study(data, output):
    tasks = [(data, m, kind) for kind in ("regular", "mid", "first", "before_end") for m in ps.p.MARKETS]
    tasks.extend((data, m, "fifth") for m in ps.h.MARKETS)
    tasks.extend((data, "chinext", k) for k in ("archive", "early_first"))
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(pool, tasks))
    blocks = {}
    for item in rows:
        batches = item.pop("batches")
        if blocks.keys() & batches.keys():
            raise ValueError("Duplicate trading tranche")
        blocks.update(batches)
    tables = {k: pd.concat([x[k] for x in rows if not x[k].empty], ignore_index=True) for k in rows[0]}
    tables.update(staggered.assemble(blocks, RULES))
    tables["probes"] = pd.concat([external(data, trial, extra) for trial, extra in
                                  ((MAIN, False), ("ordered", False), ("ordered", True))], ignore_index=True)
    tables["intervals"], tables["omissions"] = diagnostics(tables["monthly"], TRIALS)
    tables["st_audit"] = sh_recent.audit(data)
    a, changes = tables["accounts"], tables["comparisons"]
    tables["launches"] = ps.launches(changes[changes.strategy.isin(TRIALS)])
    tests = {trial: assess(changes, tables["launches"], tables["probes"], tables["stress"], trial)
             for trial in TRIALS}
    keys = ["market", "sample", "start_year", "cost_bps"]
    if (a.duplicated(keys+["rule"]).any() or a.end.max() > ps.CUTOFF or tables["signals"].signal_date.max() > ps.CUTOFF
            or not a.groupby(keys).rule.apply(lambda arms: set(RULES).issubset(arms)).all()
            or len(a) != len(COSTS)*(4*(43+6+2+3+9+3)+3*len(EXTRA))
            or (a.max_participation > .05+1e-10).any()):
        raise ValueError("Missing or invalid account")
    save(tables, output)
    inputs = [k for k in ps.FILES if k != "monthly_probes"]
    inputs += ["sh_recent", "before_end", "auction_guard", "global_check", "extra_global"]
    meta = dict(reference_revision="c9ff8308bfedc5012be0b704403c309e18d66abc",
                status_correction="Both references and both trials use the same updated Shanghai ST flags.",
                capital_rmb=r.DEFAULT_CONFIG["initial_capital_rmb"], cutoff=str(ps.CUTOFF.date()),
                inputs=[describe(data/(k+".npz")) for k in inputs], checks=tests,
                rows={k: len(df) for k, df in tables.items()}, rebalances=int(a.rebalances.sum()),
                scope="Historical research. Correlated periods. Offshore results test only position sizing.")
    r.write_json(output/"validation.json", meta)
    cols = ["market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover"]
    print(a.loc[a["sample"].eq("course") & a.cost_bps.eq(BPS) & a.rule.isin(RULES), cols].round(5).to_string(index=False))
    print("Research gates", tests)
    print("After transaction costs, before product fees.", output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Optional Beijing validation on locally rebuilt data")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    beijing_check(args.data, args.output)
