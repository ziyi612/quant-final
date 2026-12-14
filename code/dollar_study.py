"""用美元股票和两组黄金、国债基金复验原有五种配置。运行 python run.py --dollars。

股价归档用于过往选股研究，本次首次联合回放美元委托和基金持仓。仅保留 2016 年底以前数据。
按历史交易状态、近 20 日交易额、近一年收益、波动和同类股票表现选股，不含财务因子。
all 是 a 和 b 的并集。每笔成交按万分之五扣费。不同基金组合和压力测试共享行情，勿当作独立试验。
cash 为股票组合加闲置现金，stock_bid 只变更买入限价。static 在剩余额度内平分给两只基金，
reserve 按趋势投票，priority 在 static 基础上增加限价、股票优先和基金退出额度约束。
普通账户首次按下一交易日收盘、补单按再下一日开盘成交，压力账户增加资金、降低参与率，
按过去成交额中位数限制股票交易并排除过去一年曾大幅跳价的股票，计入冲击，补单延至收盘。
基金使用各自历史成交均额。缺报当天按旧价记账且不可成交，期末缺价持仓另测归零。
按连续复权单位近似交易，未验证当时可用的复权版本。沿用前收 110% 成交保护上界，
超出上界的卖单也不成交。这是资金和额度模型，并非美国交易所涨跌停或真实交收规则。
intervals 在全部配对上同步抽取 3、6、12 个月连续区块，报告年化对数差的点估计和
联合区间。omissions 从已实现路径扣除一个自然年或相对最好的两个月，不再生成委托。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

import foreign_funds
import fund_attribution
import priority_study
import reserve
import us_execution as us
from breadth_study import save
from market_data import describe
from trading_cost import COSTS, RATE

PAIRS = ("GLD_IEF", "IAU_SHY")
KEYS = ["subset", "strict", "pair", "cost_bps"]
REFS = ("cash", "stock_bid", "static", "reserve")
TRIAL = "priority"
RULES = (*REFS, TRIAL)
CONTRASTS = {TRIAL: REFS, **{name: ("cash",) for name in REFS[1:]}}


def run_group(job):
    data, subset = job
    rows, changes, daily, orders, attribution, eligibility = [], [], [], [], [], []
    for strict in (False, True):
        panels, stats = us.prepare(data, subset, strict)
        eligibility.append(stats[["count", "ordered"]].reset_index().assign(subset=subset, strict=strict))
        controls = {}
        for pair in PAIRS:
            f = foreign_funds.read(data, alt=pair == PAIRS[1])
            batch = reserve.prepare(panels, f)
            for fee in COSTS:
                key = dict(subset=subset, strict=strict, pair=pair, cost_bps=fee)
                results, pieces = {}, {}
                for name in RULES:
                    # 复用此前冻结的规则，纯股票现金对照在原实验中名为 neighbors。
                    rule = "neighbors" if name == "cash" else name
                    a, d, t = priority_study.single(rule, fee, us.FIRST, us.LAST, None, None,
                                                     batch, stats, severe=strict, usd=True)
                    results[name] = a, d.set_index("date").return_net
                    if name == "cash":
                        schedule = t.signal_date.to_numpy()
                    elif not np.array_equal(schedule, t.signal_date):
                        raise ValueError("Policy changed signal dates")
                    if name in ("cash", "stock_bid"):
                        baseline = controls.setdefault((name, fee), d.nav.to_numpy())
                        np.testing.assert_allclose(baseline, d.nav, atol=1e-12, rtol=0)
                    rows.append(dict(rule=name, **key, **a))
                    daily.append(d[priority_study.DAYS].assign(rule=name, **key))
                    if name == TRIAL:
                        orders.append(t.assign(rule=name, **key))
                    if not strict:
                        pieces[name] = fund_attribution.decompose(d, t, f, RATE)
                for name, refs in CONTRASTS.items():
                    for row in reserve.ps.compare_one(results, key, name, refs):
                        ref = row["reference"]
                        row["zero_change"] = results[name][0]["annual_zero"]-results[ref][0]["annual_zero"]
                        changes.append(row)
                        if pieces:
                            g, b, s = pieces[name]-pieces[ref]
                            attribution.append(dict(**key, strategy=name, reference=ref, gold=g, bond=b,
                                                    stocks=s, annual_log_gap=g+b+s))
        print("Completed USD", subset, "stress" if strict else "ordinary", flush=True)
    return dict(accounts=pd.DataFrame(rows), comparisons=pd.DataFrame(changes),
                daily=pd.concat(daily, ignore_index=True), orders=pd.concat(orders, ignore_index=True),
                eligibility=pd.concat(eligibility, ignore_index=True), attribution=pd.DataFrame(attribution))


def decide(tables):
    a, c = tables["accounts"], tables["comparisons"]
    keys = list(product(us.GROUPS, (False, True), PAIRS, COSTS))
    expected = {(*k, name) for k in keys for name in RULES}
    pairs = {(*k, name, ref) for k in keys for name, refs in CONTRASTS.items() for ref in refs}
    for df, more, required in ((a, ["rule"], expected), (c, ["strategy", "reference"], pairs)):
        if (len(df) != len(required) or set(df[KEYS+more].itertuples(index=False, name=None)) != required
                or not df.start.eq(pd.Timestamp("2006-04-03")).all()
                or not df.end.eq(pd.Timestamp("2016-12-30")).all()):
            raise ValueError("Incomplete USD comparison")
    if (not a.observations.eq(2707).all() or not a.starting_assets_usd.eq(np.where(a.strict, 3e7, 1e7)).all()
            or (a.max_participation > np.where(a.strict, .025, .05)+1e-10).any()
            or not np.allclose(a.mean_stock_weight+a.mean_cash+a.mean_gold+a.mean_bond, 1., atol=1e-9, rtol=0)):
        raise ArithmeticError("Incorrect USD session, capacity or holdings")
    eps = 1e-10
    c["joint"] = (c.net_change.gt(eps) & c.sharpe_change.gt(eps) & c.tail_change.le(eps)
                  & c.drawdown_change.ge(-eps) & c.zero_change.ge(-eps))
    checks = {ref: bool(c.loc[c.strategy.eq(TRIAL) & c.reference.eq(ref), "joint"].all()) for ref in REFS}
    return dict(criteria=checks, accepted=all(checks.values()))


def time_checks(daily):
    """同步抽取连续月块。另测剔除最佳两月或任一自然年的持有期收益差，不重做交易。"""
    wide = daily.pivot(index="date", columns=KEYS+["rule"], values="return_net")
    months = wide.index.to_period("M")
    days = wide.groupby(months).size().to_numpy()
    expected = set(product(us.GROUPS, (False, True), PAIRS, COSTS, RULES))
    if len(wide) != 2707 or set(wide.columns) != expected or wide.isna().any().any() or len(days) != 129:
        raise ValueError("Incomplete paired returns")
    logs = np.log1p(wide).groupby(months).sum()
    keys, gaps, omitted = [], [], []
    for tag in product(us.GROUPS, (False, True), PAIRS, COSTS):
        after = logs[(*tag, TRIAL)].to_numpy()
        for ref in REFS:
            key = dict(zip(KEYS, tag, strict=True), reference=ref)
            before = logs[(*tag, ref)].to_numpy()
            change = after-before
            keys.append(key)
            gaps.append(change)
            keep = {str(y): logs.index.year != y for y in logs.index.year.unique()}
            keep["best_two_months"] = ~np.isin(np.arange(len(after)), np.argsort(change)[-2:])
            for label, mask in keep.items():
                rates = np.expm1(np.array([before[mask].sum(), after[mask].sum()])*252/days[mask].sum())
                omitted.append(dict(**key, omitted=label, before=rates[0], after=rates[1], change=rates[1]-rates[0]))
    bands = []
    for block in (3, 6, 12):
        ci = reserve.ps.p.synchronized_intervals(np.column_stack(gaps), days, block)
        bands.append(pd.concat([pd.DataFrame(keys), ci], axis=1))
    return pd.concat(bands, ignore_index=True), pd.DataFrame(omitted)


def study(data, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(run_group, [(data, subset) for subset in us.GROUPS]))
    tables = {name: pd.concat([r[name] for r in runs], ignore_index=True) for name in runs[0]}
    checks = decide(tables)
    tables["intervals"], tables["omissions"] = time_checks(tables["daily"])
    save(tables, output)
    reserve.ps.r.write_json(output/"validation.json", dict(
        checks=checks, candidate=TRIAL, reference_revision="bc504243bd424ca17dd63e591985f568fb9c4580",
        cutoff="2016-12-30", inputs=[describe(data/f) for f in ("dollars.npz", "foreign_funds.npz")],
        rows={k: len(v) for k, v in tables.items()},
        limitations="Historical adjusted quotes, incomplete delistings and potential survivor bias. "
                    "No queue, tick size, lot, tax or exchange-specific auction model. "
                    "2011-02-17 has 190 reporting stocks and no fund quotes. Missing names carry previous marks. "
                    "Sales above 110 percent of the previous close are blocked by the simulator. "
                    "Subsets share dates. The pooled run contains both halves. "
                    "Stock-only controls repeat for each fund pair. This is a transfer test, not a live forecast."))
    c = tables["comparisons"]
    print(c.loc[c.strategy.eq(TRIAL)].groupby(["reference", "strict"]).joint.agg(["sum", "size"]))
    print("USD research gates passed", checks["accepted"], output)
