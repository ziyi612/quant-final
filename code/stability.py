"""市值风格与尾部风险的配对检验。在根目录运行 python run.py --stability。

基准是 generalization.py 的 peer + confirmed。原四维评分兼顾市值、价值、防御和趋势。
用最近 3、6、12 段中的逐段剔除法确认上涨与下跌，模糊信号计半票。每段 21 个交易日。
分别在全部合格股票和其中市值最小的五分之一计算广度。两倍广度限制到半仓至满仓，
两者取小得到 B。五组沿用原评分的分组数。市值相同按原证券顺序排序。

tilt 在原评分上增加 (2B-1) 乘以小市值标准秩的四分之一。半仓时不增加，满仓时多给
一个因子的分量。两个评分分别用原仓位、B 和 B 的平方交易。主比较是 tilt + dual 相对
peer + confirmed。defensive 将仓位下限降到四分之一，不宣称能限制实际回撤。
均按月换仓，信号日后分两次成交。若合格股票太少，或旧仓受限，实际仓位会偏离目标。

overview.csv 比较三种方案。两个 effect 是对先改选股和先改仓位的次序取均值。
差异均为新方案减基准，回撤为负数，worst_5pct_loss 为最差 5% 交易日的平均损失。
accounts.csv 包含六种组合，交易费已扣，另扣管理费和托管费的结果见 after_product_fees。
orders.csv 为两次实际成交的月账。signals.csv 为两组股票的月末投票、目标仓位和风格系数。
历史、课程期、年初重开和延续建仓的日历见 generalization.py，2026 年仅比较累计收益。
positive_month_share 只统计完整月份，2026 年 6 月初的两个交易日仍计入收益和费用。
launches.csv 汇总三年建仓窗口，同市场同余数组内不重叠。intervals.csv 同步抽取连续月块，
区间覆盖本表内三个市场在固定费率下的五种改变的年化对数收益差，不涵盖此前探索过的其他策略。
stress.csv 在 2018 至 2025 年分别重算按代码哈希拆分的两个股票池和资金规模、冲击情景。
两半均独立重算排名、广度与持仓，沿用一亿元本金和一百只的目标。冲击系数为假设值。

这些历史时期已参与过评分、平滑、仓位、交易方式和风险控制等多种方案的比较。
分组及重开账户衡量规则对输入的敏感性。不同股票池共享市场周期，不能当作未知未来。
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import generalization as g
import persistence as p
import persistence_forward as pf
import research as r
from adaptive import Forecast, centered_rank, peer_score
from capacity import check_bounds, run_window
from capacity_stress import check_costs
from cohorts import replay_period
from continuity import metrics
from followup import END
from market_data import describe

ARMS = tuple(product(("peer", "tilt"), ("confirmed", "dual", "defensive")))
BASE, PRIMARY, DEFENSIVE = ("peer", "confirmed"), ("tilt", "dual"), ("tilt", "defensive")
DIRECTIONS = {"net_change": 1, "matched_change": 1, "drawdown_change": 1, "tail_change": -1,
              "turnover_change": -1, "cost_rate_change": -1}


def signal_rule(history, mv, score):
    """history 只含合格股票，最后一行是信号日。按同一组股票的过去价格计算两组投票。"""
    if (mv.ndim != 1 or not mv.size or score.shape != mv.shape or history.shape != (253, len(mv))
            or not np.isfinite(history).all() or (history <= 0).any() or not np.isfinite(score).all()
            or not np.isfinite(mv).all() or (mv <= 0).any()):
        raise ValueError("Invalid signal history, market cap or score")
    marks = history[::21]
    returns = np.log(marks[1:]/marks[:-1])
    votes = np.stack([np.sign(p.confirmed_sum(returns[-n:])) for n in (3, 6, 12)])
    small = np.array_split(np.argsort(mv, kind="stable"), 5)[0]
    broad = np.median(((votes+1)/2).mean(axis=1))
    narrow = np.median(((votes[:, small]+1)/2).mean(axis=1))
    gross = float(np.clip(2*broad, .5, 1.))
    budget = float(np.clip(2*min(broad, narrow), .5, 1.))
    tilt = 2*budget-1
    result = score+tilt*centered_rank(-mv)/4
    return result, dict(eligible=len(mv), small=len(small), broad=broad, narrow=narrow,
                        confirmed=gross, dual=budget, defensive=budget**2, tilt=tilt)


def signals(b, ss, reference=None):
    forecasts, records = {}, []
    for s in ss:
        ids = np.flatnonzero(s.eligible)
        i = s.index
        if i < 252 or s.date != b.dates[i] or i in forecasts:
            raise ValueError("Duplicate, shifted or insufficient signal history")
        x = peer_score(b, s) if reference is None else reference[i].scores["peer5"]
        mv = b.frames["total_mv"].iloc[i].to_numpy()[ids]
        y = np.zeros_like(x)
        y[ids], row = signal_rule(b.marks[i-252:i+1, ids], mv, x[ids])
        forecasts[i] = Forecast({"peer": x, "tilt": y}, {}, np.nan)
        records.append(dict(signal_date=s.date, **row))
    return forecasts, pd.DataFrame(records)


def setup(data, market):
    inputs, reference = g.design(data, market)
    panels, records = [], []
    for b, ss, old, prices in inputs:
        scores, stats = signals(b, ss, old)
        panels.append((b, ss, scores, prices))
        records.append(stats)
    stats = pd.concat(records, ignore_index=True)
    dates = stats.signal_date
    if dates.duplicated().any() or not dates.is_monotonic_increasing or set(dates) != set(reference):
        raise ValueError("Missing or repeated signal month")
    np.testing.assert_allclose(stats.confirmed, dates.map(reference), atol=1e-12, rtol=0)
    return tuple(panels), stats


def settings(arm, fee):
    if arm not in ARMS:
        raise ValueError("Unknown score or budget")
    spec, policy = p.choice("breadth_only", fee, {})
    spec.update(model=arm[0], square_breadth=arm[1] == "defensive")
    return spec, policy


def budgets(stats, arm):
    name = "confirmed" if arm[1] == "confirmed" else "dual"
    return stats.set_index("signal_date", verify_integrity=True)[name].to_dict()


def loss_tail(daily):
    """最差 5% 交易日的平均损失，零头向上取整。"""
    x = np.asarray(daily, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Need finite daily returns")
    n = (len(x)+19)//20
    return -np.partition(x, n-1)[:n].mean()


def account(d, t, short, *, cfg=None):
    cfg = r.DEFAULT_CONFIG if cfg is None else cfg
    row = metrics(d, t, cfg, short)
    rate = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/g.ANNUAL
    net = (1+row["total_return"])*(1-rate)**len(d)
    months = d.groupby(d.date.dt.to_period("M"))
    positive = months.nav.last() > months.prior.first()
    if short and d.date.iat[-1] == pd.Timestamp(END):
        positive = positive.iloc[:-1]
    if not len(positive):
        raise ValueError("Monthly hit rate requires a full month")
    row.update(measure="total_return" if short else "annualized_return",
               after_product_fees=net**(1 if short else g.ANNUAL/len(d))-1,
               worst_5pct_loss=loss_tail(d.return_net), positive_month_share=positive.mean())
    return row


def intervals(orders):
    """所有股票池和备选方案共用同一批月份。"""
    sample = orders.loc[orders["sample"] == "course"]
    days = sample.groupby("date").days
    if len(days) != 96 or not days.nunique().eq(1).all():
        raise ValueError("Need 96 common monthly periods")
    grid = sample.pivot(index="date", columns=["market", "cost_bps", "score", "exposure"], values="net_return")
    keys, effects = [], []
    for market, fee in product(p.MARKETS, COSTS):
        for arm in ARMS[1:]:
            keys.append(dict(market=market, cost_bps=fee, score=arm[0], exposure=arm[1]))
            effects.append(np.log1p(grid[market, fee, *arm])-np.log1p(grid[market, fee, *BASE]))
    matrix = np.column_stack(effects)
    sizes = days.first().reindex(grid.index).to_numpy()
    tables = [p.synchronized_intervals(matrix, sizes, block) for block in (3, 6, 12)]
    return pd.concat([pd.concat([pd.DataFrame(keys), q], axis=1) for q in tables], ignore_index=True)


def launches(overview):
    """列出每一种不重叠起点选法，也保留全部重叠窗口。"""
    rows = []
    runs = overview[overview["sample"] == "launch"]
    for (market, fee), group in runs.groupby(["market", "cost_bps"]):
        for phase in ("all", "0", "1", "2"):
            z = group if phase == "all" else group[group.start_year % 3 == int(phase)]
            if not len(z) or (phase != "all" and (np.diff(sorted(z.start_year)) < 3).any()):
                raise ValueError("Missing or overlapping start years")
            row = dict(market=market, cost_bps=fee, phase=phase, windows=len(z))
            for field, direction in DIRECTIONS.items():
                delta = z[field]
                row[field+"_wins"] = int((delta*direction > 1e-10).sum())
                row[field+"_median"] = delta.median()
                row[field+"_worst"] = delta.min() if direction > 0 else delta.max()
            rows.append(row)
    return pd.DataFrame(rows)


def compare(key, records):
    short = key["sample"] in ("carry", "cash")
    old, a = records[BASE]
    new, b = records[PRIMARY]
    cautious = records[DEFENSIVE][0]
    measure = old["measure"]
    values = {k: row[measure] for k, (row, _) in records.items()}
    diff = values[PRIMARY]-values[BASE]
    selection = (diff+values["tilt", "confirmed"]-values["peer", "dual"])/2
    return dict(key, start=old["start"], end=old["end"], measure=measure,
                baseline=values[BASE], primary=values[PRIMARY], defensive=values[DEFENSIVE],
                net_change=diff, selection_effect=selection, exposure_effect=diff-selection,
                matched_change=g.matched(a, b, short), baseline_drawdown=old["max_drawdown"],
                primary_drawdown=new["max_drawdown"], defensive_drawdown=cautious["max_drawdown"],
                drawdown_change=new["max_drawdown"]-old["max_drawdown"],
                tail_change=new["worst_5pct_loss"]-old["worst_5pct_loss"],
                cost_rate_change=new["sum_daily_cost_rates"]-old["sum_daily_cost_rates"],
                turnover_change=new["mean_turnover"]-old["mean_turnover"])


def market_study(panels, stats, market):
    overview, accounts, orders = [], [], []
    maps = {arm: budgets(stats, arm) for arm in ARMS}
    for (label, start, end), fee in product(g.schedules(market), COSTS):
        periods = ((label, start, end),)
        if label == "course":
            periods = (("course", *p.PERIODS["course"]), ("carry", pf.START, END))
        records = {name: {} for name, _, _ in periods}
        for arm in ARMS:
            spec, policy = settings(arm, fee)
            daily, events = replay_period(panels, spec, policy, start, end, exposure_by_date=maps[arm])
            for name, a, z in periods:
                key = dict(market=market, cost_bps=fee, sample=name, start_year=int(a[:4]))
                d = daily[daily.date.between(a, z)]
                t = events[events.date.between(a, z)]
                row = account(d, t, name in ("carry", "cash"))
                records[name][arm] = row, d.set_index("date").return_net
                tags = dict(key, score=arm[0], exposure=arm[1])
                accounts.append(dict(tags, **row))
                orders.append(g.monthly(d, t, fee).assign(**tags))
        for name, a, _ in periods:
            key = dict(market=market, cost_bps=fee, sample=name, start_year=int(a[:4]))
            overview.append(compare(key, records[name]))
    return pd.DataFrame(overview), pd.DataFrame(accounts), pd.concat(orders, ignore_index=True)


def split_codes(codes):
    """分组只依赖证券代码，不使用未来是否继续交易等信息。"""
    return np.array([hashlib.sha256(str(x).encode("utf8")).digest()[0] % 2 for x in codes])


def stress(panels, stats, market):
    """单独跑课程期。拆分股票池与改变市场冲击系数是两组不同实验。"""
    b, source, full, prices = panels[-1]
    start, end = p.PERIODS["course"]
    ss = [s for s in source if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    if len(ss) != 96:
        raise ValueError("Missing course signals")
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end)
    fee = cfg["one_way_cost_bps"]
    initial = cfg["initial_capital_rmb"]
    groups = split_codes(b.codes)
    rows = []
    for part in ("all", 0, 1):
        if part == "all":
            subset, forecasts, panel_stats = ss, full, stats
            cases = tuple(product((initial, 3*initial), (0., .5, 1.)))
        else:
            subset = []
            for s in ss:
                eligible = s.eligible & (groups == part)
                subset.append(replace(s, eligible=eligible, z=r.preprocess(s.raw, eligible, cfg)))
            forecasts, panel_stats = signals(b, subset)
            cases = ((initial, 0.),)
        for (capital, kappa), arm in product(cases, (BASE, PRIMARY, DEFENSIVE)):
            spec, policy = settings(arm, fee)
            by_date = budgets(panel_stats, arm)
            spec.update(initial_capital=capital, impact_coefficient=kappa,
                        confirmed_exposure={s.index: by_date[s.date] for s in subset})
            local = dict(cfg, initial_capital_rmb=capital)
            d, t, _ = run_window(b, subset, forecasts, prices, spec, local, policy)
            check_bounds(t, policy, local)
            amount, impact = check_costs(d, fee, kappa)
            np.testing.assert_allclose(amount, (t.first_buys+t.first_sales+t.second_buys).sum(), atol=1e-10, rtol=0)
            dates = b.dates[(b.dates >= start) & (b.dates <= end)]
            if (not pd.DatetimeIndex(d.date).equals(dates) or len(d) != 1942
                    or not np.array_equal(t.signal_date, [s.date for s in subset])):
                raise ValueError("Shifted impact or split calendar")
            row = metrics(d, t, local, False)
            rows.append(dict(market=market, universe=str(part), score=arm[0], exposure=arm[1],
                             capital_rmb=capital, impact_coefficient=kappa, cost_bps=fee,
                             mean_eligible=np.mean([s.eligible.sum() for s in subset]),
                             impact_rmb=impact*capital, **row))
    return pd.DataFrame(rows)


def validate(overview, accounts, orders, signals_table, stressed):
    overview_idx, full = g.validate_accounts(overview, accounts, orders, ARMS)
    for key, row in overview_idx.iterrows():
        base, main, defense = (full.loc[(*key, *arm)] for arm in (BASE, PRIMARY, DEFENSIVE))
        measure = base.measure
        change = main[measure]-base[measure]
        np.testing.assert_allclose([row.baseline, row.primary, row.defensive, row.net_change,
                                    row.selection_effect+row.exposure_effect, row.drawdown_change],
                                   [base[measure], main[measure], defense[measure], change, change,
                                    main.max_drawdown-base.max_drawdown], atol=1e-11, rtol=0)
    z = signals_table.set_index(["market", "signal_date"], verify_integrity=True)
    if ((z.dual > z.confirmed).any() or not z.dual.between(.5, 1.).all()
            or not z.tilt.between(0, 1).all() or (z.small != np.ceil(z.eligible/5)).any()):
        raise ValueError("Bad position or universe size")
    np.testing.assert_allclose(z.defensive, z.dual**2)
    np.testing.assert_allclose(z.tilt, 2*z.dual-1)
    for name, orders_by_rule in orders.groupby("exposure"):
        ix = pd.MultiIndex.from_frame(orders_by_rule[["market", "signal_date"]])
        budget = z[name].reindex(ix).to_numpy()
        if not np.isfinite(budget).all() or (orders_by_rule.desired.to_numpy() > budget+1e-10).any():
            raise ValueError("Order above breadth budget or missing signal")
    capital = r.DEFAULT_CONFIG["initial_capital_rmb"]
    fee = r.DEFAULT_CONFIG["one_way_cost_bps"]
    fields = ["market", "universe", "score", "exposure", "capital_rmb", "impact_coefficient"]
    cases = stressed.set_index(fields, verify_integrity=True)
    expected = set()
    for m, arm in product(p.MARKETS, (BASE, PRIMARY, DEFENSIVE)):
        for size, kappa in product((capital, 3*capital), (0., .5, 1.)):
            expected.add((m, "all", *arm, size, kappa))
        for part in ("0", "1"):
            expected.add((m, part, *arm, capital, 0.))
        plain = cases.loc[(m, "all", *arm, capital, 0.)]
        study = full.loc[(m, fee, "course", 2018, *arm)]
        cols = ["annualized_return", "max_drawdown", "mean_turnover", "sum_daily_cost_rates"]
        np.testing.assert_allclose(plain[cols].to_numpy(float), study[cols].to_numpy(float), atol=1e-10, rtol=0)
    if set(cases.index) != expected or not np.isfinite(stressed.select_dtypes("number")).all().all():
        raise ValueError("Incomplete sensitivity analysis")


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"stability.json"
    r.write_json(manifest, {"passed": False})
    batches = []
    for market in p.MARKETS:
        panels, stats = setup(data, market)
        frames = market_study(panels, stats, market)
        batches.append((*frames, stats.assign(market=market), stress(panels, stats, market)))
        print(f"Completed {market} launch windows, cost tests and security splits.", flush=True)
        del panels
    overview, accounts, orders, diagnostics, stressed = (pd.concat(z, ignore_index=True) for z in zip(*batches))
    validate(overview, accounts, orders, diagnostics, stressed)
    blocks = intervals(orders)
    summary = launches(overview)
    for name, frame in (("overview", overview), ("accounts", accounts), ("orders", orders),
                        ("signals", diagnostics), ("stress", stressed), ("launches", summary), ("intervals", blocks)):
        r.save_csv(frame, output/f"{name}.csv")
    code = Path(__file__).resolve().parent
    r.write_json(manifest, {
        "passed": True, "baseline": BASE, "primary": PRIMARY, "defensive": DEFENSIVE,
        "account_segments": len(accounts), "rebalances": len(orders), "stress_accounts": len(stressed),
        "launch_windows": int(summary.loc[(summary.phase == "all") & (summary.cost_bps == BPS), "windows"].sum()),
        "scope": "Exploratory historical results. Shared calendar, overlapping launches and prior model selection.",
        "capital_rmb": r.DEFAULT_CONFIG["initial_capital_rmb"], "fees_bps_per_side": COSTS,
        "inputs": [describe(data/name) for name in (*pf.INPUTS, "history.npz")],
        "sources": [describe(path) for path in [code.parent/"run.py", *sorted(code.glob("*.py"))]]})
    active = overview[(overview.cost_bps == BPS) & (overview["sample"] != "launch")]
    fields = ["market", "sample", "measure", "baseline", "primary", "defensive", "drawdown_change", "turnover_change"]
    print(active[fields].round(4).to_string(index=False))
    print(f"After trading costs, before product fees. See {(output/'overview.csv').resolve()}")
