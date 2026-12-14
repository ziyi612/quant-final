"""跨股票池与建仓年份的同口径比较。在仓库根目录运行 python run.py --generalization。

两种选股分别是原四因子打分和市值分组打分，均用波动率倒数分配目标。仓位分别取满仓、
原广度、逐段剔除广度。逐段剔除在 3、6、12 段中每次去掉一段，若涨跌方向不能保持一致，
该股计半票，细节见 persistence.py。六个账户分别结算，不能把目标仓位当成交仓位。
三个股票池同一天交易，跨市场成绩共享行情条件。发现改动在课程期有优势后才追加分年检验，
这里没有未知的新时期，不按结果选择窗口或自动替换默认策略。

overview.csv 给出四因子满仓、原策略和仅替换广度后的收益、回撤及差异。selection_effect、
exposure_effect 是按两种改变顺序取平均，二者相加为改进组合与四因子满仓的差额。
vs_original 固定分组评分只改广度，不能与上述两项相加。匹配波动率时仅把较高风险的一方
与零收益现金混合，不另计再平衡费。measure 指明复合年化收益或短期累计收益。
accounts.csv 列示六组结果。history 从 2005 年 2 月起连续到 2025 年末，earlier 从
2016 年 2 月到 2017 年底，course 从 2018 年到 2025 年。carry 延续 course 的资金和
持仓，cash 在 2026 年重开。两者均截至 6 月 2 日。收益已扣交易费，after_product_fees
另扣管理和托管费，不模拟额外市场冲击。orders.csv 是实际交易记录，含调仓月的净收益。
launches.csv 分股票池汇总三年建仓窗口。沪市与深市主板样本自 2006 年、创业板自
2017 年起逐年以一亿元现金建仓，最后一组为 2023 年。每次均重新运行完整交易逻辑。
相邻窗口共享两年，不能视为独立试验。phase 按起始年除以三的余数分组，同组窗口不重叠。
回撤以负值表示，drawdown_change 大于零表示回撤变浅。turnover_change 大于零表示换手增加。
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

import history as h
import persistence as p
import persistence_forward as pf
import research as r
from cohorts import YEARS, replay_period
from continuity import metrics
from fill_risk import inputs
from followup import END
from market_data import describe

SCORES = ("four_factor", "peer")
EXPOSURES = ("full", "breadth", "confirmed")
ARMS = tuple(product(SCORES, EXPOSURES))
KEYS = ["market", "cost_bps", "sample", "start_year"]
ANNUAL = r.DEFAULT_CONFIG["annual_trading_days"]
BASE, ORIGINAL, REVISED = ("four_factor", "full"), ("peer", "breadth"), ("peer", "confirmed")


def schedules(market):
    if market not in p.MARKETS:
        raise ValueError("Unknown universe")
    if market in h.MARKETS:
        yield "history", h.FIRST, "2025-12-31"
    yield "earlier", *p.PERIODS["earlier"]
    yield "course", p.PERIODS["course"][0], END
    yield "cash", pf.START, END
    for year in YEARS:
        if market != "chinext" or year >= 2017:
            yield "launch", f"{year}-01-01", f"{year+2}-12-31"


def design(data, market):
    panels, by_date = [], {}
    for b, ss, prices, forecasts, budgets in inputs(data, market):
        panels.append((b, ss, forecasts, prices))
        for s in ss:
            if s.date in by_date or s.date != b.dates[s.index]:
                raise ValueError("Duplicate or shifted signal across sources")
            by_date[s.date] = budgets[s.index]
    return tuple(panels), by_date


def replay(panels, by_date, start, end, score, exposure, fee):
    if (score, exposure) not in ARMS:
        raise ValueError("Unknown combination")
    model = p.CONTROL if score == "four_factor" else p.CANDIDATE
    spec, policy = p.choice(model, fee, {})
    spec["risk_budget"] = False if exposure == "full" else exposure
    weights = by_date if exposure == "confirmed" else None
    return replay_period(panels, spec, policy, start, end, exposure_by_date=weights)


def decompose(values):
    """同一档费率、股票池和时间段，按两种次序分解选股和仓位影响。"""
    if set(values) != set(ARMS) or not np.isfinite(list(values.values())).all():
        raise ValueError("Need the complete two by three experiment")
    a, b = values[BASE], values["peer", "full"]
    c, d = values["four_factor", "confirmed"], values[REVISED]
    stock, budget = ((b-a)+(d-c))/2, ((c-a)+(d-b))/2
    np.testing.assert_allclose(stock+budget, d-a, rtol=0, atol=1e-12)
    return dict(selection_effect=stock, exposure_effect=budget, vs_four_factor=d-a,
                vs_original=d-values[ORIGINAL], breadth_change_four_factor=c-values["four_factor", "breadth"])


def matched(a, b, short):
    """匹配风险只作事后对照，等比例混入零利率现金。"""
    if (not a.index.equals(b.index) or not a.index.is_unique or not a.index.is_monotonic_increasing
            or len(a) < 2):
        raise ValueError("Different trading calendars")
    daily = np.column_stack([a, b])
    vol = daily.std(axis=0, ddof=1)
    if (not np.isfinite(daily).all() or (daily <= -1).any() or (vol <= 0).any()):
        raise ValueError("Cannot match risk of an undefined account")
    scale = vol.min()/vol
    power = 1. if short else ANNUAL/len(daily)
    adjusted = np.expm1(np.log1p(daily*scale).sum(axis=0)*power)
    return float(adjusted[1]-adjusted[0])


def compare(key, data):
    short = key["sample"] in ("cash", "carry")
    measure = "total_return" if short else "annualized_return"
    actual = {arm: z[0][measure] for arm, z in data.items()}
    pieces = decompose(actual)
    base, old, new = (data[k][0] for k in (BASE, ORIGINAL, REVISED))
    for name in ("start", "end", "observations", "rebalances"):
        if any(x[name] != base[name] for x, _ in data.values()):
            raise ValueError("Six portfolios need common dates")
    return dict(key, start=base["start"], end=base["end"], observations=base["observations"], measure=measure,
                four_factor=actual[BASE], original=actual[ORIGINAL], confirmed=actual[REVISED], **pieces,
                four_factor_drawdown=base["max_drawdown"], original_drawdown=old["max_drawdown"],
                confirmed_drawdown=new["max_drawdown"], drawdown_change=new["max_drawdown"]-old["max_drawdown"],
                matched_vs_original=matched(data[ORIGINAL][1], data[REVISED][1], short),
                turnover_change=new["mean_turnover"]-old["mean_turnover"],
                confirmed_after_product_fees=new["after_product_fees"])


def monthly(daily, orders, fee):
    """从逐日净值核对交易月起止，并保留月初两次实际成交。"""
    data = daily.groupby(daily.date.dt.to_period("M"), sort=True)
    fields = ["signal_date", "date", "completion", "first_buys", "first_sales", "second_buys", "turnover",
              "selected", "desired", "realized", "max_participation"]
    t = orders[fields].reset_index(drop=True).copy()
    if not np.array_equal(t.date, data.date.first()):
        raise ValueError("Incorrect order month")
    t["month_end"] = data.date.last().to_numpy()
    t["days"] = data.size().to_numpy()
    t["opening_nav"], t["closing_nav"] = data.prior.first().to_numpy(), data.nav.last().to_numpy()
    t["opening_cash"], t["closing_cash"] = data.cash_before.first().to_numpy(), data.cash.last().to_numpy()
    t["net_return"] = t.closing_nav/t.opening_nav-1
    t["trading_cost"] = data.trading_cost.sum().to_numpy()
    np.testing.assert_allclose(t.trading_cost, (t.first_buys+t.second_buys+t.first_sales)*fee/10000,
                               atol=1e-10, rtol=0)
    return t


def market_study(data, market):
    panels, by_date = design(data, market)
    overview, accounts, orders = [], [], []
    cfg = r.DEFAULT_CONFIG
    daily_fee = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/ANNUAL
    for (label, start, end), fee in product(schedules(market), h.COSTS):
        periods = ((label, start, end),)
        if label == "course":
            periods = (("course", *p.PERIODS["course"]), ("carry", pf.START, END))
        records = {name: {} for name, _, _ in periods}
        for score, exposure in ARMS:
            daily, events = replay(panels, by_date, start, end, score, exposure, fee)
            for sample, a, z in periods:
                key = dict(market=market, cost_bps=fee, sample=sample, start_year=int(a[:4]))
                d = daily[daily.date.between(a, z)]
                t = events[events.date.between(a, z)]
                short = sample in ("cash", "carry")
                row = metrics(d, t, cfg, short)
                net = (1+row["total_return"])*(1-daily_fee)**len(d)
                row["after_product_fees"] = net**(1 if short else ANNUAL/len(d))-1
                row["measure"] = "total_return" if short else "annualized_return"
                records[sample][score, exposure] = row, d.set_index("date").return_net
                accounts.append(dict(key, score=score, exposure=exposure, **row))
                orders.append(monthly(d, t, fee).assign(**key, score=score, exposure=exposure))
        for sample, a, _ in periods:
            key = dict(market=market, cost_bps=fee, sample=sample, start_year=int(a[:4]))
            overview.append(compare(key, records[sample]))
    return pd.DataFrame(overview), pd.DataFrame(accounts), pd.concat(orders, ignore_index=True)

def launch_summary(overview):
    """相位组内的建仓窗口互不重叠。全体计数仅描述本次样本。"""
    rows = []
    source = overview[overview["sample"] == "launch"]
    for (market, fee), g in source.groupby(["market", "cost_bps"]):
        for phase in ("all", "0", "1", "2"):
            part = g if phase == "all" else g[g.start_year % 3 == int(phase)]
            if not len(part) or (phase != "all" and (np.diff(sorted(part.start_year)) < 3).any()):
                raise ValueError("Overlapping phase group or missing launch")
            row = dict(market=market, cost_bps=fee, phase=phase, windows=len(part),
                       first_year=part.start_year.min(), last_year=part.start_year.max())
            for field in ("vs_four_factor", "vs_original", "matched_vs_original", "drawdown_change",
                          "selection_effect", "exposure_effect", "turnover_change"):
                z = part[field]
                row[field+"_positive"] = int((z > 1e-10).sum())
                row[field+"_median"], row[field+"_min"], row[field+"_max"] = z.median(), z.min(), z.max()
            rows.append(row)
    return pd.DataFrame(rows)


def validate_accounts(overview, accounts, orders, arms, *, extra_samples=None):
    """按实际成交和交易费复算月账，核对跨期移交与各组的比较范围。"""
    expected = set()
    for m, fee in product(p.MARKETS, h.COSTS):
        for name, start, end in schedules(m):
            expected.add((m, fee, name, int(start[:4])))
        expected.add((m, fee, "carry", 2026))
    if extra_samples:
        expected.update(extra_samples)
    summary = overview.set_index(KEYS)
    keys = KEYS+["score", "exposure"]
    stats = accounts.set_index(keys)
    all_runs = {(*key, *arm) for key, arm in product(expected, arms)}
    logs = dict(tuple(orders.groupby(keys)))
    if (set(summary.index) != expected or not summary.index.is_unique or not stats.index.is_unique
            or set(stats.index) != all_runs or set(logs) != all_runs):
        raise ValueError("Account coverage mismatch")
    short = accounts["sample"].isin(["cash", "carry"])
    annual = ["annualized_return", "annualized_volatility", "sharpe_rf0"]
    if not accounts[annual].isna().eq(short, axis=0).all().all():
        raise ValueError("Annual metrics must exclude 2026")
    for frame in (orders, overview, accounts[~short], accounts.drop(columns=annual)):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Incomplete comparison")
    counts = {"history": 251, "earlier": 23, "course": 96, "launch": 36, "cash": 6, "carry": 6}
    cfg = r.DEFAULT_CONFIG
    rate = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/ANNUAL
    if extra_samples:
        for (_, _, sample, _), months in extra_samples.items():
            if counts.setdefault(sample, months) != months:
                raise ValueError("Inconsistent number of months for additional sample")
    calendars = {}
    for key, t in logs.items():
        m, fee, label, year, score, exposure = key
        z = stats.loc[key]
        months = pd.DatetimeIndex(t.date).to_period("M")
        if (not months.equals(pd.period_range(z.start, z.end, freq="M")) or len(t) != counts[label]
                or not t.date.is_monotonic_increasing or t.days.sum() != z.observations
                or z.start.year != year or z.end != t.month_end.iat[-1] or z.start != t.date.iat[0]
                or (label == "launch" and (z.end.year != year+2 or z.end.month != 12 or z.start.month != 1))
                or (t.max_participation > cfg["capacity_participation"]+1e-10).any()):
            raise ValueError("Incomplete or invalid order ledger")
        dates = t[["signal_date", "date", "completion", "month_end", "days"]].reset_index(drop=True)
        if not dates.equals(calendars.setdefault((label, year), dates)):
            raise ValueError("Portfolios or stock pools have different trading dates")
        if label == "carry":
            course = logs[m, fee, "course", 2018, score, exposure]
            initial = [course.closing_nav.iat[-1], course.closing_cash.iat[-1]]
        else:
            initial = [1., 1.]
        previous = np.vstack([initial, t[["closing_nav", "closing_cash"]].to_numpy()[:-1]])
        np.testing.assert_allclose(t[["opening_nav", "opening_cash"]], previous, rtol=1e-10, atol=1e-10)
        notional = t.first_buys+t.second_buys+t.first_sales
        cost = notional*fee/10000
        np.testing.assert_allclose(t.turnover, notional/(2*t.opening_nav), atol=1e-10, rtol=0)
        np.testing.assert_allclose(t.trading_cost, cost, atol=1e-10, rtol=0)
        np.testing.assert_allclose(t.net_return, t.closing_nav/t.opening_nav-1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(t.closing_cash, t.opening_cash+t.first_sales-t.first_buys-t.second_buys-cost,
                                   rtol=1e-10, atol=1e-10)
        multiple = np.prod(1+t.net_return)
        power = 1. if label in ("cash", "carry") else ANNUAL/z.observations
        after = (multiple*(1-rate)**z.observations)**power-1
        np.testing.assert_allclose([z.total_return, z[z.measure], z.after_product_fees, z.mean_turnover,
                                    z.trading_cost_rmb],
                                   [multiple-1, multiple**power-1, after, t.turnover.mean(),
                                    cost.sum()*cfg["initial_capital_rmb"]], rtol=1e-10, atol=1e-9)
    return summary, stats


def validate(overview, accounts, orders):
    summary, stats = validate_accounts(overview, accounts, orders, ARMS)
    for key, note in summary.iterrows():
        values = {k: stats.loc[(*key, *k), note.measure] for k in ARMS}
        changed = (values[REVISED]-values[BASE])
        np.testing.assert_allclose([note.selection_effect+note.exposure_effect, note.vs_four_factor,
                                    note.vs_original, note.confirmed, note.original, note.four_factor],
                                   [changed, changed, values[REVISED]-values[ORIGINAL], values[REVISED],
                                    values[ORIGINAL], values[BASE]], atol=1e-10, rtol=0)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"generalization.json"
    r.write_json(manifest, {"passed": False})
    batches = []
    for market in p.MARKETS:
        batches.append(market_study(data, market))
        print(f"Replayed six combinations and all launch years on {market}.", flush=True)
    overview, accounts, orders = (pd.concat(group, ignore_index=True) for group in zip(*batches))
    validate(overview, accounts, orders)
    launches = launch_summary(overview)
    for name, frame in (("overview", overview), ("accounts", accounts), ("orders", orders), ("launches", launches)):
        r.save_csv(frame, output/f"{name}.csv")
    code = Path(__file__).resolve().parent
    r.write_json(manifest, {
        "passed": True, "scores": SCORES, "exposures": EXPOSURES, "comparisons": len(overview),
        "account_segments": len(accounts), "rebalances": len(orders),
        "accounts": int(accounts["sample"].ne("carry").sum()),
        "launch_windows": len(overview[overview["sample"].eq("launch") & overview.cost_bps.eq(BPS)]),
        "scope": "Previously observed time periods. Overlapping 36-month launches, no independent win rate.",
        "capital_rmb": r.DEFAULT_CONFIG["initial_capital_rmb"], "costs_bps_per_side": h.COSTS,
        "inputs": [describe(data/name) for name in (*pf.INPUTS, "history.npz")],
        "sources": [describe(path) for path in [code.parent/"run.py", *sorted(code.glob("*.py"))]]})
    focus = overview[(overview.cost_bps == BPS) & (overview["sample"] != "launch")]
    cols = ["market", "sample", "measure", "four_factor", "original", "confirmed", "vs_original",
            "confirmed_drawdown"]
    print(f"{BPS} bp per side. Returns after trading costs, before product fees.")
    print(focus[cols].round(4).to_string(index=False))
    print(f"See {(output/'overview.csv').resolve()} and launches.csv for the 36-month comparisons.")
