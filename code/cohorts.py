"""建仓年份敏感性。项目根目录运行 python code/cohorts.py，默认输出 results_cohorts。

cohort_accounts.csv 从 2006 至 2023 年逐年以相同现金建仓，各持有完整 36 个月。
每个起点只使用当时以前的历史预热，资金和持仓不继承。对照为同一组内打分与广度信号，
仅比较原委托和容量约束下的缓冲补位。换库时保留各股市值和现金。费用为买卖每笔各 5 个基点。
cohort_pairs.csv 逐起点报告两种委托的差异。cohort_summary.csv 列示完整样本及 2009 年起
的子集，后者所有投资期均避开 2008 年。相邻起点共享两年，计数不可当成独立试验的胜率。
cohort_omit_year.csv 另从 2005 年 2 月连续账户的日收益中每次剔除一个自然年。
它保留后续仓位，只用于诊断单年贡献。真正重新建仓的检验见前述三张表。
本研究在观察回测后追加，不估计真实冲击成本，不含产品费，无法保证未来表现。
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import COSTS

import research as r
from capacity import CANDIDATE, check_bounds, run_window, summarize
from continuity import handoff, scores
from history import FIRST, LAST, MARKETS, check_funding, load as load_history
from market_data import describe, load_bundle
from settlement import second_prices
from transfer import START, load_panel

YEARS = range(2006, 2024)
CAPITAL = (100_000_000, 1_000_000_000)
RULES = ("original", "reserve")
KEYS = ["market", "capital_rmb", "cost_bps", "year"]


def prepare(data, market, *, followup=False):
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=START)
    old, history_adv, past_quotes = load_history(data/"history.npz", market)
    hist = dict(cfg, backtest_start=FIRST, backtest_end=LAST)
    past = [s for s in r.build_signals(old, hist, adv20=history_adv) if s.execute_index is not None]
    yield old, past, scores(old, past), past_quotes
    if followup:
        from liquidation import market_inputs
        panel, recent, quotes = market_inputs(data, market)
    else:
        if market == "sh":
            panel, adv = load_bundle(cfg), None
        else:
            panel, adv, _ = load_panel(data/"transfer.npz", data/"market.npz")
        quotes = second_prices(data/"auctions.npz", market, panel)
        recent = [s for s in r.build_signals(panel, cfg, adv20=adv) if s.execute_index is not None]
    yield panel, recent, scores(panel, recent), quotes


def account(inputs, spec, policy, year=None):
    """先用执行日截取每个区间，再初始化独立账户。跨库时不清仓，不重复计算预热行情。"""
    start, stop = (FIRST, "2025-12-31") if year is None else (f"{year}-01-01", f"{year+2}-12-31")
    d, t = replay_period(inputs, spec, policy, start, stop)
    cfg = dict(r.DEFAULT_CONFIG, initial_capital_rmb=spec["initial_capital"])
    return summarize(d, t, cfg, "long"), d.set_index("date").return_net


def replay_period(inputs, spec, policy, start, stop, *, exposure_by_date=None, trace=None):
    """交易日期决定归属月份。只在区间起点初始化账户，日账和调仓表供独立归因。"""
    months = pd.period_range(start, stop, freq="M")
    initial, previous = None, None
    days, trades = [], []
    for b, signals, forecasts, prices in inputs:
        selected = [s for s in signals if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(stop)]
        if not selected:
            continue
        if previous is not None:
            if previous.dates[-1] != pd.Timestamp(LAST):
                raise ValueError("Unexpected split date")
            qty, cash = initial
            initial = handoff(previous, b, selected[0].index, qty)[0], cash
        cfg = dict(r.DEFAULT_CONFIG, initial_capital_rmb=spec["initial_capital"],
                   backtest_start=str(b.dates[selected[0].execute_index].date()),
                   backtest_end=min(stop, str(b.dates[-1].date())))
        local_spec = spec
        if exposure_by_date is not None:
            # 两个行情库可能使用同一个行号表示不同的交易日。按日期查找，限于本段再换回行号。
            if spec["risk_budget"] not in ("confirmed", "regime"):
                raise ValueError("Dated weights need the confirmed breadth rule")
            budgets = {s.index: exposure_by_date[s.date] for s in selected}
            local_spec = dict(spec, confirmed_exposure=budgets)
        record = {} if trace is None else {"trace": trace}
        d, t, initial = run_window(b, selected, forecasts, prices, local_spec, cfg, policy, initial, **record)
        days.append(d)
        trades.append(t)
        previous = b
    d, t = (pd.concat(frames, ignore_index=True) for frames in (days, trades))
    dates = pd.DatetimeIndex(d.date)
    first = np.flatnonzero(~dates.to_period("M").duplicated())
    if (dates.has_duplicates or not dates.is_monotonic_increasing or not dates[first].to_period("M").equals(months)
            or not np.array_equal(dates[first], t.date) or not np.array_equal(dates[first+1], t.completion)
            or not np.array_equal(dates[first[1:]-1], t.signal_date.iloc[1:])
            or t.signal_date.iat[0].to_period("M") != months[0]-1
            or not np.isfinite(t.select_dtypes("number")).all().all()
            or not np.isfinite(d.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete or overlapping account sessions")
    check_bounds(t, policy, cfg)
    check_funding(d, t, first, spec["cost_bps"], 1., 1.)
    return d, t


def compare(accounts):
    if accounts.duplicated(KEYS+["policy"]).any() or set(accounts.policy) != set(RULES):
        raise ValueError("Repeated or missing cohort rules")
    base, new = [accounts[accounts.policy.eq(p)].set_index(KEYS).sort_index() for p in RULES]
    fixed = ["start", "end", "observations", "rebalances", "starting_assets_rmb"]
    if (not base.index.equals(new.index) or not base[fixed].equals(new[fixed])
            or not base.rebalances.eq(36).all()
            or not np.array_equal(base.starting_assets_rmb, base.index.get_level_values("capital_rmb"))):
        raise ValueError("Capital, dates or rebalances differ inside a pair")
    result = base[fixed].copy()
    for name in ("annualized_return", "sharpe_rf0", "max_drawdown", "annualized_volatility",
                 "mean_abs_gap", "mean_turnover", "mean_stock_weight"):
        result[name+"_original"] = base[name]
        result[name+"_reserve"] = new[name]
        result[name+"_change"] = new[name]-base[name]
    return result.reset_index()


def summarize_pairs(pairs):
    rows = []
    fields = KEYS[:-1]
    for key, group in pairs.groupby(fields):
        for first in (2006, 2009):
            z = group[group.year >= first]
            delta = z.annualized_return_change
            rows.append(dict(zip(fields, key), first_launch=first, last_launch=int(z.year.max()), pairs=len(z),
                             gap_reduced=int((z.mean_abs_gap_change < -1e-9).sum()),
                             drawdown_smaller=int((z.max_drawdown_change > 1e-9).sum()),
                             return_higher=int((delta > 1e-9).sum()), return_lower=int((delta < -1e-9).sum()),
                             median_return_change=delta.median(), worst_return_change=delta.min(),
                             best_return_change=delta.max(), median_sharpe_change=z.sharpe_rf0_change.median(),
                             median_gap_change=z.mean_abs_gap_change.median(),
                             median_drawdown_change=z.max_drawdown_change.median()))
    return pd.DataFrame(rows)


def omit_year(original, reserve, annual):
    if (not original.index.equals(reserve.index) or original.index.has_duplicates
            or not original.index.is_monotonic_increasing or (original <= -1).any() or (reserve <= -1).any()
            or not np.isfinite(original).all() or not np.isfinite(reserve).all()):
        raise ValueError("Unmatched continuous returns")
    rows = []
    for year in ("none", *original.index.year.unique()):
        keep = np.ones(len(original), bool) if year == "none" else original.index.year != year
        if not keep.any():
            raise ValueError("No sessions after omission")
        a, b = (np.expm1(annual*np.log1p(x[keep]).mean()) for x in (original, reserve))
        rows.append(dict(omitted=str(year), observations=int(keep.sum()), original=a, reserve=b, difference=b-a))
    return rows


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    r.write_json(output/"cohorts.json", {"passed": False})
    base = next(s for s in r.make_specs(r.DEFAULT_CONFIG) if s["strategy"] == CANDIDATE)
    accounts, sensitivity = [], []
    for market in MARKETS:
        inputs = tuple(prepare(data, market))
        for fee in COSTS:
            spec = dict(base, cost_bps=fee)
            continuous = [account(inputs, spec, policy)[1] for policy in RULES]
            for row in omit_year(*continuous, r.DEFAULT_CONFIG["annual_trading_days"]):
                sensitivity.append(dict(market=market, cost_bps=fee, **row))
            for year, size, policy in product(YEARS, CAPITAL, RULES):
                stats, _ = account(inputs, dict(spec, initial_capital=size), policy, year)
                accounts.append(dict(zip(KEYS, (market, size, fee, year)), policy=policy, **stats))
        del inputs
        print(f"Replayed {market} launch years and verified cash, fees and dates.", flush=True)
    table = pd.DataFrame(accounts)
    pairs = compare(table)
    if set(pairs.set_index(KEYS).index) != set(product(MARKETS, CAPITAL, COSTS, YEARS)):
        raise ValueError("Incomplete set of annual launch dates")
    for label, frame in (("accounts", table), ("pairs", pairs), ("summary", summarize_pairs(pairs)),
                         ("omit_year", pd.DataFrame(sensitivity))):
        r.save_csv(frame, output/f"cohort_{label}.csv")
    r.write_json(output/"cohorts.json", {
        "passed": True, "source": describe(Path(__file__)), "strategy": CANDIDATE,
        "accounts": len(table), "pairs": len(pairs), "holding_months": 36,
        "inputs": [describe(data/k) for k in ("history.npz", "market.npz", "transfer.npz", "auctions.npz")],
        "scope": "Adjacent windows overlap. Post-hoc checks, no product fees or extra market impact.",
        "omit_year": "Daily return attribution only. Subsequent holdings are not recalculated."})
    print(f"See {(output/'cohort_summary.csv').resolve()}")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=project/"results_cohorts")
    args = parser.parse_args()
    study(project/"data", args.output_dir)
