"""从 2005 年开始保存同一账户，检验分段重新建仓对策略比较的影响。

跨库只在共同收盘日按证券代码换算复权份额。此后对整段行情只做一次连续撮合。
另在每个边界用该账户的日初状态建立三组局部对照，绝不把对照结果传到下一段。
所有版本使用相同的初始人民币计价单位、成交额上限、交易费和现金到账规则。
重设账户是假想初始条件，不是可免费执行的清仓或申赎。全部时期都已用于研究。
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import pandas as pd
import numpy as np

import research as r
from adaptive import Forecast, peer_score
from history import FIRST, LAST, COSTS, MARKETS, check_account, load as load_history
from liquidation import market_inputs
from market_data import describe
from settlement import STYLES, replay

KEYS = ["market", "strategy", "cost_bps"]
BLOCKS = ("earlier", "course", "recent")
CASES = ("restart", "wealth_only", "weights_only", "continuous")
CUTS = pd.to_datetime(["2018-01-01", "2026-01-01"])


def handoff(old, new, index, units):
    """按交接日市值承接每一笔持仓。不能匹配的持仓不允许消失或变成现金。"""
    date = old.dates[-1]
    src, dst = pd.Index(old.codes), pd.Index(new.codes)
    if (new.dates[index] != date or not src.is_unique or not dst.is_unique
            or units.shape != (len(src),) or not np.isfinite(units).all() or (units < 0).any()):
        raise ValueError("Invalid boundary, security identifiers or inventory")
    i = np.flatnonzero(units > 0)
    j = dst.get_indexer(src[i])
    if (j < 0).any() or (new.out[j] <= np.datetime64(date.date())).any():
        raise ValueError("Missing or expired position at handoff")
    before, after = old.marks[-1, i], new.marks[index, j]
    if not all(np.isfinite(x).all() and (x > 0).all() for x in (before, after)):
        raise ValueError("Unpriced position at handoff")
    qty = np.zeros(len(dst))
    qty[j] = units[i]*before/after
    np.testing.assert_allclose(qty[j]*after, units[i]*before, rtol=1e-12, atol=0)
    return qty, pd.DataFrame({"code": src[i], "old_units": units[i], "old_mark": before,
                              "units": qty[j], "mark": after})


def scenarios(units, cash, marks):
    """在每一段入口，交叉改变本金规模和持仓比例。现金也随本金同比例缩放。"""
    wealth = cash + units @ marks
    if (not np.isfinite(wealth) or wealth <= 0 or cash < 0 or (units < 0).any()
            or ((units > 0) & (marks <= 0)).any()):
        raise ValueError("Invalid account at boundary")
    return {"restart": (np.zeros_like(units), 1.), "wealth_only": (np.zeros_like(units), wealth),
            "weights_only": (units/wealth, cash/wealth), "continuous": (units, cash)}


def scores(panel, signals):
    return {s.index: Forecast({"peer5": peer_score(panel, s)}, {}, np.nan) for s in signals}


def study_market(data, market):
    old_cfg = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    old, adv, auctions = load_history(data/"history.npz", market)
    past = [s for s in r.build_signals(old, old_cfg, adv20=adv) if s.execute_index is not None]
    panel, signals, prices = market_inputs(data, market)
    past_scores, forecasts = scores(old, past), scores(panel, signals)
    first = signals[0].execute_index
    stops = [first, *panel.dates.searchsorted(CUTS), len(panel.dates)]
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=str(panel.dates[first].date()),
               backtest_end=str(panel.dates[-1].date()))
    fixed = {s["strategy"]: s for s in r.make_specs(cfg)}
    paths, logs, positions = [], [], []
    for name, fee in product(STYLES, COSTS):
        spec = dict(fixed[name], cost_bps=fee)
        keys = dict(market=market, strategy=name, cost_bps=fee)
        history, _, (previous, cash) = replay(old, past, past_scores, spec, old_cfg, auctions, "next_open")
        initial, transfer = handoff(old, panel, first-1, previous)
        trace = []
        daily, trades, _ = replay(panel, signals, forecasts, spec, cfg, prices, "next_open",
                                  (initial, cash), opening_positions=trace)
        np.testing.assert_allclose(daily.prior.iat[0], history.nav.iat[-1], rtol=1e-12)
        for sample, a, b in zip(BLOCKS, stops, stops[1:]):
            cohort = [s for s in signals if a <= s.execute_index < b]
            segment = dict(cfg, backtest_start=str(panel.dates[a].date()),
                           backtest_end=str(panel.dates[b-1].date()))
            units, balance = trace[a-first], daily.cash_before.iat[a-first]
            marks = panel.marks[a-1]
            if a == first:
                portfolio = transfer
            else:
                held = units > 0
                portfolio = pd.DataFrame({"code": panel.codes[held], "old_units": units[held],
                                          "old_mark": marks[held], "units": units[held], "mark": marks[held]})
            positions.append(portfolio.assign(**keys, sample=sample, signal_date=panel.dates[a-1]))
            for case, state in scenarios(units, balance, marks).items():
                if case == "continuous":
                    d = daily.iloc[a-first:b-first]
                    t = trades[trades.date.between(panel.dates[a], panel.dates[b-1])]
                else:
                    d, t, _ = replay(panel, cohort, forecasts, spec, segment, prices, "next_open", state)
                tags = dict(keys, sample=sample, scenario=case)
                paths.append(d.assign(**tags))
                logs.append(t.assign(**tags))
    return tuple(pd.concat(frames, ignore_index=True) for frames in (paths, logs, positions))


def study(root, data):
    root.mkdir(parents=True, exist_ok=True)
    batches = []
    for market in MARKETS:
        batches.append(study_market(data, market))
        print(f"{market} continuous account and matched resets completed.", flush=True)
    for name, tables in zip(("daily", "rebalances", "positions"), zip(*batches)):
        r.save_csv(pd.concat(tables, ignore_index=True), root/f"continuity_{name}.csv")
    r.write_json(root/"continuity.json", {
        "source": describe(Path(__file__)), "execution": "next_open", "history_end": LAST,
        "start": FIRST, "unit_rmb": r.DEFAULT_CONFIG["initial_capital_rmb"],
        "continuous": "Carry cash and holdings from 2005, with no withdrawals or subscriptions.",
        "weights_only": "Preserve stock and cash weights, rescale total wealth to one unit.",
        "wealth_only": "Keep total wealth, start flat.", "restart": "Start flat with one unit.",
        "scope": "Post-hoc sensitivity, not a new holdout. Starting-state changes have no transaction costs.",
        "measures": "After trading costs, before product fees. Effects split interaction equally.",
        "limits": "Data sources change after Jan 2016. No index series are spliced. No impact charges."})


def metrics(d, t, cfg, short=False):
    start = d.prior.iat[0]
    nav = d.nav.to_numpy()
    gross = nav[-1]/start
    ret = d.return_net.to_numpy()
    annual, capital = cfg["annual_trading_days"], cfg["initial_capital_rmb"]
    std = ret.std(ddof=1)
    np.testing.assert_allclose(np.prod(1+ret), gross, rtol=1e-9, atol=1e-9)
    return {"start": d.date.iat[0], "end": d.date.iat[-1], "observations": len(d),
            "rebalances": len(t), "starting_assets_rmb": start*capital,
            "ending_assets_rmb": nav[-1]*capital, "total_return": gross-1,
            "annualized_return": np.nan if short else gross**(annual/len(d))-1,
            "annualized_volatility": np.nan if short else np.sqrt(annual)*std,
            "sharpe_rf0": np.nan if short or not std else np.sqrt(annual)*ret.mean()/std,
            "max_drawdown": (nav/np.maximum.accumulate(np.r_[start, nav])[1:]-1).min(),
            "first_stock_weight": 1-d.cash_before.iat[0]/start,
            "mean_stock_weight": (1-d.cash/d.nav).mean(), "mean_holdings": d.holdings.mean(),
            "mean_turnover": t.turnover.mean(), "first_turnover": t.turnover.iat[0],
            "max_participation": t.max_participation.max(),
            "trading_cost_rmb": d.trading_cost.sum()*capital,
            "sum_daily_cost_rates": (d.trading_cost/d.prior).sum()}


def decompose(rows):
    """先改变规模或先改变持仓，等权平均两个次序。交互项仅作说明，不能再次相加。"""
    cell = rows.set_index("scenario")
    if len(cell) != 4 or set(cell.index) != set(CASES):
        raise ValueError("Four distinct starting states required")
    measure = "total_return" if rows["sample"].iat[0] == "recent" else "annualized_return"
    result = {"measure": measure}
    for field in (measure, "max_drawdown", "mean_turnover", "sum_daily_cost_rates"):
        a, b, c, d = cell.loc[list(CASES), field].to_numpy()
        size, inventory = ((b-a)+(d-c))*.5, ((c-a)+(d-b))*.5
        np.testing.assert_allclose(size+inventory, d-a, rtol=0, atol=1e-12)
        prefix = "return" if field == measure else field
        result.update({prefix+"_"+k: v for k, v in zip(CASES, (a, b, c, d))})
        result.update({prefix+"_difference": d-a, prefix+"_size": size,
                       prefix+"_inventory": inventory, prefix+"_interaction": d-b-c+a})
    return result


def reference_paths(root, kind):
    dates = ["date"] if kind == "daily" else ["signal_date", "date", "completion"]
    prior = pd.read_csv(root/f"history_{kind}.csv", parse_dates=dates)
    regular = pd.read_csv(root/f"settlement_{kind}.csv", parse_dates=dates)
    later = pd.read_csv(root/f"followup_{kind}.csv", parse_dates=dates)
    sz = later[later.coverage.eq("as_observed") & later["sample"].eq("cash")].assign(market="sz")
    asset = pd.concat([regular, sz], ignore_index=True)
    asset = asset[asset.execution.eq("next_open") & asset["sample"].isin(["earlier", "course", "cash"])].copy()
    asset["sample"] = asset["sample"].replace({"cash": "recent"})
    return dict(iter(prior.groupby(KEYS))), dict(iter(asset.groupby(KEYS+["sample"])))


def check_positions(positions, previous, sample):
    cols = ["units", "mark", "old_units", "old_mark"]
    if (len(positions) != previous.holdings or not positions.code.is_unique
            or not positions.signal_date.eq(previous.date).all() or (positions[cols] <= 0).any().any()):
        raise ValueError("Wrong inventory size, date or duplicate security at handoff")
    if sample != "earlier":
        np.testing.assert_array_equal(positions[["units", "mark"]], positions[["old_units", "old_mark"]])
    value = positions.units * positions.mark
    np.testing.assert_allclose(value, positions.old_units*positions.old_mark, rtol=5e-11, atol=0)
    np.testing.assert_allclose(value.sum()+previous.cash, previous.nav, atol=1e-9, rtol=1e-10)


def check_segment(d, t, ref, orders, previous, case, fee, cfg):
    for field in ("signal_date", "date", "completion", "selected"):
        np.testing.assert_array_equal(t[field], orders[field])
    if (not np.array_equal(d.date, ref.date) or previous.date != t.signal_date.iat[0]
            or previous.date >= d.date.iat[0] or d.date.duplicated().any()):
        raise ValueError("Discontinuous daily or signal calendar")
    dates = pd.DatetimeIndex(d.date)
    first = np.flatnonzero(~dates.to_period("M").duplicated())
    if (not np.array_equal(dates[first], t.date) or not np.array_equal(dates[first+1], t.completion)
            or not np.array_equal(dates[first[1:]-1], t.signal_date.iloc[1:])):
        raise ValueError("Incorrect auction dates")
    nav = previous.nav if case in ("wealth_only", "continuous") else 1.
    cash = nav*previous.cash/previous.nav if case in ("weights_only", "continuous") else nav
    if case == "restart":
        for actual, expected in ((d, ref), (t, orders)):
            fields = expected.select_dtypes("number").columns
            np.testing.assert_allclose(actual[fields], expected[fields], atol=1e-9, rtol=1e-10)
    return check_account(d, t, first, fee, cfg, nav, cash)


def audit(root, cfg, source):
    info = json.loads((root/"continuity.json").read_text(encoding="utf-8"))
    if (info["source"]["sha256"] != source or info["history_end"] != LAST or info["start"] != FIRST
            or info["unit_rmb"] != cfg["initial_capital_rmb"] or info["execution"] != "next_open"):
        raise ValueError("Mixed versions of continuous account simulation")
    historical, ref = reference_paths(root, "daily")
    historical_orders, orders = reference_paths(root, "rebalances")
    daily = pd.read_csv(root/"continuity_daily.csv", parse_dates=["date"])
    trades = pd.read_csv(root/"continuity_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    positions = pd.read_csv(root/"continuity_positions.csv", parse_dates=["signal_date"])
    keys = KEYS+["sample", "scenario"]
    paths, events = (dict(iter(frame.groupby(keys))) for frame in (daily, trades))
    inventory = dict(iter(positions.groupby(keys[:-1])))
    required = set(product(MARKETS, STYLES, COSTS, BLOCKS, CASES))
    blocks = {k[:-1] for k in required}
    if (set(paths) != required or set(events) != required or set(inventory) != blocks
            or set(ref) != blocks or set(orders) != blocks
            or any(f.isna().any().any() or not np.isfinite(f.select_dtypes("number")).all().all()
                   for f in (daily, trades, positions))):
        raise ValueError("Incomplete continuous account or reset cases")
    rows, lifetime = [], []
    error = 0.
    for base in product(MARKETS, STYLES, COSTS):
        label = dict(zip(KEYS, base))
        chain, logs = [historical[base]], [historical_orders[base]]
        for sample in BLOCKS:
            k = (*base, sample)
            previous = chain[-1].iloc[-1]
            check_positions(inventory[k], previous, sample)
            for case in CASES:
                d, t = paths[*k, case], events[*k, case]
                error = max(error, check_segment(d, t, ref[k], orders[k], previous, case, base[-1], cfg))
                rows.append(dict(label, sample=sample, scenario=case, **metrics(d, t, cfg, sample == "recent")))
            chain.append(paths[*k, "continuous"])
            logs.append(events[*k, "continuous"])
            if sample in ("course", "recent"):
                window = pd.concat(chain, ignore_index=True)
                if window.date.duplicated().any() or not window.date.is_monotonic_increasing:
                    raise ValueError("Overlapping history and modern portfolio")
                lifetime.append(dict(label, through=sample, **metrics(window, pd.concat(logs), cfg)))
    table = pd.DataFrame(rows)
    effects = [dict(zip(keys[:-1], k), **decompose(group))
               for k, group in table.groupby(keys[:-1], sort=False)]
    r.save_csv(table, root/"continuity_comparison.csv")
    r.save_csv(pd.DataFrame(effects), root/"continuity_effects.csv")
    r.save_csv(pd.DataFrame(lifetime), root/"continuity_lifetime.csv")
    return {"passed": True, "segments": len(paths), "reference_segments": len(blocks),
            "portfolio_snapshots": len(inventory), "positions": len(positions), "max_cash_error": error,
            "daily_rows": len(daily), "rebalances": len(trades), "lifetime_paths": len(lifetime)//2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    study(args.output, args.data)
