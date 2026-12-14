"""独立检验起始规模和平方根冲击，按同一 2018 年首个交易日的空仓账户比较。

只读 market.npz、transfer.npz 和 auctions.npz。运行 python run.py --capacity-stress。
每个账户只在初始日设定本金，盈利会继续投入。κ 为假设值，实际冲击可能与单边费率重叠。
成交额与日收益数据只支持日线近似，不能给出实盘可容纳的资金上限。
"""
from itertools import product
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

import research as r
from capacity import POLICIES, STRATEGIES, check_bounds, check_inactive, run_window, summarize
from continuity import scores
from market_data import describe, load_bundle
from settlement import second_prices
from transfer import load_panel

CAPITAL = (50_000_000, 100_000_000, 300_000_000, 1_000_000_000, 3_000_000_000)
KAPPA = (0., .5, 1.)
KEYS = ["market", "strategy", "capital_rmb", "kappa", "policy"]


def check_costs(d, fee_bps, kappa):
    """独立重建交易成本、买入资金和净值，禁止用未到账的卖出款垫付当次买单。"""
    cost_rate = fee_bps/10000
    amount = d.bought+d.sold
    impact = d.buy_impact+d.sell_impact
    fields = ["bought", "sold", "cash_before", "reserved", "cash", "buy_impact", "sell_impact"]
    if (not np.isfinite(d.select_dtypes("number")).all().all() or (d[fields] < -1e-10).any().any()
            or (d.nav <= 0).any() or (d.cash > d.nav+1e-10).any() or (d.reserved > d.cash_before+1e-10).any()
            or (d.bought*(1+cost_rate)+d.buy_impact > d.reserved+1e-10).any()
            or ((d.bought == 0) & (d.buy_impact > 1e-12)).any()
            or ((d.sold == 0) & (d.sell_impact > 1e-12)).any()
            or (kappa == 0 and (impact > 1e-12).any())):
        raise ArithmeticError("Invalid charge or unfunded trade")
    cost = cost_rate*amount+impact
    cash = 1.+(d.sold-d.bought-cost).cumsum()
    nav = d.close_before_trades+d.intraday-cost
    prior = np.r_[1., nav.to_numpy()[:-1]]
    expected = np.column_stack([cost, cash, np.r_[1., cash.to_numpy()[:-1]], nav, prior, nav/prior-1])
    fields = ["trading_cost", "cash", "cash_before", "nav", "prior", "return_net"]
    np.testing.assert_allclose(d[fields], expected, atol=1e-9, rtol=0)
    return float(amount.sum()), float(impact.sum())


def simulate(data, market):
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data)
    if market == "sh":
        panel, adv = load_bundle(cfg), None
    else:
        panel, adv, _ = load_panel(data/"transfer.npz", data/"market.npz")
    prices = second_prices(data/"auctions.npz", market, panel)
    signals = [s for s in r.build_signals(panel, cfg, adv20=adv) if s.execute_index is not None]
    forecasts = scores(panel, signals)
    fixed = {spec["strategy"]: spec for spec in r.make_specs(cfg)}
    calendar = panel.dates[signals[0].execute_index:]
    starts = np.array([s.execute_index for s in signals])-signals[0].execute_index
    if (calendar[0] != pd.Timestamp("2018-01-02") or calendar[-1] != pd.Timestamp("2025-12-31")
            or len(starts) != 96 or len(calendar) != 1942):
        raise ValueError("Unexpected course period")
    rows, orders, daily = [], [], []
    for name, capital, kappa in product(STRATEGIES, CAPITAL, KAPPA):
        spec = dict(fixed[name], initial_capital=capital, impact_coefficient=kappa)
        local = dict(cfg, initial_capital_rmb=capital)
        cases = {}
        for policy in POLICIES:
            d, t, _ = run_window(panel, signals, forecasts, prices, spec, local, policy)
            if (not pd.DatetimeIndex(d.date).equals(calendar) or not np.array_equal(t.date, calendar[starts])
                    or not np.array_equal(t.completion, calendar[starts+1])
                    or not np.array_equal(t.signal_date, [s.date for s in signals])
                    or not np.isfinite(t.select_dtypes("number")).all().all()):
                raise ValueError("Unmatched execution dates or nonfinite orders")
            check_bounds(t, policy, local)
            amount, impact = check_costs(d, spec["cost_bps"], kappa)
            notional = t.first_buys+t.first_sales+t.second_buys
            np.testing.assert_allclose(notional.sum(), amount, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(t.turnover, notional.to_numpy()/(2*d.prior.to_numpy()[starts]),
                                       rtol=0, atol=1e-10)
            cases[policy] = d, t
            tags = dict(zip(KEYS, (market, name, capital, kappa, policy)))
            rows.append({**tags, **summarize(d, t, local, "course"), "base_cost_bps": spec["cost_bps"],
                         "traded_rmb": amount*capital, "impact_rmb": impact*capital,
                         "average_extra_bps": 10000*impact/amount if amount else 0.})
            daily.append(d.assign(**tags))
            orders.append(t.assign(**tags))
        check_inactive(*cases["reserve"], *cases["bounded"])
    return pd.DataFrame(rows), pd.concat(daily, ignore_index=True), pd.concat(orders, ignore_index=True)


def study(output, data):
    output.mkdir(parents=True, exist_ok=True)
    r.write_json(output/"capacity_stress.json", {"passed": False})
    results = []
    for market in ("sh", "sz"):
        results.append(simulate(data, market))
        print(f"Checked {len(results[-1][0])} {market} capacity and impact scenarios.", flush=True)
    summary, daily, trades = [pd.concat(block, ignore_index=True) for block in zip(*results)]
    expected = set(product(("sh", "sz"), STRATEGIES, CAPITAL, KAPPA, POLICIES))
    if set(summary.set_index(KEYS).index) != expected or len(summary) != len(expected):
        raise ValueError("Unmatched capital scenarios")
    for name, table in (("comparison", summary), ("daily", daily), ("rebalances", trades)):
        r.save_csv(table, output/f"capacity_stress_{name}.csv")
    r.write_json(output/"capacity_stress.json", {
        "passed": True, "paths": len(summary), "days": len(daily), "rebalances": len(trades),
        "source": describe(Path(__file__)), "execution": "next_open",
        "inputs": [describe(data/x) for x in ("market.npz", "transfer.npz", "auctions.npz")],
        "scope": "2018-2025, start in cash. No re-scaling after the initial deposit.",
        "cost": f"{BPS} bps per side plus kappa times daily volatility times square root of fill divided by ADV.",
        "limits": "Uncalibrated per-auction impact. May overlap the base cost. No product fees."})
    print(f"See {(output/'capacity_stress_comparison.csv').resolve()}")
