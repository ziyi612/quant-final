"""冻结第十六轮的七个模型，用截至 2026 年 6 月 2 日的共同交易日独立复算。
在项目根目录运行 python code/persistence_forward.py。只读仓库内的离线数据。
从原库重新打包增量时运行 python code/persistence_forward.py --pack bars.sqlite financial.sqlite。

原模型与成交规则见提交 6f03fb058da02d5ae5a602deb02db9d865581255。
主比较为创业板每笔成交 5 基点、年初 1 亿元现金建仓时 both 对 peer_breadth。
carry 为 2018 年起延续原有资金和持仓，cash 为 2026 年空仓重开。所有账户范围相同，
覆盖 97 个交易日，仅报告区间收益。深市两组分别排除 19 和 6 只短历史股票作对照。
创业板这段走势未用于确定规则，另外两组行情及此前所有时期均已研究。市场周期相同。
日线成交代理不保证实际成交，不包含额外冲击。管理费与托管费按原设定另列。

forward_comparison.csv 逐账户列示扣交易费的表现。forward_daily.csv 为日账，
forward_orders.csv 是信号及实际调仓记录，forward_effects.csv 从两个角度解释收益差。
trend_effect 与 breadth_effect 按两种替换顺序取平均，二者之和为 both 与原规则的收益差。
market_exposure 至 fees 的五项给出同一差额的交易归因，不能与前两项相加。
matched_difference 为按事后波动率匹配的对照，不加杠杆。具体定义见 turnover.py。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import followup as f
import persistence as p
import research as r
from capacity import summarize
from cohorts import replay_period
from history import check_funding
from liquidation import market_inputs
from market_data import describe
from turnover import PARTS, check_plan, effects, market_returns

RULES = "6f03fb058da02d5ae5a602deb02db9d865581255"
START = "2026-01-01"
SHORT = {"sh": 0, "sz": 19, "chinext": 6}
INPUTS = (*p.INPUTS, "forward.npz", "followup.npz", "chinext_followup.npz")
KEYS = ["market", "exclude", "cost_bps", "origin", "arm"]

# 三份摘牌公告仅用来核实数据截止现象，不作为信号。
# https://disc.static.szse.cn/disc/disk03/finalpage/2026-04-22/17065510-f23a-4c5d-858f-0ea5dca66e82.PDF
# https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-01-22/447c27a4-a32e-423c-acfd-9db75f4cfa2c.PDF
# https://disc.static.szse.cn/disc/disk03/finalpage/2026-04-13/58b8875f-ce5e-40ee-a271-6ef6effedf67.PDF
EXITS = {"300344.SZ": "2026-04-22", "300379.SZ": "2026-01-22", "300391.SZ": "2026-04-13"}


def pack(bars, financial, data):
    with NamedTemporaryFile(dir=data, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        f.pack(bars, financial, data, temporary, chinext=True)
        with np.load(temporary, allow_pickle=False) as archive:
            dates, codes, counts = (archive[k] for k in ("dates", "codes", "sessions"))
            if (len(dates) != 97 or len(codes) != 1393 or (counts < 0).any() or (counts > len(dates)).any()
                    or {c: str(dates[n]) for c, n in zip(codes, counts) if n < len(dates)} != EXITS):
                raise ValueError("Unexpected coverage or terminal events in source database")
        temporary.replace(data/"chinext_followup.npz")
    finally:
        temporary.unlink(missing_ok=True)


def prepare(data, market):
    if market == "chinext":
        b, adv, prices = f.extend(data, chinext=True)
        mask = b.out >= np.datetime64(START)
        if dict(zip(b.codes[mask], b.out[mask].astype(str))) != EXITS:
            raise ValueError("Unexpected permanent loss of quotes on ChiNext")
        cfg = dict(r.DEFAULT_CONFIG, backtest_start=p.START, backtest_end=f.END)
        signals = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]
    else:
        b, signals, prices = market_inputs(data, market)
    seen = b.dates[(b.dates >= START) & (b.dates <= f.END)]
    if len(seen) != 97 or seen[0] != pd.Timestamp("2026-01-05") or seen[-1] != pd.Timestamp(f.END):
        raise ValueError("Incomplete evaluation interval")
    return b, signals, prices


def portfolio_inputs(panel, signals, prices, exclude):
    if exclude:
        mask = panel.ipo == np.datetime64(f.CLUSTER)
        if mask.sum() != exclude:
            raise ValueError("Unexpected short-history count")
        subset = []
        for s in signals:
            use = s.eligible & ~mask
            subset.append(replace(s, eligible=use, z=r.preprocess(s.raw, use, r.DEFAULT_CONFIG)))
        signals = subset
    forecasts, budgets, _ = p.signals_for(panel, signals)
    return ((panel, signals, forecasts, prices),), budgets


def account(inputs, budgets, arm, fee, origin):
    if origin not in ("cash", "carry"):
        raise ValueError("Missing initial conditions")
    spec, order = p.choice(arm, fee, budgets)
    start = p.PERIODS["course"][0] if origin == "carry" else START
    d, t = replay_period(inputs, spec, order, start, f.END)
    check_plan(t, order)
    recent = d.loc[d.date >= START].reset_index(drop=True)
    trades = t.loc[t.date >= START].reset_index(drop=True)
    history = d.loc[d.date < START]
    if origin == "carry":
        if (len(history) != 1942 or history.date.iat[-1] != pd.Timestamp("2025-12-31")
                or history.nav.iat[-1] != recent.prior.iat[0] or history.cash.iat[-1] != recent.cash_before.iat[0]):
            raise ValueError("Unmatched holdings at December close")
    elif not history.empty or recent.prior.iat[0] != 1. or recent.cash_before.iat[0] != 1.:
        raise ValueError("Fresh portfolio must start in cash")
    return recent, trades


def attribution(paths, market):
    """信号替换按两种顺序平均，费用等交易贡献另行复核。"""
    totals = {k: d.nav.iat[-1]/d.prior.iat[0]-1 for k, d in paths.items()}
    a, b, c, d = (totals[k] for k in (p.CANDIDATE, "trend_only", "breadth_only", "both"))
    trend, breadth = ((b-a)+(d-c))/2, ((c-a)+(d-b))/2
    result = effects(paths[p.CANDIDATE], paths["both"], market, r.DEFAULT_CONFIG["annual_trading_days"], short=True)
    np.testing.assert_allclose(result["difference"], trend+breadth, rtol=0, atol=1e-10)
    return dict(result, trend_effect=trend, breadth_effect=breadth)


def study_market(data, market):
    b, signals, prices = prepare(data, market)
    cfg = r.DEFAULT_CONFIG
    rate = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/cfg["annual_trading_days"]
    index = b.benchmark.loc[f.END]/b.benchmark.loc["2025-12-31"]-1
    rows, events, ledgers, pairs = [], [], [], []
    for exclude in sorted({0, SHORT[market]}):
        inputs, budgets = portfolio_inputs(b, signals, prices, exclude)
        bench = market_returns(inputs)
        for fee, origin in product(COSTS, ("cash", "carry")):
            keys = dict(market=market, exclude=exclude, cost_bps=fee, origin=origin)
            paths = {}
            for arm in p.ARMS:
                daily, t = account(inputs, budgets, arm, fee, origin)
                paths[arm] = daily
                stats = summarize(daily, t, cfg, "recent")
                for name in ("annualized_return", "annualized_volatility", "sharpe_rf0"):
                    stats.pop(name)
                net = (1+stats["total_return"])*(1-rate)**len(daily)-1
                rows.append(dict(keys, arm=arm, **stats, csi300_price=index, after_product_fees=net))
                ledgers.append(daily.assign(arm=arm, **keys))
                fields = ["signal_date", "date", "completion", "selected", "first_buys", "first_sales",
                          "second_buys", "turnover", "max_participation", "desired", "realized", "fills"]
                events.append(t[fields].assign(arm=arm, **keys))
            pairs.append(dict(keys, **attribution(paths, bench)))
    return pd.DataFrame(rows), pd.concat(ledgers), pd.concat(events), pd.DataFrame(pairs)


def reconcile(daily, orders, summary):
    """从两日委托和实际成交重建现金与净值，逐一检查起点、回撤和产品费。"""
    daily = daily.reset_index(drop=True)
    orders = orders.reset_index(drop=True)
    dates = pd.DatetimeIndex(daily.date)
    loc = np.flatnonzero(~dates.to_period("M").duplicated())
    if (len(dates) != 97 or not dates.is_monotonic_increasing or dates.has_duplicates
            or not dates[loc].to_period("M").equals(pd.period_range(START, f.END, freq="M"))
            or dates[-1] != pd.Timestamp(f.END) or loc[-1]+1 >= len(dates)
            or not np.array_equal(dates[loc], orders.date) or not np.array_equal(dates[loc+1], orders.completion)
            or not np.array_equal(dates[loc[1:]-1], orders.signal_date.iloc[1:])
            or orders.signal_date.iat[0] != pd.Timestamp("2025-12-31")):
        raise ValueError("Unmatched monthly auction calendar")
    initial, cash = daily.prior.iat[0], daily.cash_before.iat[0]
    if summary.origin == "cash" and (initial != 1. or cash != 1.):
        raise ValueError("Invalid cash opening balance")
    check_funding(daily, orders, loc, summary.cost_bps, initial, cash)
    nav = np.r_[initial, daily.nav.to_numpy()]
    drawdown = (nav/np.maximum.accumulate(nav)-1).min()
    cfg = r.DEFAULT_CONFIG
    rate = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/cfg["annual_trading_days"]
    product_net = nav[-1]/initial*(1-rate)**len(daily)-1
    realized = [drawdown, product_net, initial*cfg["initial_capital_rmb"], nav[-1]*cfg["initial_capital_rmb"],
                orders.turnover.mean(), orders.max_participation.max()]
    np.testing.assert_allclose(realized, [summary.max_drawdown, summary.after_product_fees,
                               summary.starting_assets_rmb, summary.ending_assets_rmb, summary.mean_turnover,
                               summary.max_participation], rtol=1e-10, atol=1e-10)


def check(summary, daily, orders, pairs):
    expected = {(m, n, fee, origin, arm) for m in p.MARKETS for n in {0, SHORT[m]}
                for fee, origin, arm in product(COSTS, ("cash", "carry"), p.ARMS)}
    if (len(summary) != len(expected) or len(daily) != len(expected)*97 or len(orders) != len(expected)*6
            or len(pairs) != len(expected)//len(p.ARMS)
            or summary.duplicated(KEYS).any() or pairs.duplicated(KEYS[:-1]).any()
            or daily.duplicated(KEYS+["date"]).any() or orders.duplicated(KEYS+["date"]).any()):
        raise ValueError("Missing or duplicated follow-up paths")
    stats = summary.set_index(KEYS).sort_index()
    if (set(stats.index) != expected or any(x.isna().any().any() or not np.isfinite(
            x.select_dtypes("number")).all().all() for x in (summary, daily, orders, pairs))):
        raise ValueError("Incomplete or non-finite portfolio report")
    if (daily.groupby("date").size() != len(expected)).any() or (orders.groupby("date").size() != len(expected)).any():
        raise ValueError("Stock pools have different calendars")
    trades = dict(tuple(orders.groupby(KEYS)))
    by_day = dict(tuple(daily.groupby(KEYS)))
    if set(by_day) != expected or set(trades) != expected:
        raise ValueError("A portfolio has no separate daily or monthly ledger")
    for row in summary.itertuples(index=False):
        key = tuple(getattr(row, k) for k in KEYS)
        reconcile(by_day[key], trades[key], row)
    gains = (daily.return_net+1).groupby([daily[k] for k in KEYS]).prod()-1
    np.testing.assert_allclose(gains.loc[stats.index], stats.total_return, rtol=0, atol=1e-10)
    active = stats.total_return.unstack("arm")
    compared = pairs.set_index(KEYS[:-1]).sort_index()
    if not compared.index.equals(active.index):
        raise ValueError("Attribution and account labels differ")
    np.testing.assert_allclose(compared[list(PARTS)].sum(axis=1), compared.difference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(compared.difference, active["both"]-active[p.CANDIDATE], rtol=0, atol=1e-10)
    np.testing.assert_allclose(compared.trend_effect+compared.breadth_effect, compared.difference, atol=1e-10, rtol=0)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    r.write_json(output/"forward_check.json", {"passed": False})
    batches = []
    for market in p.MARKETS:
        batches.append(study_market(data, market))
        print(f"Replayed both starting states on {market}.", flush=True)
    frames = [pd.concat(group, ignore_index=True) for group in zip(*batches)]
    check(*frames)
    for label, frame in zip(("comparison", "daily", "orders", "effects"), frames):
        r.save_csv(frame, output/f"forward_{label}.csv")
    r.write_json(output/"forward_check.json", {
        "passed": True, "starting_rules": RULES, "start": "2026-01-05", "end": f.END,
        "accounts": len(frames[0]), "sessions": 97, "months": 6, "arms": p.ARMS,
        "primary": "ChiNext as observed, cash, 5 bp each side, both vs peer_breadth.",
        "scope": "Only the 2026 ChiNext strategy outcomes were new. Shared calendar risk, no annualization.",
        "short_history_exclusions": SHORT, "exits": EXITS,
        "inputs": [describe(data/name) for name in INPUTS],
        "sources": [describe(path) for path in sorted(Path(__file__).parent.glob("*.py"))]})
    summary = frames[0]
    focus = summary[(summary.cost_bps == BPS) & (summary.exclude == 0) & summary.arm.isin([p.CANDIDATE, "both"])]
    cols = ["market", "origin", "arm", "total_return", "after_product_fees", "max_drawdown", "csi300_price"]
    print("97 sessions through 2026-06-02, 5 bp each side. Cumulative returns.")
    print(focus[cols].to_string(index=False, formatters={k: "{:.2%}".format for k in cols[3:]}))
    print(f"See {(output/'forward_comparison.csv').resolve()}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=root/"results_persistence_forward")
    parser.add_argument("--pack", nargs=2, type=Path, metavar=("BARS", "FINANCIAL"))
    args = parser.parse_args()
    if args.pack:
        pack(*args.pack, root/"data")
    else:
        study(root/"data", args.output_dir)
