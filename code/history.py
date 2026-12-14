"""锁定现有策略，用更早的两地历史检验跨期表现。数据完全离线，无收益拟合。

首个信号在 2005 年 1 月底，2004 年作为预热期。历史检验截至 2014 年底，与原数据
日期不重叠。2015 年 1 月至 2016 年 1 月是衔接期，部分输入曾作为课程预热数据，
另列该段累计回报。期间延续份额和现金，不用未来信息重启策略。比较基准为同市场
同费用四因子策略。上证综指只作市场背景，不与原沪深 300 序列拼接。

用旧库重建
    python code/history.py pack bars.sqlite financial.sqlite data/history.npz
单独复算并检查
    python code/history.py check results_history data/history.npz
"""
from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

from trading_cost import BPS, COSTS

import numpy as np
import pandas as pd

import research as r
from adaptive import Forecast, peer_score
from continuation import readonly
from market_data import describe
from robustness import CANDIDATE, CONTROL, transfer_evidence
from settlement import STYLES, get_openings, replay
from transfer import extract_arrays, from_arrays, period_indices

FIRST = "2005-02-01"
LAST = "2016-01-29"
BOUNDARY = pd.Timestamp("2015-01-01")
MARKETS = ("sh", "sz")
RULES = "82c0e54630e9bbd2f60ff7e94d7310274287f71c"


def pack(bars, financial, destination):
    """从两地代码并集重建。只保存月末信号、每日收益和实际使用的第二日竞价字段。"""
    with closing(readonly(bars)) as db:
        quotes = db.execute("SELECT date,close FROM daily_bars WHERE code='sh.000001' "
                            "AND adjustflag='3' AND date BETWEEN '2004-01-01' AND ? ORDER BY date", (LAST,)).fetchall()
        calendar = pd.DatetimeIndex([d for d, _ in quotes])
        result = {"dates": calendar.to_numpy("datetime64[D]"), "sse_price": np.array([p for _, p in quotes])}
        _, first = period_indices(calendar, FIRST)
        for market in MARKETS:
            x = extract_arrays(bars, financial, calendar, market=market, start=FIRST)
            x.pop("opening")
            x.pop("dates")
            openings, flags = get_openings(db, market, x["codes"], calendar[first+1], keep_status=True)
            x.update(second_open=openings, second_status=flags)
            result.update({market+"_"+k: v for k, v in x.items()})
            print(market, "securities", len(x["codes"]), "early price endings",
                  int((x["last"] < len(calendar)-1).sum()), flush=True)
    np.savez_compressed(destination, **result)


def load(path, market):
    with np.load(path, allow_pickle=False) as src:
        dates, levels = src["dates"], src["sse_price"]
        x = {key[3:]: src[key] for key in src.files if key.startswith(market+"_")}
    calendar = pd.DatetimeIndex(dates)
    signals, first = period_indices(calendar, FIRST)
    if (str(calendar[0].date()) != "2004-01-02" or str(calendar[-1].date()) != LAST
            or calendar[first[0]] != pd.Timestamp(FIRST) or signals[0] < 252 or len(first) != 132
            or not np.isfinite(levels).all() or (levels <= 0).any() or len(levels) != len(calendar)
            or not np.array_equal(calendar[first].to_period("M"), calendar[first+1].to_period("M"))):
        raise ValueError("Invalid historical market calendar")
    x.update(dates=dates, opening=np.full_like(x["adv20"], np.nan))
    b, adv, _ = from_arrays(x, dates, levels, path, market=market, start=FIRST)
    prices, flags = x["second_open"], x["second_status"]
    if (prices.shape != (len(first), len(b.codes)) or flags.shape != prices.shape
            or not np.isin(flags, (0, 1, 3)).all() or np.isinf(prices).any() or (prices <= 0).any()
            or not np.array_equal(flags > 0, np.isfinite(prices))
            or ((flags > 0) & ((first[:, None]+1 < x["first"]) | (first[:, None]+1 > x["last"]))).any()):
        raise ValueError("Misaligned historical second session")
    return b, adv, dict(zip(calendar[first+1], zip(prices, flags)))


KEYS = ["market", "strategy", "cost_bps"]


def samples(dates):
    return np.where(dates < BOUNDARY, "archive", "bridge")


def coverage(market, panel, signals, cfg):
    rows = []
    for s in signals:
        day = panel.dates[s.execute_index]
        f = panel.frames
        rows.append({"market": market, "signal_date": s.date, "date": day,
                     "quoted": np.isfinite(f["close"].iloc[s.index]).sum(),
                     "with_capital": np.isfinite(f["total_mv"].iloc[s.index]).sum(),
                     "liquid": (s.adv >= cfg["minimum_adv_thousand_rmb"]).sum(),
                     "eligible": s.eligible.sum(),
                     "below_target": int(s.eligible.sum() < cfg["main_holdings"])})
    return pd.DataFrame(rows)


def summarize(paths, trades, levels, counts, annual):
    """所有起点都使用该区间首个交易日前一日的净值，避免重启时吃掉首日收益。"""
    rows = []
    for sample in ("archive", "bridge"):
        selected = paths.loc[paths["sample"].eq(sample)]
        for (market, name, cost), daily in selected.groupby(KEYS, sort=False):
            logs = trades.loc[trades.market.eq(market) & trades["sample"].eq(sample) & trades.strategy.eq(name)
                              & trades.cost_bps.eq(cost)]
            control = selected.loc[selected.market.eq(market) & selected.strategy.eq(CONTROL)
                                   & selected.cost_bps.eq(cost)]
            stats = r.performance(daily.return_net.to_numpy(), control.return_net.to_numpy(), annual)
            start, end = daily.date.iloc[0], daily.date.iloc[-1]
            before = levels.index.get_loc(start)-1
            mask = counts.date.between(start, end)
            archive = sample == "archive"
            rows.append({"sample": sample, "market": market, "strategy": name, "cost_bps": cost,
                         "start": start, "end": end, "observations": len(daily), "rebalances": len(logs),
                         "starting_nav": daily.prior.iloc[0], "ending_nav": daily.nav.iloc[-1],
                         "total_return": stats["total_return"],
                         "annualized_return": stats["annualized_return"] if archive else np.nan,
                         "max_drawdown": stats["max_drawdown"],
                         "sharpe_rf0": stats["sharpe_rf0"] if archive else np.nan,
                         "control_total_return": stats["benchmark_total_return"],
                         "control_annualized_return": stats["benchmark_annualized_return"] if archive else np.nan,
                         "sse_composite_price_total": levels.loc[end]/levels.iloc[before]-1,
                         "mean_cash_weight": (daily.cash/daily.nav).mean(),
                         "mean_monthly_turnover": logs.turnover.mean(),
                         "months_below_target": counts.loc[mask, "below_target"].sum()})
    return pd.DataFrame(rows)


def opening_events(panel, trace, daily, keys):
    """仅记录日初持仓的异常损益。盘后才形成的买入不承担当日整段涨跌。"""
    start = panel.dates.get_loc(FIRST)
    prev = panel.marks[start-1:-1]
    moves = np.divide(panel.marks[start:], prev, out=np.ones_like(prev), where=prev > 0)-1
    ends = panel.out == panel.dates[start:].to_numpy()[:, None]
    jump = np.abs(moves) >= .5-1e-10
    records = []
    for i, j in zip(*np.nonzero(ends | jump)):
        if trace[i][j] <= 0:
            continue
        weight = trace[i][j]*prev[i, j]/daily.prior.iat[i]
        move = -1. if ends[i, j] else moves[i, j]
        records.append({**keys, "date": daily.date.iat[i], "code": panel.codes[j],
                        "event": "write_off" if ends[i, j] else "jump",
                        "opening_weight": weight, "stock_return": move, "contribution": weight*move})
    return pd.DataFrame(records)


def event_stress(root, paths, data, dates, annual):
    """保持每日实际期初权重，改写异常日贡献后重新复利。该归因检验不模拟额外交易。"""
    events = pd.read_csv(root/"history_events.csv", parse_dates=["date"])
    if (events.duplicated(KEYS+["code", "date"]).any() or events.isna().any().any()
            or not np.isfinite(events.select_dtypes("number")).all().all()
            or not events.opening_weight.between(0., 1., inclusive="right").all()
            or not events.event.isin(("jump", "write_off")).all()
            or not set(events.set_index(KEYS).index).issubset(paths)):
        raise ValueError("Invalid opening positions in event study")
    np.testing.assert_allclose(events.contribution, events.opening_weight*events.stock_return, atol=1e-10)
    for market in MARKETS:
        group = events[events.market.eq(market)]
        i = pd.DatetimeIndex(dates).get_indexer(group.date)
        j = pd.Index(data[market+"_codes"]).get_indexer(group.code)
        if (i <= 0).any() or (j < 0).any() or (group.date < FIRST).any():
            raise ValueError("Unknown date or code in event study")
        terminal = i == data[market+"_last"][j]+1
        raw = data[market+"_returns_e8"][j, i]/1e8
        if (not np.array_equal(group.event.eq("write_off"), terminal)
                or (np.abs(raw[~terminal]) < .5).any() or (i <= data[market+"_first"][j]).any()):
            raise ValueError("Invalid historical event date")
        np.testing.assert_allclose(group.stock_return, np.where(terminal, -1., raw), atol=1e-10)
    stats = []
    for k, path in paths.items():
        selected = events[events.market.eq(k[0]) & events.strategy.eq(k[1]) & events.cost_bps.eq(k[2])]
        for sample, d in path.groupby("sample"):
            series = d.set_index("date").return_net
            g = selected[selected.date.isin(series.index)]
            jumps = g[g.event.eq("jump")]
            exits = g[g.event.eq("write_off")]
            positive = jumps[jumps.contribution > 0].groupby("date").contribution.sum()
            loss = exits.groupby("date").contribution.sum()
            if (g.groupby("date").opening_weight.sum() > 1+1e-9).any():
                raise ArithmeticError("Invalid aggregate event exposure")
            adjusted = [series, series.sub(positive, fill_value=0.), series.sub(loss, fill_value=0.)]
            if any((values <= -1).any() for values in adjusted):
                raise ArithmeticError("Invalid adjusted daily return")
            exponent = annual/len(series) if sample == "archive" else 1.
            original, stripped, recovered = [(1+values).prod()**exponent-1 for values in adjusted]
            stats.append({**dict(zip(KEYS, k)), "sample": sample, "jumps": len(jumps),
                          "write_offs": len(exits), "measure": "annualized" if sample == "archive" else "total",
                          "original": original, "without_positive_jumps": stripped,
                          "last_mark_recovery": recovered})
    r.save_csv(pd.DataFrame(stats), root/"history_stress.csv")
    return len(events)


def study_market(path, market, cfg):
    panel, adv, prices = load(path, market)
    signals = [s for s in r.build_signals(panel, cfg, adv20=adv) if s.execute_index is not None]
    counts = coverage(market, panel, signals, cfg)
    forecasts = {s.index: Forecast({"peer5": peer_score(panel, s)}, {}, np.nan) for s in signals}
    fixed = {spec["strategy"]: spec for spec in r.make_specs(cfg)}
    paths, trades, events = [], [], []
    for name in STYLES:
        for fee in COSTS:
            trace = []
            d, t, _ = replay(panel, signals, forecasts, dict(fixed[name], cost_bps=fee),
                             cfg, prices, "next_open", opening_positions=trace)
            keys = dict(market=market, strategy=name, cost_bps=fee)
            events.append(opening_events(panel, trace, d, keys))
            paths.append(d.assign(**keys, sample=samples(d.date)))
            trades.append(t.assign(**keys, sample=samples(t.date)))
    daily, logs = pd.concat(paths, ignore_index=True), pd.concat(trades, ignore_index=True)
    table = summarize(daily, logs, panel.benchmark, counts, cfg["annual_trading_days"])
    return table, counts, daily, logs, pd.concat(events, ignore_index=True)


def study(root, path):
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    manifest = {"input": describe(path), "rules_version": RULES, "control": CONTROL,
                "execution": "next_open", "start": FIRST, "end": LAST,
                "archive": "2005-02 to 2014-12 precedes original data. Fixed rules, retrospective data.",
                "bridge": "2015-01 to 2016-01 overlaps original warm-up. Same positions and cash.",
                "context": "Shanghai Composite price index, for context only in both markets.",
                "source": "Baostock daily bars and QMT Capital. Publication must precede signal date.",
                "limits": ["Historical valuation fields may have been revised by the vendor.",
                           "Last quotation followed by no data is treated as a full write-off.",
                           "Observed quotes set the listing window. Historical coverage may be incomplete.",
                           "Overlapping windows and contemporaneous markets are not independent."]}
    results = [study_market(path, market, cfg) for market in MARKETS]
    for name, tables in zip(("comparison", "coverage", "daily", "rebalances", "events"), zip(*results)):
        r.save_csv(pd.concat(tables, ignore_index=True), root/f"history_{name}.csv")
    manifest["events"] = describe(root/"history_events.csv")
    r.write_json(root/"history.json", manifest)


def check_coverage(counts, data, market, dates, first, cfg):
    """从信号前已经可见的快照字段重新推导筛选数量，不使用策略导出的入选列表。"""
    starts = data[market+"_first"]
    ends = data[market+"_last"]
    signal = first-1
    active = (starts[:, None] <= signal) & (signal <= ends[:, None])
    capital = np.isfinite(data[market+"_total_mv"])
    published = data[market+"_capital_available"]
    if (not np.array_equal(capital, ~np.isnat(published)) or (published > dates[signal]).any()):
        raise ValueError("Future capital in archive")
    liquid = data[market+"_adv20"] >= cfg["minimum_adv_thousand_rmb"]
    old = (dates[signal]-dates[starts, None]).astype(int) >= cfg["min_listing_calendar_days"]
    eligible = (active & capital & liquid & old & (starts[:, None]+cfg["history_window"] <= signal)
                & np.isfinite(data[market+"_pb"]) & (data[market+"_status"][:, :, 0] == 1))
    n = eligible.sum(axis=0)
    expected = np.column_stack([active.sum(0), capital.sum(0), liquid.sum(0), n, n < cfg["main_holdings"]])
    actual = counts[["quoted", "with_capital", "liquid", "eligible", "below_target"]]
    if (not np.array_equal(actual, expected)
            or not np.array_equal(counts.signal_date.values, dates[signal])
            or not np.array_equal(counts.date.values, dates[first])):
        raise ValueError("Historical universe or signal date mismatch")


def check_ledger(d, trades, dates, first, fee, eligible, cfg):
    if (not np.array_equal(d.date.values, dates[first[0]:])
            or not np.array_equal(trades.signal_date.values, dates[first-1])
            or not np.array_equal(trades.date.values, dates[first])
            or not np.array_equal(trades.completion.values, dates[first+1])
            or not np.array_equal(trades.selected, np.minimum(eligible, cfg["main_holdings"]))):
        raise ValueError("Historical trade calendar or selection mismatch")
    return check_account(d, trades, first-first[0], fee, cfg, 1., 1.)


def check_account(d, trades, first, fee, cfg, starting_nav, starting_cash):
    """用两次成交额重建现金、换手和日收益，允许区间从任意已有持仓开始。"""
    cap = cfg["inverse_volatility_weight_cap"]
    if ((trades.max_participation > cfg["capacity_participation"]+1e-10).any()
            or (trades.target > np.minimum(1., trades.selected*cap)+1e-10).any()
            or (trades.effective_target_count > trades.selected+1e-8).any()
            or (trades[["first_buys", "second_buys", "first_sales", "max_participation",
                        "target", "turnover", "fills"]] < -1e-11).any().any()):
        raise ArithmeticError("Portfolio limit exceeded")
    return check_funding(d, trades, first, fee, starting_nav, starting_cash)


def check_funding(d, trades, first, fee, starting_nav, starting_cash):
    if ((d[["cash", "cash_before", "reserved", "bought", "sold", "holdings"]] < -1e-10).any().any()
            or (d.nav <= 0).any() or (d.cash > d.nav+1e-9).any()
            or (d.reserved > d.cash_before+1e-9).any()
            or (d.bought*(1+fee/10000) > d.reserved+1e-9).any()):
        raise ArithmeticError("Invalid daily funding")
    buy, sell = np.zeros(len(d)), np.zeros(len(d))
    buy[first], buy[first+1], sell[first] = trades.first_buys, trades.second_buys, trades.first_sales
    fees = (buy+sell)*fee/10000
    cash = starting_cash+np.cumsum(sell-buy-fees)
    nav = d.nav.to_numpy()
    prior = np.r_[starting_nav, nav[:-1]]
    expected = np.column_stack([prior, buy, sell, fees, np.r_[starting_cash, cash[:-1]], cash, nav/prior-1,
                                d.close_before_trades+d.intraday-fees])
    exported = d[["prior", "bought", "sold", "trading_cost", "cash_before", "cash", "return_net", "nav"]]
    np.testing.assert_allclose(exported, expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(trades.turnover, (buy[first]+buy[first+1]+sell[first])/(2*prior[first]),
                               atol=1e-9, rtol=0)
    allowed = np.zeros(len(d), bool)
    allowed[first+1] = True
    if (np.abs(d.intraday[~allowed]) > 1e-10).any():
        raise ArithmeticError("Unexpected intraday return outside second session")
    allowed[first] = True
    if (np.abs(d.reserved[~allowed]) > 1e-10).any():
        raise ArithmeticError("Unexpected reservation outside execution")
    return float(np.max(np.abs(cash-d.cash)))


def check_metrics(row, d, base, t, coverage_table, dates, levels, annual):
    archive = row["sample"] == "archive"
    idx = np.flatnonzero(dates >= np.datetime64(FIRST))
    use = dates[idx] < np.datetime64(BOUNDARY) if archive else dates[idx] >= np.datetime64(BOUNDARY)
    idx = idx[use]
    daily, control = d.iloc[use], base.iloc[use]
    logged = t[t["sample"].eq(row["sample"])]
    counts = coverage_table[coverage_table.date.between(row.start, row.end)]
    if (row.start != daily.date.iloc[0] or row.end != daily.date.iloc[-1] or row.observations != len(daily)
            or row.rebalances != len(logged) or row.months_below_target != counts.below_target.sum()):
        raise ValueError("Archive and warm-up overlap mixed")
    nav = np.r_[daily.prior.iloc[0], daily.nav.to_numpy()]
    ret = nav[1:]/nav[:-1]-1
    gain = nav[-1]/nav[0]
    relative = control.nav.iloc[-1]/control.prior.iloc[0]
    dd = (nav/np.maximum.accumulate(nav)-1).min()
    actual = [row.starting_nav, row.ending_nav, row.total_return, row.control_total_return, row.max_drawdown,
              row.sse_composite_price_total, row.mean_cash_weight, row.mean_monthly_turnover,
              row.annualized_return, row.control_annualized_return, row.sharpe_rf0]
    expected = [nav[0], nav[-1], gain-1, relative-1, dd, levels[idx[-1]]/levels[idx[0]-1]-1,
                (daily.cash/daily.nav).mean(), logged.turnover.mean()]
    expected.extend([gain**(annual/len(ret))-1, relative**(annual/len(ret))-1,
                     np.sqrt(annual)*ret.mean()/ret.std(ddof=1)] if archive else [np.nan]*3)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10, equal_nan=True)


def audit(root, expected_input, params, path):
    meta = json.loads((root/"history.json").read_text(encoding="utf-8"))
    if (meta["input"] != expected_input or describe(path) != expected_input
            or meta["events"] != describe(root/"history_events.csv")
            or meta["rules_version"] != RULES or meta["control"] != CONTROL or meta["execution"] != "next_open"):
        raise ValueError("Historical input or rules changed")
    summary = pd.read_csv(root/"history_comparison.csv", parse_dates=["start", "end"])
    counts = pd.read_csv(root/"history_coverage.csv", parse_dates=["signal_date", "date"])
    daily = pd.read_csv(root/"history_daily.csv", parse_dates=["date"])
    logs = pd.read_csv(root/"history_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    keys = {(m, name, fee) for m in MARKETS for name in STYLES for fee in COSTS}
    paths, trades = dict(iter(daily.groupby(KEYS))), dict(iter(logs.groupby(KEYS)))
    scopes = summary.set_index(KEYS+["sample"]).index
    if (set(paths) != keys or set(trades) != keys or scopes.has_duplicates
            or set(scopes) != {(*k, s) for k in keys for s in ("archive", "bridge")}
            or set(counts.market) != set(MARKETS)
            or any(t.isna().any().any() or not np.isfinite(t.select_dtypes("number")).all().all()
                   for t in (counts, daily, logs))
            or any(not np.array_equal(t["sample"], samples(t.date)) for t in (daily, logs))):
        raise ValueError("Incomplete historical comparison")
    if ((daily[["cash_before", "reserved", "sold", "bought", "cash", "holdings"]] < -1e-10).any().any()
            or (daily.reserved > daily.cash_before+1e-9).any()
            or (daily.bought*(1+daily.cost_bps/10000) > daily.reserved+1e-9).any()
            or (daily.nav <= 0).any() or (daily.cash > daily.nav+1e-9).any()):
        raise ArithmeticError("Invalid historical cash or reservations")
    with np.load(path, allow_pickle=False) as data:
        dates, levels = data["dates"], data["sse_price"]
        months = dates.astype("datetime64[M]")
        first = np.flatnonzero((months[1:] != months[:-1]) & (dates[1:] >= np.datetime64(FIRST)))+1
        if (len(first) != 132 or len(dates) != 2934 or str(dates[first[0]]) != FIRST or str(dates[-1]) != LAST
                or not (dates[1:] > dates[:-1]).all()):
            raise ValueError("Incomplete historical calendar")
        coverage_by_market = dict(iter(counts.groupby("market")))
        for market in MARKETS:
            check_coverage(coverage_by_market[market], data, market, dates, first, params)
        event_count = event_stress(root, paths, data, dates, params["annual_trading_days"])
    if dates[first[0]:].size*len(keys) != len(daily) or len(logs) != len(first)*len(keys):
        raise ValueError("Unexpected number of historical trading records")
    annual = params["annual_trading_days"]
    error = max(check_ledger(paths[k], trades[k], dates, first, k[2],
                             coverage_by_market[k[0]].eligible.to_numpy(), params) for k in keys)
    for _, row in summary.iterrows():
        k = row.market, row.strategy, row.cost_bps
        check_metrics(row, paths[k], paths[row.market, CONTROL, row.cost_bps], trades[k],
                      coverage_by_market[row.market], dates, levels, annual)
    selected = daily[daily.cost_bps.eq(BPS) & daily["sample"].eq("archive")]
    transfer_evidence(root, selected[selected.market.eq("sh")], selected[selected.market.eq("sz")],
                      annual, prefix="history", samples=("archive",))
    return {"passed": True, "paths": len(keys), "comparisons": len(summary), "daily_rows": len(daily),
            "rebalances": len(logs), "events": event_count, "max_cash_error": error, "archive_months": int((dates[first] < np.datetime64(BOUNDARY)).sum()),
            "bridge_months": int((dates[first] >= np.datetime64(BOUNDARY)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    builder = operations.add_parser("pack")
    for name in ("bars", "financial", "destination"):
        builder.add_argument(name, type=Path)
    checker = operations.add_parser("check")
    checker.add_argument("output", type=Path)
    checker.add_argument("path", type=Path)
    checker.add_argument("--defer-audit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.bars, args.financial, args.destination)
    else:
        study(args.output, args.path)
        paths = len(MARKETS)*len(STYLES)*len(COSTS)
        print(f"Replayed {paths} fixed historical paths through January 2016. See history_comparison.csv.")
        if not args.defer_audit:
            print(audit(args.output, describe(args.path), r.DEFAULT_CONFIG, args.path))


if __name__ == "__main__":
    main()
