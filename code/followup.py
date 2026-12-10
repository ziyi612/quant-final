"""深市后续区间。执行规则固定在 d97547c，原有沪深区间和同期沪市表现已用于研究。

截至 2026 年 6 月 2 日。其后有 20 只股票集中缺报，避免把数据截止误记为退出。
另剔除首次报价集中在 2024 年首个交易日的 19 只股票，重新生成所有截面与组合。
这一事后覆盖检查只用于衡量数据缺口，不能作为真实历史可交易的选股规则。

重建增量
    python code/followup.py pack bars.sqlite financial.sqlite data data/followup.npz
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import research as r
from adaptive import Forecast, peer_score
from continuation import readonly
from market_data import describe
from replication import summarize
from settlement import STYLES, collect, get_openings, second_prices
from transfer import START, extract_arrays, from_arrays, period_indices

LOCK = "d97547cd1532d19bf96fda7b0a004a50e3a97d98"
END = "2026-06-02"
CLUSTER = "2024-01-02"
MONTHLY = ("adv20", "pb", "pe_ttm", "total_mv", "capital_available")


def pack(bars: Path, financial: Path, data: Path, destination: Path, *, chinext=False):
    source = "chinext.npz" if chinext else "transfer.npz"
    with np.load(data/source, allow_pickle=False) as prev:
        if chinext:
            from persistence import calendar_hash
            with np.load(data/"market.npz", allow_pickle=False) as calendar:
                dates = pd.DatetimeIndex(calendar["dates"])
            if prev["calendar_sha256"].item() != calendar_hash(dates):
                raise ValueError("Different calendar in the ChiNext base")
        else:
            dates = pd.DatetimeIndex(prev["dates"])
        active = prev["last"] == len(dates)-1
        codes = prev["codes"][active]
        overlap_return = prev["returns_e8"][active, -20:]
        expected_start = np.maximum(0, prev["first"][active] - (len(dates)-20))
    with np.load(data/"forward.npz", allow_pickle=False) as other:
        extra = pd.DatetimeIndex(other["dates"])
        extra = extra[extra <= END]
    if dates[-1] != pd.Timestamp("2025-12-31") or extra[-1] != pd.Timestamp(END):
        raise ValueError("Unexpected December boundary or cutoff")
    # 12 月只需原有最后 20 个交易日，为 12 月末 ADV 提供全部历史输入。
    window = dates[-20:].append(extra)
    symbols = ["sz."+code[:6] for code in codes]
    snap = extract_arrays(bars, financial, window, symbols)
    np.testing.assert_array_equal(overlap_return, snap["returns_e8"][:, :20])
    if not np.array_equal(snap["first"], expected_start) or (snap["last"] < 19).any():
        raise ValueError("Unexplained gap at year boundary")
    _, executions = period_indices(window)
    with closing(readonly(bars)) as conn:
        opening, status = get_openings(conn, "sz", codes, window[executions+1])
    np.savez_compressed(destination, codes=codes, dates=extra.to_numpy("datetime64[D]"),
                        returns_e8=snap["returns_e8"][:, 20:], sessions=snap["last"]-19,
                        status=snap["status"], second_open=opening, second_status=status,
                        **{k: snap[k] for k in MONTHLY})


def extend(data: Path, *, chinext=False):
    source = "chinext.npz" if chinext else "transfer.npz"
    with np.load(data/source, allow_pickle=False) as archive:
        panel = dict(archive)
    with np.load(data/"market.npz", allow_pickle=False) as archive:
        original, index = archive["dates"], archive["benchmark"]
    with np.load(data/"forward.npz", allow_pickle=False) as extension:
        days = extension["dates"]
        mask = days <= np.datetime64(END)
        extra, extra_index = days[mask], extension["index_close"][mask]
    if chinext:
        from persistence import calendar_hash
        if panel.pop("calendar_sha256").item() != calendar_hash(original):
            raise ValueError("Different calendar in the ChiNext base")
        panel.update(dates=original, opening=np.full_like(panel["adv20"], np.nan))
    path = data/("chinext_followup.npz" if chinext else "followup.npz")
    with np.load(path, allow_pickle=False) as archive:
        addition = dict(archive)
    active = panel["last"] == len(original)-1
    codes = panel["codes"]
    if (not np.array_equal(original, panel["dates"]) or not np.array_equal(codes[active], addition["codes"])
            or not np.array_equal(extra, addition["dates"]) or extra[-1] != np.datetime64(END)
            or not np.isfinite(extra_index).all() or (extra_index <= 0).any()):
        raise ValueError("Disjoint follow-up data or index")
    dates = np.concatenate([original, extra])
    _, scheduled = period_indices(pd.DatetimeIndex(dates))
    new = scheduled[scheduled >= len(original)]
    m, n, k = len(codes), int(active.sum()), len(new)
    if (addition["returns_e8"].shape != (n, len(extra)) or addition["status"].shape != (n, k, 2)
            or addition["sessions"].shape != (n,) or (addition["sessions"] < 0).any()
            or (addition["sessions"] > len(extra)).any()
            or any(addition[name].shape != (n, k) for name in MONTHLY)):
        raise ValueError("Incorrect dimensions of the out-of-period panel")
    panel["dates"] = dates
    panel["last"][active] += addition["sessions"]
    for key in ("returns_e8", "status", *MONTHLY):
        field = addition[key]
        missing = np.datetime64("NaT") if key == "capital_available" else (0 if field.dtype.kind in "iu" else np.nan)
        aligned = np.full((m, *field.shape[1:]), missing, dtype=field.dtype)
        aligned[active] = field
        panel[key] = np.concatenate([panel[key], aligned], axis=1)
    # 此检验只在次日竞价补买，毋须再提供新增月份首日的开盘价。
    panel["opening"] = np.column_stack((panel["opening"], np.full((m, k), np.nan)))
    if chinext:
        from persistence import growth_auctions
        prices = growth_auctions(panel, pd.DatetimeIndex(original))
    bundle, adv, _ = from_arrays(panel, dates, np.r_[index, extra_index], path, chinext=chinext)
    if not chinext:
        prices = second_prices(data/"auctions.npz", "sz", bundle)
    opening, status = addition["second_open"], addition["second_status"]
    if (opening.shape != (k, n) or status.shape != opening.shape or np.isinf(opening).any()
            or (opening <= 0).any() or not np.isin(status, [0, 1, 3]).all()
            or not np.array_equal(np.isfinite(opening), status > 0)
            or ((status > 0) & ((new[:, None]+1 < panel["first"][active])
                                 | (new[:, None]+1 > panel["last"][active]))).any()):
        raise ValueError("Invalid follow-up auction data")
    for i, t in enumerate(new+1):
        quote, flags = np.full(m, np.nan), np.zeros(m, dtype=np.uint8)
        quote[active], flags[active] = opening[i], status[i]
        prices[bundle.dates[t]] = quote, flags
    return bundle, adv, prices


def study(output: Path, data: Path, *, core_only=False):
    b, adv, prices = extend(data)
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=START, backtest_end=END)
    full = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]
    fixed = {spec["strategy"]: spec for spec in r.make_specs(cfg)}
    cluster = b.ipo == np.datetime64(CLUSTER)
    metrics, paths, logs, ledger = [], [], [], ([], [])
    comparisons = ("as_observed",) if core_only else ("as_observed", "exclude_short_histories")
    schedules = ("next_open",) if core_only else ("next_open", "next_close")
    costs = (cfg["one_way_cost_bps"],) if core_only else (15, 50)
    for coverage in comparisons:
        signals = []
        for s in full:
            if coverage == "as_observed":
                signals.append(s)
            else:
                eligible = s.eligible & ~cluster
                signals.append(replace(s, eligible=eligible, z=r.preprocess(s.raw, eligible, cfg)))
        forecasts = {s.index: Forecast({"peer5": peer_score(b, s)}, {}, np.nan) for s in signals}
        earlier = [s for s in signals if s.date < pd.Timestamp("2017-12-01")]
        course = [s for s in signals if pd.Timestamp("2017-12-01") <= s.date < pd.Timestamp("2025-12-01")]
        recent = [s for s in signals if s.date >= pd.Timestamp("2025-12-01")]

        def run(sample, cohort, end, spec, mode, initial=None):
            beginning = b.dates[cohort[0].execute_index]
            settings = dict(cfg, backtest_start=str(beginning.date()), backtest_end=end)
            trace = (ledger if not core_only and coverage == "as_observed"
                     and sample in ("carry", "cash") else None)
            daily, trades, state = collect(trace, "sz", sample, b, cohort, forecasts, spec, settings, prices,
                                           mode, initial)
            keys = {"coverage": coverage, "strategy": spec["strategy"], "sample": sample,
                    "execution": mode, "cost_bps": spec["cost_bps"]}
            short = sample in ("carry", "cash")
            stats = summarize(daily, trades, b, cfg, initial is None, short)
            daily_fee = (cfg["management_fee_annual"]+cfg["custody_fee_annual"])/cfg["annual_trading_days"]
            metrics.append({**keys, **stats, "total_return_after_product_fees":
                            (1+stats["total_return"])*(1-daily_fee)**len(daily)-1})
            if short:
                paths.append(daily.assign(**keys))
                logs.append(trades.assign(**keys))
            return state

        for name in STYLES:
            for mode in schedules:
                for cost in costs:
                    spec = dict(fixed[name], cost_bps=cost)
                    run("earlier", earlier, "2017-12-31", spec, mode)
                    state = run("course", course, "2025-12-31", spec, mode)
                    run("cash", recent, END, spec, mode)
                    run("carry", recent, END, spec, mode, state)
    frame = pd.DataFrame(metrics)
    if core_only:
        full = frame["sample"].isin(["earlier", "course"])
        frame.loc[full, "annualized_after_product_fees"] = (
            (1+frame.loc[full, "total_return_after_product_fees"]) **
            (cfg["annual_trading_days"]/frame.loc[full, "observations"]) - 1)
        return frame
    for kind, frames in zip(("attribution", "outside"), ledger):
        r.save_csv(pd.concat(frames, ignore_index=True), output/f"followup_{kind}.csv")
    r.save_csv(frame, output/"followup_comparison.csv")
    r.save_csv(pd.concat(paths, ignore_index=True), output/"followup_daily.csv")
    r.save_csv(pd.concat(logs, ignore_index=True), output/"followup_rebalances.csv")
    r.write_json(output/"followup.json", {
        "rules_version": LOCK, "input": describe(data/"followup.npz"), "scenarios": len(frame),
        "coverage_cluster": int(cluster.sum()), "cluster_start": CLUSTER,
        "first_signal": full[-6].date, "end": END,
        "scope": "No model choice based on subsequent Shenzhen performance. Shanghai 2026 outcomes "
                 "were known before this check. The two markets share market conditions.",
        "missing_history": "19 series start together in January 2024. The exclusion run checks sensitivity "
                           "to this coverage gap and never replaces the primary panel.",
        "cutoff": "20 price series end on 2026-06-02, two sessions before the Shanghai data boundary. "
                  "The period stops there for all Shenzhen stocks. Earlier unexpected endings receive zero."})
    return frame


def audit(root, expected, params):
    """原样本必须逐策略重合，跨年起点、基准和两日现金账另外核对。"""
    import json

    meta = json.loads((root/"followup.json").read_text(encoding="utf8"))
    if meta["rules_version"] != LOCK or meta["input"] != expected:
        raise ValueError("Changed follow-up inputs or policy version")
    table = pd.read_csv(root/"followup_comparison.csv")
    history = pd.read_csv(root/"settlement_comparison.csv")
    paths = pd.read_csv(root/"followup_daily.csv", parse_dates=["date"])
    orders = pd.read_csv(root/"followup_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    keys = ["coverage", "sample", "strategy", "execution", "cost_bps"]
    old = history[history.market.eq("sz")].set_index(keys[1:]).sort_index()
    linked = table[table.coverage.eq("as_observed") & table["sample"].isin(["earlier", "course"])]
    linked = linked.set_index(keys[1:]).sort_index()
    if not old.index.equals(linked.index):
        raise ValueError("Historical scenario mismatch")
    cols = ["ending_nav", "annualized_return", "annualized_volatility", "max_drawdown", "mean_turnover"]
    np.testing.assert_allclose(linked[cols], old[cols], atol=1e-10, rtol=0)
    all_rows = table.set_index(keys)
    expected_rows = {(coverage, sample, name, mode, fee) for coverage in ("as_observed", "exclude_short_histories")
                     for sample in ("earlier", "course", "cash", "carry") for name in STYLES
                     for mode in ("next_open", "next_close") for fee in (15, 50)}
    later = {k for k in expected_rows if k[1] in ("cash", "carry")}
    daily = dict(iter(paths.groupby(keys)))
    logs = dict(iter(orders.groupby(keys)))
    if (not all_rows.index.is_unique or set(all_rows.index) != expected_rows or len(all_rows) != meta["scenarios"]
            or set(daily) != later or set(logs) != later or (paths.cash < -1e-10).any()
            or (orders.max_participation > params["capacity_participation"]+1e-10).any()
            or (paths.reserved > paths.cash_before+1e-10).any()
            or (paths.bought*(1+paths.cost_bps/10000) > paths.reserved+1e-10).any()):
        raise ArithmeticError("Unfunded or incomplete follow-up paths")
    # 用沪市同期完整交易日检查深市截尾位置，避免误算 6 月 3 日、4 日。
    sh = pd.read_csv(root/"settlement_daily.csv", usecols=["sample", "date"], parse_dates=["date"])
    calendar = pd.DatetimeIndex(sh.loc[sh["sample"].eq("carry") & sh.date.le(END), "date"].unique()).sort_values()
    first = np.flatnonzero(~calendar.to_period("M").duplicated())
    if len(calendar) != 97 or len(first) != 6 or calendar[-1] != pd.Timestamp(END):
        raise ValueError("Incorrect endpoint")
    rate = (params["management_fee_annual"]+params["custody_fee_annual"])/params["annual_trading_days"]
    for k, d in daily.items():
        coverage, sample, name, mode, fee = k
        row, t = all_rows.loc[k], logs[k]
        if (not calendar.equals(pd.DatetimeIndex(d.date)) or not calendar[first].equals(pd.DatetimeIndex(t.date))
                or not calendar[first+1].equals(pd.DatetimeIndex(t.completion))
                or not calendar[first[1:]-1].equals(pd.DatetimeIndex(t.signal_date.iloc[1:]))
                or t.signal_date.iloc[0] != pd.Timestamp("2025-12-31") or pd.notna(row.annualized_return)):
            raise ValueError("Misaligned or annualized short sample")
        initial = 1. if sample == "cash" else all_rows.loc[(coverage, "course", name, mode, fee), "ending_nav"]
        nav = d.nav.to_numpy()
        np.testing.assert_allclose(d.return_net, nav/np.r_[initial, nav[:-1]]-1, rtol=0, atol=1e-10)
        purchases = np.zeros(len(d))
        sales = np.zeros(len(d))
        purchases[first], purchases[first+1], sales[first] = t.first_buys, t.second_buys, t.first_sales
        costs = (purchases+sales)*fee/10000
        np.testing.assert_allclose(d.trading_cost, costs, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d.cash, d.cash_before+sales-purchases-costs, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d.cash_before.iloc[1:], d.cash.iloc[:-1], atol=1e-10, rtol=0)
        np.testing.assert_allclose(nav, d.close_before_trades+d.intraday-costs, atol=1e-10, rtol=0)
        dd = nav/np.maximum.accumulate(np.r_[initial, nav])[1:]-1
        np.testing.assert_allclose([row.total_return, row.total_return_after_product_fees, row.max_drawdown],
                                   [nav[-1]/initial-1, (nav[-1]/initial)*(1-rate)**len(nav)-1, dd.min()],
                                   atol=1e-9, rtol=0)
    return {"passed": True, "linked_histories": len(linked), "scenarios": len(table),
            "short_paths": len(daily), "sessions": len(calendar), "last_date": END}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    for arg in ("bars", "financial", "data", "destination"):
        build.add_argument(arg, type=Path)
    run = commands.add_parser("check")
    run.add_argument("output", type=Path)
    run.add_argument("data", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.bars, args.financial, args.data, args.destination)
        print(describe(args.destination))
    else:
        print("Replaying the fixed rules on later Shenzhen dates and checking short histories...", flush=True)
        study(args.output, args.data)
