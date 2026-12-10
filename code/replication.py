"""独立的跨数据源、跨时段和成交假设验证，不按结果自动挑选模型。"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import research as r
from adaptive import Forecast, peer_score, sliding_scores, trade_limits
from continuation import extend_bundle, read_extension
from forward import AS_OF, END
from market_data import describe, load_bundle
from robustness import CANDIDATE, CONTROL


def models(cfg):
    base = {s["strategy"]: s for s in r.make_specs(cfg) if s["strategy"] in (CONTROL, CANDIDATE)}
    for key in ("sliding", "deletion"):
        base[key] = dict(base[CANDIDATE], strategy=key, model=key)
    return base


def predict(bundle, signal):
    return Forecast({"peer5": peer_score(bundle, signal), **sliding_scores(bundle, signal)}, {}, np.nan)


def source_overlap(bundle, signals, forecasts, x, cfg):
    """固定历史价格、流动性和上市信息，只换月末 PB、PE 和总市值的来源。"""
    overlap = pd.DatetimeIndex(x["months"])
    overlap = overlap[overlap <= bundle.dates[-1]].intersection([s.date for s in signals])
    altered = bundle.frames.copy()
    for key in ("pb", "pe_ttm", "total_mv"):
        altered[key] = altered[key].copy()
        altered[key].loc[overlap] = x[key][pd.DatetimeIndex(x["months"]).get_indexer(overlap)]
    other = replace(bundle, frames=altered)
    empty = np.zeros(len(bundle.codes), dtype=bool)
    rows = []
    for s in signals:
        if s.date not in overlap:
            continue
        alternate = r.independent_causal_signal(other, s.index, cfg)
        alt_scores = {s.index: predict(other, alternate)}
        common = s.eligible & alternate.eligible
        row = {"signal_date": s.date, "course_count": s.eligible.sum(),
               "alternative_count": alternate.eligible.sum(), "common_count": common.sum()}
        for key in ("pb", "pe_ttm", "total_mv"):
            a, b = (v.frames[key].iloc[s.index].to_numpy() for v in (bundle, other))
            same = common & np.isfinite(a) & np.isfinite(b)
            diff = np.abs(b[same] / a[same] - 1)
            row[key+"_observations"] = len(diff)
            row[key+"_median_abs_relative_error"] = np.median(diff)
            row[key+"_p95_abs_relative_error"] = np.quantile(diff, .95)
            row[key+"_rank_correlation"] = spearmanr(a[same], b[same]).statistic
        for name, spec in models(cfg).items():
            orig, old, w0, _, _ = r.allocation(s, empty, spec, cfg, bundle, forecasts)
            changed, new, w1, _, _ = r.allocation(alternate, empty, spec, cfg, other, alt_scores)
            delta = np.zeros(len(bundle.codes))
            delta[old] += w0
            delta[new] -= w1
            rows.append({**row, "strategy": name, "selected": len(old), "alternative_selected": len(new),
                         "common_selected": len(np.intersect1d(old, new)),
                         "score_rank_correlation": spearmanr(orig[common], changed[common]).statistic,
                         "one_way_difference_with_cash": (abs(delta).sum()+abs(delta.sum()))/2})
    return pd.DataFrame(rows)


def portfolio_models(cfg):
    result = models(cfg)
    for name, months, mixture in (("front", 1, 0.), ("ladder", 3, 0.),
                                   ("balanced", 1, .5), ("balanced_ladder", 3, .5)):
        result[name] = dict(result[CANDIDATE], strategy=name, months=months, mixture=mixture)
    return result


def target_for_signal(bundle, s, forecasts, spec, cfg, held, state):
    """用独立的入选记录维持各篮子缓冲。组合层仅交易合并后的净额。

    月末先更新一份目标。三期组合等权持有最近三份目标，当前不合格的旧目标撤销，
    再统一按当月广度降仓。分层篮子给五个市值段相同预算，段内比较去掉规模分。
    """
    if "months" not in spec:
        _, selected, weights, _, _ = r.allocation(s, held, spec, cfg, bundle, forecasts)
        target = np.zeros(len(held))
        target[selected] = weights
        return target
    from adaptive import centered_rank, market_breadth

    n, cap = spec["holdings"], cfg["inverse_volatility_weight_cap"]
    if n < 5 or n % 5:
        raise ValueError("The five-stratum study needs equal counts per stratum")
    score = forecasts[s.index].scores["peer5"]
    front = r.ranked_selection(score, s.eligible, state["front"], n, spec["buffer"])
    current = np.zeros(len(held))
    current[front] = r.inverse_volatility_weights(s.volatility[front], cap)
    state["front"] = current > 0
    mix = spec["mixture"]
    if mix:
        ids = np.flatnonzero(s.eligible)
        mv = bundle.frames["total_mv"].iloc[s.index].to_numpy()[ids]
        within = score.copy()
        within[ids] -= centered_rank(-mv) / 4
        balanced = np.zeros_like(current)
        for group in np.array_split(ids[np.argsort(mv, kind="stable")], 5):
            eligible = np.zeros(len(held), bool)
            eligible[group] = True
            selected = r.ranked_selection(within, eligible, state["balanced"], n//5, spec["buffer"])
            balanced[selected] = r.inverse_volatility_weights(s.volatility[selected], min(1., 5*cap))/5
        state["balanced"] = balanced > 0
        current = (1-mix)*current + mix*balanced
    history = state["history"]
    history.append(current)
    del history[:-spec["months"]]
    _, equity = market_breadth(bundle, s)
    target = np.mean(history, axis=0) * s.eligible * equity
    if (target > cap+1e-12).any() or target.sum() > equity+1e-12:
        raise ArithmeticError("Invalid combined target")
    return target


def simulate(bundle, signals, forecasts, spec, cfg, openings, mode, initial=None):
    """按实际先后顺序回放信号、开盘和收盘。跨年续持保留原绝对份额和资金规模。"""
    from execution import Fill, clear_at_close, fund_at_open, plan, settle_at_close

    schedule = {s.execute_index: s for s in signals if s.execute_index is not None}
    start = int(bundle.dates.searchsorted(cfg["backtest_start"]))
    end = int(bundle.dates.searchsorted(cfg["backtest_end"], side="right"))
    if min(schedule) != start or max(schedule) >= end:
        raise ValueError("Schedule does not cover the requested sample")
    if initial is None:
        units, cash = np.zeros(len(bundle.codes)), 1.
        state = {"front": units > 0, "balanced": units > 0, "history": []}
    else:
        units, cash = initial[0].copy(), initial[1]
        state = {key: value.copy() for key, value in initial[2].items()}
    previous = float(units @ bundle.marks[start-1] + cash)
    star = np.char.startswith(bundle.codes, "688") | np.char.startswith(bundle.codes, "689")
    # 使用主板 10%、科创板 20% 的委托价格上界作为模拟假设，ST 另做成交过滤。
    upper = np.where(star, 1.20, 1.10)
    fee = spec["cost_bps"] / 10000
    daily, logs = [], []
    for i in range(start, end):
        date = bundle.dates[i]
        if i in schedule:
            s = schedule[i]
            if s.index != i-1 or s.date != bundle.dates[i-1]:
                raise ValueError("Noncausal signal time")
            target = target_for_signal(bundle, s, forecasts, spec, cfg, units > 0, state)
            selected = np.flatnonzero(target > 0)
            weights = target[selected]
            limits = trade_limits(s.adv, spec["initial_capital"], cfg["capacity_participation"])
            orders = plan(units, cash, bundle.marks[i-1], target, limits, upper)
        ended = bundle.out <= np.datetime64(date.date())
        lost = float(units[ended] @ bundle.marks[i-1, ended])
        recovery = lost if spec["terminal"] == "last_mark_cash" else 0.
        units[ended] = 0.  # 基准情景归零。另列以末价收回现金的敏感性检验。
        if i in schedule and mode == "staged":
            opening = openings[date]
            st = bundle.frames["is_st"].iloc[i].to_numpy() == 1
            limit = np.where(star, cfg["star_limit_proxy"], np.where(st, cfg["st_limit_proxy"],
                                                                    cfg["mainboard_limit_proxy"]))
            can_sell = ~ended & np.isfinite(opening) & (opening > 0)
            if cfg["approximate_price_limit_filter"]:
                can_sell &= opening-1 > -limit
            funded = fund_at_open(orders, bundle.marks[i-1]*opening, can_sell, cash, fee)
        marks = bundle.marks[i]
        before = float(units @ marks + cash)
        cost = open_pnl = 0.
        if i in schedule:
            buyable, sellable = r.trade_masks(bundle, i, cfg)
            buyable, sellable = buyable & ~ended, sellable & ~ended
            if mode == "staged":
                fill = settle_at_close(funded, units, marks, buyable, fee)
            elif mode == "signal_units":
                fill = clear_at_close(orders, units, cash, marks, buyable, sellable, fee)
            elif mode == "close_target":
                fill = Fill(*r.rebalance(units, cash, marks, selected, buyable, sellable, fee,
                                         weights, limits))
            else:
                raise ValueError("Unknown execution model")
            units, cash, cost, open_pnl = fill.units, fill.cash, fill.fee, fill.open_pnl
            traded = fill.buys + fill.sells
            if (traded > limits+1e-12).any() or ((fill.buys > 1e-12) & (fill.sells > 1e-12)).any():
                raise ArithmeticError(f"Invalid trade on {date} in {mode}, excess {(traded-limits).max()}")
            participation = np.divide(traded*spec["initial_capital"], s.adv*1000,
                                      out=np.zeros_like(traded), where=s.adv > 0)
            logs.append({"signal_date": s.date, "date": date, "eligible": int(s.eligible.sum()),
                         "target": float(weights.sum()), "selected": len(selected),
                         "effective_target_count": float(weights.sum()**2/(weights @ weights)) if len(weights) else 0.,
                         "target_size_z": float(target @ np.nan_to_num(s.z[:, 1])),
                         "bought": float(fill.buys.sum()), "sold": float(fill.sells.sum()),
                         "turnover": float(traded.sum()/(2*previous)), "max_participation": participation.max(),
                         "available_at_open": fill.available, "reserved_at_open": fill.reserve,
                         "cancelled_at_close": fill.cancelled,
                         "fills": int((traded > 1e-12).sum())})
        cash += recovery  # 假设的回收款不用于同日开盘和收盘下单
        before += recovery
        current = float(units @ marks + cash)
        if (not np.isfinite(current) or current <= 0 or cash < -1e-12 or units.min() < -1e-12
                or abs(current-(before+open_pnl-cost)) > 1e-11):
            raise ArithmeticError(f"Cash or NAV reconciliation failed on {date}")
        daily.append({"date": date, "prior": previous, "close_before_trades": before,
                      "open_sale_adjustment": open_pnl, "trading_cost": cost, "nav": current,
                      "ended_value": lost, "recovery": recovery,
                      "return_net": current/previous - 1, "cash": cash, "holdings": int((units > 0).sum())})
        previous = current
    return pd.DataFrame(daily), pd.DataFrame(logs), (units, cash, state)


def summarize(daily, trades, bundle, cfg, fresh, short):
    benchmark = bundle.benchmark.pct_change(fill_method=None).reindex(daily.date).to_numpy(copy=True)
    if fresh:
        benchmark[0] = 0.
    ret = daily.return_net.to_numpy()
    stats = r.performance(ret, benchmark, cfg["annual_trading_days"])
    if short:
        stats = {k: stats[k] for k in ("observations", "total_return", "max_drawdown", "benchmark_total_return")}
    return {"start": daily.date.min(), "end": daily.date.max(), "starting_nav": daily.prior.iloc[0],
            "ending_nav": daily.nav.iloc[-1], "rebalances": len(trades),
            "mean_turnover": trades.turnover.mean(), "mean_size_z": trades.target_size_z.mean(),
            "mean_effective_count": trades.effective_target_count.mean(),
            "mean_cash_weight": (daily.cash/daily.nav).mean(),
            "total_trading_cost_over_start": daily.trading_cost.sum()/daily.prior.iloc[0],
            "max_participation": trades.max_participation.max(), "fills": trades.fills.sum(), **stats}


def compare(bundle, cfg, x, output: Path):
    """所有模型在同一成交约束下比较。先固定 2025 年末状态，再处理后续数据。"""
    openings = dict(zip(pd.DatetimeIndex(x["first"]), x["opening"]))
    live = extend_bundle(bundle, x, cfg["history_window"])
    later = dict(cfg, backtest_start="2026-01-01", backtest_end=END)
    recent = [s for s in r.build_signals(live, later) if s.execute_index is not None]
    old = dict(cfg, backtest_start="2016-02-01", backtest_end="2017-12-31")
    prior = r.build_signals(bundle, old)
    earlier = [s for s in prior if s.date < pd.Timestamp("2017-12-01")]
    past = [s for s in prior if s.date >= pd.Timestamp("2017-12-01")]
    forecasts = {s.index: predict(bundle, s) for s in prior}
    future = {s.index: predict(live, s) for s in recent}
    last, first = past[-1], recent[0]
    np.testing.assert_array_equal(last.eligible, first.eligible)
    for name, values in forecasts[last.index].scores.items():
        np.testing.assert_allclose(values, future[first.index].scores[name], atol=1e-10)
    overlap = source_overlap(bundle, past, forecasts, x, cfg)
    r.save_csv(overlap, output / "source_overlap.csv")
    original = pd.read_csv(output / "daily_portfolios.csv", usecols=["strategy", "date", "nav_net"],
                           parse_dates=["date"])
    paths, logs, metrics = [], [], []

    def retain(sample, spec, mode, result, data, fresh=True, short=False):
        daily, trades, _ = result
        keys = dict(sample=sample, strategy=spec["strategy"], execution=mode, cost_bps=spec["cost_bps"])
        metrics.append({**keys, **summarize(daily, trades, data, cfg, fresh, short)})
        paths.append(daily.assign(**keys))
        logs.append(trades.assign(**keys))

    for name, base in portfolio_models(cfg).items():
        early = simulate(bundle, earlier, forecasts, base, old, openings, "staged")
        retain("earlier", base, "staged", early, bundle)
        experiments = [(m, base["cost_bps"]) for m in ("close_target", "signal_units", "staged")]
        if "months" in base:
            experiments = [("staged", base["cost_bps"])]
        if base["cost_bps"] != 50:
            experiments.append(("staged", 50))
        for mode, bps in experiments:
            spec = dict(base, cost_bps=bps)
            main = simulate(bundle, past, forecasts, spec, cfg, openings, mode)
            if mode == "close_target" and name in (CANDIDATE, CONTROL):
                comparison = original[original.strategy == name]
                if not pd.DatetimeIndex(main[0].date).equals(pd.DatetimeIndex(comparison.date)):
                    raise ValueError("Historical reference dates differ")
                np.testing.assert_allclose(main[0].nav, comparison.nav_net, rtol=0, atol=1e-10)
            retain("course", spec, mode, main, bundle)
            for sample, initial in (("carry", main[2]), ("cash", None)):
                result = simulate(live, recent, future, spec, later, openings, mode, initial)
                retain(sample, spec, mode, result, live, initial is None, True)
    r.save_csv(pd.concat(paths, ignore_index=True), output / "execution_daily.csv")
    r.save_csv(pd.concat(logs, ignore_index=True), output / "execution_rebalances.csv")
    result = pd.DataFrame(metrics)
    r.save_csv(result, output / "execution_comparison.csv")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--benchmark-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir
    cfg = r.load_config(args.config, args.data_dir, args.benchmark_path)
    path = cfg["data_dir"] / "forward.npz"
    bundle = load_bundle(cfg)
    data = read_extension(path, bundle)
    print("Testing opening sales, cash reservations and monthly forward rotations...", flush=True)
    frame = compare(bundle, cfg, data, root)
    r.write_json(root / "replication.json", {
        "input": describe(path), "experiments": len(frame),
        "models": list(portfolio_models(cfg)), "first_signal": AS_OF, "last_mark": END,
        "course": "2018-2025 was used in research. The front, ladder and size-budget tests also follow "
                  "inspection of 2026 monthly performance. None of these are prospective results.",
        "carry": "Keep December positions, cash and buffer state. Include the first close-to-close return.",
        "cash": "Reset positions, cash and buffer history. Benchmark starts at the first close.",
        "sources": "Course through 2025, Baostock daily returns and multiples, total capital from QMT "
                   "with announcement strictly before signal. All series may include later revisions.",
        "execution": "Staged orders are fractional adjusted units. Opening prices, price limits and fills "
                     "are daily proxies. signal_units permits pro rata clearing at the close.",
    })
    print(f"Completed {len(frame)} execution and transfer scenarios.", flush=True)


if __name__ == "__main__":
    main()
