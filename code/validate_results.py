from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS


def allocation_liquidity(root: Path) -> None:
    targets = pd.read_csv(root / "allocation_targets.csv")
    trades = pd.read_csv(root / "executed_trades.csv")
    scenario_nav, participation = 100_000_000, 0.05
    records = []
    for strategy in ["research", "research_iv"]:
        orders = trades[trades.strategy == strategy].copy()
        by_date = orders.groupby("execution_date")
        for date, group in targets[targets.strategy == strategy].groupby("execution_date"):
            w = group.target_weight.to_numpy()
            equity = w.sum()
            if equity <= 0:
                effective = np.nan
            else:
                effective = float(equity ** 2 / np.dot(w, w))
            today = by_date.get_group(date) if date in by_date.groups else orders.iloc[:0]
            valid = today.adv_thousand_rmb.gt(0) & np.isfinite(today.adv_thousand_rmb)
            rates = scenario_nav * today.loc[valid, "absolute_trade_weight"] / (
                1000 * today.loc[valid, "adv_thousand_rmb"])
            over = int(rates.gt(participation).sum())
            unknown = int((~valid).sum())
            status = "exceeded" if over else ("unknown" if unknown else "within")
            records.append({
                "strategy": strategy, "date": date, "target_equity": equity,
                "effective_names": effective, "top10_weight": np.sort(w)[-10:].sum(),
                "target_max": w.max(), "nav_scenario_rmb": scenario_nav, "adv_limit": participation,
                "executed_orders": len(today), "orders_above_limit": over,
                "orders_without_adv": unknown, "status": status,
                "max_known_participation": rates.max() if len(rates) else np.nan,
                "one_day_capacity_rmb": scenario_nav * participation / rates.max()
                    if len(rates) and rates.max() > 0 else np.nan,
            })
    monthly = pd.DataFrame(records)
    monthly.to_csv(root / "allocation_liquidity.csv", index=False, float_format="%.12g",
                   encoding="utf-8-sig")


def compare_allocations(root: Path, daily: pd.DataFrame, metrics: pd.DataFrame) -> None:
    strategies = ["research", "research_iv"]
    returns = daily[daily.strategy.isin(strategies)].pivot(
        index="date", columns="strategy", values="return_net"
    ).sort_index()[strategies]
    if returns.isna().any().any():
        raise ValueError("Missing paired daily returns")
    net = metrics[metrics.return_type == "net"].set_index(["strategy", "period"])
    block_days, repetitions, seed = 21, 2000, 20261127
    rng = np.random.default_rng(seed)
    summaries = []
    for period, original in net.loc["research"].iterrows():
        candidate = net.loc[("research_iv", period)]
        paired = returns.loc[original.start:original.end].to_numpy()
        n = len(paired)
        if n < block_days or n != original.observations or n != candidate.observations:
            raise ValueError(f"Invalid paired period: {period}")
        deltas = np.empty(repetitions)
        offsets = np.arange(block_days)
        for i in range(repetitions):
            starts = rng.integers(0, n - block_days + 1, size=(n + block_days - 1) // block_days)
            sampled = paired[(starts[:, None] + offsets).ravel()[:n]]
            sharpe = np.sqrt(252) * sampled.mean(axis=0) / sampled.std(axis=0, ddof=1)
            deltas[i] = sharpe[1] - sharpe[0]
        low, high = np.quantile(deltas, [0.025, 0.975])
        point = np.sqrt(252) * paired.mean(axis=0) / paired.std(axis=0, ddof=1)
        np.testing.assert_allclose(point, [original.sharpe_rf0, candidate.sharpe_rf0], atol=1e-9)
        summaries.append({
            "period": period, "dates": n, "equal_sharpe": point[0], "iv_sharpe": point[1],
            "sharpe_difference": point[1] - point[0], "paired_ci_low": low, "paired_ci_high": high,
            "block_days": block_days, "bootstrap_draws": repetitions, "seed": seed,
            "drawdown_difference": candidate.max_drawdown - original.max_drawdown,
        })
    pd.DataFrame(summaries).to_csv(root / "allocation_comparison.csv", index=False,
                                   float_format="%.12g", encoding="utf-8-sig")
    evaluation = "historical_holdout_2021_2025"
    equal = net.loc[("research", evaluation)]
    iv = net.loc[("research_iv", evaluation)]
    gates = {
        "net_sharpe_improves": bool(iv.sharpe_rf0 > equal.sharpe_rf0),
        "drawdown_no_deeper": bool(iv.max_drawdown >= equal.max_drawdown),
        "sharpe_improves_at_30bp": bool(net.loc[("research_iv_cost30bp", evaluation)].sharpe_rf0
                                        > net.loc[("research_cost30bp", evaluation)].sharpe_rf0),
    }
    decision = {"period": evaluation, "criteria": gates,
                "selected": "research_iv" if all(gates.values()) else "research"}
    (root / "allocation_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    root = parser.parse_args().results
    daily = pd.read_csv(root / "daily_portfolios.csv", parse_dates=["date"])
    metrics = pd.read_csv(root / "performance_metrics.csv")
    benchmark_path = root / "benchmark_csi300.csv"
    benchmark = pd.read_csv(benchmark_path, parse_dates=["date"]).set_index("date")
    checks = []
    for strategy, d in daily.groupby("strategy", sort=False):
        d = d.sort_values("date")
        nav = d.nav_net.to_numpy(); initial = np.r_[1., nav[:-1]]
        r = nav / initial - 1
        err = float(np.max(np.abs(r - d.return_net)))
        assert err < 1e-9
        capital_error = float(np.max(np.abs(d.return_gross - d.return_net - d.transaction_cost_fraction_previous_nav)))
        assert capital_error < 1e-10
        full = metrics[(metrics.strategy == strategy) & (metrics.period == "full") & (metrics.return_type == "net")].iloc[0]
        cagr = np.expm1(np.log(nav[-1]) * 252 / len(nav))
        vol = np.std(r, ddof=1) * np.sqrt(252)
        peak = np.maximum.accumulate(np.r_[1., nav])[1:]
        dd = nav / peak - 1
        assert abs(cagr - full.annualized_return) < 1e-9
        assert abs(vol - full.annualized_volatility) < 1e-9
        assert abs(dd.min() - full.max_drawdown) < 1e-9
        checks.append({"strategy": strategy, "net_return_reconciliation_max_error": err,
                       "daily_cost_identity_max_error": capital_error,
                       "cagr_independent_error": float(abs(cagr - full.annualized_return)), "passed": True})

    rows = pd.read_csv(root / "returns_monthly.csv")
    rows["month"] = pd.PeriodIndex(rows.month, freq="M")
    wide = rows[rows.strategy.isin(["baseline", "research"])].pivot(index="month", columns="strategy", values="return_net")
    diff = wide.research - wide.baseline
    stats = []
    for period, selection in [("full", diff), ("front_2018_2020", diff[diff.index.year <= 2020]),
                              ("historical_holdout_2021_2025", diff[diff.index.year >= 2021])]:
        fit = OLS(selection.to_numpy(), np.ones((len(selection), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
        mean, se = float(fit.params[0]), float(fit.bse[0]); t = mean / se
        stats.append({"period": period, "months": len(selection), "mean_monthly_research_minus_baseline": mean,
                      "hac3_standard_error": se, "hac3_t_normal_approximation": t,
                      "normal_approximation_two_sided_p": float(2 * norm.sf(abs(t))),
                      "mean_ci95_low": mean - 1.95996398454 * se, "mean_ci95_high": mean + 1.95996398454 * se,
                      "qualification": "Paired calendar-month net returns; normal HAC(3) approximation; not a causal estimate or a prospective test."})
    pd.DataFrame(stats).to_csv(root / "paired_model_comparison.csv", index=False, encoding="utf-8-sig", float_format="%.12g")

    methods = ["baseline", "research", "benchmark"]
    if "research_iv" in set(daily.strategy):
        compare_allocations(root, daily, metrics)
        allocation_liquidity(root)
        methods.append("research_iv")
    risk = []
    for strategy in methods:
        if strategy == "benchmark":
            dates = benchmark.index; nav = benchmark.nav.to_numpy(); r = benchmark["return"].to_numpy()
        else:
            d = daily[daily.strategy == strategy].sort_values("date")
            dates = pd.DatetimeIndex(d.date); nav = d.nav_net.to_numpy(); r = d.return_net.to_numpy()
        b = benchmark.reindex(dates)["return"].to_numpy()
        fit = OLS(r, np.column_stack([np.ones(len(b)), b])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        augmented = np.r_[1., nav]
        dd = augmented / np.maximum.accumulate(augmented) - 1
        trough = int(dd.argmin()); peak = int(augmented[:trough+1].argmax())
        recovered = np.flatnonzero(augmented[trough+1:] >= augmented[peak])
        recovery = (trough + 1 + int(recovered[0])) if len(recovered) else None
        def date_label(i):
            return "initial_capital" if i == 0 else str(dates[i-1].date())
        risk.append({"strategy": strategy, "market_beta": float(fit.params[1]),
                     "market_return_correlation": float(np.corrcoef(r, b)[0, 1]),
                     "daily_market_regression_intercept": float(fit.params[0]),
                     "intercept_hac5_t": float(fit.tvalues[0]),
                     "maximum_drawdown": float(dd.min()), "drawdown_peak_date": date_label(peak),
                     "drawdown_trough_date": date_label(trough),
                     "recovery_date": date_label(recovery) if recovery is not None else "not_recovered_by_2025_12_31",
                     "trading_observations_peak_to_trough": trough - peak,
                     "qualification": "Market-only descriptive regression, not full factor alpha; CSI300 is a price index."})
    pd.DataFrame(risk).to_csv(root / "risk_episodes_and_beta.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    result = {"all_checks_passed": True, "independent_check_count": len(checks), "checks": checks,
              "paired_comparisons": stats, "risk_episodes": risk,
              "limits": ["Reconciles exported results; does not certify historical data vintages or actual exchange fills.",
                         "HAC intervals describe this fixed historical comparison; model family and signal choices were not preregistered before the historical data existed."]}
    (root / "independent_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"checked_strategies": len(checks), "paired_comparison": stats[0], "risk_episodes": risk}, ensure_ascii=False))


if __name__ == "__main__":
    main()
