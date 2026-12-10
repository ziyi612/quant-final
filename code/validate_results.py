from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS

from robustness import (CANDIDATE, CONTROL, audit_execution, audit_impact, audit_replication,
                        audit_settlement, audit_transfer, paired_evidence)


def allocation_liquidity(root: Path, params: dict) -> None:
    targets = pd.read_csv(root / "allocation_targets.csv")
    trades = pd.read_csv(root / "executed_trades.csv")
    scenario_nav, participation = params["initial_capital_rmb"], params["capacity_participation"]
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


def compare_allocations(root: Path, daily: pd.DataFrame, metrics: pd.DataFrame, annual: int) -> None:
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
            sharpe = np.sqrt(annual) * sampled.mean(axis=0) / sampled.std(axis=0, ddof=1)
            deltas[i] = sharpe[1] - sharpe[0]
        low, high = np.quantile(deltas, [0.025, 0.975])
        point = np.sqrt(annual) * paired.mean(axis=0) / paired.std(axis=0, ddof=1)
        np.testing.assert_allclose(point, [original.sharpe_rf0, candidate.sharpe_rf0], atol=1e-9)
        summaries.append({
            "period": period, "dates": n, "equal_sharpe": point[0], "iv_sharpe": point[1],
            "sharpe_difference": point[1] - point[0], "paired_ci_low": low, "paired_ci_high": high,
            "block_days": block_days, "bootstrap_draws": repetitions, "seed": seed,
            "drawdown_difference": candidate.max_drawdown - original.max_drawdown,
        })
    pd.DataFrame(summaries).to_csv(root / "allocation_comparison.csv", index=False,
                                   float_format="%.12g", encoding="utf-8-sig")
    # 这段历史已经用于比较，只输出配对差异，不在检验区间自动挑选赢家。


def study_overview(root: Path, params: dict):
    """把两地、两种起点的同口径结果汇总。保留未通过时间外检验的情景。"""
    history = pd.read_csv(root/"settlement_comparison.csv")
    follow = pd.read_csv(root/"followup_comparison.csv")
    new = follow[follow.coverage.eq("as_observed") & follow["sample"].isin(("cash", "carry"))].copy()
    new["market"] = "sz"
    return overview_table(root, params, pd.concat([history, new], ignore_index=True))


def overview_table(root: Path, params: dict, full: pd.DataFrame):
    selected = full[full.execution.eq("next_open") & full.cost_bps.eq(params["one_way_cost_bps"])]
    rows = []
    measures = ["total_return", "total_return_after_product_fees", "annualized_return",
                "annualized_after_product_fees", "sharpe_rf0", "max_drawdown", "mean_turnover"]
    for (market, sample), frame in selected.groupby(["market", "sample"]):
        strategies = frame.set_index("strategy")
        if (set(strategies.index) != {CONTROL, "iv_breadth", "peer", CANDIDATE}
                or not strategies.index.is_unique or frame.benchmark_total_return.nunique() != 1
                or any(frame[k].nunique() != 1 for k in ("start", "end", "observations"))):
            raise ValueError("Unmatched overview sample")
        candidate, control = strategies.loc[CANDIDATE], strategies.loc[CONTROL]
        short = sample in ("carry", "cash")
        field = "total_return" if short else "annualized_return"
        benchmark = "benchmark_total_return" if short else "benchmark_annualized_return"
        row = {"market": market, "sample": sample, "start": candidate.start, "end": candidate.end,
               "observations": candidate.observations, "execution": candidate.execution,
               "one_way_cost_bps": candidate.cost_bps, "measure": field, "candidate": CANDIDATE,
               "control": CONTROL, "candidate_net": candidate[field], "control_net": control[field],
               "csi300_price": candidate[benchmark], "minus_control": candidate[field]-control[field],
               "minus_index": candidate[field]-candidate[benchmark]}
        for label, values in (("candidate", candidate), ("control", control)):
            row.update({label+"_"+k: values[k] for k in measures})
        if short and any(pd.notna(row["candidate_"+k]) for k in ("annualized_return", "sharpe_rf0")):
            raise ValueError("Unexpected annualized short-period metric")
        rows.append(row)
    if len(rows) != 8:
        raise ValueError("Expected two markets by four periods")
    results = pd.DataFrame(rows)
    results["sample"] = pd.Categorical(results["sample"], ["earlier", "course", "carry", "cash"], ordered=True)
    results.sort_values(["sample", "market"]).to_csv(root/"study_overview.csv", index=False,
                                                      encoding="utf-8-sig", float_format="%.12g")
    return {"rows": len(results), "execution": "next_open", "candidate": CANDIDATE, "control": CONTROL}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    root = args.results
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    if not summary.get("all_checks_passed"):
        raise ValueError("Research run incomplete. Start with python run.py")
    daily = pd.read_csv(root / "daily_portfolios.csv", parse_dates=["date"])
    metrics = pd.read_csv(root / "performance_metrics.csv")
    benchmark_path = root / "benchmark_csi300.csv"
    benchmark = pd.read_csv(benchmark_path, parse_dates=["date"]).set_index("date")
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    if (summary["parameters_sha256"] != manifest["parameters_sha256"]
            or summary["strategies"] != daily.strategy.nunique()
            or summary["trade_date_count"] * summary["strategies"] != len(daily)):
        raise ValueError("Incomplete strategy results or mixed runs")
    params = manifest["parameters"]
    annual = params["annual_trading_days"]
    execution = audit_execution(root, daily, params)
    rotation = (audit_replication(root, params, summary["forward_check"])
                if summary.get("replication_expected") else None)
    transfer = (audit_transfer(root, summary["transfer_input"], params) if summary.get("transfer_input") else None)
    settlement = (audit_settlement(root, summary["settlement_input"], params)
                  if summary.get("settlement_input") else None)
    impact = (audit_impact(root, params, manifest["source_sha256"]["settlement.py"])
              if settlement else None)
    followup = None
    if summary.get("followup_input"):
        from followup import audit
        followup = audit(root, summary["followup_input"], params)
    overview = study_overview(root, params) if followup else None
    exits = None
    if summary.get("exit_input"):
        from liquidation import audit as audit_exits
        exits = audit_exits(root, summary["exit_input"], params)
    history = budget_check = quote_check = continuity = capacity = None
    if summary.get("history_input"):
        from market_data import quote_audit
        quote_check = quote_audit(root, args.data_dir, params)
        from history import audit as audit_history
        history = audit_history(root, summary["history_input"], params, args.data_dir / "history.npz")
        from risk import audit as audit_budget
        budget_check = audit_budget(root, params, manifest["source_sha256"]["risk.py"])
        from continuity import audit as audit_continuity
        from capacity import audit as audit_capacity
        continuity = audit_continuity(root, params, manifest["source_sha256"]["continuity.py"])
        capacity = audit_capacity(root, params, manifest["source_sha256"]["capacity.py"])
    attribution = None
    if settlement:
        from attribution import audit as audit_attribution
        attribution = audit_attribution(root, followup)
    paired_evidence(daily, annual, root)
    checks = []
    for strategy, d in daily.groupby("strategy", sort=False):
        d = d.sort_values("date")
        nav = d.nav_net.to_numpy()
        if d.date.duplicated().any() or not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError(f"Invalid portfolio series for {strategy}")
        if not pd.DatetimeIndex(d.date).equals(benchmark.index):
            raise ValueError(f"Benchmark alignment failed for {strategy}")
        initial = np.r_[1., nav[:-1]]
        r = nav / initial - 1
        err = float(np.max(np.abs(r - d.return_net)))
        np.testing.assert_allclose(r, d.return_net, rtol=0, atol=1e-9)
        capital_error = float(np.max(np.abs(d.return_gross - d.return_net - d.transaction_cost_fraction_previous_nav)))
        if not capital_error < 1e-10:
            raise ArithmeticError(f"Cost reconciliation failed for {strategy}")
        full = metrics[(metrics.strategy == strategy) & (metrics.period == "full") & (metrics.return_type == "net")].iloc[0]
        cagr = np.expm1(np.log(nav[-1]) * annual / len(nav))
        vol = np.std(r, ddof=1) * np.sqrt(annual)
        peak = np.maximum.accumulate(np.r_[1., nav])[1:]
        dd = nav / peak - 1
        np.testing.assert_allclose([cagr, vol, dd.min()],
                                   [full.annualized_return, full.annualized_volatility, full.max_drawdown],
                                   atol=1e-9, rtol=0)
        checks.append({"strategy": strategy, "net_return_reconciliation_max_error": err,
                       "daily_cost_identity_max_error": capital_error,
                       "cagr_independent_error": float(abs(cagr - full.annualized_return)), "passed": True})

    rows = pd.read_csv(root / "returns_monthly.csv")
    rows["month"] = pd.PeriodIndex(rows.month, freq="M")
    wide = rows[rows.strategy.isin(["baseline", "research"])].pivot(index="month", columns="strategy", values="return_net")
    diff = wide.research - wide.baseline
    stats = []
    for row in metrics[(metrics.strategy == "research") & (metrics.return_type == "net")].itertuples():
        period = row.period
        selection = diff.loc[pd.Period(row.start, "M"):pd.Period(row.end, "M")]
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
        compare_allocations(root, daily, metrics, annual)
        allocation_liquidity(root, params)
        methods.extend(["research_iv", CONTROL, "seven_fixed", "seven_adaptive",
                        "adaptive_risk", "anchor", "peer_global", "peer", CANDIDATE])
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
                     "recovery_date": date_label(recovery) if recovery is not None else "not_recovered_by_sample_end",
                     "trading_observations_peak_to_trough": trough - peak,
                     "qualification": "Market-only descriptive regression, not full factor alpha; CSI300 is a price index."})
    pd.DataFrame(risk).to_csv(root / "risk_episodes_and_beta.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    result = {"all_checks_passed": True, "execution": execution, "rotation": rotation,
              "transfer": transfer, "settlement": settlement, "followup": followup, "overview": overview, "impact": impact,
              "continuity": continuity, "capacity": capacity,
              "suspensions": quote_check, "risk_budget": budget_check, "history": history, "exits": exits, "attribution": attribution, "independent_check_count": len(checks), "checks": checks,
              "paired_comparisons": stats, "risk_episodes": risk,
              "limits": ["Reconciles exported results; does not certify historical data vintages or actual exchange fills.",
                         "HAC intervals describe this fixed historical comparison; model family and signal choices were not preregistered before the historical data existed."]}
    (root / "independent_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Validated {len(checks)} strategies, {execution['timing_rows']} rebalance dates "
          f"and {execution['constrained_fills']} participation-limited executions.")
    display = metrics[(metrics.period == "full") & (metrics.return_type == "net")]
    print(display[display.strategy.isin(["baseline", "research", CONTROL, "peer", CANDIDATE])][
        ["strategy", "annualized_return", "annualized_volatility", "sharpe_rf0", "max_drawdown"]
    ].round(4).to_string(index=False))

    if rotation:
        runs = pd.read_csv(root / "execution_comparison.csv")
        chosen = runs[runs.strategy.isin([CONTROL, CANDIDATE]) & runs.execution.eq("staged")
                      & runs.cost_bps.eq(params["one_way_cost_bps"])]
        print(f"Validated {rotation['scenarios']} additional execution scenarios.")
        print("Staged, after trading fees. Carry and cash are partial-year total returns.")
        print(chosen[["sample", "strategy", "total_return", "annualized_return", "max_drawdown",
                      "benchmark_total_return"]].round(4).to_string(index=False, na_rep="--"))
    if transfer:
        report = pd.read_csv(root / "transfer_comparison.csv")
        rows = report[report.strategy.isin([CONTROL, CANDIDATE]) & report.cost_bps.eq(15)
                      & report.terminal.eq("zero")]
        print(f"Validated {transfer['scenarios']} Shenzhen scenarios with the same trading calendar.")
        print(rows[["sample", "strategy", "annualized_return", "sharpe_rf0", "max_drawdown"]]
              .round(4).to_string(index=False))
        print("Results are historical. Transfer tests share market cycles. See transfer_uncertainty.csv.")
    if settlement:
        table = pd.read_csv(root/"settlement_comparison.csv")
        selected = table[table.execution.eq("next_open") & table.cost_bps.eq(15)
                         & table.strategy.isin([CONTROL, CANDIDATE])]
        print(f"Validated {settlement['scenarios']} two-session scenarios. Second purchase at next open:")
        print(selected[["market", "sample", "strategy", "total_return", "annualized_return",
                        "annualized_after_product_fees", "max_drawdown", "benchmark_total_return"]]
              .round(4).to_string(index=False, na_rep="--"))

    if impact:
        print(f"Validated {impact['scenarios']} size and impact scenarios. "
              "Impact coefficients are hypothetical. See impact_comparison.csv.")
    if followup:
        later = pd.read_csv(root/"followup_comparison.csv")
        chosen = later[later.coverage.eq("as_observed") & later.cost_bps.eq(15)
                       & later.execution.eq("next_open") & later["sample"].isin(["cash", "carry"])
                       & later.strategy.isin([CONTROL, CANDIDATE])]
        print(f"Shenzhen follow-up through {followup['last_date']}, {followup['sessions']} sessions.")
        print(chosen[["sample", "strategy", "total_return", "benchmark_total_return", "max_drawdown"]]
              .round(4).to_string(index=False))
        print("See study_overview.csv for matched net returns in both markets.")
    if history:
        print(f"Checked {history['paths']} historical paths, {history['rebalances']} rebalances. "
              "See history_comparison.csv for pre-2015 data and the warm-up overlap.")
    if continuity and capacity:
        print(f"Checked {continuity['segments']} starting states and {capacity['paths']} capacity paths. "
              "See continuity_effects.csv, capacity_comparison.csv and capacity_paired.csv.")
    if budget_check:
        print(f"Reconciled {budget_check['paths']} risk paths, including {budget_check['reference_paths']} "
              "original paths. Compare risk_comparison.csv and risk_matched.csv.")
    if exits:
        sensitivity = pd.read_csv(root/"exit_comparison.csv")
        rows = sensitivity[sensitivity.strategy.eq(CANDIDATE) & sensitivity["sample"].eq("carry")]
        print("Exit sensitivity on carried positions. These are post-hoc scenarios. See exit_comparison.csv.")
        print(rows[["market", "policy", "total_return", "largest_prior_weight", "max_drawdown"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
