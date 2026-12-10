"""样本外推、因子增量、配对不确定性与交易流水核验。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import FEATURES, centered_rank, market_breadth

CONTROL = "research_iv_capacity"
CANDIDATE = "peer_breadth"


def score_audit(bundle, signals, forecasts, cfg, masks, labels):
    """固定同一截面和标签，检验市值组内评分及其新增解释力。"""
    records, regressions = [], {}
    executed = [s for s in signals if s.execute_index is not None]
    for k, s in enumerate(executed):
        ids = np.flatnonzero(s.eligible)
        if len(ids) < 20:
            continue
        partial = k + 1 == len(executed)
        stop = len(bundle.dates) - 1 if partial else executed[k+1].execute_index
        y = labels(bundle, s, stop, cfg, masks[s.execute_index])[0][ids]
        rank_y = centered_rank(y)
        ranks = forecasts[s.index].scores
        base = np.column_stack((np.ones(len(y)), s.z[ids]))
        x = np.column_stack((base, ranks["peer5"][ids]))
        coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        reduced = np.linalg.lstsq(base, y, rcond=None)[0]
        total = np.square(y-y.mean()).sum()
        err_base = np.square(y-base @ reduced).sum()
        err_full = np.square(y-x @ coef).sum()
        breadth, scale = market_breadth(bundle, s)
        extra = np.zeros(len(bundle.codes))
        extra[ids] = ranks["peer5"][ids]
        regressions[s.date] = (coef, pd.Series(extra, index=bundle.codes))
        row = {"signal_date": s.date, "execution_date": bundle.dates[s.execute_index],
               "return_end": bundle.dates[stop], "partial": partial, "n": len(ids),
               "breadth": breadth, "target_equity": scale, "rank": rank,
               "four_factor_r2": 1-err_base/total if total else np.nan,
               "augmented_r2": 1-err_full/total if total else np.nan,
               "incremental_r2": (err_base-err_full)/total if total else np.nan,
               "score_coefficient": coef[-1]}
        for model in ("fixed", "central", "anchor_central", "peer1", "peer5"):
            score = ranks[model][ids]
            row[model + "_rank_ic"] = np.mean(centered_rank(score) * rank_y)
            ordered = np.array_split(np.argsort(score, kind="stable"), 5)
            row[model + "_top_minus_bottom"] = y[ordered[-1]].mean()-y[ordered[0]].mean()
        records.append(row)
    return pd.DataFrame(records), regressions


def score_attribution(run, four_factor, regressions, factors):
    """仅对可建模仓位计入截距；冻结仓位与现金差异单列到残差。"""
    attr = four_factor.set_index("signal_date")
    rows = []
    for day, h in run["holdings"].groupby("signal_date"):
        if day not in regressions:
            continue
        coeff, extra = regressions[day]
        valid = h.loc[h.signal_eligible]
        w = valid.weight.to_numpy()
        z = np.column_stack((np.ones(len(w)), valid[factors].to_numpy(), extra.loc[valid.code].to_numpy()))
        contributions = (w @ z) * coeff
        gross = attr.loc[day, "gross_return"]
        rows.append({"signal_date": day, "gross_return": gross, "modeled_weight": w.sum(),
                     "unmodeled_weight": h.weight.sum()-w.sum(),
                     **dict(zip(["intercept", *factors, "peer_score"], contributions)),
                     "residual": gross-contributions.sum(),
                     "partial": attr.loc[day, "partial_final_period"]})
    return pd.DataFrame(rows)


def paired_evidence(daily: pd.DataFrame, annual: int, root: Path) -> None:
    """连续交易日成对抽样，不把重叠窗口当独立试验。"""
    # 同一资本、同一费率、同一退市假设的所有受限候选共同参与校正。
    # 压力测试只改变执行假设，不作为可选择的交易规则。
    family = [CONTROL, CANDIDATE, "seven_fixed", "seven_adaptive", "adaptive_risk",
              "adaptive_short", "adaptive_long", "anchor_raw", "anchor", "anchor_short",
              "anchor_long", "iv_breadth", "anchor_breadth", "peer_global", "peer",
              "peer_three", "peer_ten"]
    universe = daily[daily.strategy.isin(family)].pivot(
        index="date", columns="strategy", values="return_net").sort_index()[family]
    if not np.isfinite(universe.to_numpy()).all():
        raise ValueError("Incomplete strategy family")
    paired = universe[[CONTROL, CANDIDATE]]
    if paired.isna().any().any():
        raise ValueError("Unmatched return paths")
    r = paired.to_numpy()

    def sharpe(x):
        return np.sqrt(annual) * x.mean(axis=-2) / x.std(axis=-2, ddof=1)

    series = universe.to_numpy()
    point = sharpe(series)
    observed = point[1:] - point[0]
    n = len(r)
    rows = []
    for block in (21, 63):
        if n < block:
            continue
        rng = np.random.default_rng(20261210)
        differences, max_deviations = [], []
        for _ in range(40):
            starts = rng.integers(0, n, (50, (n + block-1)//block))
            idx = (starts[..., None] + np.arange(block)).reshape(50, -1)[:, :n] % n
            draws = sharpe(series[idx])
            delta = draws[:, 1:] - draws[:, :1]
            differences.extend(delta[:, 0])
            max_deviations.extend(np.abs(delta - observed).max(axis=1))
        low, high = np.quantile(differences, [.025, .975])
        # 对跨规则最大绝对误差取分位数，给出同时置信带，避免只报胜者。
        radius = np.quantile(max_deviations, .95)
        rows.append({"candidate": CANDIDATE, "control": CONTROL, "block_days": block,
                     "replicates": len(differences), "observations": n, "seed": 20261210,
                     "sharpe_delta": np.diff(sharpe(r))[0], "low_95": low, "high_95": high,
                     "family_size": len(family)-1, "simultaneous_low_95": observed[0]-radius,
                     "simultaneous_high_95": observed[0]+radius,
                     "scope": "Historical circular bootstrap for the listed family, excludes design iterations"})
    pd.DataFrame(rows).to_csv(root / "paired_risk_comparison.csv", index=False, float_format="%.12g")
    years = []
    for year in paired.index.year.unique():
        mask = paired.index.year == year
        original, candidate = (1+r[mask]).prod(axis=0)-1
        rest = r[~mask]
        years.append({"year": year, "control": original, "candidate": candidate,
                      "excess": candidate-original,
                      "cagr_delta_without_year": np.diff((1+rest).prod(axis=0)**(annual/len(rest)))[0]
                      if len(rest) else np.nan})
    pd.DataFrame(years).to_csv(root / "year_sensitivity.csv", index=False, float_format="%.12g")


def audit_execution(root: Path, daily: pd.DataFrame, params: dict) -> dict:
    """从导出的逐笔成交复算成交额、费用和时点，独立于交易引擎。"""
    calendar = pd.DatetimeIndex(daily.loc[daily.strategy == CONTROL, "date"]).sort_values()
    reb = pd.read_csv(root / "rebalances.csv", parse_dates=["signal_date", "execution_date"])
    limits = pd.read_csv(root / "execution_limits.csv")
    if limits.empty or limits.duplicated(["strategy", "execution_date"]).any():
        raise ValueError("Missing or duplicate execution audit rows")
    trades = pd.read_csv(root / "executed_trades.csv")
    if trades.duplicated(["strategy", "execution_date", "code"]).any():
        raise ValueError("Duplicate fills")
    if ((trades.buy_nav_units < 0) | (trades.sell_nav_units < 0)
            | ((trades.buy_nav_units > 1e-12) & (trades.sell_nav_units > 1e-12))).any():
        raise ValueError("Unexpected trading directions")
    learning = pd.read_csv(root / "factor_learning.csv", parse_dates=["signal_date", "last_label_end"])
    weights = learning[list(FEATURES)].to_numpy()
    np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-9)
    if ((weights < 0).any() or (learning.last_label_end > learning.signal_date).any()
            or (learning.last_label_end.isna() != learning.matured_months.eq(0)).any()):
        raise ValueError("Invalid learning weights or use of unfinished labels")
    positions = calendar.searchsorted(reb.signal_date, side="right")
    if (positions >= len(calendar)).any() or not (calendar[positions] == reb.execution_date).all():
        raise ValueError("Execution must be the trading day after the signal")
    if reb.duplicated(["strategy", "execution_date"]).any():
        raise ValueError("Duplicate rebalance")
    keys = ["strategy", "execution_date"]
    expected = reb[reb.strategy.isin(limits.strategy.unique())][keys].copy()
    expected["execution_date"] = expected.execution_date.dt.strftime("%Y-%m-%d")
    if set(map(tuple, expected.to_numpy())) != set(map(tuple, limits[keys].to_numpy())):
        raise ValueError("Missing execution audit rows")
    totals = trades.groupby(keys)[["buy_nav_units", "sell_nav_units"]].sum()
    realized = daily.assign(execution_date=daily.date.dt.strftime("%Y-%m-%d")).set_index(keys)
    np.testing.assert_allclose(totals.reindex(realized.index, fill_value=0).to_numpy(),
                               realized[totals.columns].to_numpy(), rtol=1e-9, atol=1e-10)
    scoped = trades.merge(limits[keys+["initial_capital_rmb"]], on=keys,
                          how="inner", validate="many_to_one")
    notionals = (scoped.buy_nav_units + scoped.sell_nav_units) * scoped.initial_capital_rmb
    rates = notionals / (1000 * scoped.adv_thousand_rmb)
    if (not np.isfinite(rates).all() or (rates < 0).any()
            or (rates > params["capacity_participation"] + 1e-9).any()):
        raise ValueError("Invalid participation in exported trades")
    fills = scoped.assign(amount=notionals).groupby(keys).amount.sum()
    np.testing.assert_allclose(fills.reindex(limits.set_index(keys).index, fill_value=0),
                               limits.filled_rmb, rtol=1e-9, atol=.01)
    np.testing.assert_allclose(limits.filled_rmb + limits.unfilled_rmb, limits.requested_rmb,
                               rtol=1e-9, atol=.01)
    metrics = pd.read_csv(root / "performance_metrics.csv")
    bps = metrics[(metrics.period == "full") & (metrics.return_type == "net")].set_index("strategy").cost_bps
    fee = (daily.buy_nav_units + daily.sell_nav_units) * daily.strategy.map(bps) / 10000
    np.testing.assert_allclose(fee, daily.transaction_cost_nav_units, atol=1e-11)
    parts = pd.read_csv(root / "peer_attribution.csv")
    np.testing.assert_allclose(parts[["intercept", "value_bp", "small_size", "momentum_12_1",
                                     "low_volatility", "peer_score", "residual"]].sum(axis=1),
                               parts.gross_return, rtol=0, atol=1e-10)
    targets = pd.read_csv(root / "allocation_targets.csv")
    peer = targets[targets.strategy == CANDIDATE]
    if ((peer.target_weight < 0).any()
            or (peer.target_weight > params["inverse_volatility_weight_cap"]+1e-10).any()):
        raise ValueError("Weight cap violated")
    grouped = peer.groupby("execution_date").target_weight.sum()
    schedule = limits[limits.strategy == CANDIDATE].set_index("execution_date")
    np.testing.assert_allclose(grouped.reindex(schedule.index).to_numpy(), schedule.target_equity, atol=1e-9)
    return {"timing_rows": len(reb), "learning_rows": len(learning),
            "constrained_fills": len(scoped), "max_participation": float(rates.max()),
            "constrained_rebalances": len(limits)}
