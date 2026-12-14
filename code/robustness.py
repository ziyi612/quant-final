"""样本外推、因子增量、配对不确定性与交易流水核验。"""
from __future__ import annotations

from pathlib import Path

from trading_cost import BPS, RATE, COSTS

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
    if params["one_way_cost_bps"] != BPS or not metrics.cost_bps.eq(BPS).all():
        raise ValueError("Unexpected fees in portfolio results")
    fee = (daily.buy_nav_units + daily.sell_nav_units) * RATE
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


def audit_replication(root: Path, params: dict, reference: dict) -> dict:
    """从导出表独立核验延续持仓、调仓日、成本和委托资金覆盖。"""
    import json

    meta = json.loads((root / "replication.json").read_text(encoding="utf-8"))
    if meta["input"]["sha256"] != reference["sha256"]:
        raise ValueError("Fixed and rotating baskets have different data")
    keys = ["sample", "strategy", "execution", "cost_bps"]
    summary = pd.read_csv(root / "execution_comparison.csv", parse_dates=["start", "end"])
    daily = pd.read_csv(root / "execution_daily.csv", parse_dates=["date"])
    logs = pd.read_csv(root / "execution_rebalances.csv", parse_dates=["signal_date", "date"])
    fees = params["one_way_cost_bps"]
    rolls = {k: v for k, v in logs.groupby(keys)}
    paths = {k: v for k, v in daily.groupby(keys)}
    expected = set()
    for name in meta["models"]:
        expected.add(("earlier", name, "staged", fees))
        for sample in ("course", "carry", "cash"):
            expected.add((sample, name, "staged", fees))
            if name in (CANDIDATE, CONTROL, "sliding", "deletion"):
                for mode in ("close_target", "signal_units"):
                    expected.add((sample, name, mode, fees))
    if (summary.duplicated(keys).any() or len(summary) != meta["experiments"]
            or set(summary.set_index(keys).index) != expected or set(paths) != expected or set(rolls) != expected
            or daily.duplicated(keys+["date"]).any() or logs.duplicated(keys+["date"]).any()):
        raise ValueError("Unexpected or missing replication path")
    if ((logs.max_participation > params["capacity_participation"]+1e-10).any()
            or (logs.reserved_at_open > logs.available_at_open+1e-10).any()
            or (logs[["bought", "sold", "available_at_open", "reserved_at_open"]] < -1e-11).any().any()
            or (daily.cash < -1e-10).any() or (daily.nav <= 0).any()
            or (daily.cash > daily.nav+1e-10).any()):
        raise ArithmeticError("Infeasible cash or participation in exported replication")
    staged = logs.execution.eq("staged")
    if (logs.loc[staged, "bought"] * (1+logs.loc[staged, "cost_bps"]/10000)
            > logs.loc[staged, "reserved_at_open"]+1e-10).any():
        raise ArithmeticError("Insufficient cash reserved at the open")
    errors = []
    for k, row in summary.set_index(keys).iterrows():
        sample, name, mode, cost = k
        d, t = paths[k], rolls[k]
        calendar = pd.DatetimeIndex(d.date)
        first = calendar[~calendar.to_period("M").duplicated()]
        if (not calendar.is_monotonic_increasing or len(d) != row.observations or len(t) != row.rebalances
                or calendar[0] != row.start or calendar[-1] != row.end
                or not first.equals(pd.DatetimeIndex(t.date)) or (t.signal_date >= t.date).any()
                or not (t.signal_date.dt.to_period("M")+1 == t.date.dt.to_period("M")).all()
                or not calendar[calendar.get_indexer(first[1:])-1].equals(pd.DatetimeIndex(t.signal_date.iloc[1:]))):
            raise ValueError("Invalid rotation calendar")
        if sample in ("cash", "carry"):
            if (len(first) != 6 or len(calendar) != reference["observations"]
                    or t.signal_date.iloc[0] != pd.Timestamp(meta["first_signal"])
                    or calendar[-1] != pd.Timestamp(meta["last_mark"])
                    or pd.notna(row.annualized_return)):
                raise ValueError("Incorrect horizon or reporting of partial year")
        nav = d.nav.to_numpy()
        initial = paths[("course", name, mode, cost)].nav.iloc[-1] if sample == "carry" else 1.
        prior = np.r_[initial, nav[:-1]]
        np.testing.assert_allclose(d.prior, prior, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d.return_net, nav/prior-1, atol=1e-10, rtol=0)
        paid = (t.bought + t.sold) * cost/10000
        expected_cost = pd.Series(paid.to_numpy(), index=t.date).reindex(calendar, fill_value=0.)
        np.testing.assert_allclose(d.trading_cost, expected_cost, atol=1e-10, rtol=0)
        delta_cash = (t.sold-t.bought-paid).to_numpy()
        cash0 = paths[("course", name, mode, cost)].cash.iloc[-1] if sample == "carry" else 1.
        cash = cash0 + pd.Series(delta_cash, index=t.date).reindex(calendar, fill_value=0.).cumsum()
        np.testing.assert_allclose(d.cash, cash, atol=1e-9, rtol=0)
        error = float(abs(d.close_before_trades+d.open_sale_adjustment-d.trading_cost-d.nav).max())
        if not error < 1e-9:
            raise ArithmeticError("Unreconciled opening sale")
        errors.append(error)
        dd = (nav/np.maximum.accumulate(np.r_[initial, nav])[1:]-1).min()
        np.testing.assert_allclose([row.total_return, row.max_drawdown, row.starting_nav, row.ending_nav],
                                   [nav[-1]/initial-1, dd, initial, nav[-1]], atol=1e-9, rtol=0)
    evidence = daily.loc[(daily["sample"] == "course") & daily.execution.eq("staged") & daily.cost_bps.eq(fees)]
    staged_evidence(evidence, root, params["annual_trading_days"])
    return {"scenarios": len(summary), "daily_rows": len(daily), "rebalances": len(logs),
            "max_abs_nav_error": max(errors), "passed": True}


def staged_evidence(daily: pd.DataFrame, root: Path, annual: int) -> None:
    """以相同的交易规则和成本，在所有备选方案之间同时评估夏普差。"""
    wide = daily.pivot(index="date", columns="strategy", values="return_net").sort_index()
    alternatives = [name for name in wide if name != CONTROL]
    returns = wide[[CONTROL, *alternatives]].to_numpy()
    if not np.isfinite(returns).all():
        raise ValueError("Unaligned daily paths")

    def differences(matrix):
        sharpe = matrix.mean(axis=-2)/matrix.std(axis=-2, ddof=1)*np.sqrt(annual)
        return sharpe[..., 1:] - sharpe[..., :1]

    n = len(returns)
    observed = differences(returns)
    results = []
    for block in (21, 63):
        rng = np.random.default_rng(20261210)
        draws = []
        for _ in range(40):
            start = rng.integers(0, n, (50, (n+block-1)//block))
            idx = (start[..., None] + np.arange(block)).reshape(50, -1)[:, :n] % n
            draws.append(differences(returns[idx]))
        sims = np.concatenate(draws)
        radius = np.quantile(np.abs(sims-observed).max(axis=1), .95)
        for j, name in enumerate(alternatives):
            low, high = np.quantile(sims[:, j], [.025, .975])
            results.append({"strategy": name, "control": CONTROL, "block_days": block,
                            "replicates": len(sims), "family_size": len(alternatives),
                            "sharpe_delta": observed[j], "low_95": low, "high_95": high,
                            "simultaneous_low_95": observed[j]-radius, "simultaneous_high_95": observed[j]+radius})
    pd.DataFrame(results).to_csv(root / "staged_uncertainty.csv", index=False, float_format="%.12g")


def audit_transfer(root: Path, expected_input: dict, params: dict) -> dict:
    """用日流水重新算深市检验的现金、费用与风险指标，和沪市使用同一交易日历。"""
    import json

    meta = json.loads((root / "transfer.json").read_text(encoding="utf-8"))
    if meta["source"] != expected_input:
        raise ValueError("Transfer panel changed during the run")
    summary = pd.read_csv(root / "transfer_comparison.csv", parse_dates=["start", "end"])
    daily = pd.read_csv(root / "transfer_daily.csv", parse_dates=["date"])
    logs = pd.read_csv(root / "transfer_rebalances.csv", parse_dates=["date", "signal_date"])
    reference = pd.read_csv(root / "execution_daily.csv", parse_dates=["date"])
    reference = reference[reference.execution.eq("staged") & reference.cost_bps.eq(BPS)]
    keys = ["sample", "strategy", "cost_bps", "terminal"]
    names = set(reference.strategy)
    conditions = {(BPS, "zero"), (BPS, "last_mark_cash")}
    required = {(s, name, *cost) for name in names for s in ("earlier", "course") for cost in conditions}
    groups = {k: v for k, v in daily.groupby(keys)}
    trades = {k: v for k, v in logs.groupby(keys)}
    if (len(summary) != meta["scenarios"] or summary.duplicated(keys).any()
            or set(summary.set_index(keys).index) != required or set(groups) != required or set(trades) != required):
        raise ValueError("Missing or duplicate transfer scenario")
    if ((logs.max_participation > params["capacity_participation"]+1e-10).any()
            or (logs.reserved_at_open > logs.available_at_open+1e-10).any()
            or (logs.bought*(1+logs.cost_bps/10000) > logs.reserved_at_open+1e-10).any()
            or (daily.nav <= 0).any() or (daily.cash < -1e-10).any() or (daily.cash > daily.nav+1e-10).any()):
        raise ValueError("Infeasible transfer execution")
    errors = []
    for k, row in summary.set_index(keys).iterrows():
        sample, name, cost, terminal = k
        d, t = groups[k], trades[k]
        calendar = pd.DatetimeIndex(d.date)
        reference_dates = reference.loc[reference["sample"].eq(sample) & reference.strategy.eq(name), "date"]
        expected = calendar[~calendar.to_period("M").duplicated()]
        if (not calendar.equals(pd.DatetimeIndex(reference_dates)) or len(d) != row.observations
                or not expected.equals(pd.DatetimeIndex(t.date)) or len(t) != row.rebalances
                or not calendar[calendar.get_indexer(expected[1:])-1].equals(pd.DatetimeIndex(t.signal_date.iloc[1:]))
                or (t.signal_date >= t.date).any() or calendar[0] != row.start or calendar[-1] != row.end):
            raise ValueError("Transfer dates differ from the expected calendar")
        reset = d.ended_value.to_numpy() if terminal == "last_mark_cash" else np.zeros(len(d))
        np.testing.assert_allclose(d.recovery, reset, rtol=0, atol=1e-11)
        fees = (t.bought+t.sold)*cost/10000
        fee_daily = pd.Series(fees.to_numpy(), index=t.date).reindex(calendar, fill_value=0.)
        flows = pd.Series((t.sold-t.bought-fees).to_numpy(), index=t.date).reindex(calendar, fill_value=0.)
        np.testing.assert_allclose(d.trading_cost, fee_daily, rtol=0, atol=1e-10)
        np.testing.assert_allclose(d.cash, 1+np.cumsum(flows.to_numpy()+reset), rtol=0, atol=1e-9)
        np.testing.assert_allclose(d.nav, d.close_before_trades+d.open_sale_adjustment-fee_daily.to_numpy(),
                                   rtol=0, atol=1e-9)
        nav = d.nav.to_numpy()
        ret = nav/np.r_[1., nav[:-1]]-1
        errors.append(float(np.max(np.abs(ret-d.return_net))))
        annual = params["annual_trading_days"]
        dd = nav/np.maximum.accumulate(np.r_[1., nav])[1:]-1
        np.testing.assert_allclose([row.total_return, row.annualized_return, row.max_drawdown, row.sharpe_rf0],
                                   [nav[-1]-1, nav[-1]**(annual/len(nav))-1, dd.min(),
                                    np.sqrt(annual)*ret.mean()/ret.std(ddof=1)], rtol=0, atol=1e-9)
    if max(errors) > 1e-9:
        raise ArithmeticError("Transfer daily returns differ from NAV")
    points = daily[daily.cost_bps.eq(BPS) & daily.terminal.eq("zero")]
    transfer_evidence(root, reference, points, params["annual_trading_days"])
    return {"scenarios": len(summary), "daily_rows": len(daily), "rebalances": len(logs),
            "max_return_error": max(errors), "passed": True}


def window_checks(returns: pd.DataFrame, annual: int, months: int = 36):
    """滚动窗口衡量跨期一致性。重叠窗口并不独立，删年统计保持原持仓路径不变。"""
    if (months < 1 or not returns.index.is_monotonic_increasing or returns.index.has_duplicates
            or not np.isfinite(returns.to_numpy()).all() or (returns <= -1).any().any()):
        raise ValueError("Bad dated returns for rolling comparison")
    paired = returns[[CANDIDATE, CONTROL]]
    calendar = paired.index.to_period("M")
    periods = calendar.unique()
    if len(periods) < months or not periods.equals(pd.period_range(periods[0], periods[-1], freq="M")):
        raise ValueError("Need consecutive months for a rolling comparison")
    logs = np.log1p(paired)

    def difference(mask):
        selected = logs.loc[mask]
        gains = np.expm1(selected.sum().to_numpy()*annual/len(selected))
        return {"sessions": len(selected), "candidate_annualized": gains[0],
                "control_annualized": gains[1], "difference": gains[0]-gains[1]}

    rolling, omitted = [], []
    for i in range(months-1, len(periods)):
        first, last = periods[i-months+1], periods[i]
        mask = (calendar >= first) & (calendar <= last)
        rolling.append({"first_month": str(first), "last_month": str(last), "months": months,
                        **difference(mask)})
    for year in paired.index.year.unique():
        mask = paired.index.year != year
        if mask.any():
            omitted.append({"omitted_year": year, **difference(mask)})
    return rolling, omitted


def transfer_evidence(root, shanghai, shenzhen, annual, prefix="transfer", samples=("earlier", "course")):
    """每次对两地同时抽取同一段交易日，保留市场共同波动，不重复计算样本数。"""
    rows, by_year, rolling, omitted = [], [], [], []
    for sample in samples:
        def paired(table):
            data = table[table["sample"].eq(sample) & table.strategy.isin((CONTROL, CANDIDATE))]
            return data.pivot(index="date", columns="strategy", values="return_net")[[CONTROL, CANDIDATE]]
        sh, sz = paired(shanghai), paired(shenzhen)
        if not sh.index.equals(sz.index):
            raise ValueError("Cannot resample markets on different dates")
        if sample == samples[-1]:
            for name, panel in (("sh", sh), ("sz", sz)):
                windows, years = window_checks(panel, annual)
                rolling.extend(dict(market=name, **entry) for entry in windows)
                omitted.extend(dict(market=name, **entry) for entry in years)
        paths = np.stack([sh.to_numpy(), sz.to_numpy()], axis=1)
        active = paths[:, :, 1]-paths[:, :, 0]
        corr = np.corrcoef(active.T)[0, 1]
        for year in sorted(set(sh.index.year)):
            win = sh.index.year == year
            excess = np.diff((1+paths[win]).prod(axis=0), axis=1).ravel()
            by_year.append({"sample": sample, "year": year, "observations": int(win.sum()),
                            "shanghai_difference": excess[0], "shenzhen_difference": excess[1]})

        def difference(series):
            ratio = np.sqrt(annual)*series.mean(axis=-3)/series.std(axis=-3, ddof=1)
            return ratio[..., 1]-ratio[..., 0]

        n = len(paths)
        observed = difference(paths)
        for block in (21, 63):
            rng = np.random.default_rng(20261210)
            replicates = []
            for _ in range(40):
                start = rng.integers(0, n, (50, (n+block-1)//block))
                idx = (start[..., None] + np.arange(block)).reshape(50, -1)[:, :n] % n
                replicates.append(difference(paths[idx]))
            distribution = np.concatenate(replicates)
            for label, values, point in (("shanghai", distribution[:, 0], observed[0]),
                                         ("shenzhen", distribution[:, 1], observed[1]),
                                         ("mean_of_market_differences", distribution.mean(axis=1), observed.mean())):
                low, high = np.quantile(values, [.025, .975])
                rows.append({"sample": sample, "market": label, "candidate": CANDIDATE,
                             "control": CONTROL, "observations": n, "replicates": len(values),
                             "block_days": block, "daily_active_correlation": corr,
                             "sharpe_difference": point, "low_95": low, "high_95": high})
    pd.DataFrame(rows).to_csv(root / f"{prefix}_uncertainty.csv", index=False, float_format="%.12g")
    pd.DataFrame(by_year).to_csv(root / f"{prefix}_years.csv", index=False, float_format="%.12g")
    pd.DataFrame(rolling).to_csv(root / f"{prefix}_rolling.csv", index=False, float_format="%.12g")
    pd.DataFrame(omitted).to_csv(root / f"{prefix}_omit_year.csv", index=False, float_format="%.12g")


def sleeve_statistics(nav, first, exposure, annual):
    """按每月首个交易日收盘的净值调整持有比例，月间让现金和持仓自然漂移。"""
    if (len(first) < 2 or first[0] != 0 or first[-1] >= len(nav)-1
            or (np.diff(first) <= 0).any() or len(first) != len(exposure)
            or (nav <= 0).any() or not np.isfinite(nav).all() or not np.isfinite(exposure).all()
            or (exposure < 0).any() or (exposure > 1+1e-10).any()):
        raise ValueError("Invalid sleeve schedule or weight")
    # 第一次调仓收盘为净值起点。每次新比例只影响此后收益，旧比例计至本次收盘。
    idx = np.arange(1, len(nav))
    block = np.searchsorted(first, idx, side="left")-1
    growth = nav[idx]/nav[first[block]]
    relative = 1 + exposure[block]*(growth-1)
    endings = relative[np.r_[first[1:], len(nav)-1]-1]
    wealth = relative*np.r_[1., np.cumprod(endings)[:-1]][block]
    daily = wealth/np.r_[1., wealth[:-1]]-1
    vol = daily.std(ddof=1)
    drawdown = wealth/np.maximum.accumulate(np.r_[1., wealth])[1:]-1
    return {"annualized_return": wealth[-1]**(annual/len(daily))-1,
            "sharpe_rf0": daily.mean()/vol*np.sqrt(annual) if vol > 0 else np.nan,
            "max_drawdown": drawdown.min()}


def timing_diagnostic(root, paths, logs, annual):
    """同一选股组合上诊断仓位时点。固定均值和循环移位包含事后信息，仅作对照。

    基础组合已经扣除其成交费。仓位层不另收成本，不模拟真实执行、容量和持股反馈，
    因此本表与逐单回测分开，移位名次也不是独立抽样的显著性检验。
    """
    rows = []
    for market in ("sh", "sz"):
        for sample in ("earlier", "course"):
            key = (market, sample, "peer", "next_open", BPS)
            daily = paths[key].reset_index(drop=True)
            orders = logs[market, sample, CANDIDATE, "next_open", BPS]
            first = pd.Index(daily.date).get_indexer(orders.date)
            targets = orders.target.to_numpy()
            prices = daily.nav.to_numpy()
            checks = [("whole_sleeve", None, np.ones_like(targets)),
                      ("mean_exposure_ex_post", None, np.full_like(targets, targets.mean())),
                      ("one_month_late", None, np.r_[1., targets[:-1]])]
            checks.extend(("observed" if delay == 0 else "circular_placebo", delay, np.roll(targets, delay))
                          for delay in range(len(targets)))
            for mode, shift, weights in checks:
                result = sleeve_statistics(prices, first, weights, annual)
                if mode == "whole_sleeve":
                    expected = (prices[-1]/prices[0])**(annual/(len(prices)-1))-1
                    np.testing.assert_allclose(result["annualized_return"], expected, atol=1e-12, rtol=0)
                rows.append({"market": market, "sample": sample, "method": mode,
                             "shift_months": shift, "first_close": daily.date.iloc[0],
                             "sessions_after_entry": len(prices)-1, "mean_target": weights.mean(), **result})
    pd.DataFrame(rows).to_csv(root/"timing_diagnostic.csv", index=False, float_format="%.12g")


def audit_settlement(root: Path, expected_input: dict, params: dict) -> dict:
    """只使用导出表复算每日现金，并对换股收益与广度仓位做四组合对照。"""
    import json
    from settlement import STYLES

    meta = json.loads((root/"settlement.json").read_text(encoding="utf-8"))
    if meta["input"] != expected_input:
        raise ValueError("Second-session input changed")
    summary = pd.read_csv(root/"settlement_comparison.csv", parse_dates=["start", "end"])
    daily = pd.read_csv(root/"settlement_daily.csv", parse_dates=["date"])
    trades = pd.read_csv(root/"settlement_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    single = pd.read_csv(root/"execution_daily.csv", parse_dates=["date"])
    single = single[single.strategy.eq(CONTROL) & single.execution.eq("staged") & single.cost_bps.eq(BPS)]
    keys = ["market", "sample", "strategy", "execution", "cost_bps"]
    paths = dict(iter(daily.groupby(keys)))
    logs = dict(iter(trades.groupby(keys)))
    expect = {(m, s, name, mode, fee) for m in ("sh", "sz")
              for s in (("earlier", "course", "cash", "carry") if m == "sh" else ("earlier", "course"))
              for name in STYLES for mode in ("next_open", "next_close") for fee in COSTS}
    if (len(summary) != meta["scenarios"] or set(paths) != expect or set(logs) != expect
            or summary.duplicated(keys).any() or set(summary.set_index(keys).index) != expect):
        raise ValueError("Incomplete settlement comparison")
    if (not np.isfinite(daily.select_dtypes("number").to_numpy()).all()
            or (daily[["cash_before", "reserved", "sold", "bought", "cash"]] < -1e-11).any().any()
            or (daily.reserved > daily.cash_before+1e-10).any()
            or (daily.bought*(1+daily.cost_bps/10000) > daily.reserved+1e-10).any()
            or (daily.nav <= 0).any() or (daily.cash > daily.nav+1e-10).any()
            or (trades.max_participation > params["capacity_participation"]+1e-10).any()):
        raise ArithmeticError("Invalid order reservation, cash or volume cap")
    annual = params["annual_trading_days"]
    rate = (params["management_fee_annual"]+params["custody_fee_annual"])/annual
    max_error = 0.
    for k, row in summary.set_index(keys).iterrows():
        market, sample, name, mode, cost = k
        d, t = paths[k], logs[k]
        dates = pd.DatetimeIndex(d.date)
        first = np.flatnonzero(~dates.to_period("M").duplicated())
        if (not dates.equals(pd.DatetimeIndex(single.loc[single["sample"].eq(sample), "date"]))
                or not dates[first].equals(pd.DatetimeIndex(t.date)) or dates[0] != row.start
                or not dates[first+1].equals(pd.DatetimeIndex(t.completion)) or dates[-1] != row.end
                or len(d) != row.observations or len(t) != row.rebalances
                or not dates[first[1:]-1].equals(pd.DatetimeIndex(t.signal_date.iloc[1:]))
                or (t.signal_date >= t.date).any()):
            raise ValueError("Settlement session mismatch")
        buys, sells = np.zeros(len(d)), np.zeros(len(d))
        buys[first], buys[first+1], sells[first] = t.first_buys, t.second_buys, t.first_sales
        np.testing.assert_allclose(d[["bought", "sold"]], np.column_stack([buys, sells]), rtol=0, atol=1e-10)
        base = paths[(market, "course", name, mode, cost)]
        nav0, cash0 = (base.nav.iloc[-1], base.cash.iloc[-1]) if sample == "carry" else (1., 1.)
        fees = (buys+sells)*cost/10000
        cash = cash0+np.cumsum(sells-buys-fees)
        np.testing.assert_allclose(d.trading_cost, fees, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d.cash_before, np.r_[cash0, cash[:-1]], atol=1e-9, rtol=0)
        np.testing.assert_allclose(d.cash, cash, atol=1e-9, rtol=0)
        max_error = max(max_error, float(np.max(abs(cash-d.cash))))
        allowed = np.zeros(len(d), dtype=bool)
        if mode == "next_open":
            allowed[first+1] = True
        np.testing.assert_allclose(d.intraday.to_numpy()[~allowed], 0., atol=1e-10)
        nav = d.nav.to_numpy()
        np.testing.assert_allclose(nav, d.close_before_trades+d.intraday-fees, atol=1e-9, rtol=0)
        ret = nav/np.r_[nav0, nav[:-1]]-1
        np.testing.assert_allclose(d.return_net, ret, atol=1e-10, rtol=0)
        dd = nav/np.maximum.accumulate(np.r_[nav0, nav])[1:]-1
        product = np.prod((1+ret)*(1-rate))
        np.testing.assert_allclose([row.total_return, row.max_drawdown, row.total_return_after_product_fees],
                                   [nav[-1]/nav0-1, dd.min(), product-1], atol=1e-9, rtol=0)
        if sample in ("carry", "cash"):
            if pd.notna(row.annualized_return) or pd.notna(row.annualized_after_product_fees):
                raise ValueError("Partial-year performance must not be annualized")
        else:
            np.testing.assert_allclose([row.annualized_return, row.annualized_after_product_fees, row.sharpe_rf0],
                                       [(nav[-1]/nav0)**(annual/len(ret))-1, product**(annual/len(ret))-1,
                                        np.sqrt(annual)*ret.mean()/ret.std(ddof=1)], atol=1e-9, rtol=0)
    timing_diagnostic(root, paths, logs, annual)
    decomposition = []
    for k, g in summary.groupby(["market", "sample", "execution", "cost_bps"]):
        market, sample, mode, fee = k
        statistic = "total_return" if sample in ("cash", "carry") else "annualized_return"
        base, risk, selection, both = g.set_index("strategy").loc[list(STYLES), statistic]
        score = ((selection-base)+(both-risk))/2
        exposure = ((risk-base)+(both-selection))/2
        if abs(score+exposure-(both-base)) > 1e-12:
            raise ArithmeticError("Decomposition failed")
        decomposition.append({"market": market, "sample": sample, "execution": mode, "cost_bps": fee,
                              "measure": statistic, "selection_effect": score, "breadth_effect": exposure,
                              "interaction_before_sharing": both-selection-risk+base, "total_difference": both-base})
    pd.DataFrame(decomposition).to_csv(root/"settlement_decomposition.csv", index=False, float_format="%.12g")
    same = daily[daily.execution.eq("next_open") & daily.cost_bps.eq(BPS)]
    transfer_evidence(root, same[same.market.eq("sh")], same[same.market.eq("sz")], annual, prefix="settlement")
    return {"scenarios": len(summary), "daily_rows": len(daily), "rebalances": len(trades),
            "max_cash_error": max_error, "passed": True}


def audit_impact(root: Path, params: dict, source_sha: str):
    """核对每个压力情景的资金、成交费用和市值，并以零冲击逐日匹配两日执行主表。"""
    import json

    meta = json.loads((root/"impact.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(root/"impact_comparison.csv")
    daily = pd.read_csv(root/"impact_daily.csv", parse_dates=["date"])
    reference = pd.read_csv(root/"settlement_daily.csv", parse_dates=["date"])
    reference = reference[reference["sample"].eq("course") & reference.execution.eq("next_open")
                          & reference.cost_bps.eq(params["one_way_cost_bps"])]
    keys = ["market", "strategy", "capital_rmb", "kappa"]
    paths = dict(iter(daily.groupby(keys)))
    expected = {(market, strategy, size, coefficient)
                for market in ("sh", "sz") for strategy in (CANDIDATE, CONTROL)
                for size in (50_000_000, 100_000_000, 300_000_000) for coefficient in (0., .5, 1.)}
    if (meta["source_sha256"] != source_sha or len(summary) != meta["scenarios"]
            or set(paths) != expected or set(summary.set_index(keys).index) != expected
            or summary.duplicated(keys).any() or daily.duplicated(keys+["date"]).any()
            or not np.isfinite(daily.select_dtypes("number").to_numpy()).all()
            or (daily[["cash_before", "reserved", "sold", "bought", "cash", "buy_impact", "sell_impact"]]
                < -1e-10).any().any() or (daily.nav <= 0).any() or (daily.reserved > daily.cash_before+1e-10).any()
            or (summary.max_participation > params["capacity_participation"]+1e-10).any()):
        raise ValueError("Incomplete or infeasible size-dependent cost scenarios")
    annual = params["annual_trading_days"]
    errors = []
    for key, row in summary.set_index(keys).iterrows():
        market, name, capital, coefficient = key
        d = paths[key]
        baseline = reference[reference.market.eq(market) & reference.strategy.eq(name)]
        if not pd.DatetimeIndex(d.date).equals(pd.DatetimeIndex(baseline.date)):
            raise ValueError("Cost scenario calendar differs from baseline")
        if coefficient == 0.:
            if d.buy_impact.abs().max() > 1e-12 or d.sell_impact.abs().max() > 1e-12:
                raise ArithmeticError("A zero coefficient produced impact")
            if capital == params["initial_capital_rmb"]:
                fields = ["bought", "sold", "trading_cost", "cash", "nav"]
                np.testing.assert_allclose(d[fields], baseline[fields], rtol=0, atol=1e-10)
                errors.append(float(np.max(np.abs(d.nav.to_numpy()-baseline.nav.to_numpy()))))
        rate = params["one_way_cost_bps"]/10000
        notional = d.bought+d.sold
        impact = d.buy_impact+d.sell_impact
        expected_cost = notional*rate+impact
        if (d.bought*(1+rate)+d.buy_impact > d.reserved+1e-10).any():
            raise ArithmeticError("Unfunded impact charge")
        np.testing.assert_allclose(expected_cost, d.trading_cost, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d.cash, 1+(d.sold-d.bought-expected_cost).cumsum(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(d.nav, d.close_before_trades+d.intraday-expected_cost, atol=1e-9, rtol=0)
        nav = d.nav.to_numpy()
        ret = nav/np.r_[1., nav[:-1]]-1
        dd = (nav/np.maximum.accumulate(np.r_[1., nav])[1:]-1).min()
        np.testing.assert_allclose([row.traded_rmb, row.impact_rmb, row.total_cost_rmb],
                                   [capital*notional.sum(), capital*impact.sum(), capital*expected_cost.sum()],
                                   rtol=1e-9, atol=.01)
        np.testing.assert_allclose([row.average_extra_bps, row.annualized_return, row.max_drawdown, row.sharpe_rf0],
                                   [impact.sum()/notional.sum()*10000, nav[-1]**(annual/len(nav))-1,
                                    dd, ret.mean()*np.sqrt(annual)/ret.std(ddof=1)], rtol=0, atol=1e-9)
    return {"scenarios": len(paths), "matched_reference_paths": len(errors),
            "max_zero_impact_nav_error": max(errors), "passed": True}
