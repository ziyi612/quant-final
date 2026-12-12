# Course reference: https://github.com/styluck/quant
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from adaptive import Forecast, market_breadth, peer_score, risk_budget, trade_limits, walk_forward
from forward import AS_OF, check_forward
from robustness import CANDIDATE, CONTROL, score_attribution, score_audit
from market_data import Bundle, describe, load_bundle, sha256, month_ends, auction_bands, price_limits

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FACTORS = ["value_bp", "small_size", "momentum_12_1", "low_volatility"]
DEFAULT_CONFIG = {
    "project_title": "沪市价值与低风险多因子策略：选股信号、持仓权重与交易成本",
    "role": "公募主动量化",
    "data_dir": "data",
    "benchmark_path": None,
    "benchmark_name": "CSI300_price_index",
    "warmup_start": "2015-01-01",
    "backtest_start": "2018-01-01",
    "backtest_end": "2025-12-31",
    "development_end": "2020-12-31",
    "holdout_start": "2021-01-01",
    "min_listing_calendar_days": 365,
    "history_window": 252,
    "momentum_short_skip": 21,
    "volatility_window": 63,
    "volatility_min_observations": 50,
    "adv_window": 20,
    "adv_min_observations": 20,
    "minimum_adv_thousand_rmb": 20000,
    "mad_multiplier": 3.0,
    "mad_consistency_factor": 1.4826,
    "zscore_ddof": 1,
    "main_holdings": 100,
    "inverse_volatility_weight_cap": 0.02,
    "buffer_multiple": 1.5,
    "one_way_cost_bps": 15,
    "cost_scenarios_bps": [5, 30, 50],
    "holdings_scenarios": [50, 150],
    "approximate_price_limit_filter": True,
    "mainboard_limit_proxy": 0.098,
    "star_limit_proxy": 0.198,
    "st_limit_proxy": 0.048,
    "capacity_participation": 0.05,
    "initial_capital_rmb": 100_000_000,
    "annual_risk_budget": 0.18,
    "capacity_execution_days": 3,
    "annual_trading_days": 252,
    "assumed_risk_free_rate": 0.0,
    "management_fee_annual": 0.008,
    "custody_fee_annual": 0.001,
    "main_terminal_assumption": "zero_on_recorded_outDate",
    "upper_terminal_sensitivity": "cash_at_last_observed_mark_on_recorded_outDate",
    "factor_directions": {"value_bp": 1, "small_size": 1, "momentum_12_1": 1, "low_volatility": 1},
    "baseline_factor_weights": {"value_bp": 0.5, "small_size": 0.5},
    "research_factor_weights": {"value_bp": 0.25, "small_size": 0.25, "momentum_12_1": 0.25, "low_volatility": 0.25}
}


def log(message: str) -> None:
    print(message, flush=True)


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


@dataclass
class Signal:
    index: int
    date: pd.Timestamp
    execute_index: int | None
    eligible: np.ndarray
    z: np.ndarray
    adv: np.ndarray
    raw: np.ndarray
    volatility: np.ndarray


def preprocess(raw: np.ndarray, eligible: np.ndarray, cfg: dict) -> np.ndarray:
    z = np.full_like(raw, np.nan, dtype=float)
    if not eligible.any():
        return z
    x = raw[eligible]
    if len(x) <= cfg["zscore_ddof"]:
        z[eligible] = 0.
        return z
    median = np.median(x, axis=0)
    mad = np.median(np.abs(x - median), axis=0)
    width = cfg["mad_multiplier"] * cfg["mad_consistency_factor"] * mad
    width = np.where(width > 0, width, np.inf)
    clipped = np.clip(x, median - width, median + width)
    std = clipped.std(axis=0, ddof=cfg["zscore_ddof"])
    z[eligible] = np.divide(clipped - clipped.mean(axis=0), std,
                            out=np.zeros_like(clipped), where=std > 1e-14)
    return z


def signal_from_raw(bundle: Bundle, i: int, raw: np.ndarray, adv: np.ndarray,
                    history_count: np.ndarray, cfg: dict) -> Signal:
    f, date = bundle.frames, bundle.dates[i]
    close, af = f["close"].iloc[i].to_numpy(), f["adj_factor"].iloc[i].to_numpy()
    pb, mv = f["pb"].iloc[i].to_numpy(), f["total_mv"].iloc[i].to_numpy()
    age = (date.to_datetime64().astype("datetime64[D]") - bundle.ipo).astype("timedelta64[D]").astype(float)
    ended = ~np.isnat(bundle.out) & (bundle.out <= np.datetime64(date.date()))
    eligible = (np.isfinite(raw).all(axis=1) & np.isfinite(close) & (close > 0)
                & np.isfinite(af) & (af > 0) & np.isfinite(pb) & (pb > 0)
                & np.isfinite(mv) & (mv > 0) & (f["is_st"].iloc[i].to_numpy() == 0)
                & (f["vol"].iloc[i].to_numpy() > 0) & np.isfinite(adv)
                & (adv >= cfg["minimum_adv_thousand_rmb"])
                & (history_count >= cfg["history_window"])
                & (age >= cfg["min_listing_calendar_days"]) & ~ended)
    directions = np.array([cfg["factor_directions"][factor] for factor in FACTORS], dtype=float)
    volatility = -raw[:, 3]
    raw = raw * directions
    z = preprocess(raw, eligible, cfg)
    return Signal(i, date, i + 1 if i + 1 < len(bundle.dates) else None,
                  eligible, z, adv, raw, volatility)


def build_signals(bundle: Bundle, cfg: dict, *, adv20: pd.DataFrame | None = None,
                  signal_indices: np.ndarray | None = None) -> list[Signal]:
    f, p = bundle.frames, bundle.adjusted
    ret = p.pct_change(fill_method=None)
    momentum = p.shift(cfg["momentum_short_skip"]) / p.shift(cfg["history_window"]) - 1
    risk = -ret.rolling(cfg["volatility_window"], min_periods=cfg["volatility_min_observations"]).std(ddof=1)
    if adv20 is None:
        adv = f["amount"].rolling(cfg["adv_window"], min_periods=cfg["adv_min_observations"]).mean()
    else:
        if (cfg["adv_window"] != 20 or cfg["adv_min_observations"] != 20
                or not adv20.index.equals(p.index) or not adv20.columns.equals(p.columns)):
            raise ValueError("Expected aligned, complete trailing 20-day average amounts")
        adv = adv20
    history = f["close"].rolling(cfg["history_window"], min_periods=1).count()
    idx = bundle.dates
    if signal_indices is None:
        signal_indices = month_ends(idx)
    elif (signal_indices.ndim != 1 or not np.issubdtype(signal_indices.dtype, np.signedinteger)
          or not len(signal_indices) or signal_indices[0] < 0 or signal_indices[-1] >= len(idx)-1
          or (np.diff(signal_indices) <= 0).any()):
        raise ValueError("Invalid signal dates")
    first_signal_month = (pd.Timestamp(cfg["backtest_start"]) - pd.offsets.MonthEnd(1)).to_period("M")
    result = []
    for i in signal_indices:
        if idx[i].to_period("M") < first_signal_month:
            continue
        pb, mv = f["pb"].iloc[i].to_numpy(), f["total_mv"].iloc[i].to_numpy()
        raw = np.column_stack([np.divide(1.0, pb, out=np.full_like(pb, np.nan), where=pb > 0),
                               -np.log(np.where(mv > 0, mv, np.nan)),
                               momentum.iloc[i].to_numpy(), risk.iloc[i].to_numpy()])
        result.append(signal_from_raw(bundle, int(i), raw, adv.iloc[i].to_numpy(),
                                      history.iloc[i].to_numpy(), cfg))
    return result


def independent_causal_signal(bundle: Bundle, i: int, cfg: dict) -> Signal:
    """用截至 i 的小窗口独立复算，不读取已生成的因子表。"""
    f = bundle.frames
    lo = i - max(cfg["history_window"], cfg["volatility_window"])
    price = f["close"].iloc[lo:i+1].to_numpy()
    adj = f["adj_factor"].iloc[lo:i+1].to_numpy()
    valid = (price > 0) & (adj > 0)
    if not cfg.get("legacy_limits"):
        valid &= f["vol"].iloc[lo:i+1].to_numpy() > 0
    marks = np.where(valid, price*adj, np.nan)
    # 窗口首日可能正值停牌。只回看这一列最近一次成交，不读取现成的复权价格序列。
    need = np.flatnonzero(~valid[0] & (bundle.ipo <= bundle.dates[lo].to_datetime64())
                          & ~(bundle.out <= bundle.dates[lo].to_datetime64()))
    if lo > 0 and len(need) and not cfg.get("legacy_limits"):
        raw, factors, traded = (f[key].iloc[:lo, need].to_numpy() for key in ("close", "adj_factor", "vol"))
        known = (raw > 0) & (factors > 0) & (traded > 0)
        cols = np.flatnonzero(known.any(axis=0))
        idx = lo-1-np.argmax(known[::-1, cols], axis=0)
        marks[0, need[cols]] = raw[idx, cols]*factors[idx, cols]
    ap = pd.DataFrame(marks).ffill().to_numpy()
    pb, mv = (f[k].iloc[i].to_numpy() for k in ("pb", "total_mv"))
    daily = np.divide(ap[1:], ap[:-1], out=np.full_like(ap[1:], np.nan), where=ap[:-1] > 0) - 1
    lastret = daily[-cfg["volatility_window"]:]
    enough = np.isfinite(lastret).sum(axis=0) >= cfg["volatility_min_observations"]
    risk = np.full(len(pb), np.nan)
    risk[enough] = -np.nanstd(lastret[:, enough], axis=0, ddof=1)
    momentum = ap[-1 - cfg["momentum_short_skip"]] / ap[-1 - cfg["history_window"]] - 1
    amounts = f["amount"].iloc[i+1-cfg["adv_window"]:i+1].to_numpy()
    count = np.isfinite(amounts).sum(axis=0)
    adv = np.divide(np.nansum(amounts, axis=0), count, out=np.full(len(pb), np.nan),
                    where=count >= cfg["adv_min_observations"])
    history = np.isfinite(price[-cfg["history_window"]:]).sum(axis=0)
    raw = np.column_stack([1 / pb, -np.log(mv), momentum, risk])
    return signal_from_raw(bundle, i, raw, adv, history, cfg)


def ranked_selection(score: np.ndarray, eligible: np.ndarray, held: np.ndarray,
                     n: int, buffer_multiple: float) -> np.ndarray:
    candidates = np.flatnonzero(eligible)
    order = candidates[np.argsort(-score[candidates], kind="stable")]
    ranks = np.full(len(score), np.inf)
    ranks[order] = np.arange(1, len(order) + 1)
    retained = order[held[order] & (ranks[order] <= math.ceil(n * buffer_multiple))]
    if len(retained) > n:
        retained = retained[:n]
    fill = order[~np.isin(order, retained)][:max(0, n - len(retained))]
    return np.r_[retained, fill].astype(int)


def inverse_volatility_weights(volatility: np.ndarray, cap: float) -> np.ndarray:
    if not 0 < cap <= 1:
        raise ValueError("Single-stock target cap must be in (0, 1]")
    valid = np.isfinite(volatility) & (volatility > 0)
    weights = np.zeros(len(volatility), dtype=float)
    available = np.flatnonzero(valid)
    if len(available) * cap <= 1:
        weights[available] = cap
        return weights
    remaining = 1.0
    while len(available):
        risk = volatility[available]
        inverse_risk = risk.min() / risk
        tentative = remaining * inverse_risk / inverse_risk.sum()
        hits_cap = tentative > cap
        if not hits_cap.any():
            weights[available] = tentative
            break
        weights[available[hits_cap]] = cap
        remaining -= cap * int(hits_cap.sum())
        available = available[~hits_cap]
    return weights


def allocation(signal: Signal, held: np.ndarray, spec: dict, cfg: dict,
               bundle: Bundle, forecasts: dict, *, nav=None) -> tuple:
    model = spec["model"]
    score = (forecasts[signal.index].scores[model] if model else
             np.nan_to_num(signal.z, nan=0) @ spec["weights"])
    dynamic = None
    if spec.get("capacity_blend", False):
        from pressure import retain
        score, dynamic = retain(signal, held, forecasts, spec, cfg, nav)
    select = spec.get("selector", ranked_selection)
    selected = select(score, signal.eligible, held, spec["holdings"], spec["buffer"])
    if spec["allocation"] == "inverse_volatility":
        weights = inverse_volatility_weights(signal.volatility[selected], cfg["inverse_volatility_weight_cap"])
    else:
        weights = np.full(len(selected), 1 / len(selected)) if len(selected) else np.empty(0)
    exposure, risk = 1.0, np.nan
    if spec["risk_budget"] == "breadth":
        _, exposure = market_breadth(bundle, signal)
        weights = weights * exposure
    elif spec["risk_budget"] in ("confirmed", "regime"):
        exposure = dynamic if dynamic is not None else float(spec["confirmed_exposure"][signal.index])
        floor = .25 if spec["risk_budget"] == "regime" else .5
        if not floor <= exposure <= 1.:
            raise ValueError("Invalid breadth position")
        if spec.get("square_breadth", False):
            if spec["risk_budget"] == "regime":
                raise ValueError("Regime budget already includes the cash decision")
            exposure = exposure**2
        weights = weights * exposure
    elif spec["risk_budget"]:
        exposure, risk = risk_budget(bundle, signal, selected, weights, cfg)
        weights = weights * exposure
    return score, selected, weights, exposure, risk


def rebalance(units: np.ndarray, cash: float, marks: np.ndarray, selected: np.ndarray,
              can_buy: np.ndarray, can_sell: np.ndarray, cost: float,
              target_weights: np.ndarray | None = None,
              limits: np.ndarray | None = None) -> tuple:
    """Trade against pretrade-NAV dollar targets, freezing blocked positions."""
    values = units * marks
    nav = float(cash + values.sum())
    target = np.zeros_like(values)
    if len(selected):
        target[selected] = nav / len(selected) if target_weights is None else nav * target_weights
    sells = np.where(can_sell, np.maximum(values - target, 0), 0)
    if limits is not None:
        if not np.isfinite(limits).all() or (limits < 0).any():
            raise ValueError("Invalid trade limits")
        sells = np.minimum(sells, limits)
    units = units.copy()
    units -= np.divide(sells, marks, out=np.zeros_like(sells), where=marks > 0)
    cash += float(sells.sum() * (1 - cost))
    aftersell = units * marks
    requests = np.where(can_buy, np.maximum(target - aftersell, 0), 0)
    if limits is not None:
        requests = np.minimum(requests, limits)
    required = float(requests.sum() * (1 + cost))
    scale = min(1.0, max(0.0, cash) / required) if required > 0 else 0.0
    buys = requests * scale
    units += np.divide(buys, marks, out=np.zeros_like(buys), where=marks > 0)
    cash -= float(buys.sum() * (1 + cost))
    fees = float((sells.sum() + buys.sum()) * cost)
    if abs(cash) < 1e-13:
        cash = 0.0
    if cash < -1e-10 or units.min() < -1e-10:
        raise AssertionError("Negative cash or units")
    units[abs(units) < 1e-15] = 0
    return units, cash, buys, sells, fees


def trade_masks(bundle: Bundle, i: int, cfg: dict, *, bands=None) -> tuple:
    close = bundle.frames["close"].iloc[i].to_numpy()
    vol = bundle.frames["vol"].iloc[i].to_numpy()
    can = np.isfinite(close) & (close > 0) & np.isfinite(vol) & (vol > 0)
    # 前一有效复权标记除以当日复权因子，避免把除权日的价格跳空当成跌停。
    factor = bundle.frames["adj_factor"].iloc[i].to_numpy()
    can &= np.isfinite(factor) & (factor > 0)
    previous = np.divide(bundle.marks[i-1], factor, out=np.full_like(close, np.nan), where=factor > 0)
    delta = np.divide(close, previous, out=np.full_like(close, np.nan), where=previous > 0) - 1
    if bands is None:
        bands = auction_bands(bundle.codes)
    st = bundle.frames["is_st"].iloc[i].to_numpy() == 1
    limit = price_limits(bands, bundle.dates[i], st, cfg)
    if cfg.get("legacy_limits"):
        # 保留原报告用的未复权昨收比较，便于复核历史表格。
        previous = bundle.frames["close"].iloc[:i].ffill().iloc[-1].to_numpy()
        delta = np.divide(close, previous, out=np.full_like(close, np.nan), where=previous > 0) - 1
        limit = np.where(st, cfg["st_limit_proxy"], limit)
    if cfg["approximate_price_limit_filter"]:
        return can & (delta < limit), can & (delta > -limit)
    return can.copy(), can.copy()


def make_specs(cfg: dict) -> list[dict]:
    baseline = np.array([cfg["baseline_factor_weights"].get(factor, 0) for factor in FACTORS], dtype=float)
    research = np.array([cfg["research_factor_weights"].get(factor, 0) for factor in FACTORS], dtype=float)
    for weights in [baseline, research]:
        if (weights < 0).any() or not np.isclose(weights.sum(), 1):
            raise ValueError("Factor weights must be nonnegative and sum to one")
    def spec(name, weights, n=None, buffer=None, bps=None, terminal="zero", allocation="equal",
             model=None, risk_budget=False, capital=0):
        return {"strategy": name, "weights": weights,
                "allocation": allocation, "model": model, "risk_budget": risk_budget,
                "initial_capital": capital,
                "holdings": cfg["main_holdings"] if n is None else n,
                "buffer": cfg["buffer_multiple"] if buffer is None else buffer,
                "cost_bps": cfg["one_way_cost_bps"] if bps is None else bps, "terminal": terminal}
    without_momentum, without_lowvol = research.copy(), research.copy()
    without_momentum[2], without_lowvol[3] = 0, 0
    without_momentum /= without_momentum.sum()
    without_lowvol /= without_lowvol.sum()
    result = [spec("baseline", baseline), spec("research", research),
              spec("research_no_buffer", research, buffer=1.0),
              spec("research_no_momentum", without_momentum),
              spec("research_no_lowvol", without_lowvol)]
    for n in cfg["holdings_scenarios"]:
        result.append(spec(f"research_n{n}", research, n=n))
    for bps in cfg["cost_scenarios_bps"]:
        for model, weights in [("baseline", baseline), ("research", research)]:
            result.append(spec(f"{model}_cost{bps}bp", weights, bps=bps))
    for model, weights in [("baseline", baseline), ("research", research)]:
        result.append(spec(f"{model}_terminal_upper", weights, terminal="last_mark_cash"))
    result.append(spec("research_iv", research, allocation="inverse_volatility"))
    for bps in cfg["cost_scenarios_bps"]:
        result.append(spec(f"research_iv_cost{bps}bp", research, bps=bps, allocation="inverse_volatility"))
    # 对照组只改变一个环节。所有新方案均受相同的事前成交额限制。
    capital = cfg["initial_capital_rmb"]

    def constrained(name, model=None, risk=False, bps=None, size=capital, terminal="zero"):
        return spec(name, research, bps=bps, allocation="inverse_volatility",
                    model=model, risk_budget=risk, capital=size, terminal=terminal)

    result.extend([
        constrained("research_iv_capacity"),
        constrained("seven_fixed", "fixed"),
        constrained("seven_adaptive", "central"),
        constrained("adaptive_risk", "central", True),
        constrained("adaptive_short", "short", True),
        constrained("adaptive_long", "long", True),
        constrained("iv_breadth", risk="breadth"),
        constrained("anchor_breadth", "anchor_central", "breadth"),
        constrained("peer_global", "peer1"),
        constrained("peer", "peer5"),
        constrained("peer_breadth", "peer5", "breadth"),
        constrained("peer_three", "peer3", "breadth"),
        constrained("peer_ten", "peer10", "breadth"),
        constrained("peer_large", "peer5", "breadth", size=capital * 3),
        constrained("peer_terminal_upper", "peer5", "breadth", terminal="last_mark_cash"),
        constrained("anchor_raw", "anchor_raw"),
        constrained("anchor", "anchor_central"),
        constrained("anchor_short", "anchor_short"),
        constrained("anchor_long", "anchor_long"),
        constrained("anchor_large", "anchor_central", size=capital * 3),
        constrained("anchor_terminal_upper", "anchor_central", terminal="last_mark_cash"),
        constrained("adaptive_large", "central", True, size=capital * 3),
        constrained("adaptive_terminal_upper", "central", True, terminal="last_mark_cash"),
    ])
    for bp in cfg["cost_scenarios_bps"]:
        result.extend([constrained(f"peer_breadth_cost{bp}bp", "peer5", "breadth", bps=bp),
                       constrained(f"anchor_cost{bp}bp", "anchor_central", bps=bp),
                       constrained(f"research_iv_capacity_cost{bp}bp", bps=bp),
                       constrained(f"adaptive_risk_cost{bp}bp", "central", True, bps=bp)])
    return result


def simulate(bundle: Bundle, signals: list[Signal], spec: dict, cfg: dict,
             all_trade_masks: dict[int, tuple], forecasts: dict) -> dict:
    start = int(bundle.dates.searchsorted(pd.Timestamp(cfg["backtest_start"])))
    end = int(bundle.dates.searchsorted(pd.Timestamp(cfg["backtest_end"]), side="right"))
    schedule = {s.execute_index: s for s in signals if s.execute_index is not None
                and start <= s.execute_index < end}
    units = np.zeros(len(bundle.codes))
    cash, previous_nav, gross_nav = 1.0, 1.0, 1.0
    terminated = np.zeros(len(bundle.codes), dtype=bool)
    daily, holdings, trades, rebalances, events = [], [], [], [], []
    targets, constraints = [], []
    capital = spec["initial_capital"]
    max_weight_error = 0.0
    min_cash, min_units = 1.0, 0.0
    for i in range(start, end):
        date, marks = bundle.dates[i], bundle.marks[i]
        if i in schedule:
            signal = schedule[i]
            scores, selected, target_weights, exposure, risk = allocation(
                signal, units > 0, spec, cfg, bundle, forecasts)
        due = ~np.isnat(bundle.out) & (bundle.out <= np.datetime64(date.date())) & ~terminated
        for j in np.flatnonzero(due & (units > 0)):
            value = float(units[j] * marks[j])
            recovery = value if spec["terminal"] == "last_mark_cash" else 0.0
            cash += recovery
            units[j] = 0
            events.append({"strategy": spec["strategy"], "date": date, "code": bundle.codes[j],
                           "recorded_out_date": str(bundle.out[j]), "mark_value_nav_units": value,
                           "recovery_nav_units": recovery, "assumed_loss_nav_units": value - recovery,
                           "loss_fraction_previous_nav": (value - recovery) / previous_nav,
                           "assumption": spec["terminal"]})
        terminated |= due
        pre_nav = float(cash + np.dot(units, marks))
        gross_return = pre_nav / previous_nav - 1
        gross_nav *= 1 + gross_return
        fee = bought = sold = 0.0
        if i in schedule:
            if spec["strategy"] in ("research", "research_iv", "research_iv_capacity", "seven_fixed", "seven_adaptive", "adaptive_risk", "anchor", "peer_breadth", "iv_breadth"):
                targets.extend({"strategy": spec["strategy"], "signal_date": signal.date,
                                "execution_date": date, "code": bundle.codes[j],
                                "target_weight": weight,
                                "trailing_volatility": signal.volatility[j]}
                               for j, weight in zip(selected, target_weights))
            buyable, sellable = all_trade_masks[i]
            buyable, sellable = buyable & ~terminated, sellable & ~terminated
            before_units = units.copy()
            limits = trade_limits(signal.adv, capital, cfg["capacity_participation"]) if capital else None
            units, cash, buys, sells, fee = rebalance(
                units, cash, marks, selected, buyable, sellable, spec["cost_bps"] / 10000,
                target_weights if spec["allocation"] == "inverse_volatility" else None, limits)
            bought, sold = float(buys.sum()), float(sells.sum())
            nav = float(cash + np.dot(units, marks))
            weights = units * marks / nav
            changes = (buys + sells) / pre_nav
            traded_idx = np.flatnonzero(changes > 1e-12)
            if limits is not None:
                desired = -before_units * marks
                desired[selected] += pre_nav * target_weights
                possible = np.where(desired > 0, buyable, sellable)
                orders = np.abs(desired) > 1e-12
                clipped = orders & possible & (np.abs(desired) > limits + 1e-12)
                valid = np.isfinite(signal.adv) & (signal.adv > 0)
                if ((buys + sells) > limits + 1e-12).any():
                    raise AssertionError("Daily participation budget exceeded")
                constraints.append({
                    "strategy": spec["strategy"], "signal_date": signal.date, "execution_date": date,
                    "initial_capital_rmb": capital, "pretrade_assets_rmb": pre_nav * capital,
                    "intended_orders": int(orders.sum()), "market_blocked": int((orders & ~possible).sum()),
                    "missing_adv_blocked": int((clipped & ~valid).sum()),
                    "liquidity_clipped": int((clipped & valid).sum()),
                    "requested_rmb": np.abs(desired).sum() * capital,
                    "filled_rmb": (bought + sold) * capital,
                    "unfilled_rmb": np.abs(desired - buys + sells).sum() * capital,
                    "max_participation": np.divide((buys + sells) * capital, signal.adv * 1000,
                                                    out=np.zeros_like(buys), where=valid).max(),
                    "forecast_volatility": risk, "risk_scale": exposure, "target_equity": target_weights.sum(),
                    "realized_equity": float(weights.sum()), "max_realized_weight": weights.max(),
                })
            valid_capacity = traded_idx[np.isfinite(signal.adv[traded_idx]) & (signal.adv[traded_idx] > 0)]
            capacity = (signal.adv[valid_capacity] * 1000 * cfg["capacity_participation"]
                        * cfg["capacity_execution_days"] / changes[valid_capacity])
            target_flags = np.zeros(len(units), dtype=bool)
            target_flags[selected] = target_weights > 0
            for j in np.flatnonzero(units > 0):
                holdings.append({"strategy": spec["strategy"], "signal_date": signal.date,
                                 "execution_date": date, "code": bundle.codes[j], "weight": weights[j],
                                 "adjusted_units": units[j], "adjusted_mark": marks[j],
                                 "target_selected": bool(target_flags[j]),
                                 "signal_eligible": bool(signal.eligible[j]), "score": scores[j],
                                 **{factor: signal.z[j, k] for k, factor in enumerate(FACTORS)}})
            for j in traded_idx:
                trades.append({"strategy": spec["strategy"], "signal_date": signal.date,
                               "execution_date": date, "code": bundle.codes[j],
                               "buy_nav_units": buys[j], "sell_nav_units": sells[j],
                               "absolute_trade_weight": changes[j], "adv_thousand_rmb": signal.adv[j],
                               "capacity_rmb": (signal.adv[j] * 1000 * cfg["capacity_participation"]
                                                * cfg["capacity_execution_days"] / changes[j])
                               if np.isfinite(signal.adv[j]) else np.nan})
            exposures = weights @ np.nan_to_num(signal.z, nan=0)
            blocked_held = (before_units > 0) & ~sellable
            rebalances.append({"strategy": spec["strategy"], "signal_date": signal.date,
                               "execution_date": date, "eligible_count": int(signal.eligible.sum()),
                               "target_count": len(selected), "held_count": int((units > 0).sum()),
                               "cash_weight": cash / nav, "invested_weight": float(weights.sum()),
                               "unmodeled_weight": float(weights[~signal.eligible].sum()),
                               "blocked_sell_held_count": int(blocked_held.sum()),
                               "blocked_target_buy_count": int((target_flags & ~buyable).sum()),
                               "buy_weight_pretrade_nav": bought / pre_nav,
                               "sell_weight_pretrade_nav": sold / pre_nav,
                               "one_way_turnover": (bought + sold) / (2 * pre_nav),
                               "transaction_cost_fraction_pretrade_nav": fee / pre_nav,
                               "capacity_min_rmb": float(capacity.min()) if len(capacity) else np.nan,
                               "capacity_p10_rmb": float(np.quantile(capacity, .1)) if len(capacity) else np.nan,
                               "capacity_observed_traded_count": len(capacity),
                               "capacity_missing_traded_count": len(traded_idx) - len(capacity),
                               **{factor: exposures[k] for k, factor in enumerate(FACTORS)}})
        nav = float(cash + np.dot(units, marks))
        if nav <= 0:
            raise AssertionError("Nonpositive portfolio value")
        weight_sum = float(np.dot(units, marks) / nav + cash / nav)
        max_weight_error = max(max_weight_error, abs(weight_sum - 1))
        min_cash, min_units = min(min_cash, cash), min(min_units, float(units.min()))
        if cash < -1e-10 or units.min() < -1e-10 or not np.isfinite(nav):
            raise AssertionError("Nonfinite or negative portfolio assets")
        daily.append({"strategy": spec["strategy"], "date": date, "nav_net": nav,
                      "nav_gross": gross_nav, "return_net": nav / previous_nav - 1,
                      "return_gross": gross_return, "cash_weight": cash / nav,
                      "invested_weight": 1 - cash / nav, "holdings_count": int((units > 0).sum()),
                      "transaction_cost_nav_units": fee,
                      "transaction_cost_fraction_previous_nav": fee / previous_nav,
                      "buy_nav_units": bought, "sell_nav_units": sold,
                      "weight_cash_sum": weight_sum})
        previous_nav = nav
    return {"spec": spec, "daily": pd.DataFrame(daily), "holdings": pd.DataFrame(holdings),
            "trades": pd.DataFrame(trades), "rebalances": pd.DataFrame(rebalances),
            "terminal_events": pd.DataFrame(events), "targets": pd.DataFrame(targets),
            "last_units": units, "last_cash": cash, "constraints": pd.DataFrame(constraints),
            "validation": {"strategy": spec["strategy"], "maximum_weight_cash_sum_error": max_weight_error,
                           "minimum_cash": min_cash, "minimum_units": min_units}}


def one_period_labels(bundle: Bundle, signal: Signal, end_idx: int, cfg: dict,
                      masks: tuple, terminal: str = "zero") -> tuple:
    e = signal.execute_index
    if e is None:
        raise ValueError("Signal has no execution observation")
    start_mark, end_mark = bundle.marks[e], bundle.marks[end_idx]
    already_ended = ~np.isnat(bundle.out) & (bundle.out <= np.datetime64(bundle.dates[e].date()))
    can_buy = masks[0] & ~already_ended
    y = np.divide(end_mark, start_mark, out=np.ones_like(start_mark), where=start_mark > 0) - 1
    exited = (~np.isnat(bundle.out) & (bundle.out > np.datetime64(bundle.dates[e].date()))
              & (bundle.out <= np.datetime64(bundle.dates[end_idx].date())))
    if terminal == "zero":
        y[exited] = -1
    y[~can_buy] = 0.0  # this equal-weight cohort leaves blocked initial purchases in cash
    return y, exited & can_buy, ~can_buy


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-14 or np.std(b) < 1e-14:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def factor_diagnostics(bundle: Bundle, signals: list[Signal], cfg: dict,
                       masks: dict[int, tuple]) -> dict:
    ic_rows, group_rows, regressions, coefficient_rows, factor_corr = [], [], {}, [], []
    executable = [s for s in signals if s.execute_index is not None]
    for k, signal in enumerate(executable):
        e = signal.execute_index
        next_idx = executable[k + 1].execute_index if k + 1 < len(executable) else len(bundle.dates) - 1
        partial = k + 1 == len(executable)
        ids = np.flatnonzero(signal.eligible)
        if len(ids) < 20:
            continue
        y, exits, blocked = one_period_labels(bundle, signal, next_idx, cfg, masks[e], "zero")
        yu, _, _ = one_period_labels(bundle, signal, next_idx, cfg, masks[e], "last_mark_cash")
        z, yy = signal.z[ids], y[ids]
        design = np.column_stack([np.ones(len(ids)), z])
        coefficients, _, rank, _ = np.linalg.lstsq(design, yy, rcond=None)
        fitted = design @ coefficients
        ss = float(np.square(yy - yy.mean()).sum())
        r2 = 1 - float(np.square(yy - fitted).sum()) / ss if ss > 0 else np.nan
        row = {"signal_date": signal.date, "execution_date": bundle.dates[e],
               "end_execution_or_dataset_date": bundle.dates[next_idx], "partial_final_period": partial,
               "sample_count": len(ids), "regression_rank": int(rank), "r_squared": r2,
               "intercept": coefficients[0], "terminal_proxy_count": int(exits[ids].sum()),
               "blocked_entry_count": int(blocked[ids].sum()),
               **{f: coefficients[j + 1] for j, f in enumerate(FACTORS)}}
        coefficient_rows.append(row)
        regressions[signal.date] = {"coefficients": coefficients, "start_idx": e,
                                    "end_idx": next_idx, "partial": partial}
        for j, factor in enumerate(FACTORS):
            ric = corr(rankdata(z[:, j]), rankdata(yy))
            ic_rows.append({"factor": factor, "signal_date": signal.date,
                            "execution_date": bundle.dates[e], "end_date": bundle.dates[next_idx],
                            "partial_final_period": partial, "n": len(ids),
                            "rank_ic": ric, "pearson_ic": corr(z[:, j], yy),
                            "rank_ic_terminal_upper": corr(rankdata(z[:, j]), rankdata(yu[ids])),
                            "terminal_proxy_count": int(exits[ids].sum()),
                            "blocked_entry_cash_count": int(blocked[ids].sum())})
            order = ids[np.argsort(signal.z[ids, j], kind="stable")]
            for g, group in enumerate(np.array_split(order, 5), start=1):
                group_rows.append({"factor": factor, "signal_date": signal.date,
                                   "execution_date": bundle.dates[e], "end_date": bundle.dates[next_idx],
                                   "partial_final_period": partial, "group": g, "n": len(group),
                                   "return_gross": float(y[group].mean()),
                                   "return_terminal_upper": float(yu[group].mean()),
                                   "terminal_proxy_count": int(exits[group].sum()),
                                   "blocked_entry_cash_count": int(blocked[group].sum())})
            for jj in range(j + 1, len(FACTORS)):
                factor_corr.append({"signal_date": signal.date, "factor_a": factor,
                                    "factor_b": FACTORS[jj], "correlation": corr(z[:, j], z[:, jj])})
    return {"ic": pd.DataFrame(ic_rows), "groups": pd.DataFrame(group_rows),
            "coefficients": pd.DataFrame(coefficient_rows), "regressions": regressions,
            "cross_correlations": pd.DataFrame(factor_corr)}


def nw_mean_t(values: np.ndarray, lag: int = 3) -> float:
    x = values[np.isfinite(values)]
    n = len(x)
    if n < 5:
        return np.nan
    u = x - x.mean()
    lrv = np.dot(u, u) / n
    for j in range(1, min(lag, n - 1) + 1):
        lrv += 2 * (1 - j / (lag + 1)) * np.dot(u[j:], u[:-j]) / n
    return float(x.mean() / np.sqrt(lrv / n)) if lrv > 0 else np.nan


def periods(cfg: dict):
    start, end = cfg["backtest_start"], cfg["backtest_end"]
    dev, test = cfg["development_end"], cfg["holdout_start"]
    return [("full", start, end), (f"front_{start[:4]}_{dev[:4]}", start, dev),
            (f"historical_holdout_{test[:4]}_{end[:4]}", test, end)]


def summarize_ic(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    result = []
    for factor, group in frame.groupby("factor", sort=False):
        for period, lo, hi in periods(cfg):
            g = group[group.execution_date.between(lo, hi) & ~group.partial_final_period]
            x = g.rank_ic.to_numpy()
            std = np.std(x, ddof=1) if len(x) > 1 else np.nan
            result.append({"factor": factor, "period": period, "complete_periods": len(x),
                           "mean_rank_ic": x.mean() if len(x) else np.nan,
                           "std_rank_ic": std, "icir_monthly": x.mean()/std if std > 0 else np.nan,
                           "icir_annualized": x.mean()/std*np.sqrt(12) if std > 0 else np.nan,
                           "positive_ic_fraction": float((x > 0).mean()) if len(x) else np.nan,
                           "newey_west_mean_t_lag3": nw_mean_t(x),
                           "mean_rank_ic_terminal_upper": g.rank_ic_terminal_upper.mean()})
    return pd.DataFrame(result)


def attribution(run: dict, diagnostics: dict, bundle: Bundle) -> pd.DataFrame:
    rows = []
    daily = run["daily"].set_index("date")
    for _, reb in run["rebalances"].iterrows():
        key = reb.signal_date
        if key not in diagnostics["regressions"]:
            continue
        reg = diagnostics["regressions"][key]
        lo, hi = bundle.dates[reg["start_idx"]], bundle.dates[reg["end_idx"]]
        interval = daily.loc[(daily.index > lo) & (daily.index <= hi)]
        gross_return = float(np.prod(1 + interval.return_gross) - 1)
        net_return = float(np.prod(1 + interval.return_net) - 1)
        c = reg["coefficients"]
        intercept = float(c[0] * reb.invested_weight)
        contributions = np.array([reb[factor] * c[j + 1] for j, factor in enumerate(FACTORS)])
        residual = gross_return - intercept - float(contributions.sum())
        closure = gross_return - (intercept + float(contributions.sum()) + residual)
        rows.append({"strategy": run["spec"]["strategy"], "signal_date": key,
                     "execution_date": lo, "end_date": hi,
                     "partial_final_period": reg["partial"], "gross_return": gross_return,
                     "net_return_excluding_entry_cost_including_end_rebalance_cost": net_return,
                     "intercept_contribution": intercept,
                     **{factor + "_contribution": contributions[j] for j, factor in enumerate(FACTORS)},
                     "residual_contribution": residual, "closure_error": closure,
                     "invested_weight": reb.invested_weight, "unmodeled_weight": reb.unmodeled_weight})
    return pd.DataFrame(rows)


def performance(returns: np.ndarray, benchmark: np.ndarray, annual: int = 252) -> dict:
    n = len(returns)
    if n == 0:
        return {}
    wealth, bmwealth = np.prod(1 + returns), np.prod(1 + benchmark)
    nav = np.r_[1.0, np.cumprod(1 + returns)]
    dd = nav / np.maximum.accumulate(nav) - 1
    vol = float(np.std(returns, ddof=1) * np.sqrt(annual))
    active = returns - benchmark
    te = float(np.std(active, ddof=1) * np.sqrt(annual))
    cagr, bmcagr = wealth ** (annual / n) - 1, bmwealth ** (annual / n) - 1
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2) * annual)
    worst_count = max(1, math.ceil(n * 0.05))
    return {"sortino_rf0": returns.mean() * annual / downside if downside > 0 else np.nan,
            "daily_cvar95_loss": -np.sort(returns)[:worst_count].mean(),
            "observations": n, "total_return": wealth - 1, "annualized_return": cagr,
            "annualized_volatility": vol, "sharpe_rf0": returns.mean()*annual/vol if vol > 0 else np.nan,
            "max_drawdown": float(dd.min()), "benchmark_total_return": bmwealth - 1,
            "benchmark_annualized_return": bmcagr, "annualized_return_minus_benchmark": cagr-bmcagr,
            "relative_wealth_annualized_excess": (wealth / bmwealth)**(annual/n)-1,
            "tracking_error": te, "information_ratio": active.mean()*annual/te if te > 0 else np.nan,
            "daily_win_fraction": float((returns > 0).mean())}


def build_period_metrics(run: dict, benchmark_returns: pd.Series, cfg: dict) -> pd.DataFrame:
    result = []
    d = run["daily"]
    for name, lo, hi in periods(cfg):
        part = d[d.date.between(lo, hi)]
        b = benchmark_returns.reindex(part.date).to_numpy()
        for kind in ["net", "gross"]:
            result.append({"strategy": run["spec"]["strategy"], "period": name,
                           "return_type": kind, "start": part.date.min(), "end": part.date.max(),
                           "cost_bps": run["spec"]["cost_bps"], "target_holdings": run["spec"]["holdings"],
                           "terminal_assumption": run["spec"]["terminal"],
                           **performance(part["return_"+kind].to_numpy(), b, cfg["annual_trading_days"])})
    return pd.DataFrame(result)


def validation_samples(bundle: Bundle, signals: list[Signal], cfg: dict) -> pd.DataFrame:
    """早期历史与不相交股票池，各自从现金建仓。股票池拆半时保持每只股票的名义规模。"""
    records = []
    stock_fold = np.array([hashlib.sha256(c.encode()).digest()[0] % 2 for c in bundle.codes])
    subsets = []
    if (cfg["backtest_start"] == "2018-01-01" and bundle.dates[0] <= pd.Timestamp("2015-01-05")
            and cfg["history_window"] == 252):
        older = dict(cfg, backtest_start="2016-02-01", backtest_end="2017-12-31")
        early_signals = [s for s in build_signals(bundle, older) if s.date < pd.Timestamp("2017-12-01")]
        subsets.append(("earlier_history", older, early_signals, len(bundle.codes)))
    for fold in (0, 1):
        restricted = []
        for s in signals:
            eligible = s.eligible & (stock_fold == fold)
            restricted.append(replace(s, eligible=eligible, z=preprocess(s.raw, eligible, cfg)))
        half = dict(cfg, main_holdings=max(1, cfg["main_holdings"] // 2),
                    initial_capital_rmb=cfg["initial_capital_rmb"]/2,
                    inverse_volatility_weight_cap=min(1., 2*cfg["inverse_volatility_weight_cap"]))
        subsets.append((f"universe_half_{fold}", half, restricted, int((stock_fold == fold).sum())))
    for label, params, subset, count in subsets:
        masks = {s.execute_index: trade_masks(bundle, s.execute_index, params)
                 for s in subset if s.execute_index is not None}
        predictions = {s.index: Forecast({"peer5": peer_score(bundle, s)}, {}, np.nan) for s in subset}
        for spec in make_specs(params):
            if spec["strategy"] not in (CONTROL, CANDIDATE):
                continue
            r = simulate(bundle, subset, spec, params, masks, predictions)
            daily = r["daily"]
            benchmark = bundle.benchmark.reindex(daily.date).pct_change(fill_method=None).to_numpy(copy=True)
            benchmark[0] = 0.
            records.append({"sample": label, "strategy": spec["strategy"], "codes": count,
                            "start": daily.date.min(), "end": daily.date.max(),
                            "initial_capital_rmb": spec["initial_capital"],
                            "target_holdings": spec["holdings"],
                            "rebalances": len(r["rebalances"]),
                            **performance(daily.return_net.to_numpy(), benchmark, cfg["annual_trading_days"])})
    return pd.DataFrame(records)


def unit_checks() -> list[dict]:
    units, cash, buys, sells, cost = rebalance(np.zeros(2), 1, np.ones(2), np.array([0, 1]),
                                             np.ones(2, bool), np.ones(2, bool), 0)
    assert np.allclose(units, [.5, .5]) and cash == 0 and cost == 0
    u2, c2, _, _, fee = rebalance(np.zeros(2), 1, np.ones(2), np.array([0, 1]),
                                 np.ones(2, bool), np.ones(2, bool), .01)
    assert np.isclose(u2.sum()+c2, 1/1.01) and np.isclose(fee, .01/1.01)
    u3, c3, _, _, fee3 = rebalance(u2, c2, np.ones(2), np.array([], dtype=int),
                                  np.ones(2, bool), np.ones(2, bool), .01)
    assert np.isclose(c3, (1-.01)/(1+.01)) and u3.sum() == 0
    frozen_u, frozen_c, _, _, _ = rebalance(np.array([.5, 0]), .5, np.ones(2), np.array([1]),
                                            np.ones(2, bool), np.array([False, True]), 0)
    assert np.allclose(frozen_u, [.5, .5]) and frozen_c == 0
    assert np.allclose(inverse_volatility_weights(np.array([1., 2., 4., 4.]), .4),
                       [.4, .3, .15, .15])
    limited = inverse_volatility_weights(np.array([.03, .02, 0., np.nan, np.inf]), .02)
    assert np.allclose(limited, [.02, .02, 0, 0, 0])
    u, c, _, _, _ = rebalance(np.zeros(5), 1, np.ones(5), np.arange(5),
                               np.ones(5, bool), np.ones(5, bool), 0, limited)
    assert np.allclose(u, limited) and np.isclose(c, .96)
    return [{"check": "constant_price_zero_cost_equal_allocation", "passed": True},
            {"check": "constant_price_exact_buy_and_sell_cost_accounting", "passed": True},
            {"check": "blocked_sale_preserves_units_and_cash_scales_new_purchase", "passed": True},
            {"check": "inverse_volatility_proportions_cap_and_residual_cash", "passed": True}]


def load_config(config_path: Path | None, data_dir: Path | None, benchmark_path: Path | None) -> dict:
    project = Path(__file__).resolve().parents[1]
    cfg = DEFAULT_CONFIG.copy()
    overrides = {}
    if config_path is not None:
        overrides = json.loads(config_path.read_text(encoding="utf-8-sig"))
        cfg.update(overrides)
    for field in ("data_dir", "benchmark_path"):
        if cfg[field] is not None:
            base = config_path.resolve().parent if field in overrides else project
            cfg[field] = base / cfg[field]
    if data_dir is not None:
        cfg["data_dir"] = data_dir
    if benchmark_path is not None:
        cfg["benchmark_path"] = benchmark_path
    if not (pd.Timestamp(cfg["warmup_start"]) < pd.Timestamp(cfg["backtest_start"])
            < pd.Timestamp(cfg["development_end"]) < pd.Timestamp(cfg["holdout_start"])
            < pd.Timestamp(cfg["backtest_end"])):
        raise ValueError("Invalid warm-up, development or evaluation dates")
    if cfg["assumed_risk_free_rate"] != 0:
        raise ValueError("Reported Sharpe and Sortino ratios use a zero risk-free rate")
    if (not 0 < cfg["capacity_participation"] <= 1 or cfg["initial_capital_rmb"] <= 0
            or not 0 < cfg["annual_risk_budget"] <= 1 or cfg["annual_trading_days"] < 1
            or cfg["history_window"] < 252 or not 1 <= cfg["adv_min_observations"] <= cfg["adv_window"]
            or cfg["main_holdings"] <= 0 or cfg["buffer_multiple"] < 1
            or not 0 < cfg["inverse_volatility_weight_cap"] <= 1
            or not 0 < cfg["momentum_short_skip"] < cfg["history_window"]
            or not 2 <= cfg["volatility_min_observations"] <= cfg["volatility_window"] <= cfg["history_window"]
            or cfg["one_way_cost_bps"] < 0 or min(cfg["cost_scenarios_bps"], default=0) < 0):
        raise ValueError("Invalid risk, history, capital, fee or liquidity settings")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--legacy-limits", action="store_true")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--benchmark-path", type=Path)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 避免中断后旧摘要让未完成的回测通过独立检查。
    write_json(output / "run_summary.json", {"all_checks_passed": False})
    write_json(output / "independent_validation.json", {"all_checks_passed": False})
    cfg = load_config(args.config, args.data_dir, args.benchmark_path)
    cfg["legacy_limits"] = args.legacy_limits
    parameters = {k: v for k, v in cfg.items() if k not in ("data_dir", "benchmark_path")}
    serialized = json.dumps(parameters, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    parameter_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    started = time.time()
    log("Loading market data and checking alignment...")
    bundle = load_bundle(cfg)
    scripts = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).parents[1] / "run.py"]
    write_json(output / "run_manifest.json", {"parameters": parameters, "parameters_sha256": parameter_hash,
                "source_sha256": {f.name: sha256(f) for f in scripts},
                "design": {"candidate": CANDIDATE, "execution_matched_control": CONTROL,
                           "iterations": ["matured-label weighting", "residual scoring", "size peers and breadth"],
                           "scope": "2018-2025 was examined during model design. Earlier history, disjoint pools, later fixed and rotating baskets are separate diagnostics."},

                "config_sha256": sha256(args.config) if args.config is not None else parameter_hash,
                "research_script_sha256": sha256(Path(__file__)),
                "data": bundle.manifest, "python": sys.version, "pandas": pd.__version__,
                "numpy": np.__version__,
                "benchmark_epoch": "First strategy execution close; first benchmark return set to zero. Initial strategy construction cost retained.",
                "factor_label": "Executable equal-weight one-period cohort; signal-date buckets fixed before labels; blocked initial buys remain cash at zero return, with the stated terminal payoff proxy."})
    log("Calculating monthly factors...")
    signals = build_signals(bundle, cfg)
    valid_signals = [s for s in signals if s.execute_index is not None]
    if not valid_signals or bundle.dates[valid_signals[0].execute_index] != bundle.dates[
            bundle.dates.searchsorted(pd.Timestamp(cfg["backtest_start"]))]:
        raise ValueError("Backtest must start with the first trading day of a month")
    masks = {s.execute_index: trade_masks(bundle, s.execute_index, cfg) for s in valid_signals}
    if valid_signals[0].index < cfg["history_window"]:
        raise ValueError("Insufficient trading history before the first signal")
    forecasts, learning = walk_forward(bundle, signals, cfg, masks, one_period_labels)
    save_csv(learning, output / "factor_learning.csv")
    peer_audit, peer_models = score_audit(bundle, signals, forecasts, cfg, masks, one_period_labels)
    save_csv(peer_audit, output / "peer_diagnostics.csv")
    signal_rows, overview = [], []
    for signal in signals:
        overview.append({"signal_date": signal.date, "execution_date": bundle.dates[signal.execute_index]
                         if signal.execute_index is not None else pd.NaT,
                         "eligible_count": int(signal.eligible.sum()), "historical_signal_only": signal.execute_index is None})
        for j in np.flatnonzero(signal.eligible):
            signal_rows.append({"signal_date": signal.date, "code": bundle.codes[j],
                                "adv_thousand_rmb": signal.adv[j],
                                **{factor: signal.z[j, k] for k, factor in enumerate(FACTORS)},
                                **{factor+"_raw": signal.raw[j, k] for k, factor in enumerate(FACTORS)}})
    save_csv(pd.DataFrame(overview), output / "universe_by_signal.csv")
    save_csv(pd.DataFrame(signal_rows), output / "signal_factors.csv")
    del signal_rows
    diagnostics = factor_diagnostics(bundle, signals, cfg, masks)
    save_csv(diagnostics["ic"], output / "factor_ic_monthly.csv")
    save_csv(summarize_ic(diagnostics["ic"], cfg), output / "factor_ic_summary.csv")
    save_csv(diagnostics["groups"], output / "factor_groups_monthly.csv")
    save_csv(diagnostics["coefficients"], output / "cross_sectional_regressions.csv")
    save_csv(diagnostics["cross_correlations"], output / "factor_cross_correlations.csv")
    runs, metrics, attribution_frames = {}, [], []
    benchmark_returns = bundle.benchmark.pct_change(fill_method=None)
    first_execution_index = min(s.execute_index for s in valid_signals)
    benchmark_returns.iloc[first_execution_index] = 0.0
    all_specs = make_specs(cfg)
    for spec in all_specs:
        log(f"Simulating {spec['strategy']} ({len(runs)+1}/{len(all_specs)})...")
        run = simulate(bundle, signals, spec, cfg, masks, forecasts)
        runs[spec["strategy"]] = run
        metrics.append(build_period_metrics(run, benchmark_returns, cfg))
        attribution_frames.append(attribution(run, diagnostics, bundle))
        if spec["strategy"] == CANDIDATE:
            parts = score_attribution(run, attribution_frames[-1], peer_models, FACTORS)
            save_csv(parts, output / "peer_attribution.csv")
    for field, filename in [("daily", "daily_portfolios.csv"), ("holdings", "holdings_monthly.csv"),
                            ("trades", "executed_trades.csv"), ("rebalances", "rebalances.csv"),
                            ("terminal_events", "terminal_events.csv"), ("targets", "allocation_targets.csv")]:
        save_csv(pd.concat([run[field] for run in runs.values()], ignore_index=True), output / filename)
    save_csv(pd.concat([r["constraints"] for r in runs.values() if not r["constraints"].empty],
                       ignore_index=True), output / "execution_limits.csv")
    metric_frame = pd.concat(metrics, ignore_index=True)
    ref = metric_frame[metric_frame.strategy == "baseline"].set_index(["period", "return_type"])
    metric_frame["annualized_return_minus_baseline"] = metric_frame.annualized_return.to_numpy() - (
        ref.annualized_return.reindex(pd.MultiIndex.from_frame(metric_frame[["period", "return_type"]])).to_numpy())
    save_csv(metric_frame, output / "performance_metrics.csv")
    attrs = pd.concat(attribution_frames, ignore_index=True)
    save_csv(attrs, output / "return_attribution.csv")
    all_daily = pd.concat([run["daily"] for run in runs.values()], ignore_index=True)
    month_rows, annual_rows = [], []
    for name, run in runs.items():
        for column, destination, frequency in [("month", month_rows, "M"), ("year", annual_rows, "Y")]:
            for period, frame in run["daily"].groupby(run["daily"].date.dt.to_period(frequency)):
                row = {"strategy": name, column: str(period), "return_net": np.prod(1+frame.return_net)-1,
                       "return_gross": np.prod(1+frame.return_gross)-1,
                       "benchmark_return": np.prod(1+benchmark_returns.reindex(frame.date))-1,
                       "mean_cash_weight": frame.cash_weight.mean(),
                       "transaction_cost_nav_units": frame.transaction_cost_nav_units.sum()}
                destination.append(row)
    save_csv(pd.DataFrame(month_rows), output / "returns_monthly.csv")
    save_csv(pd.DataFrame(annual_rows), output / "returns_annual.csv")
    start_date = all_daily.date.min()
    bm = pd.DataFrame({"date": bundle.dates, "close": bundle.benchmark.to_numpy(),
                       "return": benchmark_returns.to_numpy()})
    bm = bm[bm.date >= start_date].copy()
    bm["nav"] = (1 + bm["return"]).cumprod()
    save_csv(bm, output / "benchmark_csi300.csv")
    bm_metrics = []
    for period, lo, hi in periods(cfg):
        r = benchmark_returns.loc[lo:hi].to_numpy()
        bm_metrics.append({"period": period, **performance(r, r, cfg["annual_trading_days"])})
    save_csv(pd.DataFrame(bm_metrics), output / "benchmark_metrics.csv")
    style_rows = []
    for name, run in runs.items():
        for j, factor in enumerate(FACTORS):
            for jj in range(j+1, len(FACTORS)):
                style_rows.append({"strategy": name, "factor_a": factor, "factor_b": FACTORS[jj],
                                   "time_series_exposure_correlation": run["rebalances"][[factor, FACTORS[jj]]].corr().iloc[0, 1]})
    save_csv(pd.DataFrame(style_rows), output / "style_exposure_correlations.csv")
    latest = signals[-1]
    candidates = {}
    for name, label in [("research", "historical"), ("research_iv", "iv"),
                        ("research_iv_capacity", "iv_capacity"), ("seven_fixed", "seven_fixed"),
                        ("seven_adaptive", "seven_adaptive"), ("adaptive_risk", "adaptive_risk"),
                        ("anchor", "anchor"), ("peer", "peer"), ("peer_breadth", "peer_breadth"),
                        ("iv_breadth", "iv_breadth"), ("anchor_breadth", "anchor_breadth")]:
        filename = f"latest_{label}_signal_{latest.date:%Y%m%d}.csv"
        run = runs[name]
        score, selected, weights, _, _ = allocation(latest, run["last_units"] > 0, run["spec"],
                                                   cfg, bundle, forecasts)
        ordered = np.flatnonzero(latest.eligible)
        ordered = ordered[np.argsort(-score[ordered], kind="stable")]
        ranks = {int(j): k+1 for k, j in enumerate(ordered)}
        latest_rows = [{"signal_date": latest.date, "code": bundle.codes[j], "name": bundle.names[bundle.codes[j]],
                        "score_rank": ranks[j], "score": score[j], "target_weight": weight,
                        "raw_close": bundle.frames["close"].iloc[latest.index, j],
                        "adv_rmb_assumed": latest.adv[j]*1000,
                        "historical_signal_only": True,
                        **{factor: latest.z[j, k] for k, factor in enumerate(FACTORS)}}
                       for j, weight in zip(selected, weights)]
        candidates[name] = pd.DataFrame(latest_rows)
        save_csv(candidates[name], output / filename)
    log("Checking disjoint stock pools and earlier dates...")
    save_csv(validation_samples(bundle, signals, cfg), output / "validation_samples.csv")
    forward_path = cfg["data_dir"] / "forward.npz"
    forward_info = None
    if latest.date == pd.Timestamp(AS_OF) and forward_path.exists():
        forward_info = check_forward(forward_path, candidates, cfg, output)
    # 固定样本的外推实验只适用于配套的完整课程时间轴和沪深 300 基准。
    replication_expected = (forward_info is not None and not cfg["legacy_limits"]
                            and cfg["benchmark_path"] is None
                            and all(cfg[k] == DEFAULT_CONFIG[k] for k in
                                    ("backtest_start", "backtest_end", "warmup_start",
                                     "history_window", "main_holdings", "adv_window",
                                     "volatility_window", "momentum_short_skip")))
    checks = unit_checks()
    errors = []
    for signal in signals:
        a = independent_causal_signal(bundle, signal.index, cfg)
        np.testing.assert_array_equal(a.eligible, signal.eligible)
        np.testing.assert_allclose(a.z, signal.z, equal_nan=True, atol=1e-9)
        errors.append(float(np.nanmax(abs(a.z - signal.z))))
    checks.append({"check": "all_signals_reconstructed_from_trailing_data", "passed": True,
                   "signals": len(signals), "max_factor_error": max(errors)})
    targets = runs["research_iv"]["targets"]
    cap = cfg["inverse_volatility_weight_cap"]
    for _, group in targets.groupby("signal_date"):
        w = group.target_weight.to_numpy()
        valid = np.isfinite(group.trailing_volatility) & group.trailing_volatility.gt(0)
        expected_sum = min(1.0, cap * valid.sum())
        assert np.isclose(w.sum(), expected_sum) and ((w >= 0) & (w <= cap + 1e-12)).all()
        free = valid & (group.target_weight < cap - 1e-12)
        products = (group.target_weight[free] * group.trailing_volatility[free]).to_numpy()
        if len(products):
            assert np.allclose(products, products[0], rtol=1e-10, atol=1e-14)
    checks.append({"check": "inverse_volatility_causal_window_cap_and_weight_sum",
                   "signal_date_count": int(targets.signal_date.nunique()), "passed": True})
    closure = float(attrs.closure_error.abs().max())
    assert closure < 1e-12
    checks.append({"check": "all_attribution_rows_close_with_explicit_residual", "passed": True,
                   "rows": len(attrs), "max_absolute_closure_error": closure})
    for run in runs.values():
        assert run["validation"]["maximum_weight_cash_sum_error"] < 1e-12
        checks.append({"check": "daily_nonnegative_assets_and_weights_plus_cash", "passed": True,
                       **run["validation"]})
    write_json(output / "validation.json", {"checks": checks,
                 "limits": ["Checks test bookkeeping/causal alignment, not economic correctness of source revisions or executable auction fills.",
                            "Attribution residual absorbs model misspecification and different execution/holdings; closure is an accounting identity, not goodness of fit.",
                            "The main table ends in 2025. Follow-on rotations and the later fixed basket use separate tables."]})
    fee_rows = []
    daily_fee = (cfg["management_fee_annual"]+cfg["custody_fee_annual"]) / cfg["annual_trading_days"]
    main_models = ["baseline", "research", "research_iv", "research_iv_capacity",
                   "seven_fixed", "seven_adaptive", "adaptive_risk", "anchor", "iv_breadth", "anchor_breadth", "peer", "peer_breadth"]
    for name in main_models:
        d = runs[name]["daily"]
        fr = (1+d.return_net.to_numpy())*(1-daily_fee)-1
        df = pd.DataFrame({"strategy": name, "date": d.date, "return_after_assumed_product_fees": fr,
                           "nav_after_assumed_product_fees": np.cumprod(1+fr),
                           "daily_assumed_product_fee_rate": daily_fee})
        fee_rows.append(df)
    save_csv(pd.concat(fee_rows, ignore_index=True), output / "daily_after_product_fees.csv")
    product_metrics = []
    for name, df in zip(main_models, fee_rows):
        for period, lo, hi in periods(cfg):
            sub = df[df.date.between(lo, hi)]
            product_metrics.append({"strategy": name, "period": period,
                **performance(sub.return_after_assumed_product_fees.to_numpy(),
                              benchmark_returns.reindex(sub.date).to_numpy(), cfg["annual_trading_days"])})
    save_csv(pd.DataFrame(product_metrics), output / "product_fee_metrics.csv")
    transfer_path = cfg["data_dir"] / "transfer.npz"
    transfer_input = (describe(transfer_path) if replication_expected and args.config is None
                      and transfer_path.exists() and (cfg["data_dir"] / "market.npz").exists() else None)
    auctions = cfg["data_dir"] / "auctions.npz"
    settlement_input = describe(auctions) if transfer_input is not None and auctions.is_file() else None
    supplement = cfg["data_dir"] / "followup.npz"
    followup_input = describe(supplement) if settlement_input is not None and supplement.is_file() else None
    exit_path = cfg["data_dir"] / "exit.npz"
    exit_input = describe(exit_path) if followup_input is not None and exit_path.is_file() else None
    archive = cfg["data_dir"] / "history.npz"
    history_input = describe(archive) if followup_input is not None and archive.is_file() else None
    summary = {"history_input": history_input, "followup_input": followup_input, "replication_expected": replication_expected, "transfer_input": transfer_input,
               "settlement_input": settlement_input, "exit_input": exit_input,
               "parameters_sha256": parameter_hash, "forward_check": forward_info, "title": cfg["project_title"], "elapsed_seconds": time.time()-started,
               "strategies": len(runs), "trade_date_count": len(runs["research"]["daily"]),
               "signals_count_including_latest_unexecuted": len(signals),
               "minimum_signal_universe": min(int(s.eligible.sum()) for s in signals),
               "maximum_signal_universe": max(int(s.eligible.sum()) for s in signals),
               "main_net_metrics": metric_frame[(metric_frame.strategy.isin(main_models))
                     & (metric_frame.return_type=="net")].to_dict("records"),
               "main_terminal_events": {name: len(runs[name]["terminal_events"]) for name in main_models},
               "all_checks_passed": True}
    write_json(output / "run_summary.json", summary)
    log(f"Completed {len(runs)} backtests and {len(checks)} internal checks.")


if __name__ == "__main__":
    main()
