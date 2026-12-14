# -*- coding: utf-8 -*-
"""
Alpha101 量价因子扩展模块。

在既有四因子框架（价值、规模、动量、低波动）之外，引入一组由日频开高低收构造的
Alpha101 价量因子，检验它们能否为组合带来增量。模块不修改 research.py 的既有逻辑，
只在运行时把合成因子登记进 FACTORS，因而可以直接复用预处理、选股、缓冲、交易成本
与绩效评价的全套实现。

设计要点：
    - 12 个候选因子只依赖日频 OHLC 与成交量，全部可在离线数据上精确定算
    - 因子方向统一为“数值越大越看多”，方向由开发期 IC 的符号决定
    - 合成方式为 ICIR 加权，并做 20 日平滑以抑制月度调仓下的换手
    - 因子筛选只用开发期（development_end 之前），持有期（holdout_start 之后）仅做评价

运行：
    python code/alpha101.py --data-dir data --output-dir results_alpha101
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import research
from market_data import load_bundle, month_ends
from research import (DEFAULT_CONFIG, FACTORS, Signal, load_config, log,
                      performance, preprocess, trade_masks, write_json)

ALPHA_NAME = "alpha101_composite"
BASE_FACTORS = ("value_bp", "small_size", "momentum_12_1", "low_volatility")
ALPHA_DEFAULTS = {
    "alpha_smoothing_days": 20,          # 合成因子的时序平滑窗口
    "alpha_icir_min": 0.20,              # 开发期 ICIR 门槛
    "alpha_corr_max": 0.50,              # 因子间平均截面相关性上限
    "alpha_weight_scenarios": [0.0, 0.167, 0.25, 0.333],  # 合成因子在总权重中的占比
}
CANDIDATES = {
    "a06_open_vol": "开盘价与成交额的 10 日滚动相关（负向）",
    "a12_volume_reversal": "成交额变化方向与收盘变动的量价背离（负向）",
    "a13_rank_cov": "收盘价与成交额的秩协方差（负向）",
    "a14_reversal_openvol": "短期反转与开盘量价相关的乘积（负向）",
    "a16_high_vol_cov": "最高价与成交额的秩协方差（负向）",
    "a18_close_open": "日内振幅、日内涨跌与开收盘相关的合成（负向）",
    "a23_high_reversal": "创 20 日新高后的短线反转（负向）",
    "a33_intraday": "收盘相对开盘的日内强度（负向）",
    "a34_vol_reversal": "波动比与一日反转的合成",
    "a38_ts_reversal": "收盘时序高位与日内强势的双重反转（负向）",
    "a44_high_volume": "最高价与成交额排名的滚动相关（负向）",
    "a53_low_shadow": "下影线占比的 9 日变化（负向）",
}


# ---------------------------------------------------------------- 数据
def load_ohlc(bundle, cfg: dict) -> dict[str, pd.DataFrame]:
    """读取补充的日频 OHLC，对齐到 bundle 的日期与代码。"""
    path = Path(cfg["data_dir"]) / "ohlc.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 {path}。请先运行项目的 00_fetch_sohu.py 与 12_export_ohlc.py")
    with np.load(path, allow_pickle=False) as data:
        dates = pd.DatetimeIndex(data["dates"], name="date")
        codes = data["codes"]
        frames = {}
        for name in ("open", "high", "low"):
            values = data[name].T                      # 代码 × 日期 → 日期 × 代码
            f = pd.DataFrame(values, index=dates, columns=codes)
            frames[name] = f.reindex(index=bundle.dates, columns=bundle.codes)
    return frames


# ---------------------------------------------------------------- 因子
def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, pct=True)


def _corr(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=max(2, window // 2)).corr(y)


def _cov(x: pd.DataFrame, y: pd.DataFrame, window: int) -> pd.DataFrame:
    return x.rolling(window, min_periods=max(2, window // 2)).cov(y)


def _ts_rank(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    return frame.rolling(window, min_periods=max(2, window // 2)).apply(
        lambda v: pd.Series(v).rank(pct=True).iloc[-1], raw=False)


def _roll(frame: pd.DataFrame, window: int, how: str) -> pd.DataFrame:
    roll = frame.rolling(window, min_periods=max(2, window // 2))
    return getattr(roll, how)()


def candidate_factors(bundle, ohlc: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """计算 12 个候选因子，返回“日期 × 代码”的宽表。"""
    close = bundle.frames["close"].reindex(index=bundle.dates, columns=bundle.codes).astype(float)
    # market.npz 的 vol 是“当日是否有成交”的布尔标记，真实成交量缺失，
    # 因此与量相关的因子改用成交额（千元）作为资金流代理。
    vol = bundle.frames["amount"].reindex(index=bundle.dates, columns=bundle.codes).astype(float)
    open_ = ohlc["open"].astype(float)
    high = ohlc["high"].astype(float)
    low = ohlc["low"].astype(float)
    ret = close.pct_change(fill_method=None)

    out = {}
    out["a06_open_vol"] = -_corr(open_, vol, 10)
    out["a12_volume_reversal"] = -np.sign(vol.diff(1)) * close.diff(1)
    out["a13_rank_cov"] = -_rank(_cov(_rank(close), _rank(vol), 5))
    out["a14_reversal_openvol"] = (-_rank(ret.diff(3))) * _corr(open_, vol, 10)
    out["a16_high_vol_cov"] = -_rank(_cov(_rank(high), _rank(vol), 5))
    out["a18_close_open"] = -_rank(
        _roll((close - open_).abs(), 5, "std") + (close - open_)
        + _corr(close, open_, 10))
    out["a23_high_reversal"] = -high.diff(2).where(high > _roll(high, 20, "mean"), 0.0)
    out["a33_intraday"] = -_rank(1 - open_ / close)
    out["a34_vol_reversal"] = _rank(
        (1 - _rank(_roll(ret, 2, "std") / _roll(ret, 5, "std")))
        + (1 - _rank(close.diff(1))))
    out["a38_ts_reversal"] = (-_rank(_ts_rank(close, 10))) * _rank(close / open_)
    out["a44_high_volume"] = -_corr(high, _rank(vol), 5)
    span = (close - low)
    shadow = ((close - low) - (high - close)) / span.where(span > 0)
    out["a53_low_shadow"] = -shadow.diff(9)
    return out


def _standardize(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """逐日截面缩尾与 Z-score，口径与 research.preprocess 一致。"""
    values = raw.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i][:, None]
        eligible = np.isfinite(row[:, 0])
        if eligible.sum() < 3:              # 截面样本过少时无法可靠标准化
            continue
        out[i] = preprocess(row, eligible, cfg)[:, 0]
    return pd.DataFrame(out, index=raw.index, columns=raw.columns)


def monthly_ic(factor: pd.DataFrame, bundle, signal_indices: np.ndarray) -> pd.Series:
    """月末截面秩相关：当期因子值与下一期复权收益。"""
    adj = bundle.adjusted
    values = {}
    for i in signal_indices:
        if i + 1 >= len(bundle.dates):
            continue
        nxt = min(i + 2, len(bundle.dates) - 1)
        forward = (adj.iloc[nxt] / adj.iloc[i] - 1).to_numpy(dtype=float)
        x = factor.iloc[i].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(forward)
        if ok.sum() < 100:
            continue
        values[bundle.dates[i + 1]] = pd.Series(x[ok]).corr(
            pd.Series(forward[ok]), method="spearman")
    return pd.Series(values).sort_index()


def select_factors(ic: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """按开发期 ICIR 与截面相关性筛选，返回明细表与入选因子。"""
    rows = []
    for name in CANDIDATES:
        if name not in ic.columns:          # 允许只传入部分因子的检验结果
            continue
        x = ic.loc[ic.index <= pd.Timestamp(cfg["development_end"]), name].dropna()
        std = x.std(ddof=1) if len(x) > 1 else np.nan
        icir = x.mean() / std if std and std > 0 else np.nan
        rows.append({"factor": name, "development_mean_ic": x.mean(),
                     "development_icir": icir, "development_positive_ic": float((x > 0).mean()) if len(x) else np.nan,
                     "development_periods": len(x)})
    table = pd.DataFrame(rows).sort_values("development_icir", key=lambda s: s.abs(),
                                           ascending=False).reset_index(drop=True)
    dev = ic.loc[ic.index <= pd.Timestamp(cfg["development_end"])]
    corr = dev.corr(method="spearman")
    keep, dropped = [], {}
    for _, row in table.iterrows():
        name = row["factor"]
        if not abs(row["development_icir"]) >= cfg["alpha_icir_min"]:
            continue
        clash = next((k for k in keep if abs(corr.loc[name, k]) > cfg["alpha_corr_max"]), None)
        if clash is not None:
            dropped[name] = {"correlated_with": clash, "correlation": float(corr.loc[name, clash])}
            continue
        keep.append(name)
    table = table.assign(selected=table["factor"].isin(keep))
    return table, keep, dropped


# ---------------------------------------------------------------- 信号
def build_signals_with_alpha(bundle, cfg: dict, composite: pd.DataFrame) -> list[Signal]:
    """在既有四因子上追加合成 Alpha 因子，其余流程与原实现保持一致。"""
    base = research.build_signals(bundle, cfg)
    out = []
    for s in base:
        extra = composite.iloc[s.index].to_numpy(dtype=float)
        raw = np.column_stack([s.raw, extra])
        eligible = s.eligible & np.isfinite(extra)
        z = preprocess(raw, eligible, cfg)
        out.append(Signal(s.index, s.date, s.execute_index, s.eligible, z,
                          s.adv, raw, s.volatility))
    return out


def alpha_weights(cfg: dict, alpha_weight: float) -> np.ndarray:
    """把既有四个基础因子的权重按比例压缩，腾出 alpha_weight 给合成因子。"""
    base = np.array([cfg["research_factor_weights"][f] for f in BASE_FACTORS], dtype=float)
    base = base / base.sum() * (1.0 - alpha_weight)
    return np.r_[base, alpha_weight]


# ---------------------------------------------------------------- 主流程
def _spec(cfg: dict, name: str, weights: np.ndarray) -> dict:
    """沿用既有 spec 结构，仅替换权重向量。"""
    return {"strategy": name, "weights": weights, "allocation": "equal",
            "model": None, "risk_budget": False, "initial_capital": 0,
            "holdings": cfg["main_holdings"], "buffer": cfg["buffer_multiple"],
            "cost_bps": cfg["one_way_cost_bps"], "terminal": "zero"}


def _periods(cfg: dict) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    return {"development": (pd.Timestamp(cfg["backtest_start"]), pd.Timestamp(cfg["development_end"])),
            "holdout": (pd.Timestamp(cfg["holdout_start"]), pd.Timestamp(cfg["backtest_end"])),
            "full": (pd.Timestamp(cfg["backtest_start"]), pd.Timestamp(cfg["backtest_end"]))}


def study(cfg: dict, output: Path) -> dict:
    log("Loading bundle and supplementary OHLC...")
    bundle = load_bundle(cfg)
    ohlc = load_ohlc(bundle, cfg)

    log("Computing Alpha101 candidates...")
    cache_dir = output / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{bundle.dates[-1]:%Y%m%d}_{len(bundle.dates)}_{len(bundle.codes)}"
    cached = {name: cache_dir / f"{name}_{tag}.parquet" for name in CANDIDATES}
    if all(path.exists() for path in cached.values()):
        factors = {name: pd.read_parquet(path) for name, path in cached.items()}
    else:
        factors = candidate_factors(bundle, ohlc)
        for name, path in cached.items():
            factors[name].to_parquet(path)
    signal_indices = month_ends(bundle.dates)

    log("Measuring monthly IC...")
    ic = pd.DataFrame({name: monthly_ic(frame, bundle, signal_indices)
                       for name, frame in factors.items()})
    table, keep, dropped = select_factors(ic, cfg)
    if not keep:
        raise ValueError("No Alpha101 factor passed the development-period screen")
    log(f"Selected {len(keep)} factors: {', '.join(keep)}")

    rows = table.set_index("factor")
    weights, composite = {}, None
    for name in keep:
        icir = float(rows.loc[name, "development_icir"])
        direction, w = float(np.sign(icir)), abs(icir)
        weights[name] = {"direction": direction, "weight": w}
        z = _standardize(factors[name], cfg).to_numpy(dtype=float)
        term = direction * w * np.where(np.isfinite(z), z, 0.0)
        composite = term if composite is None else composite + term
    composite = composite / sum(v["weight"] for v in weights.values())
    composite = pd.DataFrame(composite, index=bundle.dates, columns=bundle.codes)
    composite = composite.rolling(cfg["alpha_smoothing_days"],
                                  min_periods=max(2, cfg["alpha_smoothing_days"] // 3)).mean()

    log("Building signals (four base factors + composite)...")
    signals = build_signals_with_alpha(bundle, cfg, composite)
    valid = [s for s in signals if s.execute_index is not None]
    masks = {s.execute_index: trade_masks(bundle, s.execute_index, cfg) for s in valid}

    # 让 simulate 的暴露统计认识新增因子：此时 base signals 已构造完毕
    if ALPHA_NAME not in FACTORS:
        FACTORS.append(ALPHA_NAME)

    base4 = np.array([cfg["baseline_factor_weights"].get(f, 0.0) for f in BASE_FACTORS], dtype=float)
    research4 = np.array([cfg["research_factor_weights"].get(f, 0.0) for f in BASE_FACTORS], dtype=float)
    research4 = research4 / research4.sum()

    specs = [_spec(cfg, "baseline_value_size", np.r_[base4, 0.0]),
             _spec(cfg, "research_four_factor", np.r_[research4, 0.0])]
    for alpha_weight in cfg["alpha_weight_scenarios"]:
        specs.append(_spec(cfg, f"alpha101_{alpha_weight:.2f}",
                           alpha_weights(cfg, alpha_weight)))

    overview, daily_all = [], []
    for spec in specs:
        log(f"Simulating {spec['strategy']} ...")
        run = research.simulate(bundle, signals, spec, cfg, masks, {})
        daily = run["daily"].copy()
        daily_all.append(daily)
        rebal = run["rebalances"]
        turnover = float(rebal["one_way_turnover"].mean()) if len(rebal) else np.nan
        # 基准是价格指数，必须先转成日收益率再与组合比较
        bench_prices = pd.Series(bundle.benchmark.to_numpy(dtype=float), index=bundle.dates)
        benchmark = bench_prices.pct_change().reindex(daily["date"]).to_numpy(dtype=float)
        for label, (lo, hi) in _periods(cfg).items():
            sel = (daily["date"] >= lo) & (daily["date"] <= hi)
            rets = daily.loc[sel, "return_net"].to_numpy(dtype=float)
            bm = benchmark[sel.to_numpy()]
            ok = np.isfinite(bm)
            stats = performance(rets[ok], bm[ok])
            bm_ok = bm[ok]
            n = len(rets[ok])
            bm_total = float(np.prod(1 + bm_ok) - 1) if n else np.nan
            bm_ann = (1 + bm_total) ** (252 / n) - 1 if n and bm_total > -1 else np.nan
            row = {"strategy": spec["strategy"], "period": label, "observations": n,
                   "annualized_return": stats.get("annualized_return"),
                   "annualized_volatility": stats.get("annualized_volatility"),
                   "sharpe_rf0": stats.get("sharpe_rf0"),
                   "max_drawdown": stats.get("max_drawdown"),
                   "total_return": stats.get("total_return"),
                   "benchmark_annualized_return": bm_ann,
                   "annualized_excess": (stats.get("annualized_return") - bm_ann)
                   if np.isfinite(bm_ann) else np.nan,
                   "mean_one_way_turnover": turnover}
            overview.append(row)
        # 单期超额与跟踪误差
        for label, (lo, hi) in _periods(cfg).items():
            sel = (daily["date"] >= lo) & (daily["date"] <= hi)
            rets = daily.loc[sel, "return_net"].to_numpy(dtype=float)
            bm = benchmark[sel.to_numpy()]
            ok = np.isfinite(bm)
            active = rets[ok] - bm[ok]
            idx = [i for i, row in enumerate(overview)
                   if row["strategy"] == spec["strategy"] and row["period"] == label]
            if idx:
                overview[idx[0]]["tracking_error"] = float(np.std(active, ddof=1) * np.sqrt(252))
                overview[idx[0]]["information_ratio"] = (
                    float(np.mean(active) * 252 / (np.std(active, ddof=1) * np.sqrt(252)))
                    if np.std(active, ddof=1) > 0 else np.nan)

    ov = pd.DataFrame(overview)
    ov.to_csv(output / "study_overview.csv", index=False, encoding="utf-8-sig")
    pd.concat(daily_all, ignore_index=True).to_csv(output / "daily_nav.csv",
                                                   index=False, encoding="utf-8-sig")
    table.to_csv(output / "factor_selection.csv", index=False, encoding="utf-8-sig")
    ic.to_csv(output / "factor_ic.csv", encoding="utf-8-sig")

    holdout = ov[ov.period == "holdout"].set_index("strategy")
    base_row = holdout.loc["research_four_factor"] if "research_four_factor" in holdout.index else None
    best = holdout.sort_values("information_ratio", ascending=False).index[0] if len(holdout) else None
    payload = {
        "complete": True,
        "alpha_factors_selected": keep,
        "alpha_factor_weights": weights,
        "alpha_factors_dropped_for_correlation": dropped,
        "smoothing_days": cfg["alpha_smoothing_days"],
        "alpha_weight_scenarios": cfg["alpha_weight_scenarios"],
        "holdout_information_ratio": {k: float(v) for k, v in
                                      holdout["information_ratio"].items()},
        "best_holdout_strategy": best,
        "research_four_factor_ir": float(base_row["information_ratio"]) if base_row is not None else None,
        "caveats": [
            "OHLC 来自公开行情接口补充，收益率与净值仍用课程数据的收盘价乘复权因子。",
            "开发期（2018-2020）用于因子筛选与权重设定，持有期（2021-2025）只用于评价。",
            "因子筛选的 ICIR 门槛与相关性上限由配置给出，未做多重检验校正。",
        ],
    }
    write_json(output / "validation.json", payload)
    log(f"Results saved to {output}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--benchmark-path", type=Path)
    ap.add_argument("--output-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results_alpha101")
    args = ap.parse_args()
    cfg = load_config(args.config, args.data_dir, args.benchmark_path)
    cfg = {**ALPHA_DEFAULTS, **cfg}
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "validation.json", {"complete": False})
    study(cfg, output)


if __name__ == "__main__":
    main()
