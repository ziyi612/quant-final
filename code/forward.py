"""独立检查期末候选篮子。只在首日收盘建仓，之后不换股，不把它当作月度策略回测。

和按月换股检验共用 forward.npz。重建入口见 continuation.py。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import trade_limits
from market_data import describe

AS_OF = "2025-12-31"
END = "2026-06-04"


def check_forward(path: Path, candidates: dict[str, pd.DataFrame], cfg: dict,
                  output: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        codes = pd.Index(data["codes"])
        dates = pd.DatetimeIndex(data["dates"])
        daily, close = data["returns"], data["index_close"]
        if "terminal" in data.files:
            traded, st = data["amount"][0] > 0, data["is_st"][0] == 1
            terminal = data["terminal"]
            for j in np.flatnonzero(~np.isnat(terminal)):
                i = dates.searchsorted(pd.Timestamp(terminal[j]))
                if i < len(dates):
                    daily[j, i] = -1.
        else:
            traded, st = data["entry_tradable"], data["entry_st"]
    if (dates.empty or dates[0] <= pd.Timestamp(AS_OF) or dates.has_duplicates
            or not dates.is_monotonic_increasing or codes.has_duplicates
            or daily.shape != (len(codes), len(dates)) or not np.isfinite(daily).all()
            or (daily < -1).any() or not np.isfinite(close).all() or (close <= 0).any()):
        raise ValueError("Invalid forward data")
    benchmark = close / close[0]
    paths = {"date": dates, "benchmark": benchmark}
    rows = []
    for name, selected in candidates.items():
        idx = codes.get_indexer(selected.code)
        if (idx < 0).any() or selected.code.duplicated().any() or not selected.signal_date.eq(pd.Timestamp(AS_OF)).all():
            raise ValueError("Unmatched forward basket")
        target = selected.target_weight.to_numpy()
        if not np.isfinite(target).all() or (target < 0).any() or target.sum() > 1 + 1e-10:
            raise ValueError("Invalid forward target weights")
        # 每种选股方案从现金出发，采用同一笔初始资金、相同参与率和每边费率。
        star = selected.code.str.startswith(("688", "689")).to_numpy()
        limits = np.where(star, cfg["star_limit_proxy"],
                          np.where(st[idx], cfg["st_limit_proxy"], cfg["mainboard_limit_proxy"]))
        buyable = traded[idx].copy()
        if cfg["approximate_price_limit_filter"]:
            buyable &= daily[idx, 0] < limits
        budget = trade_limits(selected.adv_rmb_assumed.to_numpy() / 1000, cfg["initial_capital_rmb"],
                              cfg["capacity_participation"])
        purchases = np.where(buyable, np.minimum(budget, target), 0.)
        cost = cfg["one_way_cost_bps"] / 10000
        purchases /= max(1., purchases.sum() * (1 + cost))
        cash = 1 - purchases.sum() * (1 + cost)
        # 第一天的涨跌只用于判断能否成交，首日收益仅计建仓费用。
        relative_prices = np.cumprod(1 + daily[idx, 1:], axis=1)
        nav = cash + np.r_[purchases.sum(), purchases @ relative_prices]
        np.testing.assert_allclose(nav[0], 1 - purchases.sum() * cost, atol=1e-12)
        paths[name] = nav
        rows.append({"strategy": name, "signal_date": AS_OF, "execution_date": dates[0],
                     "end_date": dates[-1], "observations": len(dates), "return_intervals": len(dates)-1,
                     "holdings": int((purchases > 0).sum()), "initial_equity": purchases.sum(),
                     "cash": cash, "entry_cost": purchases.sum() * cost,
                     "total_return": nav[-1]-1, "benchmark_return": benchmark[-1]-1,
                     "excess_return": nav[-1]-benchmark[-1],
                     "max_drawdown": (nav / np.maximum.accumulate(np.r_[1., nav])[1:]-1).min()})
    pd.DataFrame(paths).to_csv(output / "forward_nav.csv", index=False, float_format="%.12g")
    pd.DataFrame(rows).to_csv(output / "forward_baskets.csv", index=False, float_format="%.12g")
    return {**describe(path), "universe": len(codes), "as_of": AS_OF, "observations": len(dates),
            "method": "Fixed basket from cash at next close, entry costs, no rotation or exit charge."}
