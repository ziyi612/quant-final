"""独立检查期末候选篮子。只在首日收盘建仓，之后不换股，不把它当作月度策略回测。

可选重建命令只读日线库、课程指数和股票清单。正式回测直接使用 forward.npz。
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive import trade_limits
from market_data import describe

AS_OF = "2025-12-31"
END = "2026-06-04"


def pack(database: Path, raw: Path, pool: Path, destination: Path) -> None:
    """仅提取信号日股票池的日涨跌幅、建仓所需标志和指数，排除账户与采集记录。"""
    factors = pd.read_csv(pool, usecols=["signal_date", "code"])
    codes = factors.loc[factors.signal_date == AS_OF, "code"].to_numpy(dtype=str)
    if not len(codes) or len(np.unique(codes)) != len(codes):
        raise ValueError("Invalid frozen universe")
    benchmark = pd.read_csv(raw / "csi300_daily.csv", index_col="date").close
    benchmark = benchmark.loc[(benchmark.index > AS_OF) & (benchmark.index <= END)]
    if benchmark.index.has_duplicates or not benchmark.index.is_monotonic_increasing:
        raise ValueError("Invalid benchmark calendar")
    metadata = pd.read_csv(raw / "sse_stock_basic.csv", index_col="code").outDate
    returns = np.zeros((len(codes), len(benchmark)), dtype=np.float64)
    tradable, st = np.zeros(len(codes), bool), np.zeros(len(codes), bool)
    dates = benchmark.index.to_list()
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        for j, code in enumerate(codes):
            symbol = "sh." + code[:6]
            rows = connection.execute(
                "SELECT date, pctChg, tradestatus, isST, volume FROM daily_bars "
                "WHERE code=? AND adjustflag='3' AND date>? AND date<=? ORDER BY date",
                (symbol, AS_OF, END)).fetchall()
            by_date = {row[0]: row[1:] for row in rows}
            terminal = metadata.loc[symbol]
            for i, day in enumerate(dates):
                if pd.notna(terminal) and day >= terminal:
                    # 与主回测相同，在记录的退市日将剩余价值归零。
                    returns[j, i] = -1.
                    break
                if day not in by_date:
                    raise ValueError(f"Unexplained missing quote for {symbol} on {day}")
                change, status, is_st, volume = by_date[day]
                if status not in (0, 1) or (status == 1 and change is None):
                    raise ValueError(f"Missing trading status or return for {symbol} on {day}")
                if status == 1:
                    returns[j, i] = change / 100
                if i == 0:
                    tradable[j] = status == 1 and (volume or 0) > 0
                    st[j] = is_st == 1
    finally:
        connection.close()
    np.savez_compressed(destination, codes=codes, dates=np.array(dates, dtype="datetime64[D]"),
                        returns=returns, entry_tradable=tradable, entry_st=st,
                        index_close=benchmark.to_numpy(float))


def check_forward(path: Path, candidates: dict[str, pd.DataFrame], cfg: dict,
                  output: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        codes = pd.Index(data["codes"])
        dates = pd.DatetimeIndex(data["dates"])
        daily, close = data["returns"], data["index_close"]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("database", "raw", "pool", "destination"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    pack(a.database, a.raw, a.pool, a.destination)
    print(describe(a.destination))
