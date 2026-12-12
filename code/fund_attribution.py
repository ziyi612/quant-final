"""把联合账户相对持有现金的年化对数收益差分为黄金、国债和股票三部分。

先运行 python run.py --reserve，然后运行 python code/fund_attribution.py
按股基各自成交金额扣去单边费用，前收盘持仓取得除息日权益。第二天只可能在开盘补买。
使用 log(1+r)/r 将当日各资产损益按同一比例转换为对数收益贡献，跨日相加后按 252 日年化。
三部分之和为年化对数收益差，不等于复合年化收益率之差。股票部分包含占用现金带来的改变。
只处理保存逐日账和成交记录的普通账户。带额外冲击费用的 tight 不按比例拆分。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import funds
from research import save_csv


KEY = ["market", "sample", "start_year", "cost_bps"]


def decompose(d, t, f, fee):
    days = pd.DatetimeIndex(d.date)
    ix = f.dates.get_indexer(days)
    if (not len(t) or not len(ix) or ix[0] <= 0 or (np.diff(ix) != 1).any()
            or not t.date.is_unique or t.date.iat[0] != days[0]
            or not t.date.isin(days).all() or not t.completion.isin(days).all()
            or not np.array_equal(days.get_indexer(t.date)+1, days.get_indexer(t.completion))
            or t.date.isin(t.completion).any()):
        raise ValueError("Invalid dates or overlapping trades")
    first, second = days.isin(t.date), days.isin(t.completion)
    close = d[["gold", "bond"]].to_numpy()
    prior = np.vstack([np.zeros(2), close[:-1]])
    ratio = f.price[ix]/f.price[ix-1]
    delta = close-prior*ratio
    if ((delta[second] < -1e-9).any() or (np.abs(delta[~(first | second)]) > 1e-9).any()):
        raise ArithmeticError("Unexpected fund sale or off-schedule holding change")
    # 首日按收盘、补单按开盘计算实际买入成本。无交易日忽略 CSV 舍入差异。
    traded = np.zeros_like(delta)
    traded[first] = delta[first]
    traded[second] = np.maximum(0., delta[second])*f.opening[ix[second]]/ratio[second]
    if ((np.maximum(traded, 0.).sum(1) > d.bought+1e-9).any()
            or (np.maximum(-traded, 0.).sum(1) > d.sold+1e-9).any()):
        raise ArithmeticError("Fund trades exceed portfolio turnover")
    income = prior*f.income[ix]/f.price[ix-1]
    np.testing.assert_allclose(income.sum(1), d.entitlement, atol=1e-9, rtol=0)
    np.testing.assert_allclose((d.bought+d.sold)*fee, d.trading_cost, atol=1e-9, rtol=0)
    fee_funds = np.abs(traded)*fee
    pnl = close-prior-traded+income-fee_funds
    equity = (d.stocks.diff().fillna(d.stocks.iat[0])+d.sold-d.bought+traded.sum(1)
              -d.trading_cost+fee_funds.sum(1))
    np.testing.assert_allclose(equity+pnl.sum(1), d.nav-d.prior, atol=1e-9, rtol=0)
    r = d.return_net.to_numpy()
    link = np.divide(np.log1p(r), r, out=np.ones(len(r)), where=r != 0)/d.prior.to_numpy()
    pieces = (np.column_stack([pnl, equity])*link[:, None]).sum(0)*252/len(r)
    total = np.log(d.nav.iat[-1]/d.prior.iat[0])*252/len(r)
    np.testing.assert_allclose(pieces.sum(), total, atol=1e-9, rtol=0)
    return pieces


def attribute(daily, orders, series):
    daily = daily[daily.rule.isin(orders.rule.unique()) & daily["sample"].ne("tight")]
    events = orders.groupby(KEY+["rule"])
    rows = []
    for tag, group in daily.groupby(KEY):
        results = {}
        for name, d in group.groupby("rule"):
            t = events.get_group((*tag, name))
            results[name] = decompose(d, t, series, tag[-1]/10000)
        if set(results) != {"reserve", "static", "neighbors", "gold", "bond"}:
            raise ValueError("Incomplete fund comparisons")
        base = results.pop("neighbors")
        np.testing.assert_allclose(base[:2], 0., atol=1e-10, rtol=0)
        for rule, values in results.items():
            g, b, s = values-base
            rows.append(dict(zip(KEY, tag, strict=True), rule=rule, reference="neighbors",
                             gold=g, bond=b, stocks=s, annual_log_gap=g+b+s))
    if not rows:
        raise ValueError("No comparable records")
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root/"data")
    parser.add_argument("--output-dir", type=Path, default=root/"results_reserve")
    args = parser.parse_args()
    out = args.output_dir
    series = funds.read(args.data_dir)
    for prefix in ("", "tenth_"):
        daily = pd.read_csv(out/(prefix+"daily.csv"), parse_dates=["date"])
        orders = pd.read_csv(out/(prefix+"orders.csv"), parse_dates=["date", "completion"])
        frame = attribute(daily, orders, series)
        save_csv(frame, out/(prefix+"fund_attribution.csv"))
        print(prefix+"fund_attribution.csv", len(frame))


if __name__ == "__main__":
    main()
