"""检验不完整成交额窗口造成的滞留仓位。该情景在发现跨年仓位集中后提出。

原始比较要求信号日前连续 20 个交易日都有正成交额，否则该月交易上限为零。
对照情景只放宽不合格存量股的退出条件。另取日线库中明确停牌的交易日计零，
其他日必须有正成交额，分母仍为 20。记录缺失、全月停牌或首日无法卖出时继续持有。
原始入选资格、打分、交易顺序、单边费用和参与上限不变。两套结果并列披露。

仅重建时需要原始库
    python code/liquidation.py pack bars.sqlite data data/exit.npz
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

import research as r
from adaptive import Forecast, peer_score
from continuation import extend_bundle, read_extension, readonly
from followup import extend
from market_data import dated_rows, describe, load_bundle
from replication import summarize
from robustness import CANDIDATE, CONTROL
from settlement import replay, second_prices
from transfer import START


def market_inputs(data, market):
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=START)
    if market == "sh":
        old = load_bundle(cfg)
        supplement = read_extension(data/"forward.npz", old)
        panel = extend_bundle(old, supplement, len(old.dates)-1)
        auctions = second_prices(data/"auctions.npz", market, panel)
        adv = None
    else:
        panel, adv, auctions = extend(data)
    signals = [s for s in r.build_signals(panel, cfg, adv20=adv) if s.execute_index is not None]
    return panel, signals, auctions


def exit_mean(rows):
    """20 个交易日的日均额，单位为千元。清楚标记的停牌日才计零。"""
    if len(rows) != 20:
        return 0.
    amount, halts = 0., 0
    for flag, volume, traded in rows:
        if flag == 0 and not volume and not traded:
            halts += 1
        elif (flag == 1 and (volume or 0) > 0 and (traded or 0) > 0
              and np.isfinite(traded) and np.isfinite(volume)):
            amount += traded
        else:
            return 0.
    return amount / 20000 if 0 < halts < 20 else 0.


def pack(bars, data, destination):
    """补充所有相关股票的月末限额，不根据历史是否持仓或事后盈亏筛选。"""
    result = {}
    sql = ("SELECT date,tradestatus,volume,amount FROM daily_bars "
           "WHERE code=? AND adjustflag='3' AND date BETWEEN ? AND ? ORDER BY date")
    with closing(readonly(bars)) as db:
        for market in ("sh", "sz"):
            b, signals, _ = market_inputs(data, market)
            dates = np.array([s.date for s in signals], dtype="datetime64[D]")
            days = b.dates.strftime("%Y-%m-%d").to_numpy()
            missing = np.stack([~np.isfinite(s.adv) for s in signals])
            missing &= (b.ipo <= dates[:, None]) & ~(b.out <= dates[:, None])
            extra = np.zeros(missing.shape)
            for i, j in zip(*np.nonzero(missing)):
                k = signals[i].index
                symbol = market+"."+b.codes[j][:6]
                period = days[k-19:k+1]
                rows = dated_rows(db, sql, symbol, period[0], period[-1])
                if [row[0] for row in rows] == period.tolist():
                    extra[i, j] = exit_mean([row[1:] for row in rows])
            result[market+"_dates"] = dates
            result[market+"_codes"] = b.codes
            result[market+"_adv"] = extra
            print(market, "partial windows", int((extra > 0).sum()), flush=True)
    np.savez_compressed(destination, **result)


def alternative(signals, extra):
    """保留原来全部因子、入选掩码和评分。只有原本无额度的截面外股票可补充卖出额度。"""
    if (extra.shape != (len(signals), len(signals[0].eligible)) or not np.isfinite(extra).all()
            or (extra < 0).any()):
        raise ValueError("Invalid exit liquidity panel")
    updated = []
    for s, row in zip(signals, extra):
        use = row > 0
        if (use & (s.eligible | np.isfinite(s.adv))).any():
            raise ValueError("Exit-only liquidity cannot change eligibility or an existing limit")
        updated.append(replace(s, adv=np.where(use, row, s.adv)))
    return updated


def exit_sales(b, signals, extra, positions, final, start, capital, participation):
    """按信号日之后两次实际持仓变化核对补充额度，不能买入，也不能把退出损失当作卖出。"""
    events = []
    for s, row in zip(signals, extra, strict=True):
        i = s.execute_index
        j = i-start
        before, after = positions[j], positions[j+1]
        following = positions[j+2] if j+2 < len(positions) else final[0]
        scope = row > 0
        if ((after > before+1e-12) & scope).any() or ((following > after+1e-12) & scope).any():
            raise ArithmeticError("An exit-only allowance was used for buying")
        ended = b.out <= np.datetime64(b.dates[i].date())
        for k in np.flatnonzero(scope & (before > 0)):
            proceeds = (before[k]-after[k])*b.marks[i, k] if not ended[k] else 0.
            cap = row[k]*1000*participation
            if proceeds*capital > cap+1e-5:
                raise ArithmeticError("Supplementary sale exceeded its limit")
            events.append({"signal_date": s.date, "date": b.dates[i], "code": b.codes[k],
                           "prior_units": before[k], "next_units": after[k], "ended": ended[k],
                           "mark": b.marks[i, k], "sale": proceeds, "adv_thousand": row[k],
                           "limit_rmb": cap})
    return pd.DataFrame(events)


def simulate_market(data, market):
    panel, signals, prices = market_inputs(data, market)
    with np.load(data/"exit.npz", allow_pickle=False) as x:
        if (not np.array_equal(x[market+"_codes"], panel.codes)
                or not np.array_equal(x[market+"_dates"], np.asarray([s.date for s in signals], "datetime64[D]"))):
            raise ValueError("Misaligned exit allowances")
        extra = x[market+"_adv"]
    adjusted = alternative(signals, extra)
    forecasts = {s.index: Forecast({"peer5": peer_score(panel, s)}, {}, np.nan) for s in signals}
    specs = {s["strategy"]: s for s in r.make_specs(r.DEFAULT_CONFIG)}
    periods = np.array([s.date.year*100+s.date.month for s in signals])
    subsets = {"earlier": periods < 201712, "course": (periods >= 201712) & (periods < 202512),
               "carry": periods >= 202512, "cash": periods >= 202512}
    stop = {"earlier": "2017-12-31", "course": "2025-12-31"}
    summary, paths, sales = [], [], []

    def run(spec, sample, policy, initial=None):
        use = policy != "original"
        mask = subsets[sample]
        cohort = [s for s, keep in zip(adjusted if use else signals, mask) if keep]
        first = cohort[0].execute_index
        cfg = dict(r.DEFAULT_CONFIG, backtest_start=str(panel.dates[first].date()),
                   backtest_end=stop.get(sample, str(panel.dates[-1].date())))
        positions = []
        d, t, state = replay(panel, cohort, forecasts, spec, cfg, prices, "next_open", initial,
                             opening_positions=positions)
        keys = {"market": market, "sample": sample, "strategy": spec["strategy"], "policy": policy}
        d["largest_prior_weight"] = [np.max(held*panel.marks[first+j-1])/d.prior.iat[j]
                                     for j, held in enumerate(positions)]
        if use:
            orders = exit_sales(panel, cohort, extra[mask], positions, state, first,
                                spec["initial_capital"], cfg["capacity_participation"])
            if not orders.empty:
                sales.append(orders.assign(**keys))
        short = sample in ("carry", "cash")
        summary.append({**keys, **summarize(d, t, panel, cfg, initial is None, short),
                        "largest_prior_weight": d.largest_prior_weight.max()})
        paths.append(d.assign(**keys))
        return state

    for name in (CONTROL, CANDIDATE):
        spec = specs[name]
        for policy in ("original", "halt_zero"):
            run(spec, "earlier", policy)
            state = run(spec, "course", policy)
            run(spec, "carry", policy, state)
            run(spec, "cash", policy)
            if policy == "original":
                # 固定原年末持仓、份额和现金，只在 2026 年改变退出规则。
                run(spec, "carry", "same_start", state)
    return pd.DataFrame(summary), pd.concat(paths, ignore_index=True), pd.concat(sales, ignore_index=True)


def study(output, data):
    runs = [simulate_market(data, market) for market in ("sh", "sz")]
    for stem, items in zip(("comparison", "daily", "orders"), zip(*runs)):
        r.save_csv(pd.concat(items, ignore_index=True), output/f"exit_{stem}.csv")
    r.write_json(output/"exit.json", {"input": describe(data/"exit.npz"),
                 "scope": "Post-hoc liquidity sensitivity after reviewing later Shenzhen positions. "
                          "No observation in this stress test is an untouched holdout.",
                 "original": "Require 20 positive trading amounts for every order.",
                 "halt_zero": "Only for exits, count confirmed halts at zero in the 20-session mean.",
                 "same_start": "Start from original year-end holdings and allow the alternative exits in 2026."})


def audit(root, expected, params):
    """匹配原始 16 条净值路径，独立核算退出成交、现金、费用与延续持仓起点。"""
    import json
    if json.loads((root/"exit.json").read_text(encoding="utf8"))["input"] != expected:
        raise ValueError("Changed exit allowances")
    keys = ["market", "sample", "strategy", "policy"]
    summary = pd.read_csv(root/"exit_comparison.csv")
    daily = pd.read_csv(root/"exit_daily.csv", parse_dates=["date"])
    sales = pd.read_csv(root/"exit_orders.csv", parse_dates=["date", "signal_date"])
    old = pd.read_csv(root/"settlement_daily.csv", parse_dates=["date"])
    later = pd.read_csv(root/"followup_daily.csv", parse_dates=["date"])
    original = pd.concat([old, later[later.coverage.eq("as_observed")].assign(market="sz")])
    original = original[original.cost_bps.eq(BPS) & original.execution.eq("next_open")
                        & original.strategy.isin([CANDIDATE, CONTROL])]
    reference = dict(iter(original.groupby(keys[:3])))
    paths = dict(iter(daily.groupby(keys)))
    targets = {(*k, kind) for k in reference for kind in ("original", "halt_zero")}
    targets.update((*k, "same_start") for k in reference if k[1] == "carry")
    detail = summary.set_index(keys)
    if (len(reference) != 16 or set(paths) != targets or set(detail.index) != targets
            or not detail.index.is_unique or not np.isfinite(daily.select_dtypes("number")).all().all()
            or (daily[["cash", "reserved", "sold", "bought", "largest_prior_weight"]] < -1e-10).any().any()
            or (daily.largest_prior_weight > 1+1e-10).any() or (daily.nav <= 0).any()
            or (summary.max_participation > params["capacity_participation"]+1e-10).any()):
        raise ArithmeticError("Incomplete or invalid exit comparison")
    check_sales(sales, daily, params)
    annual = params["annual_trading_days"]
    max_error = 0.
    for key, d in paths.items():
        market, sample, name, policy = key
        ref, row = reference[key[:3]], detail.loc[key]
        if not np.array_equal(d.date, ref.date) or len(d) != row.observations:
            raise ValueError("Exit comparison calendar changed")
        if policy == "original":
            cols = ["prior", "nav", "cash", "bought", "sold", "trading_cost"]
            np.testing.assert_allclose(d[cols], ref[cols], rtol=0, atol=1e-9)
            max_error = max(max_error, float(np.max(abs(d.nav.to_numpy()-ref.nav.to_numpy()))))
        start, cash = 1., 1.
        if sample == "carry":
            base_policy = "original" if policy == "same_start" else policy
            prior = paths[market, "course", name, base_policy].iloc[-1]
            start, cash = prior.nav, prior.cash
        rate = params["one_way_cost_bps"]/10000
        fees = (d.sold+d.bought)*rate
        nav = d.nav.to_numpy()
        if (d.bought*(1+rate) > d.reserved+1e-10).any() or (d.reserved > d.cash_before+1e-10).any():
            raise ArithmeticError("Unfunded buy in exit comparison")
        np.testing.assert_allclose(d.trading_cost, fees, rtol=0, atol=1e-10)
        np.testing.assert_allclose(d.cash_before, np.r_[cash, d.cash.iloc[:-1]], rtol=0, atol=1e-9)
        np.testing.assert_allclose(d.cash, d.cash_before+d.sold-d.bought-fees, rtol=0, atol=1e-9)
        np.testing.assert_allclose(nav, d.close_before_trades+d.intraday-fees, atol=1e-9, rtol=0)
        np.testing.assert_allclose(d.prior, np.r_[start, nav[:-1]], atol=1e-9, rtol=0)
        np.testing.assert_allclose(d.return_net, nav/d.prior-1, rtol=0, atol=1e-9)
        dd = nav/np.maximum.accumulate(np.r_[start, nav])[1:]-1
        np.testing.assert_allclose([row.starting_nav, row.ending_nav, row.total_return, row.max_drawdown,
                                    row.largest_prior_weight],
                                   [start, nav[-1], nav[-1]/start-1, dd.min(), d.largest_prior_weight.max()],
                                   rtol=0, atol=1e-9)
        if sample in ("carry", "cash"):
            if pd.notna(row.annualized_return):
                raise ValueError("Unexpected short-period CAGR")
        else:
            np.testing.assert_allclose(row.annualized_return, (nav[-1]/start)**(annual/len(nav))-1,
                                       rtol=0, atol=1e-9)
    return {"scenarios": len(summary), "matched_histories": len(reference), "max_original_nav_error": max_error,
            "extra_orders": len(sales), "extra_sales": int((sales.sale > 0).sum()), "passed": True}


def check_sales(sales, daily, params):
    """只允许额外卖出，按前一期已知的成交额约束，并与当日总回款核对。"""
    keys = ["market", "sample", "strategy", "policy", "date"]
    if (sales.empty or sales.isna().any().any() or sales.duplicated(keys+["code"]).any()
            or not sales.policy.isin(["same_start", "halt_zero"]).all()
            or sales.ended.dtype != bool or (sales.signal_date >= sales.date).any()
            or (sales.signal_date.dt.to_period("M")+1 != sales.date.dt.to_period("M")).any()
            or not np.isfinite(sales.select_dtypes("number")).all().all()
            or (sales[["prior_units", "adv_thousand", "limit_rmb"]] <= 0).any().any()
            or (sales[["sale", "next_units", "mark"]] < 0).any().any()
            or (sales.next_units > sales.prior_units+1e-12).any()
            or (sales.sale*params["initial_capital_rmb"] > sales.limit_rmb*(1+1e-9)).any()):
        raise ValueError("Invalid sell-only trade")
    np.testing.assert_allclose(sales.limit_rmb, sales.adv_thousand*1000*params["capacity_participation"],
                               rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(sales.sale, np.where(sales.ended, 0., (sales.prior_units-sales.next_units)*sales.mark),
                               rtol=0, atol=1e-10)
    extra = sales.groupby(keys).sale.sum()
    first = daily.loc[~daily.assign(month=daily.date.dt.to_period("M")).duplicated(keys[:-1]+["month"])]
    total = first.set_index(keys).sold.reindex(extra.index)
    if total.isna().any() or (extra > total+1e-10).any():
        raise ValueError("Supplementary sale not in first-close proceeds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("pack")
    for key in ("bars", "data", "destination"):
        create.add_argument(key, type=Path)
    verify = commands.add_parser("check")
    for key in ("output", "data"):
        verify.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.bars, args.data, args.destination)
    else:
        print("Testing exits after suspensions without changing eligible stocks...", flush=True)
        study(args.output, args.data)
