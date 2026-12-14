"""在同一选股、广度、交易与成本规则下比较风险预算的执行。

固定原有 18% 年化预算及 63、252 日窗口。只读信号日及以前的收益。看到旧时段
回撤后增设的研究，对所有已知时段一并披露，不能把这些结果当作全新的样本外验证。

对于中心化日收益矩阵 X 与多头权重 w，把 X 的正部 P 和负部 N 分开，
X = P - N。经验方差正比于 ||Pw - Nw||²。因 Pw 和 Nw 逐项非负，可用
||Pw||² + ||Nw||² 作上界。上界对每只股票的权重单调，减少任一多头不会增加上界。
它约束过去两段窗口的估计，不能保证将来波动或最大回撤。

inventory 在同一上界中加入按信号日成交额度仍无法卖出的旧仓。按原目标共同缩放，
取满足总仓位和两个风险上限的最大比例。即使全部取消买入仍不达标时，只下卖单，
单列不可行情形。recheck 在首日收盘看见成交后，用同一信号窗口和剩余风险额度缩量补买。
预算中旧仓按首日收盘估值，新买单按最高允许金额预留。隔夜波动和部分成交会使实际仓位偏离计划。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import research as r
from adaptive import Forecast, peer_score
from history import BOUNDARY, FIRST, LAST, MARKETS, load as load_history
from liquidation import market_inputs
from market_data import describe
from robustness import CANDIDATE
from settlement import replay
from trading_cost import COSTS

POLICIES = ("original", "volatility", "split", "inventory", "recheck")
KEYS = ["market", "sample", "policy", "cost_bps"]
SAMPLES = ("archive", "bridge", "earlier", "course", "carry", "cash")
LONG = ("archive", "earlier", "course")


def risk_matrices(prices, annual, windows):
    """正负分开前后共用样本均值、自由度及年化尺度。"""
    if (not np.isfinite(prices).all() or (prices <= 0).any() or len(prices) <= max(windows)
            or min(windows) < 2 or annual <= 0):
        raise ValueError("Need positive prices and complete trailing risk windows")
    returns = prices[1:]/prices[:-1]-1
    ordinary, split = [], []
    for n in windows:
        sample = returns[-n:]
        x = (sample-sample.mean(axis=0))*np.sqrt(annual/(n-1))
        pos, neg = np.maximum(x, 0.), np.maximum(-x, 0.)
        ordinary.append(x.T @ x)
        split.append(pos.T @ pos + neg.T @ neg)
    return np.stack(ordinary), np.stack(split)


def risks(matrices, w):
    return np.sqrt(np.maximum((matrices @ w) @ w, 0.))


def project(target, floor, matrices, budget):
    """按信号日估值。floor 只影响预算，后续委托仍按缩小后的理想持仓发出。"""
    if (not np.isfinite(target).all() or not np.isfinite(floor).all() or (target < 0).any()
            or (floor < 0).any() or target.shape != floor.shape or target.sum() > 1+1e-10
            or not np.isfinite(matrices).all() or (matrices < 0).any() or not 0 < budget < np.inf):
        raise ValueError("Expected long-only weights and nonnegative split matrices")
    gross = target.sum()

    def feasible(scale):
        planned = np.maximum(floor, target*scale)
        return planned.sum() <= gross+1e-12 and risks(matrices, planned).max() <= budget+1e-12

    if feasible(1.):
        return 1., True
    if not feasible(0.):
        return 0., False
    if not floor.any():
        return min(1., budget/risks(matrices, target).max()), True
    lo, hi = 0., 1.
    for _ in range(36):
        mid = (lo+hi)*.5
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo, True



def remaining_fraction(held, requested, matrices, fee, gross, budget):
    """以首日收盘净值为单位，新单按最高委托金额计，预扣买入费用。"""
    if (not np.isfinite(held).all() or not np.isfinite(requested).all()
            or not np.isfinite([fee, gross, budget]).all() or not np.isfinite(matrices).all()
            or min(fee, gross) < 0 or budget <= 0 or (held < 0).any() or (requested < 0).any()
            or (matrices < 0).any() or held.sum()+requested.sum()*(1+fee) > 1+1e-9):
        raise ValueError("Invalid or unfunded second order")
    cost = fee*requested.sum()

    def check(scale):
        weights = (held+scale*requested)/(1.-cost*scale)
        return weights.sum() <= gross+1e-12 and risks(matrices, weights).max() <= budget+1e-12

    if not check(0.):
        return 0., False
    if check(1.):
        return 1., True
    lo, hi = 0., 1.
    for _ in range(36):
        mid = (lo+hi)*.5
        if check(mid):
            lo = mid
        else:
            hi = mid
    return lo, True


class Budget:
    """结算器仅传入信号日前已知的价格、仓位与限额。"""
    def __init__(self, policy, cfg):
        if policy not in POLICIES:
            raise ValueError("Unknown portfolio risk policy")
        self.policy = policy
        self.annual = cfg["annual_trading_days"]
        self.budget = cfg["annual_risk_budget"]
        self.windows = (cfg["volatility_window"], cfg["history_window"])
        self.log = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        if len(history) != signal.index+1:
            raise ValueError("Risk projection requires prices ending at the signal")
        active = (target > 0) | (units > 0)
        prices = history[-max(self.windows)-1:, active]
        ordinary, split = risk_matrices(prices, self.annual, self.windows)
        held = units[active]*prices[-1]
        value = cash+held.sum()
        w = target[active]
        # 结算器卖单份额上界为成交额度 / 最高可成交价。跌停等另行在撮合时生效。
        floor = np.maximum(held-limits[active]/upper[active], 0.)/value
        current = held/value
        estimate = risks(ordinary, w).max()
        baseline = risks(split, w).max()
        allowed, feasible = 1., True
        if self.policy == "volatility" and estimate > self.budget:
            allowed = self.budget/estimate
        if self.policy in ("split", "inventory", "recheck"):
            obstacle = floor if self.policy in ("inventory", "recheck") else np.zeros_like(floor)
            allowed, feasible = project(w, obstacle, split, self.budget)
        attainable = np.maximum(floor, w*allowed)
        proposed_risk = risks(split, attainable)
        self.log.append({"signal_date": signal.date, "scale": allowed, "feasible": int(feasible),
                         "prior_stock_weight": current.sum(), "gross_budget": w.sum(),
                         "original_volatility": estimate, "original_bound": baseline,
                         "floor_weight": floor.sum(), "floor_bound": risks(split, floor).max(),
                         "planned_weight": attainable.sum(), "planned_bound": proposed_risk.max(),
                         "planned_short_bound": proposed_risk[0], "planned_long_bound": proposed_risk[1],
                         "planned_volatility": risks(ordinary, attainable).max()})
        self.pending = (active, split, w.sum())
        return target*allowed

    def after_close(self, units, mark, cash, order, fee):
        """只缩减已预留现金的补买委托。旧仓按首日收盘估值，隔夜波动仍会带来误差。"""
        from dataclasses import replace
        active, split, gross = self.pending
        if ((~active) & ((units > 0) | (order.units > 0))).any():
            raise ValueError("Second order introduces unscored securities")
        stock = units[active]*mark[active]
        nav = stock.sum()+cash
        held = stock/nav
        request = (order.units[active]*order.ceiling[active])/nav
        scale, possible = 1., True
        if self.policy == "recheck":
            scale, possible = remaining_fraction(held, request, split, fee, gross, self.budget)
        adjusted = (held+request*scale)/(1.-fee*request.sum()*scale)
        self.log[-1].update(first_close_bound=risks(split, held).max(), first_close_weight=held.sum(),
                            pending_weight=request.sum(), second_scale=scale, second_feasible=int(possible),
                            second_projected_bound=risks(split, adjusted).max(),
                            second_projected_weight=adjusted.sum())
        return replace(order, units=order.units*scale, reserve=order.reserve*scale)


def summarize(d, t, sample, cfg):
    nav = d.nav.to_numpy()
    ret = d.return_net.to_numpy()
    annual = cfg["annual_trading_days"]
    start = d.prior.iat[0]
    multiple = nav[-1]/start
    dd = nav/np.maximum.accumulate(np.r_[start, nav])[1:]-1
    long = sample in LONG
    return {"start": d.date.iat[0], "end": d.date.iat[-1], "observations": len(d), "rebalances": len(t),
            "starting_nav": start, "ending_nav": nav[-1], "total_return": multiple-1,
            "annualized_return": multiple**(annual/len(d))-1 if long else np.nan,
            "annualized_volatility": ret.std(ddof=1)*np.sqrt(annual) if long else np.nan,
            "sharpe_rf0": np.sqrt(annual)*ret.mean()/ret.std(ddof=1) if long else np.nan,
            "max_drawdown": dd.min(), "mean_stock_weight": (1-d.cash/d.nav).mean(),
            "mean_turnover": t.turnover.mean(), "reduced_months": int((t.scale < 1-1e-9).sum()),
            "infeasible_months": int((t.feasible == 0).sum()),
            "second_reductions": int(((t.second_scale < 1-1e-9) & (t.pending_weight > 1e-10)).sum()),
            "first_close_infeasible": int((t.second_feasible == 0).sum()),
            "over_budget_after_fills": int((t.realized_bound > cfg["annual_risk_budget"]+1e-9).sum())}


def post_fill_risk(panel, signals, trace, state, daily, cfg):
    """实际两日成交后的持仓权重。风险窗口仍止于信号日，用来分离成交偏差。"""
    rows = []
    start = signals[0].execute_index
    windows = (cfg["volatility_window"], cfg["history_window"])
    for s in signals:
        j = s.execute_index+1
        after = trace[j+1-start] if j+1-start < len(trace) else state[0]
        ids = after > 0
        prices = panel.marks[s.index-max(windows):s.index+1, ids]
        _, split = risk_matrices(prices, cfg["annual_trading_days"], windows)
        weights = panel.marks[j, ids]*after[ids]/daily.nav.iat[j-start]
        rows.append({"realized_bound": risks(split, weights).max(),
                     "realized_weight": weights.sum(), "largest_weight": weights.max(initial=0.)})
    return pd.DataFrame(rows)


def study_market(data, market, archive):
    cfg = dict(r.DEFAULT_CONFIG)
    if archive:
        panel, adv, prices = load_history(data/"history.npz", market)
        history = dict(cfg, backtest_start=FIRST, backtest_end=LAST)
        signals = [s for s in r.build_signals(panel, history, adv20=adv) if s.execute_index is not None]
        groups = [(signals, LAST, "archive", "bridge", BOUNDARY)]
    else:
        panel, signals, prices = market_inputs(data, market)
        end = str(panel.dates[-1].date())
        earlier = [s for s in signals if s.date < pd.Timestamp("2017-12-01")]
        course = [s for s in signals if s.date >= pd.Timestamp("2017-12-01")]
        cash = [s for s in signals if s.date >= pd.Timestamp("2025-12-01")]
        groups = [(earlier, "2017-12-31", "earlier", "earlier", pd.Timestamp("2018-01-01")),
                  (course, end, "course", "carry", pd.Timestamp("2026-01-01")),
                  (cash, end, "cash", "cash", pd.Timestamp("2026-01-01"))]
    forecasts = {s.index: Forecast({"peer5": peer_score(panel, s)}, {}, np.nan) for s in signals}
    spec = next(x for x in r.make_specs(cfg) if x["strategy"] == CANDIDATE)
    results, paths, orders = [], [], []
    for cohort, end, left, right, boundary in groups:
        first = str(panel.dates[cohort[0].execute_index].date())
        params = dict(cfg, backtest_start=first, backtest_end=end)
        for policy in POLICIES:
            for cost in COSTS:
                rule = Budget(policy, params)
                trace = []
                d, t, state = replay(panel, cohort, forecasts, dict(spec, cost_bps=cost), params, prices,
                                     "next_open", opening_positions=trace, target_rule=rule)
                risk = pd.DataFrame(rule.log)
                if not t.signal_date.equals(risk.signal_date):
                    raise ValueError("Risk record is not aligned with its signal")
                actual = post_fill_risk(panel, cohort, trace, state, d, params)
                t = pd.concat([t, risk.drop(columns="signal_date"), actual], axis=1)
                keys = {"market": market, "policy": policy, "cost_bps": cost}
                d = d.assign(**keys, sample=np.where(d.date < boundary, left, right))
                t = t.assign(**keys, sample=np.where(t.date < boundary, left, right))
                for sample, window in d.groupby("sample", sort=False):
                    logs = t[t["sample"].eq(sample)]
                    results.append({**keys, "sample": sample, **summarize(window, logs, sample, cfg)})
                paths.append(d)
                orders.append(t)
    return pd.DataFrame(results), pd.concat(paths, ignore_index=True), pd.concat(orders, ignore_index=True)


def study(output, data):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for market in MARKETS:
        for archive in (True, False):
            results.append(study_market(data, market, archive))
            print(f"{market} {'pre-2016' if archive else 'later'} risk replays completed.", flush=True)
    for name, records in zip(("comparison", "daily", "rebalances"), zip(*results)):
        r.save_csv(pd.concat(records, ignore_index=True), output/f"risk_{name}.csv")
    r.write_json(output/"risk.json", {
        "source": describe(Path(__file__)), "risk_budget": r.DEFAULT_CONFIG["annual_risk_budget"],
        "strategy": CANDIDATE, "execution": "next_open", "policies": list(POLICIES),
        "scope": "Exploratory analysis after inspecting the archive. No untouched holdout.",
        "planned_weight": "Pre-funding target plus old stock that cannot be sold under size limits.",
        "realized_bound": "Weights after two fills evaluated against pre-signal history, not realized volatility.",
        "matched": "Ex post equal volatility using cash at zero, no leverage, no additional fees.",
        "limits": "Estimated risk can exceed budget after fills. No guarantee of future volatility or drawdown."})


def references(root):
    """全流程中独立生成的原选股路径。保留每笔成交和现金用于逐日核对。"""
    archive = pd.read_csv(root/"history_daily.csv", parse_dates=["date"])
    regular = pd.read_csv(root/"settlement_daily.csv", parse_dates=["date"])
    later = pd.read_csv(root/"followup_daily.csv", parse_dates=["date"])
    later = later[later.coverage.eq("as_observed") & later.execution.eq("next_open")].assign(market="sz")
    joined = pd.concat([archive, regular[regular.execution.eq("next_open")], later], ignore_index=True)
    matched = joined[joined.strategy.eq(CANDIDATE)]
    return dict(iter(matched.groupby(["market", "sample", "cost_bps"])))


def risk_matched(daily, annual):
    """仅作事后归因。两条日收益都与零收益现金混合至较低波动水平，不放大任一路径。"""
    rows = []
    for (m, sample, fee), g in daily.groupby(["market", "sample", "cost_bps"]):
        panel = g.pivot(index="date", columns="policy", values="return_net")
        for policy in POLICIES[1:]:
            pair = panel[["original", policy]].to_numpy()
            std = pair.std(axis=0, ddof=1)
            if not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Degenerate risk comparison")
            scale = std.min()/std
            adjusted = pair*scale
            np.testing.assert_allclose(adjusted.std(axis=0, ddof=1), std.min(), atol=1e-11)
            nav = np.vstack([np.ones(2), np.cumprod(1+adjusted, axis=0)])
            drawdown = (nav/np.maximum.accumulate(nav, axis=0)-1).min(axis=0)
            returns = nav[-1]**(annual/len(pair) if sample in LONG else 1.)-1
            rows.append({"market": m, "sample": sample, "cost_bps": fee, "policy": policy,
                         "measure": "annualized" if sample in LONG else "total",
                         "original_multiplier": scale[0], "policy_multiplier": scale[1],
                         "matched_daily_std": std.min(), "original_return": returns[0],
                         "policy_return": returns[1], "difference": returns[1]-returns[0],
                         "original_drawdown": drawdown[0], "policy_drawdown": drawdown[1]})
    return pd.DataFrame(rows)


def check_projection(t, policy, cfg):
    """按导出的目标、最低持仓与首日余额复核风控约束及补单。"""
    budget = cfg["annual_risk_budget"]
    tol = 2e-9
    split = policy in ("inventory", "recheck")
    weights = ["scale", "second_scale", "target", "gross_budget", "floor_weight",
               "prior_stock_weight", "largest_weight", "realized_weight", "first_close_weight",
               "pending_weight", "second_projected_weight"]
    risks_used = ["floor_bound", "original_volatility", "original_bound", "planned_volatility",
                  "planned_bound", "planned_short_bound", "planned_long_bound", "first_close_bound",
                  "second_projected_bound", "realized_bound"]
    # planned_weight 是按可卖额度保留旧仓后、尚未按现金缩量的需求。原策略可能超过 100%。
    if (not t.feasible.isin([0, 1]).all() or not t.second_feasible.isin([0, 1]).all()
            or (t[weights+risks_used] < -tol).any().any() or (t[weights] > 1+tol).any().any()
            or (t.original_volatility > t.original_bound+tol).any()
            or (t.planned_volatility > t.planned_bound+tol).any()
            or (t.floor_weight > t.prior_stock_weight+tol).any()
            or (t.planned_weight+tol < np.maximum(t.target, t.floor_weight)).any()
            or (t.planned_weight > t.target+t.floor_weight+tol).any()
            or (t.planned_bound+tol < np.maximum(t.original_bound*t.scale, t.floor_bound)).any()
            or (t.planned_bound > t.original_bound*t.scale+t.floor_bound+tol).any()
            or (t.largest_weight > t.realized_weight+tol).any()
            or (t.max_participation > cfg["capacity_participation"]+tol).any()):
        raise ArithmeticError("Invalid exposure or risk bounds")
    np.testing.assert_allclose(t.target, t.gross_budget*t.scale, rtol=0, atol=tol)
    np.testing.assert_allclose(t.planned_bound, np.maximum(t.planned_short_bound, t.planned_long_bound),
                               rtol=0, atol=tol)
    if split:
        feasible = t.feasible.eq(1)
        possible = (t.floor_bound <= budget+tol) & (t.floor_weight <= t.gross_budget+tol)
        interior = feasible & t.scale.lt(1-tol)
        if (not feasible.equals(possible) or (t.loc[feasible, "planned_bound"] > budget+tol).any()
                or (t.loc[feasible, "planned_weight"] > t.gross_budget[feasible]+tol).any()
                or (t.loc[~feasible, ["scale", "first_buys", "second_buys"]] > tol).any().any()
                or (interior & (t.planned_bound < budget-tol) & (t.planned_weight < t.gross_budget-tol)).any()):
            raise ArithmeticError("Projected risk or gross constraint not satisfied")
    else:
        ordinary = t.original_volatility if policy == "volatility" else t.original_bound
        expected = np.ones(len(t)) if policy == "original" else budget/np.maximum(ordinary, budget)
        np.testing.assert_allclose(t.scale, expected, atol=tol, rtol=0)
        if (t.feasible != 1).any():
            raise ArithmeticError("Unexpected floor in unconstrained policy")
    added = t.pending_weight*t.second_scale
    gross = (t.first_close_weight+added)/(1.-t.cost_bps/10000*added)
    np.testing.assert_allclose(t.second_projected_weight, gross, atol=tol, rtol=0)
    if policy == "recheck":
        allowed = t.second_feasible.eq(1)
        possible = (t.first_close_bound <= budget+tol) & (t.first_close_weight <= t.gross_budget+tol)
        interior = allowed & t.second_scale.lt(1-tol)
        if (not allowed.equals(possible) or (t.loc[allowed, "second_projected_bound"] > budget+tol).any()
                or (t.loc[allowed, "second_projected_weight"] > t.gross_budget[allowed]+tol).any()
                or (t.loc[~allowed, ["second_scale", "second_buys"]] > tol).any().any()
                or (interior & (t.second_projected_bound < budget-tol)
                    & (t.second_projected_weight < t.gross_budget-tol)).any()):
            raise ArithmeticError("Unfunded or oversized second risk allocation")
    elif (t.second_scale != 1).any() or (t.second_feasible != 1).any():
        raise ArithmeticError("Unexpected second risk allocation")


def check_path(d, t, row, reference, start, cash, cfg):
    dates = pd.DatetimeIndex(d.date)
    first = np.flatnonzero(~dates.to_period("M").duplicated())
    if (not dates.equals(pd.DatetimeIndex(reference.date)) or not first.size or dates.has_duplicates
            or not np.array_equal(dates[first], t.date) or not np.array_equal(dates[first+1], t.completion)
            or not np.array_equal(dates[first[1:]-1], t.signal_date.iloc[1:])
            or t.signal_date.iat[0].to_period("M")+1 != dates[0].to_period("M")
            or row.start != dates[0] or row.end != dates[-1] or row.rebalances != len(t)
            or row.observations != len(d)):
        raise ValueError("Misaligned risk study calendar")
    rate = row.cost_bps/10000
    buy, sell = np.zeros(len(d)), np.zeros(len(d))
    buy[first], buy[first+1], sell[first] = t.first_buys, t.second_buys, t.first_sales
    cost = (buy+sell)*rate
    balances = cash+np.cumsum(sell-buy-cost)
    nav = d.nav.to_numpy()
    prior = np.r_[start, nav[:-1]]
    before = np.r_[cash, balances[:-1]]
    ret = nav/prior-1
    np.testing.assert_allclose(d[["bought", "sold", "trading_cost", "cash", "cash_before", "prior",
                                  "return_net", "nav"]],
                               np.column_stack([buy, sell, cost, balances, before, prior, ret,
                                                d.close_before_trades+d.intraday-cost]), atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(t.turnover, (buy[first]+buy[first+1]+sell[first])/(2*prior[first]),
                               atol=1e-9, rtol=0)
    np.testing.assert_allclose(t.prior_stock_weight, 1.-before[first]/prior[first], atol=1e-9, rtol=0)
    np.testing.assert_allclose(t.first_close_weight, 1.-balances[first]/nav[first], atol=1e-9, rtol=0)
    np.testing.assert_allclose(t.realized_weight, 1.-balances[first+1]/nav[first+1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(d.reserved.to_numpy()[first+1],
                               t.pending_weight*t.second_scale*(1+rate)*nav[first], atol=1e-9, rtol=0)
    mask = np.zeros(len(d), bool)
    mask[first+1] = True
    np.testing.assert_allclose(d.intraday.to_numpy()[~mask], 0., atol=1e-10)
    mask[first] = True
    np.testing.assert_allclose(d.reserved.to_numpy()[~mask], 0., atol=1e-10)
    if row.policy == "original":
        cols = ["nav", "cash", "trading_cost", "bought", "sold", "intraday", "holdings"]
        np.testing.assert_allclose(d[cols], reference[cols], rtol=0, atol=1e-9)
    annual = cfg["annual_trading_days"]
    long = row["sample"] in LONG
    dd = nav/np.maximum.accumulate(np.r_[start, nav])[1:]-1
    actual = [row.starting_nav, row.ending_nav, row.total_return, row.max_drawdown,
              row.mean_stock_weight, row.mean_turnover, row.annualized_return,
              row.annualized_volatility, row.sharpe_rf0]
    expected = [start, nav[-1], np.prod(1+ret)-1, dd.min(), (1-balances/nav).mean(), t.turnover.mean()]
    expected.extend([np.prod(1+ret)**(annual/len(d))-1, np.std(ret, ddof=1)*np.sqrt(annual),
                     np.sqrt(annual)*np.mean(ret)/np.std(ret, ddof=1)] if long else [np.nan]*3)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9, equal_nan=True)
    counts = [(t.scale < 1-1e-9).sum(), (t.feasible == 0).sum(), (t.second_feasible == 0).sum(),
              ((t.second_scale < 1-1e-9) & (t.pending_weight > 1e-10)).sum(),
              (t.realized_bound > cfg["annual_risk_budget"]+1e-9).sum()]
    np.testing.assert_array_equal([row.reduced_months, row.infeasible_months, row.first_close_infeasible,
                                   row.second_reductions, row.over_budget_after_fills], counts)
    return float(np.max(np.abs(balances-d.cash)))


def audit(root, params, source):
    info = json.loads((root/"risk.json").read_text(encoding="utf-8"))
    if info["source"]["sha256"] != source or info["risk_budget"] != params["annual_risk_budget"]:
        raise ValueError("Risk study source or parameters changed")
    table = pd.read_csv(root/"risk_comparison.csv", parse_dates=["start", "end"])
    daily = pd.read_csv(root/"risk_daily.csv", parse_dates=["date"])
    logs = pd.read_csv(root/"risk_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    paths, orders = dict(iter(daily.groupby(KEYS))), dict(iter(logs.groupby(KEYS)))
    reference = references(root)
    keys = {(m, s, policy, fee) for m in MARKETS for s in SAMPLES for policy in POLICIES for fee in COSTS}
    if (set(reference) != {(m, s, fee) for m, s, _, fee in keys}
            or set(paths) != keys or set(orders) != keys or set(table.set_index(KEYS).index) != keys
            or len(table) != len(keys) or any(t.isna().any().any()
            or not np.isfinite(t.select_dtypes("number")).all().all() for t in (daily, logs))):
        raise ValueError("Missing or invalid risk study paths")
    if ((daily[["cash", "cash_before", "reserved", "bought", "sold", "holdings"]] < -1e-10).any().any()
            or (daily.nav <= 0).any() or (daily.cash > daily.nav+1e-10).any()
            or (daily.reserved > daily.cash_before+1e-10).any()
            or (daily.bought*(1+daily.cost_bps/10000) > daily.reserved+1e-10).any()):
        raise ArithmeticError("Invalid funding in risk study")
    error = 0.
    for _, row in table.iterrows():
        k = m, sample, policy, fee = tuple(row[key] for key in KEYS)
        d, t = paths[k], orders[k]
        original_dates = orders[m, sample, "original", fee].signal_date
        if not np.array_equal(t.signal_date, original_dates):
            raise ValueError("Risk policies used different information dates")
        check_projection(t, policy, params)
        start = cash = 1.
        if sample in ("bridge", "carry"):
            prior = "archive" if sample == "bridge" else "course"
            previous = paths[m, prior, policy, fee].iloc[-1]
            start, cash = previous.nav, previous.cash
            if previous.date != t.signal_date.iat[0]:
                raise ValueError("Risk study restarted at the wrong date")
        error = max(error, check_path(d, t, row, reference[m, sample, fee], start, cash, params))
    matched = risk_matched(daily, params["annual_trading_days"])
    r.save_csv(matched, root/"risk_matched.csv")
    return {"passed": True, "paths": len(paths), "reference_paths": len(reference), "daily_rows": len(daily),
            "rebalances": len(logs), "matched_volatility": len(matched), "max_cash_error": error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    study(args.output, args.data)
