"""等额分批建仓，隔离每批资金直至期末。仅用于在已观察日历上检查交易日依赖。

2018–2025 年三批分别按月末、月中、月末前第三个交易日发信号。早期沪深为月末和
每月第 5 个交易日两批，止于 2015 年末。手数未取整，不同行情表的复权份额不汇总。
未开始的批次只持现金。各批实际资金之和恒等于整个账户资产，不按月重置或挪用资金。
不同批次两阶段交易日期必须完全错开。每只股票每次订单的两日共享限额按同一 5% ADV 执行。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import breadth
import pressure_study as ps


def combine(calendars):
    """对净值求和。期初等额分配，后续权重自然漂移。"""
    count = len(calendars)
    index = pd.DatetimeIndex(calendars[0][0].date)
    if count < 2 or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Incomplete combined calendar")
    used = set()
    cash = nav = cost = volume = 0.
    max_participation = 0.
    for d, t in calendars:
        days = pd.DatetimeIndex(d.date)
        if (not days.equals(index[-len(days):]) or abs(d.prior.iat[0]-1.) > 1e-12
                or abs(d.cash_before.iat[0]-1.) > 1e-12):
            raise ValueError("Inconsistent ending date or initial state")
        executions = set(t.date) | set(t.completion)
        active = (d.bought > 0) | (d.sold > 0)
        if (len(executions) != 2*len(t) or used & executions or not executions.issubset(set(days))
                or not set(days[active]).issubset(executions)):
            raise ValueError("Coincident or misaligned auctions")
        used.update(executions)
        max_participation = max(max_participation, t.max_participation.max())
        if max_participation > .05+1e-10:
            raise ValueError("Excess liquidity participation")
        path = d.set_index("date").reindex(index)
        nav = nav+path.nav.fillna(1.)/count
        cash = cash+path.cash.fillna(1.)/count
        cost = cost+path.trading_cost.fillna(0.)/count
        volume = volume+(path.bought+path.sold).fillna(0.)/count
    prior = nav.shift(1, fill_value=1.)
    out = pd.DataFrame(dict(nav=nav, prior=prior, return_net=nav/prior-1, cash=cash,
                            trading_cost=cost, turnover=volume/(2*prior))).rename_axis("date").reset_index()
    if (out.cash < -1e-10).any() or (out.cash > out.nav+1e-10).any() or not np.isfinite(out.nav).all():
        raise ValueError("Invalid aggregate balances")
    return out, max_participation


def metrics(d, fee):
    r = d.return_net.to_numpy()
    y = ps.g.ANNUAL
    nav = d.nav.to_numpy()
    vol = r.std(ddof=1)*np.sqrt(y)
    np.testing.assert_allclose(d.trading_cost, 2*d.turnover*d.prior*fee/10000, atol=1e-11)
    np.testing.assert_allclose(np.prod(1+r), nav[-1], rtol=1e-10)
    return dict(start=d.date.iat[0], end=d.date.iat[-1], observations=len(d),
                annualized_return=nav[-1]**(y/len(r))-1, sharpe_rf0=y*r.mean()/vol,
                annualized_volatility=vol, max_drawdown=(nav/np.maximum.accumulate(np.r_[1., nav])[1:]-1).min(),
                worst_5pct_loss=ps.st.loss_tail(r), mean_turnover=d.turnover.sum()/d.date.dt.to_period("M").nunique(),
                sum_daily_cost_rates=(d.trading_cost/d.prior).sum(), mean_stock_weight=(1-d.cash/d.nav).mean())


def batch(panels, q, kind, sample, fee, rule):
    """仅调整本批的实际本金。各批共同使用一亿元，不能重复领取现金。"""
    early = sample == "past"
    spec, policy, by = breadth.settings(rule, fee, q)
    spec["initial_capital"] /= 2 if early else 3
    if kind == "regular":
        start, end = ((ps.h.FIRST, ps.midmonth.EARLY_LAST) if early else ps.p.PERIODS["course"])
        d, t = ps.replay_period(panels, spec, policy, start, end, exposure_by_date=by)
    elif kind in ("mid", "fifth", "before_end"):
        import before_end
        timing = before_end.months if kind == "before_end" else ps.midmonth.months
        d, t = ps.midmonth.replay(*panels[0], spec, policy, by, early=early, schedule=timing)
    else:
        raise ValueError("Unexpected split calendar")
    return d[["date", "prior", "cash_before", "nav", "cash", "bought", "sold", "trading_cost"]], t[
        ["date", "completion", "max_participation"]]


def assemble(rows, rules):
    """按市场及账户配对，不把多个日历下的同一天当成额外的历史样本。"""
    records, pairs, logs = [], [], []
    for market in ps.p.MARKETS:
        for sample, kinds in (("course", ("regular", "mid", "before_end")), ("past", ("regular", "fifth"))):
            if sample == "past" and market == "chinext":
                continue
            for fee in ps.h.COSTS:
                key = dict(market=market, sample=sample, cost_bps=fee, tranches=len(kinds))
                results = {}
                for rule in rules:
                    blocks = [rows[market, k, sample, fee, rule] for k in kinds]
                    d, use = combine(blocks)
                    result = metrics(d, fee)
                    results[rule] = result, d.set_index("date").return_net
                    records.append(dict(key, rule=rule, max_participation=use, **result))
                    logs.append(d.assign(**key, rule=rule))
                for rule in rules[2:]:
                    pairs.extend(ps.compare_one(results, key, rule, rules[:2]))
    return dict(split_accounts=pd.DataFrame(records), split_comparisons=pd.DataFrame(pairs),
                split_daily=pd.concat(logs, ignore_index=True))
