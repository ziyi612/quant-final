"""按相对表现轮换规模风格，并将受约束的闲置资金分给两只 ETF。

股票选择重新从财报和量价构造，不使用旧股票得分。全账户的股票仓位建议
仍沿用三市共同的持仓成本和市场广度规则。每个观察日只使用当时已知的历史。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import breadth
import funds
import intramonth
import pressure
import priority
import repo_cash
import research
import reserve
import settlement
import unified as u


def ranks(x):
    """中性缺失，保留并列值。分母固定为有效样本数，避免极少量有效值被放大。"""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    score = np.zeros_like(x)
    if ok.sum() >= 2:
        a = rankdata(x[ok])
        score[ok] = (a-(len(a)+1)*.5)/len(a)
    return score


def standard(x):
    if not np.isfinite(x).all():
        raise ValueError("Invalid score")
    sd = x.std()
    return (x-x.mean())/sd if sd > 1e-12 else np.zeros_like(x)


def leadership(prices, small):
    """同一批股票的两端各取五分之一，比较三种期限，分别计入与跳过近一个月。"""
    n = len(small)//5
    if (prices.shape != (253, len(small)) or n == 0 or not np.isfinite(small).all() or
            not np.isfinite(prices).all() or (prices <= 0).any()):
        raise ValueError("Need one year of positive prices per eligible name")
    order = np.argsort(-small, kind="stable")
    spread = np.log(prices[:, order[:n]]).mean(axis=1)-np.log(prices[:, order[-n:]]).mean(axis=1)
    anchor = spread[-np.array([63, 126, 252])-1]
    paths = spread[[-1, -22], None]-anchor
    return float(1+np.sign(np.where(abs(paths) < 1e-12, 0., paths)).mean())


def score(prices, small, trend, attention, impulse, position, quiet, *,
          working=None, change=None, book=None, operating=None, constant=False, flow=True):
    """规模以外，每个维度各投一票。境外量价迁移试验统一省略利润、营运资本和估值。"""
    loading = leadership(prices, small)
    if constant:
        loading = 1.
    volatility = -np.diff(np.log(prices[-64:]), axis=0).std(axis=0)
    stability = ranks(ranks(volatility)+ranks(quiet))
    legs = [stability]
    if flow:
        legs.append(ranks(ranks(attention)+ranks(impulse)+ranks(position)))
    if all(v is None for v in (working, change, book, operating)):
        legs.append(ranks(trend))
    elif any(v is None for v in (working, change, book, operating)):
        raise ValueError("Incomplete financial factors")
    else:
        legs.append(ranks(ranks(working)+ranks(change)))
        value = ranks(ranks(book)+ranks(operating))
        legs.append(ranks(value+ranks(trend)))
    evidence = standard(np.sum(legs, axis=0))
    result = standard(loading*np.sqrt(12.)*ranks(small)+evidence)
    return result, loading


def signals(panel, inputs, *, constant=False, flow=True, financial=True):
    b, main, mid, forecasts, px = panel
    scores, rows = {}, []
    for s in sorted(main+mid, key=lambda t: t.index):
        i = s.index
        ids = np.flatnonzero(s.eligible)
        if i < 252 or b.dates[i] != s.date or s.execute_index != i+1:
            raise ValueError("Incorrect observation date")
        attention, _, change = inputs.features[i].T
        impulse, position, quiet, working, operating = inputs.secondary[i].T
        terms = dict(working=working, change=change, book=s.raw[ids, 0], operating=operating) if financial else {}
        z = np.zeros(len(b.codes))
        z[ids], loading = score(b.marks[i-252:i+1, ids], s.raw[ids, 1], s.raw[ids, 2],
                                attention, impulse, position, quiet, constant=constant, flow=flow, **terms)
        scores[i] = replace(forecasts[i], scores={"rotation": z})
        rows.append(dict(signal_date=s.date, eligible=len(ids), loading=loading))
    return (b, main, mid, scores, px), pd.DataFrame(rows)


class FundBudget:
    """先为股票目标及不能立即卖出的旧仓预留金额。基金的全部目标须有一次估计卖出额度。"""

    def __init__(self, series, enabled):
        self.series = series
        self.enabled = enabled
        self.rows = []

    def defensive_limits(self, room):
        return min(.25, room*.5)

    def __call__(self, s, history, units, cash, target, limits, upper):
        i = s.index
        if (len(history) != i+1 or i < 252 or s.date != self.series.dates[i] or target[-2:].any()
                or target.sum() > 1+1e-10 or (limits < 0).any() or (upper < 1).any()):
            raise ValueError("Unexpected equity instructions")
        amounts = units*history[-1]
        nav = cash+amounts.sum()
        held = amounts/nav
        movable = (limits/upper)/nav
        required = np.maximum(target[:-2], held[:-2]-movable[:-2]).sum()
        room = max(0., 1.-required)
        active = self.series.traded[i-252:i+1].all(axis=0) & self.enabled
        sleeve = np.minimum(movable[-2:], self.defensive_limits(room))*active
        combined = np.r_[target[:-2], sleeve]
        if (combined.sum() > 1+1e-10 or sleeve.sum() > room+1e-10 or not np.isfinite(combined).all()
                or (combined < 0).any() or target[:-2].max() > .02+1e-10):
            raise ArithmeticError("Unfunded allocation")
        self.rows.append(dict(signal_date=s.date, stock_target=target.sum(), room=room,
                              retained_excess=required-target.sum(), gold=sleeve[0], bond=sleeve[1],
                              gold_exit=movable[-2], bond_exit=movable[-1]))
        return combined

    @staticmethod
    def after_close(units, mark, cash, order, fee):
        return order


def account(prepared, group, state, start, end, capital, fee, severe, rates=None, *,
            defensive=True, model="rotation", joint=None, buy_policy=None, between=None, substitute=None, auction=None,
            roster_capital=None):
    (b, main, mid, fs, px), series = prepared
    spec, _, by = breadth.settings("ordered", fee, state)
    quotas = []

    def select(scores, eligible, held, n, buffer):
        if joint is not None:
            choice = joint.select(scores[:-2], eligible[:-2], held[:-2], n, group)
        else:
            choice = u.quota(scores[:-2]+.125*held[:-2], eligible[:-2], held[:-2], n, buffer, group=group)
        if substitute is not None:
            current = schedule[len(quotas)]
            choice = substitute(current, choice, scores[:-2], eligible[:-2], held[:-2], group, n)
        quotas.append(np.bincount(group[choice], minlength=len(u.MARKETS)))
        return choice

    # 错峰分账仅固定选股名额，交易限额、现金和成本仍按子账户自己的实际本金计算。
    count = u.count(capital if roster_capital is None else roster_capital)
    if roster_capital is not None and (roster_capital < capital or joint is None or joint.equity.n != count):
        raise ValueError("Inconsistent parent stock count")
    spec.update(model=model, capacity_blend=False, holdings=count, initial_capital=capital,
                selector=select)
    if severe:
        spec["impact_coefficient"] = 1.
    ix = [j for j, s in enumerate(main) if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
    if not ix or pd.Timestamp(end) > b.dates[-1] or not np.isfinite(fee) or fee < 0:
        raise ValueError("Invalid account interval or fee")
    regular = [main[j] for j in ix]
    if mid and ix[-1] == len(mid) and len(mid)+1 == len(main):
        # 最后一个月尚未到月中观察日，只执行已经产生的月末信号。
        end_date = pd.Timestamp(end)
        if end_date.day >= 15 or b.dates[regular[-1].execute_index].to_period("M") != end_date.to_period("M"):
            raise ValueError("Missing midmonth observation")
        schedule = intramonth.routine(regular[:-1], [mid[j] for j in ix[:-1]], by)+regular[-1:]
    else:
        schedule = intramonth.routine(regular, [mid[j] for j in ix], by) if mid else regular
    if between is not None:
        between.start(schedule)
    spec["confirmed_exposure"] = {s.index: pressure.exposure(by[s.date]) for s in schedule}
    cfg = dict(research.DEFAULT_CONFIG, initial_capital_rmb=capital, capacity_participation=.025 if severe else .05,
               approximate_price_limit_filter=True, backtest_start=str(b.dates[schedule[0].execute_index].date()),
               backtest_end=end)
    track = reserve.Book() if joint is None else joint
    budget = FundBudget(series, defensive) if joint is None else joint
    bids = priority.Bids(priority=True, narrow=False, with_funds=True) if buy_policy is None else buy_policy
    close = severe or (auction is not None and auction.close_only)
    d, t, final = settlement.replay(b, schedule, fs, spec, cfg, px, "next_close" if close else "next_open",
                                     opening_positions=track, target_rule=budget, buy_policy=bids, between=between,
                                     auction=auction)
    interest = np.zeros(len(d))
    if rates is not None and between is not None:
        from resilience_study import overnight
        interest = overnight(d.set_index("date"), t, between.log, rates, capital)
    elif rates is not None:
        book, _ = repo_cash.sweep(d.set_index("date"), *rates, capital)
        np.testing.assert_array_equal(book.date, d.date)
        interest = (book.nav-book.base_nav).to_numpy()
    dates = series.dates.get_indexer(d.date)
    opened = np.asarray(track.units)
    closed = np.vstack((opened[1:], final[0][-2:]))
    if (dates < 0).any() or (closed < -1e-12).any() or not (np.diff(dates) == 1).all():
        raise ArithmeticError("Invalid defensive positions")
    d[["gold", "bond"]] = closed*series.price[dates]
    d["entitlement"] = (opened*series.income[dates]).sum(axis=1)
    d["wait"] = series.wait[dates, 1]
    reserve.add_income(d, t)
    path = d.set_index("date")[["nav", "cash", "bought", "sold", "trading_cost", "gold", "bond",
                                "entitlement", "receivable", "uninvested_income"]].copy()
    path["interest"] = interest
    path["stock"] = path.nav-path.cash-path.gold-path.bond-path.entitlement.cumsum()
    if joint is not None:
        joint.after_trading(d, t, final)
    audit = pd.DataFrame(budget.rows)
    if (not t.signal_date.equals(audit.signal_date) or not np.array_equal(np.sum(quotas, axis=1), t.selected)
            or (np.asarray(quotas) > spec["holdings"]//2).any()
            or (t.max_participation > cfg["capacity_participation"]+1e-10).any()
            or (path.stock < -1e-10).any() or (path.cash < -1e-10).any()):
        raise ArithmeticError("Invalid holdings, participation or signal alignment")
    t[list(u.MARKETS)] = np.asarray(quotas)
    t["mid"] = ~t.signal_date.isin([s.date for s in regular])
    t["proposal"] = t.signal_date.map(by)
    return path, pd.concat([t, audit.drop(columns="signal_date")], axis=1)
