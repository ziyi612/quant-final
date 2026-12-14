"""仅检验每日股票仓位上限能否迁移至 KRX，不包含 A 股选股、基金或逆回购。

安装 pyarrow 后执行 python code/daily_transfer.py CACHE OUTPUT，仅读本地 marcap 年表。
来源及字段见 rotation_transfer.py，历史幅度分段见 guard_transfer.py。分别用 2006—2007
和 2016—2017 年预热，在 2008—2014 和 2018—2025 年逐板检验，不跨缺年拼接。

三组按月末同一合格池等权。full 目标满仓，daily 看市场广度和跌幅，cushion 看市场
广度和本账户截至信号收盘的实际净值。基准为满仓，只用两种规则的上限。
月内实际仓位偏离目标至少 10 个百分点才单向调整。只用已有现金，下一收盘
撮合一次，成交不保证达到目标。单股限前 20 日平均成交额的 5%，缺任一日停单。
日线无法还原排队或市场冲击。缺报满 20 日减记，另测旧价结转。收益不另计股息。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import balanced
import diversified
import execution
import guard_transfer as gt
import rotation_transfer as kr
import settlement
import unified_study as us
from adaptive import trade_limits
from breadth_study import save


def universes(samples):
    """按当时的负对数总市值降序取最小五分之一，名单沿用到下个月末。"""
    result = []
    for s in samples:
        if (len(s.ids) < 5 or s.small.shape != s.ids.shape or not np.isfinite(s.small).all()
                or len(np.unique(s.ids)) != len(s.ids) or (result and s.i <= result[-1][0])):
            raise ValueError("Invalid market observations")
        small = np.array_split(s.ids[np.argsort(-s.small, kind="stable")], 5)[0]
        result.append((s.i, s.ids, small))
    if not result:
        raise ValueError("Missing market observations")
    return result


def target(weights, ids, limit, monthly):
    """月内减仓按已有持仓等比例，补仓仅填当月名单的等权缺口。"""
    goal = np.zeros_like(weights)
    goal[ids] = limit/len(ids)
    if monthly:
        return goal
    exposure = weights.sum()
    gap = limit-exposure
    if abs(gap) < .10-1e-12:
        return None
    if gap < 0:
        return weights*(limit/exposure)
    demand = np.maximum(goal-weights, 0.)
    return weights+demand*(gap/demand.sum())


def account(market, observations, tape, fee_bps, *, band, carry=False, rule="daily"):
    """每晚用当日市值作为连续单位数量，次日用相对价格结算，金额按初始本金归一化。"""
    start = observations[0][0]
    first = {i: ids for i, ids, _ in observations}
    signals = pd.RangeIndex(start, len(market.days)-1)
    bands = np.asarray(band, dtype=float)
    if bands.ndim == 0:
        bands = np.full(len(market.days), float(bands))
    if (bands.shape != (len(market.days),) or not np.isin(bands, [.12, .15, .30]).all()
            or not 0 <= fee_bps < 10000 or start < 63 or not len(signals)
            or len(first) != len(observations) or not set(first).issubset(signals)
            or rule not in ("full", "daily", "cushion", "monthly", "diversified") or not tape.index.is_unique
            or not tape["limit"].reindex(signals).between(0., 1.).all()):
        raise ValueError("Invalid archive, daily limits or costs")
    cushion = balanced.Cushion() if rule == "cushion" else None
    if cushion is not None:
        state = tape.loc[signals, ["broad_week", "small_week", "rebound"]]
        if (state.isna().any().any() or state.rebound.dtype != bool
                or not all(state[k].between(0., 1.).all() for k in ("broad_week", "small_week"))):
            raise ValueError("Invalid daily market breadth")
    fee = fee_bps/10000
    held = np.zeros(len(market.codes))
    cash = 1.
    adjustment = diversified.Adjustment() if rule == "diversified" else None
    prices = np.ones_like(held)
    rows = []
    for i in signals:
        band = bands[i+1]
        upper = np.full_like(held, 1.+band)
        monthly = i in first
        if monthly:
            ids = first[i]
        before = held.sum()+cash
        if cushion is not None:
            limit, _ = cushion.observe(before, tape.loc[i])
        else:
            limit = 1. if rule == "full" else tape.at[i, "limit"]
        current = held.sum()/before
        allow = monthly or rule != "monthly"
        if adjustment is not None:
            allow = adjustment.allow(limit, monthly)
        goal = target(held/before, ids, limit, monthly) if allow else None
        if goal is not None:
            adv = market.data[3, i-19:i+1].mean(axis=0, dtype=float)/1000
            maximum = trade_limits(adv, kr.CAPITAL, .05)
            order = execution.plan(held, cash, prices, goal, maximum, upper)
            buy = settlement.reserve_buy(order.buy, upper, cash, maximum, fee)
            sell = np.minimum(order.sell, maximum/upper)

        # 买卖数量已固定。次日涨跌计入原持仓，无法成交的订单作废。
        j = i+1
        r = market.change[j]
        relative = 1+r
        writes = market.lost[j] & (not carry)
        loss = held[writes].sum()
        held[writes] = 0.
        held *= relative
        marked = held.sum()+cash
        bought = sold = participation = 0.
        if goal is not None:
            live = market.available[j] & ~writes
            _, spend = settlement.match_buy(buy, relative, live & (r < band-.002), fee)
            proceeds = np.where(live & (r > -band+.002) & (relative <= upper), sell*relative, 0.)
            held += spend-proceeds
            bought, sold = spend.sum(), proceeds.sum()
            cash += sold*(1-fee)-bought*(1+fee)
            traded = spend+proceeds
            if (traded > maximum+1e-12).any() or (not monthly and min(bought, sold) > 1e-10):
                raise ArithmeticError("Invalid daily fill")
            share = np.divide(traded, maximum, out=np.zeros_like(held), where=maximum > 0)
            participation = .05*share.max()
        cost = fee*(bought+sold)
        nav = cash+held.sum()
        if (not np.isfinite(nav) or nav <= 0. or cash < -1e-10 or (held < -1e-10).any()
                or abs(nav-marked+cost) > 1e-10):
            raise ArithmeticError("Invalid KRW account")
        rows.append(dict(date=market.days[j], signal_date=market.days[i], monthly=monthly,
                         adjusted=goal is not None, limit=limit, prior=current, actual=held.sum()/nav,
                         nav=nav, cash=cash, sold=sold, bought=bought, interest=0.,
                         trading_cost=cost, write_off=loss/before, max_participation=participation))
    return pd.DataFrame(rows).set_index("date")


def study(folder, output):
    summaries, daily, comparisons = [], [], []
    for archive, start, months, band in ((gt.ARCHIVE, "2008-01-01", 84, .15),
                                         (kr.ARCHIVE, "2018-01-01", 96, .30)):
        market = kr.load(folder, False, archive=archive)
        for board, venue in enumerate(kr.VENUES, 1):
            obs = universes(kr.observations(market, board, start=start, months=months))
            tape = balanced.market_path(market.marks, obs)
            for fee, carry in ((BPS, False), (BPS, True)):
                key = dict(board=venue, start=start, end=str(market.days[-1].date()),
                           cost_bps=fee, assumption="carry" if carry else "loss")
                stats = {}
                for rule in ("full", "daily", "cushion"):
                    book = account(market, obs, tape, fee, band=band, carry=carry, rule=rule)
                    item = us.metrics(book, kr.CAPITAL)
                    item["cost_krw"] = item.pop("stock_cost_rmb")
                    del item["repo_profit_rmb"], item["stock_only_annualized"]
                    stats[rule] = item
                    summaries.append(dict(**key, rule=rule, **item, write_off_days=int(book.write_off.gt(0).sum()),
                                          extra_orders=int((book.adjusted & ~book.monthly).sum()),
                                          max_participation=book.max_participation.max()))
                    daily.append(book.reset_index().assign(**key, rule=rule))
                for rule in ("daily", "cushion"):
                    changes = {k+"_change": stats[rule][k]-stats["full"][k] for k in
                               ("annualized_return", "max_drawdown", "sharpe_rf0", "worst_5pct_loss", "mean_turnover")}
                    comparisons.append(dict(**key, rule=rule, reference="full", **changes))
            print("KRX", venue, start, months, flush=True)
        del market
    save(dict(accounts=pd.DataFrame(summaries), daily=pd.concat(daily, ignore_index=True),
              comparisons=pd.DataFrame(comparisons)), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    study(args.folder, args.output)
