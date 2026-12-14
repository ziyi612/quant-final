"""把实际持仓的损益拆回到每天的现金账本，独立于交易决策。

market 是当月合格股票每日等权收益乘以股票期初权重。再按月末或错日信号
的总市值分成二十组，size 是股票所属组相对市场的收益。within 是同组内差额，
outside 是当期池外旧仓相对市场的差额。两项也会吸收行业、流动性等未建模差异。
这里的市场和规模组合每日等权，不含交易费，仅作解释，不等价于可投资的基准。

股票和 ETF 都按开盘前持仓从前收盘标到当日收盘。另列基金红利、第二次撮合
从开盘到收盘的差额、实际交易成本和逆回购。回撤与全期使用对数分摊以保留加总性，
最差 5% 交易日取算术平均。指标均用小数表示。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


LEGS = ("market", "size", "within", "outside", "gold", "bond", "income", "execution", "cost", "repo")


def grouping(signal, n):
    ids = np.flatnonzero(signal.eligible[:-2])
    if n < 2 or len(ids) < n or not np.isfinite(signal.raw[ids, 1]).all():
        raise ValueError("Insufficient cross section for attribution")
    size = np.full(len(signal.eligible)-2, -1, dtype=int)
    order = ids[np.argsort(-signal.raw[ids, 1], kind="stable")]
    for k, cohort in enumerate(np.array_split(order, n)):
        size[cohort] = k
    return size


def stocks(groups, previous, close, units, out, start, end):
    """退市日全损，之后退出横截面。不能在交易时利用事后才知道的退出日期。"""
    valid = (previous > 0) & (np.isnat(out) | (out > start))
    active = valid & (groups >= 0)
    if not active.any() or np.any((~valid) & (units != 0)) or (units < 0).any():
        raise ValueError("Invalid stock valuation")
    ret = np.divide(close, previous, out=np.ones_like(close, dtype=float), where=valid)-1.
    ret[out <= end] = -1.
    common = ret[active].mean()
    count = np.bincount(groups[active], minlength=groups.max()+1)
    sums = np.bincount(groups[active], weights=ret[active], minlength=len(count))
    returns = np.divide(sums, count, out=np.full(len(count), common), where=count > 0)
    peers = np.r_[returns, common][groups]
    held = units*previous
    matched = held*active
    return (held.sum()*common, held@(peers-common), matched@(ret-peers),
            (held-matched)@(ret-common))


class Trace:
    """按需留存回放前的份额。回放结束并结清基金分红及逆回购后再归因。"""
    opening = None

    def record_opening(self, panel):
        self.panel = panel[:2]
        self.opening = []

    def append(self, units):
        if self.opening is not None:
            self.opening.append(units[:-2].copy())
        super().append(units)

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        if self.opening is not None:
            self.execution = daily.set_index("date").intraday

    def attribute(self, path, n=20):
        b, main = self.panel
        ix = b.dates.get_indexer(path.index)
        dates = [s.index for s in main]
        if (not len(ix) or ix[0] <= dates[0] or not (np.diff(ix) == 1).all()
                or len(ix) != len(self.opening) or not self.execution.index.equals(path.index)
                or not self.series.dates.equals(b.dates)):
            raise ValueError("Misaligned attribution dates")
        rows = []
        last = None
        for i, j, units in zip(ix, np.searchsorted(dates, ix)-1, self.opening, strict=True):
            if last != j:
                group = grouping(main[j], n)
                last = j
            rows.append(stocks(group, b.marks[i-1, :-2], b.marks[i, :-2], units, b.out[:-2],
                               b.dates[i-1].to_datetime64(), b.dates[i].to_datetime64()))
        pnl = pd.DataFrame(rows, columns=LEGS[:4], index=path.index)
        pnl[["gold", "bond"]] = np.asarray(self.units)*(self.series.price[ix]-self.series.price[ix-1])
        pnl["income"] = path.entitlement
        pnl["execution"] = self.execution
        pnl["cost"] = -path.trading_cost
        pnl["repo"] = path.interest.diff().fillna(path.interest.iloc[0])
        wealth = path.nav+path.interest
        initial = wealth.shift(fill_value=1.)
        np.testing.assert_allclose(pnl.to_numpy().sum(1), wealth-initial, rtol=0., atol=1e-10)
        daily = pnl.div(initial, axis=0).assign(net=wealth/initial-1.)
        return daily


def summary(daily):
    r = daily.net.to_numpy()
    pnl = daily[list(LEGS)]
    if (not len(r) or not np.isfinite(daily.to_numpy()).all() or (r <= -1.).any()
            or not daily.index.is_monotonic_increasing or not daily.index.is_unique):
        raise ValueError("Invalid return history")
    np.testing.assert_allclose(pnl.sum(axis=1), r, rtol=0., atol=1e-10)
    log = np.log1p(r)
    split = pnl.mul(np.divide(log, r, out=np.ones_like(r), where=r != 0.), axis=0)
    nav = np.r_[1., (1.+r).cumprod()]
    trough = int((nav/np.maximum.accumulate(nav)).argmin())
    peak = int(nav[:trough+1].argmax())
    worst = np.argsort(r, kind="stable")[:int(np.ceil(.05*len(r)))]
    full = split.sum()*252/len(r)
    draw = split.iloc[peak:trough].sum()
    tail = pnl.iloc[worst].mean()
    np.testing.assert_allclose([np.exp(full.sum()), np.exp(draw.sum()), tail.sum()],
                               [nav[-1]**(252/len(r)), nav[trough]/nav[peak], r[worst].mean()],
                               rtol=1e-9, atol=1e-10)
    return pd.DataFrame([dict(measure=key, days=days, total=row.sum(), **row.to_dict())
                         for key, row, days in (("annual_log", full, len(r)), ("drawdown_log", draw, trough-peak),
                                                ("tail_mean", tail, len(worst)))])
