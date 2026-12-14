"""只迁移账户保护模块，运行 python code/floor_transfer.py CACHE OUTPUT --fetch。

沿用 rotation_transfer 的数据版本、量价信号、持仓、交易和缺报处理，需 pyarrow。
数据已在本地缓存时可省略 --fetch。使用 2004—2005、2013—2014 年预热，分别从
2006 年初、2015 年初新建账户，复算至 2007 与 2017 年底。2006、2007、2016、2017
以前只用作其他组预热，2015 年韩股数据为本轮新增。另单列 2015 年末的原账户。
原始韩股日线不再分发，所有市场沿用同一账户保护规则，结果不用于改参数。

主板与 KOSDAQ 分开执行，保留当地交易单位及 guard_transfer 的两次收盘成交，
月内仅在 daily 中允许按最近 20 日成交额的 5% 估计次日减仓上限。缺任一日停止发单。
股票部分只用量价信号，不能复验中国市场的财报、ETF 或逆回购。2015 年 6 月 15 日
价格幅度变化参考 https://en.yna.co.kr/view/AEN20150518008800320 。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import capital_floor as protection
import diversified_transfer as transfer
import guard_transfer as guard
import guarded
import rotation_transfer as kr
import unified_study as study
from adaptive import trade_limits


NEW = ("c6f3bbf8ef800cf7dc4fcdc7e6acc57d770a2c1d2f7f3753b032b9d9f3b7a970", 510433, 248)
EARLY = {**{y: transfer.EARLY[y] for y in (2004, 2005)},
         **{y: guard.ARCHIVE[y] for y in (2006, 2007)}}
LATE = {**{y: guard.ARCHIVE[y] for y in (2013, 2014)}, 2015: NEW,
        **{y: kr.ARCHIVE[y] for y in (2016, 2017)}}
METHODS = ("guarded", "scheduled", "daily")


class Policy(guard.Rebalance):
    def __init__(self, fee, method):
        super().__init__(fee, True)
        if method not in METHODS:
            raise ValueError("Invalid protection method")
        self.method = method
        self.high = 1.
        self.last = -1
        self.checks = []

    def observe(self, i, value):
        if not 0. < value < np.inf or (self.last >= 0 and i != self.last+1):
            raise ValueError("Nonconsecutive funding observations")
        self.high = max(self.high, value)
        self.wealth = value
        self.last = i

    def target(self, i, changes, amounts, cash, target, limits, upper):
        approved = super().target(i, changes, amounts, cash, target, limits, upper)
        if self.method == "guarded":
            return approved
        if i != self.last or abs(amounts.sum()+cash-self.wealth) > 1.e-10:
            raise ArithmeticError("Missing closing mark")
        _, x, ids, _ = self.pending
        held = amounts[ids]/self.wealth
        locked = np.maximum(held-limits[ids]/upper[ids]/self.wealth, 0.)
        aim = np.clip(approved[ids], locked, held+limits[ids]/upper[ids]/self.wealth)
        size = np.maximum(held-locked, aim-held)
        costs = self.fee*np.minimum(size*upper[ids]**2, limits[ids]/self.wealth).sum()
        z, detail = protection.permitted(x, locked, aim, self.wealth, self.high, (costs, costs))
        self.checks.append(dict(index=i, stage="scheduled", **detail))
        approved[ids] = np.minimum(approved[ids], locked+z*(aim-locked))
        return approved

    def resize(self, order, amounts, cash, *, second):
        old = super().resize(order, amounts, cash, second=second)
        if self.method == "guarded":
            return old
        i, x, ids, _ = self.pending
        nav = amounts.sum()+cash
        held = amounts[ids]/nav
        target = held+old.units[ids]/nav
        costs = self.fee*(old.units@old.ceiling)/nav
        z, detail = protection.permitted(x, held, target, nav, max(self.high, nav), (0., costs))
        self.checks.append(dict(index=i+int(second), stage="second" if second else "first", **detail))
        return guarded.reduce_order(old, z)

    def sale(self, i, changes, amounts, held, band):
        if self.method != "daily":
            return None
        ids = np.flatnonzero(held)
        if not len(ids):
            return None
        if (i != self.last or changes.shape != (252, len(held)) or amounts.shape != (20, len(held))
                or self.pending is not None or not 0. < band <= .30):
            raise ArithmeticError("Mistimed risk reduction")
        active = amounts[:, ids].astype(float)
        valid = (np.isfinite(active) & (active > 0.)).all(axis=0)
        adv = np.where(valid, active.mean(axis=0)/1000., 0.)
        limit = trade_limits(adv, kr.CAPITAL, .05)
        capacity = limit/((1.+band)*self.wealth)
        rates = np.full(len(ids), (1.+band)*self.fee)
        request, audit = protection.liquidation(changes[:, ids], held[ids]/self.wealth,
                                                 capacity, rates, self.wealth, self.high)
        self.checks.append(dict(index=i, stage="between", **audit))
        if not (request > 1.e-12).any():
            return None
        qty, cap = np.zeros_like(held), np.zeros_like(held)
        qty[ids] = np.minimum(held[ids], request*self.wealth)
        cap[ids] = limit
        return qty, cap


def analyze(market, board, sections, fee, assumption, method):
    policy = Policy(fee, method)
    path = kr.account(market, sections, "rotation", fee, assumption,
                      band=transfer.bands(market.days, board), controller=policy, monitor=policy)
    if (policy.pending is not None or len(policy.records) != len(sections) or path.cash.lt(-1.e-10).any()
            or path.max_participation.gt(.05+1.e-10).any() or not path.index.is_unique):
        raise ArithmeticError("Incomplete external account")
    if method != "guarded":
        checks = pd.DataFrame(policy.checks)
        if checks.excess.gt(1.e-10).any() or checks.duplicated(["index", "stage"]).any():
            raise ArithmeticError("External limit breach")
    return path


def run(folder, output, fetch=False):
    results, daily = [], []
    for archive, year, months in ((EARLY, 2006, 24), (LATE, 2015, 36)):
        market = kr.load(folder, fetch, archive=archive)
        for k, venue in enumerate(kr.VENUES, start=1):
            sections = kr.observations(market, k, start=f"{year}-01-01", months=months)
            for fee, assumption in ((BPS, "loss"), (BPS, "carry"), (BPS, "upside")):
                for method in METHODS:
                    tag = dict(year=year, board=venue, cost_bps=fee, assumption=assumption, rule=method)
                    path = analyze(market, venue, sections, fee, assumption, method)
                    if path.index[0].year != year or path.index[-1].year != max(archive):
                        raise ArithmeticError("Missing external history")
                    daily.append(path.reset_index().assign(**tag))
                    for period in (["all", "new"] if year == 2015 else ["all"]):
                        x = path[path.index.year == 2015] if period == "new" else path
                        if period == "new" and len(x) != NEW[2]:
                            raise ArithmeticError("Missing new sessions")
                        metrics = study.metrics(x, kr.CAPITAL)
                        metrics["cost_krw"] = metrics.pop("stock_cost_rmb")
                        del metrics["repo_profit_rmb"], metrics["stock_only_annualized"]
                        empty = x.nav-x.cash < 1.e-8
                        results.append(dict(**tag, period=period, **metrics, empty_days=int(empty.sum()),
                                            longer_idle=int(empty.groupby((~empty).cumsum()).sum().max())))
            print(year, venue, len(sections), flush=True)
    tables = dict(accounts=pd.DataFrame(results), daily=pd.concat(daily, ignore_index=True))
    kr.save(tables, output)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.output, fetch=args.fetch)
