"""利用原回购日历中的短期空档。上层的订单与账户比较见 cash_protection.py。

沿用 repo_cash 的上交所 GC001 实占天数、年化百分比报价、本金上限、金额单位和佣金。
两种空档均需本日没有已排定的股票和基金订单，且没有占用中的原回购。其一是半月首日，
下一个交易日仍属同半月，且前收盘未产生调仓，故次日也没有第二笔。其二是半月倒数
第二个交易日，次日原计划不再新借出资金。要求下一市场日是下一工作日，晚回款一日也
不推迟原计划。只检验没有月内其他临时指令的标准调仓日历，不适用错日或五日补单。
按盘前已知日历判断，2020 年春节延期开市前按当时公布的交易日排期，见 repo_cash。

按前收盘现金、已到期回款和当日原有资金占用限制申报，公布最低可接受利率后才读取
当日利率。新增交易当天扣费，到期才确认收入，新增净收入不再作为出借本金。同一日
不能挤占原委托或之前的出借。成交报价以开盘价代理。每笔出借按本金扣万五。要求报价足以覆盖费用，实际成交量未知。
low 将新增交易改按日内最低利率，2026 年缺少日低，改用开盘利率的一半。thin 将新成交额
减半。late 将所有回购可用日期推迟一个交易日，重算原计划现金对照。joint 同时施加
三项变化。假设顺利回款的到期日模拟没有涵盖违约或更长结算中断。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import extension_inputs
import extension_study as extension
import repo_cash as repo
import repo_inputs
import snapshot_forward


SCENARIOS = ("open", "late", "thin", "low", "joint")
FEE = float(repo.FEES[0])
MIN_RATE = np.ceil(FEE*36500*100)/100


def calendars(data):
    history, prices = repo_inputs.read(data)
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as z:
        prior = z["days"]
    extra = extension.load(data, extension_inputs.FILE)
    days = pd.DatetimeIndex(np.r_[prior, extra["days"]], name="date")
    _, (series, quotes, plan) = extension.instruments(data, days, extra)
    cut = days.searchsorted(snapshot_forward.END, side="right")
    single = repo.plans(days[:cut], quotes["open"][:cut], overnight=True)
    single.extend(x for x in repo.plans(days, quotes["open"], overnight=True) if x[0] >= cut)
    return {(False, False): (history, prices, repo.plans(history, prices["open"])),
            (False, True): (history, prices, repo.plans(history, prices["open"], overnight=True)),
            (True, False): (series, quotes, plan), (True, True): (series, quotes, single)}


def slots(dates):
    """按已知日历留下两个交易日供实占计息与延期检查，不靠次日持仓决定今日是否出借。"""
    if (len(dates) < 3 or dates.has_duplicates or dates.hasnans or not dates.is_monotonic_increasing):
        raise ValueError("Invalid repo calendar")
    half, _ = repo.calendar(dates)
    stamps = dates.to_numpy("datetime64[D]")
    first = np.r_[False, half[1:] != half[:-1]]
    last = np.r_[first[1:], False]
    mask = np.zeros(len(dates), bool)
    mask[:-2] = (~last[:-2]) & (first[:-2] | last[1:-1])
    mask[:-1] &= np.busday_count(stamps[:-1], stamps[1:]) == 1
    extra = pd.Timestamp("2020-01-31")
    if dates[0] < extra < dates[-1] and extra not in dates:
        announced = dates.union(pd.DatetimeIndex([extra])).sort_values()
        before = dates < pd.Timestamp("2020-01-27")
        mask[before] = slots(announced)[announced.get_indexer(dates[before])]
    return mask


def original(path, capital, calendar, blocked, *, intraday, late=False):
    """重放初始回购，不在调仓日使用任何交易预算。reserved 只供原程序的资金复核。"""
    dates, quotes, plan = calendar
    if (blocked.shape != (len(path),) or blocked.dtype != bool
            or ((path.bought.gt(0.) | path.sold.gt(0.)).to_numpy() & ~blocked).any()):
        raise ValueError("Account contains unscheduled orders")
    mark = path.assign(cash_before=path.cash.shift(fill_value=1.), reserved=0.)
    if intraday:
        order_dates = set(path.index[blocked])
        plan = [v for v in plan if dates[v[0]] not in order_dates and dates[v[2]] <= path.index[-1]]
    book, _ = repo.sweep(mark, dates, quotes, plan, capital, stress="late" if late else "open")
    book = book.set_index("date")
    if not book.index.equals(path.index) or book.locked[blocked].gt(.01).any():
        raise ArithmeticError("Original repo uses committed cash")
    if not late:
        np.testing.assert_allclose(book.nav-book.base_nav, path.interest, atol=5.e-10, rtol=0.)
    return book


def increments(path, base, capital, calendar, blocked, style):
    """输出逐日增量和全部额外申报。额外释放的资金不改变原策略任何决策。"""
    days, quotes, _ = calendar
    ids = days.get_indexer(path.index)
    if (style not in SCENARIOS or not base.index.equals(path.index) or (ids < 0).any()
            or len(ids) < 3 or not np.all(np.diff(ids) == 1) or blocked.shape != ids.shape
            or blocked.dtype != bool or capital <= 0. or not np.isfinite(capital)
            or not np.isfinite(base[["locked", "free", "closing_cash"]]).all().all()
            or not np.isfinite(path.cash).all() or (base.locked < 0.).any()):
        raise ValueError("Missing funding records or inconsistent dates")
    eligible = slots(days)[ids] & ~blocked & base.locked.eq(0.).to_numpy()
    eligible[-2:] = False
    duration = 2 if style in ("late", "joint") else 1
    if duration == 2:
        eligible[1:] &= ~eligible[:-1].copy()
    i = np.flatnonzero(eligible)
    # 不把任何旧收益作为出借本金。开盘前已到期的旧资金回到可用余额中。
    principal = path.cash.shift(fill_value=1.).to_numpy()*capital
    budget = np.maximum(0., np.minimum(principal[i], base.free.to_numpy()[i]))
    orders = np.floor(np.minimum(repo.CEILING, budget/(1.+FEE))/repo.LOT)*repo.LOT
    stamps = path.index.to_numpy("datetime64[D]")
    span = (stamps[i+2]-stamps[i+1]).astype(int)
    rate = quotes["open"][ids[i], 0]
    if style in ("joint", "low"):
        rate = quotes["low"][ids[i], 0] if "low" in quotes else rate*.5
    if np.isinf(rate).any() or (span <= 0).any():
        raise ValueError("Invalid overnight quote or accrual period")
    cash = orders
    if style in ("thin", "joint"):
        cash = np.floor(orders*.5/repo.LOT)*repo.LOT
    matched = np.where(rate >= MIN_RATE, cash, 0.)
    payment, receipt = matched*FEE, matched*np.nan_to_num(rate)*span/36500.
    reserved, paid, accrued = np.zeros((3, len(path)))
    for j in range(duration):
        reserved[i+j] += matched
    paid[i], accrued[i+duration] = payment, receipt
    delta = np.cumsum(accrued-paid)
    lock = reserved > 0.
    # 完整占用区间只用于事后检查，发现冲突即失败，不回头删除订单。
    occupied = base.locked.to_numpy()
    free = base.free.to_numpy()-reserved+delta
    closing = base.closing_cash.to_numpy()-reserved+delta
    if (not np.isfinite([free, closing, delta]).all() or blocked[lock].any() or occupied[lock].any()
            or free.min() < -.01 or closing.min() < -.01
            or (payment > receipt+1.e-8).any() or (matched > orders).any()
            or (matched+payment > budget+.01).any() or reserved[-1] != 0. or delta[-1] < -.01):
        raise ArithmeticError("Additional repo displaces cash or committed orders")
    trades = pd.DataFrame(dict(date=path.index[i], maturity=path.index[i+1], available=path.index[i+duration],
                               budget=budget, days=span, requested=orders, principal=matched, fee=payment, gain=receipt,
                               quote=np.nan_to_num(rate), missing=np.isnan(rate)))
    ledger = pd.DataFrame(dict(locked=reserved, fee=paid, gain=accrued, surplus=delta, free=free, closing=closing),
                          index=path.index)
    return ledger, trades
