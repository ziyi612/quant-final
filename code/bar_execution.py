"""将前一收盘已确定的股票委托分配到盘中，基金仍按原收盘规则。见 bar_study.py。

每段开始前，申报不得超过上一完整五分钟成交股数的一定比例。结算时再对本段
实际股数应用同一上限。第一根和午后第一根只观察，不用未来成交量分割订单。
在两段交易之间累计执行量，不得突破日初给定的股数、现金和报价上限。
若区间价格触及日涨跌停代理范围，该段两边均不成交。每笔买入计该段最高价，
卖出计最低价，另扣原有佣金和冲击。尾盘对照用相同约束，仅允许最后一根成交。
这是保守的模拟计价。行情缺失、单边报价、排队及自身对行情的影响仍可能使模拟
不能实现。分段容量和资金约束可以检查，不能由此推断真实交易会按该价格成交。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from market_data import REFORM, auction_bands, price_limits


# 两所 A 股的申报价格最小变动单位为一分，普通限价四舍五入至分。
# https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml
# https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf#page=14
# https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20260424_10816474.shtml
# https://www.szse.cn/lawrules/service/member/t20260630_621404.html
ST_REFORM = pd.Timestamp("2026-07-06")


def cent_bounds(previous, masks, day, st, cfg):
    """整数分计价。保留原限幅缓冲，再排除触及实际取整边界的区间。

    适用于研究池的普通交易日，不还原无涨跌幅限制的例外、盘中价格笼子或委托队列。
    风险警示变更只影响可卖区间。即使限幅放宽，警示股仍不允许新买。
    """
    if (previous.ndim != 1 or previous.shape != st.shape or st.dtype != bool
            or previous.dtype.kind not in "iu" or (previous < 0).any() or (previous >= 2**31).any()
            or len(masks) != 4 or any(a.shape != st.shape or a.dtype != bool for a in masks)):
        raise ValueError("Invalid pre-session cents or market identifiers")
    narrow = st & (day < ST_REFORM)
    proxy = price_limits(masks, day, narrow, cfg)
    if day >= REFORM:
        narrow = narrow & ~masks[2]
    percent = np.where(masks[3], 30, np.where(masks[int(day >= REFORM)], 20, np.where(narrow, 5, 10)))
    p = previous.astype(np.int64)
    lower = np.maximum(1, np.minimum(p-1, (p*(100-percent)+50)//100))
    upper = np.maximum(p+1, (p*(100+percent)+50)//100)
    return proxy, lower, upper


def tradable(previous, band, high, low, ticks=None):
    """所有段共用已知盘前边界。上段触限不抹去下一段可参考的历史股数。"""
    ok = ((previous[:, None] > 0) & (low > previous[:, None]*(1.-band[:, None]))
          & (high < previous[:, None]*(1.+band[:, None])))
    if ticks is None:
        return ok
    lower, upper = ticks
    if lower.shape != previous.shape or upper.shape != previous.shape:
        raise ValueError("Unaligned trading limits")
    return ok & (low > lower[:, None]) & (high < upper[:, None])


def paced_fills(request, star, liquidate, limit):
    """把可交易手数均匀释放到 46 个时段。只在额度内追赶欠量，未到时间不得提前报出。"""
    n = len(request)
    if (limit.shape != (n, 48) or (limit < 0.).any() or not np.isfinite(limit).all()
            or limit[:, [0, 24]].any()):
        raise ValueError("Inconsistent session limits")
    lot = np.where(star, 200., 100.)
    pieces = np.maximum(1., np.floor(request/lot))
    filled = np.zeros_like(limit, dtype=float)
    done = np.zeros(n)
    periods = [k for k in range(48) if k not in (0, 24)]
    for step, k in enumerate(periods, 1):
        opened = np.floor(pieces*step/len(periods)+.5)
        # 科创板一次至少 200 股、之后逐股递增。清仓零头只随最后一批处理。
        due = np.where(opened >= pieces, request,
                       np.where(star, np.floor(opened*request/pieces), opened*lot))
        offered = np.minimum(np.maximum(due-done, 0.), limit[:, k])
        regular = np.where(star, np.where(offered >= 200., np.floor(offered), 0.),
                           100.*np.floor(offered/100.))
        filled[:, k] = np.where(liquidate & (opened >= pieces) & (limit[:, k] >= request-done),
                                np.maximum(0., request-done), regular)
        done += filled[:, k]
    return filled


def breakdown(bars, previous, band, star, volume_fraction, request, side, liquidate, ceiling, *, last, paced=False, ticks=None):
    """逐行是一只股票，逐列为先后 48 段。输入和返回数量均为实际股，价格以分计。"""
    n = len(request)
    if (bars.shape != (n, 48, 3) or any(a.shape != (n,) for a in
            (previous, band, star, request, side, liquidate, ceiling))
            or not np.isfinite([previous, band, request, ceiling]).all() or not np.isfinite(bars).all()
            or (bars < 0).any() or (bars[:, :, 0] < bars[:, :, 1]).any() or (previous < 0).any()
            or (request < 0.).any() or (ceiling < 0.).any() or not 0. < volume_fraction <= 1.
            or not ((band > 0.) & (band < 1.)).all() or not isinstance(last, (bool, np.bool_))
            or any(a.dtype != bool for a in (side, star, liquidate)) or (liquidate & ~side).any()):
        raise ValueError("Invalid intraday budget or prices")
    if not isinstance(paced, bool) or (last and paced):
        raise ValueError("Time slicing requires a complete session")
    high, low, volume = np.moveaxis(bars.astype(float), -1, 0)
    quote = np.where(side[:, None], low, high)
    valid = tradable(previous, band, high, low, ticks) & (quote <= ceiling[:, None])
    # 第一根与午休后的第一根不报单。下一根按其成交量限额，不假设上一根余量仍在。
    room = np.zeros_like(volume)
    room[:, 1:] = np.minimum(volume[:, :-1], volume[:, 1:])*volume_fraction
    room[:, 24] = 0.
    if last:
        room[:, :-1] = 0.
    room[~valid] = 0.
    limit = np.where(star[:, None], np.where(room >= 200., np.floor(room), 0.), 100.*np.floor(room/100.))
    # 之前的合法容量已足以成交整单时，后续段一律停止。零股只允许在全部退出时一次卖清。
    if paced:
        fill = paced_fills(request, star, liquidate, limit)
    else:
        rest = np.maximum(request[:, None]-(np.cumsum(limit, axis=1)-limit), 0.)
        fill = np.minimum(limit, rest)
        rounded = np.where(star[:, None], np.where(fill >= 200., np.floor(fill), 0.), 100.*np.floor(fill/100.))
        fill = np.where(liquidate[:, None] & (limit >= rest), fill, rounded)
    if ((fill > room+1.e-7).any() or (fill.sum(axis=1) > request+1.e-6).any()
            or ((fill > 0.) & ~valid).any()):
        raise ArithmeticError("Daily or interval budget breached")
    return fill, quote


class Session:
    close_only = True

    def __init__(self, tape, fraction, *, last, paced=False, retry_sales=False, pricing=None, cents=False):
        if not (0. < fraction <= 1.) or not isinstance(last, bool):
            raise ValueError("Invalid interval or volume restriction")
        if not isinstance(paced, bool) or not isinstance(retry_sales, bool) or (last and paced):
            raise ValueError("Inconsistent scheduling options")
        self.cents = cents
        self.paced, self.retry_sales, self.pricing = paced, retry_sales, pricing
        self.tape, self.fraction, self.last = tape, fraction, last
        self.events = []
        self.dates = None

    def start(self, b, spec, cfg, mode):
        if (self.dates is not None or mode != "next_close" or not 0 < spec["initial_capital"] < np.inf
                or hasattr(b, "restrict_auction") or len(b.codes) <= 2):
            raise ValueError("Need an independent two-session stock and fund account")
        self.capital, self.cfg = spec["initial_capital"], cfg
        self.dates = b.dates
        self.rows = self.tape.dates.get_indexer(self.dates)
        self.n = len(b.codes)-2
        self.cols = pd.Index(self.tape.codes).get_indexer(b.codes[:-2])
        self.bands = auction_bands(b.codes[:-2])
        self.clock = -1

    def match_equity(self, i, stage, prior, order, sell, held, ended):
        """在任何当日收盘价传入之前撮合。返回股票买股、卖股、扣款和进账四个向量。"""
        buy = order.units
        if (not self.clock < i < len(self.dates) or stage not in ("first", "next_close", "between")
                or any(a.shape != (self.n+2,) for a in (prior, buy, sell, held, ended, order.ceiling))
                or not np.isfinite([prior, buy, sell, held, order.ceiling]).all()
                or ended.dtype != bool or (sell < 0.).any() or (buy < 0.).any()
                or ((sell > held+1.e-10) & ~ended).any() or ((sell > 0.) & (buy > 0.)).any()):
            raise ValueError("Out-of-order session or invalid funded order")
        self.clock = i
        j = np.flatnonzero(((buy+sell)[:self.n] > 0.) & ~ended[:self.n])
        if (prior[j] <= 0.).any():
            raise ValueError("Order without a prior mark")
        previous, st, bars = self.tape.lookup(self.rows[i], self.cols[j])
        masks = tuple(mask[j] for mask in self.bands)
        ticks = None
        if self.cents:
            band, lower, upper = cent_bounds(previous, masks, self.dates[i], st, self.cfg)
            ticks = lower, upper
        else:
            band = price_limits(masks, self.dates[i], st, self.cfg)
        side = sell[j] > 0.
        liquidate = side & (sell[j] >= held[j]-1.e-13)
        approved = (buy[j]+sell[j])*prior[j]
        factor = prior[j]*self.capital*100./np.where(previous > 0., previous, 1.)
        request = (buy[j]+sell[j])*factor
        ceiling = order.ceiling[j]/prior[j]*previous
        # 当天已公告的风险警示状态只允许清退。未取得除权参考价或分钟线则不成交。
        allowed = (side | ~st) & (previous > 0.)
        fill, quote = breakdown(bars, previous, band, self.bands[0][j], self.fraction,
                                np.where(allowed, request, 0.), side, liquidate, ceiling,
                                last=self.last, paced=self.paced, ticks=ticks)
        if self.pricing is not None:
            # 撮合数量及报价范围已确定。分段均价仅影响结算金额，不重算本段或后续段的数量。
            quote = self.pricing(self.rows[i], self.cols[j], side, bars, fill, quote)
        joined = np.minimum(fill.sum(1)/factor, buy[j]+sell[j])
        value = (fill*quote).sum(1)/(100.*self.capital)
        if ((value > joined*order.ceiling[j]+1.e-11).any() or (joined > buy[j]+sell[j]+1.e-12).any()):
            raise ArithmeticError("Order exceeded reserved amount or shares")
        added, removed, paid, received = (np.zeros(self.n) for _ in range(4))
        added[j], removed[j] = np.where(side, 0., joined), np.where(side, joined, 0.)
        paid[j], received[j] = np.where(side, 0., value), np.where(side, value, 0.)
        volumes = bars[:, :, 2].astype(float)
        total = volumes[:, -1] if self.last else volumes.sum(axis=1)
        participation = np.divide(request, total, out=np.zeros_like(total), where=(total > 0.) & (previous > 0.))
        rate = np.divide(fill, volumes, out=np.zeros_like(fill), where=volumes > 0.)
        left = np.maximum(0., approved-joined*prior[j])
        self.events.append(dict(date=self.dates[i], stage=stage, requested=len(j),
                                missing=int(((total <= 0.) | (previous <= 0.)).sum()),
                                clipped=int((left > 1.e-12).sum()), above_five_pct=int((participation > .05).sum()),
                                peak_requested=participation.max(initial=0.), peak_filled=rate.max(initial=0.),
                                requested_buy=approved[~side].sum(), requested_sell=approved[side].sum(),
                                buy_cut=left[~side].sum(), sell_cut=left[side].sum(), filled_bars=int((fill > 0).sum()),
                                notional=value.sum(), cash_paid=paid.sum(), cash_received=received.sum()))
        if self.cents:
            hi, lo = bars[:, :, 0], bars[:, :, 1]
            crossed = tradable(previous, band, hi, lo) & ((lo <= lower[:, None]) | (hi >= upper[:, None]))
            self.events[-1]["at_rounded_limit"] = int((crossed & (volumes > 0)).sum())
            if (crossed & (fill > 0)).any():
                raise ArithmeticError("Fill at rounded daily price limit")
        return added, removed, paid, received
