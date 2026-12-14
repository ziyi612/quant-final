"""先按已到账现金结算首日收盘买卖，下一交易日才允许再投入卖出回款。

日涨跌、成交开关和次日开盘相对价无法识别集合竞价中的真实排队或冲击。
重建第二交易日数据可运行 python code/settlement.py pack bars.sqlite data data/auctions.npz
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from trading_cost import BPS

import numpy as np
import pandas as pd

from continuation import readonly
from market_data import REFORM, dated_rows, describe, auction_bands, price_limits
from robustness import CANDIDATE, CONTROL

STYLES = (CONTROL, "iv_breadth", "peer", CANDIDATE)


def get_openings(db, exchange, codes, second, *, keep_status=False):
    days = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(second)}
    query = ("SELECT date,open,preclose,tradestatus,volume,isST FROM daily_bars "
             "WHERE code=? AND adjustflag='3' AND date IN (" + ",".join("?" for _ in days) + ")")
    relative = np.full((len(days), len(codes)), np.nan)
    status = np.zeros(relative.shape, dtype=np.uint8)
    for j, code in enumerate(codes):
        symbol = exchange+"."+code[:6]
        for d, op, prior, traded, volume, st in dated_rows(db, query, symbol, *days):
            if traded == 1 and (volume or 0) > 0 and (op or 0) > 0 and (prior or 0) > 0:
                relative[days[d], j] = op/prior
                if exchange == "sz" or keep_status:
                    status[days[d], j] = 1 + 2*st
    return relative, status


def pack(bars: Path, data: Path, destination: Path):
    panels = {}
    with closing(readonly(bars)) as db:
        for exchange, filename in (("sh", "market.npz"), ("sz", "transfer.npz")):
            with np.load(data/filename, allow_pickle=False) as x:
                dates = pd.DatetimeIndex(x["dates"])
                codes = x["codes"]
            if exchange == "sh":
                with np.load(data/"forward.npz", allow_pickle=False) as x:
                    dates = dates.append(pd.DatetimeIndex(x["dates"]))
            first = np.flatnonzero(~dates.to_period("M").duplicated())
            second = dates[first[dates[first] >= "2016-02-01"] + 1]
            relative, status = get_openings(db, exchange, codes, second)
            panels[exchange+"_dates"] = second.to_numpy("datetime64[D]")
            panels[exchange+"_codes"] = codes
            panels[exchange+"_relative"] = relative
            if exchange == "sz":
                panels["sz_status"] = status
    np.savez_compressed(destination, **panels)


def second_prices(path, exchange, bundle):
    """对齐每月第二个交易日。深市快照额外需要这一天的成交和 ST 标志。"""
    with np.load(path, allow_pickle=False) as data:
        codes = data[exchange+"_codes"]
        days = pd.DatetimeIndex(data[exchange+"_dates"])
        values = data[exchange+"_relative"]
        if exchange == "sz":
            status = data["sz_status"]
            if (status.shape != values.shape or not np.isin(status, (0, 1, 3)).all()
                    or not np.array_equal(status > 0, np.isfinite(values))):
                raise ValueError("Inconsistent Shenzhen auction flags")
        else:
            status = None
    if (not np.array_equal(codes, bundle.codes) or days.has_duplicates
            or values.shape != (len(days), len(codes)) or np.isinf(values).any() or (values <= 0).any()):
        raise ValueError("Invalid auction fields")
    return {day: (values[i], status[i] if status is not None else None) for i, day in enumerate(days)}


@dataclass(frozen=True)
class Impact:
    """第八讲的平方根冲击。单次冲击金额为 κσ × 成交额 × √(成交额/ADV)。

    限额和实际成交额都以初始净值为单位。冲击系数是情景假设，未用逐笔成交估计。
    """
    rate_cap: np.ndarray
    limit: np.ndarray

    @classmethod
    def build(cls, daily_vol, limits, participation, coefficient):
        risk = np.where(limits > 0, daily_vol, 0.)
        if (not 0 < participation <= 1 or coefficient < 0 or not np.isfinite(coefficient)
                or not np.isfinite(risk).all() or (risk < 0).any()
                or not np.isfinite(limits).all() or (limits < 0).any()):
            raise ValueError("Invalid volatility, impact or liquidity inputs")
        return cls(coefficient*risk*np.sqrt(participation), limits)

    def charge(self, fills):
        if (fills > self.limit+1e-12).any() or (fills < 0).any() or not np.isfinite(fills).all():
            raise ArithmeticError("Invalid per-auction participation")
        fraction = np.divide(fills, self.limit, out=np.zeros_like(fills), where=self.limit > 0)
        return float(fills @ (self.rate_cap*np.sqrt(fraction)))


@dataclass(frozen=True)
class ReservedBuy:
    units: np.ndarray
    ceiling: np.ndarray
    cash_available: float
    reserve: float


def available_for_buys(units, marks, cash, target_weight):
    """按已知价格计算尚可投入的现金，保留旧仓，不预支卖出回款。

    若股票现值为 V，净值为 N，买入金额及费用之和不超过 wN−V，则按该组标价
    买入后 V+金额 ≤ w(N−费用)。成交前的价格变化和未卖出的超额旧仓仍可造成偏差。
    """
    if (units.shape != marks.shape or units.ndim != 1 or not 0 <= target_weight <= 1+1e-10
            or not np.isfinite(cash) or cash < -1e-12 or not np.isfinite(units).all()
            or not np.isfinite(marks).all() or (units < 0).any() or (marks < 0).any()
            or ((units > 0) & (marks == 0)).any()):
        raise ValueError("Invalid current position or cash budget")
    value = float(units @ marks)
    return max(0., min(cash, target_weight*(value+cash)-value))


def reserve_buy(request, ceiling, cash, remaining, fee, impact=None):
    """委托数量只依赖上次收盘后已知的目标、价格上界、参与限额和现金。"""
    if (cash < -1e-12 or fee < 0 or (remaining < -1e-12).any()
            or (request < 0).any() or (ceiling < 0).any()
            or not np.isfinite([cash, fee]).all()
            or not all(np.isfinite(x).all() for x in (request, ceiling, remaining))):
        raise ValueError("Invalid settlement inputs")
    max_units = np.divide(np.maximum(remaining, 0.), ceiling, out=np.zeros_like(request), where=ceiling > 0)
    qty = np.minimum(request, max_units)
    # 以全部参与额度对应的最坏费率预留，不把事后实际冲击用于事前定量。
    bound = ceiling*(1+fee+impact.rate_cap) if impact is not None else None
    quote = qty @ bound if bound is not None else (qty @ ceiling)*(1+fee)
    if quote > 0:
        qty *= min(1., max(cash, 0.)/quote)
    reserved = qty @ bound if bound is not None else (qty @ ceiling)*(1+fee)
    return ReservedBuy(qty, ceiling, cash, float(reserved))


def match_buy(order, price, can_buy, fee):
    valid = can_buy & np.isfinite(price) & (price > 0) & (price <= order.ceiling)
    filled = np.where(valid, order.units, 0.)
    spent = filled*np.where(valid, price, 0.)
    if (order.reserve > order.cash_available+1e-12 or spent.sum()*(1+fee) > order.reserve+1e-12):
        raise ArithmeticError("Purchase was not fully funded")
    return filled, spent


def replay(b, signals, forecasts, spec, cfg, prices, mode, initial=None, *, opening_positions=None, target_rule=None,
           buy_policy=None, overlay=None, between=None, auction=None):
    """首日收盘只能用原现金买入。余单在次日开盘或收盘结算，两个交易日共用一次限额。"""
    import research as r
    from adaptive import trade_limits
    from execution import plan

    if mode not in ("next_open", "next_close"):
        raise ValueError("Unrecognized second auction")
    if auction is not None:
        auction.start(b, spec, cfg, mode)
    intraday_match = getattr(auction, "match_equity", None)
    retry_sales = getattr(auction, "retry_sales", False)
    session_available = intraday_match is not None and (mode == "next_close" or
                                                        getattr(auction, "full_stock_session", False))
    if retry_sales and not session_available:
        raise ValueError("Sale retry requires a complete intraday venue")
    extra_match = getattr(between, "settle_session", None)
    if intraday_match is not None and (overlay is not None or
            (between is not None and getattr(between, "enabled", True) and extra_match is None)):
        raise ValueError("Cannot combine intraday fills with daily rebalancing")
    if extra_match is not None and not session_available:
        raise ValueError("Standing orders require continuous trading")
    # between 只在两日换仓之外接管订单，不得改写已经过联合风控的目标。
    daily_rule = overlay if between is None else between
    if overlay is not None and any(x is not None for x in (target_rule, buy_policy, between)):
        raise ValueError("Incompatible trading policies")
    schedule = {s.execute_index: s for s in signals}
    start = int(b.dates.searchsorted(cfg["backtest_start"]))
    end = int(b.dates.searchsorted(cfg["backtest_end"], side="right"))
    if (min(schedule) != start or max(schedule)+1 >= end or len(schedule) != len(signals)
            or any(b.dates[i+1] not in prices or s.index+1 != i or i+1 in schedule
                   for i, s in schedule.items())):
        raise ValueError("Missing or misaligned second session")
    # 独立复验允许尾段改用另一种股票撮合，开关须在一整轮委托开始之前生效。
    active_from = getattr(auction, "active_from", start)
    if (not isinstance(active_from, (int, np.integer)) or not start <= active_from < end
            or active_from-1 in schedule):
        raise ValueError("Execution window splits an order")
    venue = auction
    enable_sales = retry_sales
    units, cash = (np.zeros(len(b.codes)), 1.) if initial is None else (initial[0].copy(), initial[1])
    previous = float(cash + units @ b.marks[start-1])
    fee = spec["cost_bps"]/10000
    coefficient = spec.get("impact_coefficient", 0.)
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Impact coefficient must be finite and nonnegative")
    bands = auction_bands(b.codes)
    ceilings = tuple(np.where(bands[3], 1.3, np.where(wide, 1.2, 1.1)) for wide in bands[:2])
    daily, records = [], []
    for i in range(start, end):
        auction = venue if i >= active_from else None
        retry_sales = enable_sales and auction is not None
        intraday_match = getattr(auction, "match_equity", None)
        date = b.dates[i]
        if between is not None:
            between.observe(i-1, previous)
        if opening_positions is not None:
            opening_positions.append(units.copy())
        if i in schedule:
            signal = schedule[i]
            upper = ceilings[int(date >= REFORM)]
            ranking = getattr(target_rule, "ranking", None)
            if ranking is not None:
                ranking.prepare(signal, units, cash, b.marks[i-1], spec, cfg, upper)
            _, selected, weights, _, _ = r.allocation(signal, units > 0, spec, cfg, b, forecasts, nav=previous)
            limits = trade_limits(signal.adv, spec["initial_capital"], cfg["capacity_participation"])
            target = np.zeros_like(units)
            target[selected] = weights
            if target_rule is not None:
                target = target_rule(signal, b.marks[:i], units, cash, target, limits, upper)
            if overlay is not None:
                target = overlay.rebalance(signal, target)
            orders = plan(units, cash, b.marks[i-1], target, limits, upper)
            exposed = (orders.buy > 0) | (orders.sell > 0)
            impact = (Impact.build(np.where(exposed, signal.volatility, 0.), limits, cfg["capacity_participation"], coefficient)
                      if coefficient else None)
            limit_buys = spec.get("cash_headroom", False)
            budget = available_for_buys(units, b.marks[i-1], cash, target.sum()) if limit_buys else cash
            args = (orders.buy, orders.ceiling, budget, limits, fee, impact)
            first_buy = (reserve_buy(*args) if buy_policy is None else
                         buy_policy(*args, mark=b.marks[i-1], volatility=signal.volatility, second=False))
            sell_order = np.minimum(orders.sell, np.divide(limits, orders.ceiling,
                                    out=np.zeros_like(units), where=orders.ceiling > 0))
            base_nav = previous
        extra = None
        if daily_rule is not None and i not in schedule and i-1 not in schedule:
            # 第 i 日交易前只传到 i-1 日收盘，预留现金后才能读取当日成交状态与价格。
            extra = daily_rule.prepare(i-1, units, cash, b.marks[:i], spec, cfg, ceilings[int(date >= REFORM)])
            if extra is not None and extra_match is not None and intraday_match is None:
                raise ValueError("Standing order submitted before session activation")
        ended = b.out <= np.datetime64(date.date())
        units[ended] = 0.
        # 盘中委托只传上一收盘价、已批准订单、持仓和退出状态，不能用当天收盘筛选股票。
        fund_match = getattr(auction, "match_funds", None)
        if fund_match is not None and (intraday_match is None or mode != "next_close"):
            raise ValueError("Unsupported joint execution")
        if intraday_match is not None:
            if i in schedule:
                session = intraday_match(i, "first", b.marks[i-1], first_buy, sell_order, units, ended)
                if fund_match is not None:
                    etfs = fund_match(i, "first", b.marks[i-1], first_buy, sell_order, units, ended)
            elif i-1 in schedule:
                session = intraday_match(i, mode, b.marks[i-1], second_buy, residual_sale, units, ended)
                if fund_match is not None:
                    etfs = fund_match(i, mode, b.marks[i-1], second_buy, residual_sale, units, ended)
            elif extra is not None:
                session = intraday_match(i, "between", b.marks[i-1], extra.funded, extra.sell, units, ended)
                fill = extra_match(extra, i, date, fee, session)
        mark = b.marks[i]
        pre = float(cash + units @ mark)
        bought = sold = intraday = reserved = buy_impact = sell_impact = 0.
        cash_before = cash
        if i in schedule:
            can_buy, can_sell = r.trade_masks(b, i, cfg, bands=bands)
            if hasattr(b, "restrict_auction"):
                can_buy = b.restrict_auction(date, "buy", can_buy)
                can_sell = b.restrict_auction(date, "sell", can_sell)
            if intraday_match is not None:
                can_buy[:-2] = can_sell[:-2] = False
            accepted, paid1 = match_buy(first_buy, mark, can_buy & ~ended, fee)
            released = np.where(can_sell & ~ended & (mark <= orders.ceiling), sell_order, 0.)
            if auction is not None and intraday_match is None:
                accepted, released = auction.apply(i, "first", mark, accepted, released, units)
                paid1 = accepted*mark
            proceeds = released * mark
            if intraday_match is not None:
                accepted[:-2], released[:-2], paid1[:-2], proceeds[:-2] = session
                if fund_match is not None:
                    accepted[-2:], released[-2:], paid1[-2:], proceeds[-2:] = etfs
                intraday = float((accepted-released)@mark+proceeds.sum()-paid1.sum())
            sold, bought = float(proceeds.sum()), float(paid1.sum())
            units += accepted - released
            # 到这里才收到首日卖出的回款。第二笔委托完全在本次收盘后定量。
            if impact is not None:
                buy_impact, sell_impact = impact.charge(paid1), impact.charge(proceeds)
            cash = max(0., cash - bought*(1+fee) - buy_impact) + sold*(1-fee) - sell_impact
            reserved = first_buy.reserve
            notional1 = paid1+proceeds
            remaining = np.maximum(orders.buy-accepted, 0.)
            next_upper = ceilings[int(b.dates[i+1] >= REFORM)]
            budget = available_for_buys(units, mark, cash, target.sum()) if limit_buys else cash
            args = (remaining, mark*next_upper, budget, limits-notional1, fee, impact)
            second_buy = (reserve_buy(*args) if buy_policy is None else
                          buy_policy(*args, mark=mark, volatility=signal.volatility, second=True))
            if target_rule is not None:
                second_buy = target_rule.after_close(units, mark, cash, second_buy, fee)
            if intraday_match is not None:
                residual_sale = np.zeros_like(units)
                if retry_sales:
                    # 首日收盘后确定补卖量。只用原卖单、实际余额及两天共用的金额上限。
                    room = np.divide(np.maximum(limits-notional1, 0.), mark*next_upper,
                                     out=np.zeros_like(units), where=mark > 0.)
                    residual_sale[:-2] = np.minimum.reduce(
                        [np.maximum(sell_order-released, 0.), units, room])[:-2]
                    if (residual_sale*second_buy.units > 0.).any():
                        raise ArithmeticError("Conflicting directions")
        elif i-1 in schedule:
            relative, flags = prices[date]
            if flags is None:
                st = b.frames["is_st"].iloc[i].to_numpy() == 1
                traded = b.frames["vol"].iloc[i].to_numpy() > 0
            else:
                st, traded = flags == 3, flags > 0
            limit = price_limits(bands, date, st, cfg)
            if mode == "next_open":
                price = b.marks[i-1]*relative
                possible = traded & np.isfinite(relative) & (relative > 0)
            else:
                price = mark
                relative = np.divide(mark, b.marks[i-1], out=np.zeros_like(mark), where=b.marks[i-1] > 0)
                possible = traded
            if cfg["approximate_price_limit_filter"]:
                possible = possible & (relative-1 < limit)
            if hasattr(b, "restrict_auction"):
                possible = b.restrict_auction(date, mode, possible)
            if intraday_match is not None:
                possible[:-2] = False
            filled, paid2 = match_buy(second_buy, price, possible & ~ended, fee)
            if intraday_match is not None:
                filled[:-2], retry, paid2[:-2], extra_sales = session
                if fund_match is not None:
                    filled[-2:], sold_funds, paid2[-2:], receipts = etfs
                    if sold_funds.any() or receipts.any():
                        raise ArithmeticError("Second order cannot sell funds")
                if (retry > residual_sale[:-2]+1.e-12).any() or (retry > units[:-2]+1.e-12).any():
                    raise ArithmeticError("Unfunded second sale")
            elif auction is not None:
                filled, _ = auction.apply(i, mode, price, filled, np.zeros_like(units), units)
                paid2 = np.where(filled > 0., price, 0.)*filled
            bought = float(paid2.sum())
            reserved = second_buy.reserve
            intraday = float(filled @ mark - bought)
            units += filled
            if impact is not None:
                buy_impact = impact.charge(paid2)
            cash = max(0., cash-bought*(1+fee)-buy_impact)
            total = notional1+paid2
            if retry_sales:
                sold = float(extra_sales.sum())
                units[:-2] -= retry
                intraday += sold-float(retry@mark[:-2])
                total[:-2] += extra_sales
                if impact is not None:
                    # 将两天卖出的金额合并计冲击，避免靠拆单自动降低模拟成本。
                    sell_impact = max(0., impact.charge(proceeds+np.r_[extra_sales, 0., 0.])-impact.charge(proceeds))
                cash += sold*(1-fee)-sell_impact
            if (total > limits+1e-12).any() or (accepted+filled > orders.buy+1e-12).any():
                raise ArithmeticError("Two-day order exceeded original units or participation")
            if between is not None and hasattr(between, "settled"):
                between.settled(i, limits, total)
                if retry_sales and hasattr(between, "credit_sale"):
                    between.credit_sale(i, sold*(1.-fee)-sell_impact)
            participation = np.divide(total*spec["initial_capital"], signal.adv*1000, out=np.zeros_like(total),
                                      where=signal.adv > 0)
            records.append({"signal_date": signal.date, "date": b.dates[i-1], "completion": date,
                            "target": float(target.sum()), "selected": len(selected),
                            "effective_target_count": float(target.sum()**2/(target @ target)) if target.any() else 0.,
                            "target_size_z": float(target @ np.nan_to_num(signal.z[:, 1])),
                            "first_buys": paid1.sum(), "first_sales": proceeds.sum(), "second_buys": bought,
                            "turnover": total.sum()/(2*base_nav), "max_participation": participation.max(),
                            "fills": int((notional1 > 1e-12).sum()+(paid2 > 1e-12).sum())})
            if retry_sales:
                records[-1].update(second_sales=sold, fills=records[-1]["fills"]+int((extra_sales > 1.e-12).sum()))
        elif extra is not None:
            if intraday_match is None:
                fill = daily_rule.execute(extra, i, date, mark, b.marks[i-1], ended, bands, cfg, fee)
            else:
                intraday = float(fill.change@mark+fill.sold-fill.bought)
            units += fill.change
            bought, sold, reserved = fill.bought, fill.sold, fill.reserved
            buy_impact, sell_impact = fill.buy_impact, fill.sell_impact
            cash = max(0., cash-bought*(1+fee)-buy_impact) + sold*(1-fee) - sell_impact
        cost = (bought+sold)*fee + buy_impact + sell_impact
        if bought*(1+fee)+buy_impact > reserved+1e-11 or sold*(1-fee) < sell_impact-1e-11:
            raise ArithmeticError("Insufficient reservation for size-dependent costs")
        nav = float(cash + units @ mark)
        if (not np.isfinite(nav) or nav <= 0 or cash < -1e-11 or (units < -1e-11).any()
                or abs(nav - (pre+intraday-cost)) > 1e-10 or abs(cash_before+sold-bought-cost-cash) > 1e-10):
            raise ArithmeticError(f"Two-session accounting error on {date}")
        daily.append({"date": date, "prior": previous, "close_before_trades": pre,
                      "cash_before": cash_before, "reserved": reserved, "bought": bought,
                      "sold": sold, "intraday": intraday, "trading_cost": cost, "nav": nav,
                      "return_net": nav/previous-1, "cash": cash, "holdings": int((units > 0).sum())})
        if "impact_coefficient" in spec:
            daily[-1].update(buy_impact=buy_impact, sell_impact=sell_impact)
        previous = nav
    return pd.DataFrame(daily), pd.DataFrame(records), (units, cash)


def collect(ledger, market, sample, panel, cohort, forecasts, spec, cfg, prices, mode, initial):
    """只为核心对照留存日初持仓。将份额复制后交给事后归因，不改变撮合过程。"""
    from attribution import STYLES as ATTRIBUTED, attribute
    trace = ([] if ledger is not None and spec["strategy"] in ATTRIBUTED
             and mode == "next_open" and spec["cost_bps"] == BPS else None)
    daily, trades, state = replay(panel, cohort, forecasts, spec, cfg, prices, mode, initial,
                                  opening_positions=trace)
    if trace is not None:
        detail, outside = attribute(panel, cohort, forecasts, trace, daily)
        for sink, frame in zip(ledger, (detail, outside)):
            sink.append(frame.assign(market=market, sample=sample, strategy=spec["strategy"]))
    return daily, trades, state


def study_market(root, path, market, *, core_only=False, ledger=None):
    import research as r
    from adaptive import Forecast, peer_score
    from continuation import extend_bundle, read_extension
    from forward import END
    from market_data import load_bundle
    from replication import summarize
    from transfer import START, load_panel

    cfg = dict(r.DEFAULT_CONFIG, data_dir=root, backtest_start=START)
    if market == "sh":
        b = load_bundle(cfg)
        x = read_extension(root/"forward.npz", b)
        adv = None
    else:
        b, adv, _ = load_panel(root/"transfer.npz", root/"market.npz")
    prices = second_prices(path, market, b)
    all_signals = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]

    def predict(panel, signals):
        return {s.index: Forecast({"peer5": peer_score(panel, s)}, {}, np.nan) for s in signals}

    fc = predict(b, all_signals)
    if market == "sh":
        live = extend_bundle(b, x, cfg["history_window"])
        later = dict(cfg, backtest_start="2026-01-01", backtest_end=END)
        recent = [s for s in r.build_signals(live, later) if s.execute_index is not None]
        future = predict(live, recent)
    earlier = [s for s in all_signals if s.date < pd.Timestamp("2017-12-01")]
    course = [s for s in all_signals if s.date >= pd.Timestamp("2017-12-01")]
    metrics, paths, events = [], [], []

    def run(sample, panel, signals, scores, spec, mode, initial=None):
        start = panel.dates[signals[0].execute_index]
        end = "2017-12-31" if sample == "earlier" else str(panel.dates[-1].date())
        p = dict(cfg, backtest_start=str(start.date()), backtest_end=end)
        daily, logs, state = collect(ledger, market, sample, panel, signals, scores, spec, p, prices, mode, initial)
        keys = {"market": market, "sample": sample, "strategy": spec["strategy"],
                "cost_bps": spec["cost_bps"], "execution": mode}
        short = sample in ("carry", "cash")
        stats = summarize(daily, logs, panel, p, initial is None, short)
        annual = p["annual_trading_days"]
        daily_rate = (p["management_fee_annual"]+p["custody_fee_annual"])/annual
        product = (1+stats["total_return"])*(1-daily_rate)**len(daily)
        metrics.append({**keys, **stats, "total_return_after_product_fees": product-1,
                        "annualized_after_product_fees": np.nan if short else product**(annual/len(daily))-1})
        paths.append(daily.assign(**keys))
        events.append(logs.assign(**keys))
        return state

    fixed = {item["strategy"]: item for item in r.make_specs(cfg)}
    schedules = ("next_open",) if core_only else ("next_open", "next_close")
    for mode in schedules:
        for name in STYLES:
            spec = fixed[name]
            run("earlier", b, earlier, fc, spec, mode)
            state = run("course", b, course, fc, spec, mode)
            if market == "sh":
                run("carry", live, recent, future, spec, mode, state)
                run("cash", live, recent, future, spec, mode)
    return pd.DataFrame(metrics), pd.concat(paths, ignore_index=True), pd.concat(events, ignore_index=True)


def study(output, data, panel):
    from research import save_csv, write_json
    ledger = ([], [])
    results = [study_market(data, panel, market, ledger=ledger) for market in ("sh", "sz")]
    for kind, frames in zip(("attribution", "outside"), ledger):
        save_csv(pd.concat(frames, ignore_index=True), output/f"settlement_{kind}.csv")
    for key, values in zip(("comparison", "daily", "rebalances"), zip(*results)):
        save_csv(pd.concat(values, ignore_index=True), output / f"settlement_{key}.csv")
    write_json(output/"settlement.json", {
        "input": describe(panel), "scenarios": sum(len(result[0]) for result in results),
        "scope": "Two-session orders were investigated after the original historical and Shanghai "
                 "2026 comparisons. No outcome is a prospective return.",
        "first": "Cash available before the auction funds all first-session closing buys. "
                 "First-session sale proceeds cannot fund purchases at that auction.",
        "second": "Only original unfilled buy quantities may be submitted at the next open or close. "
                  "Both sessions share one signal-date ADV allowance. No sell retry.",
        "caveats": "Daily auction proxies, fractional adjusted units, and assumed proportional costs. "
                   "No queue priority, actual broker execution or guaranteed market liquidity."})


def stress_market(data, market):
    """在 2018 至 2025 年同时改变初始资金和冲击系数。选股、时点、费率及参与上限均保持不变。"""
    import research as r
    from adaptive import Forecast, peer_score
    from market_data import load_bundle
    from replication import summarize
    from transfer import load_panel

    cfg = dict(r.DEFAULT_CONFIG, data_dir=data)
    if market == "sh":
        b, adv = load_bundle(cfg), None
    else:
        b, adv, _ = load_panel(data/"transfer.npz", data/"market.npz")
    prices = second_prices(data/"auctions.npz", market, b)
    signals = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]
    forecasts = {s.index: Forecast({"peer5": peer_score(b, s)}, {}, np.nan) for s in signals}
    specs = {s["strategy"]: s for s in r.make_specs(cfg)}
    summary, ledger = [], []
    for name in (CONTROL, CANDIDATE):
        for capital in (50_000_000, 100_000_000, 300_000_000):
            for k in (0., .5, 1.):
                spec = dict(specs[name], initial_capital=capital, impact_coefficient=k)
                d, trades, _ = replay(b, signals, forecasts, spec, cfg, prices, "next_open")
                keys = {"market": market, "strategy": name, "capital_rmb": capital, "kappa": k}
                amount = d.bought+d.sold
                impact = d.buy_impact+d.sell_impact
                summary.append({**keys, **summarize(d, trades, b, cfg, True, False),
                                "base_cost_bps": spec["cost_bps"], "traded_rmb": amount.sum()*capital,
                                "impact_rmb": impact.sum()*capital,
                                "average_extra_bps": impact.sum()/amount.sum()*10000,
                                "total_cost_rmb": d.trading_cost.sum()*capital})
                ledger.append(d.assign(**keys))
    return pd.DataFrame(summary), pd.concat(ledger, ignore_index=True)


def stress(output, data):
    from research import save_csv, write_json
    from market_data import sha256
    runs = [stress_market(data, m) for m in ("sh", "sz")]
    summary, daily = [pd.concat(x, ignore_index=True) for x in zip(*runs)]
    save_csv(summary, output/"impact_comparison.csv")
    save_csv(daily, output/"impact_daily.csv")
    write_json(output/"impact.json", {
        "scenarios": len(summary), "source_sha256": sha256(Path(__file__)),
        "cost": f"{BPS} bps plus kappa times signal-day trailing volatility times square root of the "
                "auction amount divided by trailing 20-session ADV. Both sides and both sessions are charged.",
        "limits": "Kappa is an uncalibrated stress assumption. It may overlap the base fee. "
                  "No recalibration to the 2026 follow-up. Fill quantities are constrained by cash."})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    for key in ("bars", "data", "destination"):
        build.add_argument(key, type=Path)
    check = commands.add_parser("check")
    for key in ("output", "data", "panel"):
        check.add_argument(key, type=Path)
    a = parser.parse_args()
    if a.command == "pack":
        pack(a.bars, a.data, a.destination)
        print(describe(a.destination))
    else:
        print("Testing fully reserved first-close orders and second-day purchases...", flush=True)
        study(a.output, a.data, a.panel)
        print("Testing capital, auction impact and pre-funded cost reserves...", flush=True)
        stress(a.output, a.data)
