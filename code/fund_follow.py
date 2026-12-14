"""在 2026 年已看过的 227 个交易日中，检验基金交易假设是否高估可成交份数。

python code/fund_follow.py 在 --depth 的同一起点上更换基金撮合方式。股票保持相同的
信号、执行、成本与风控规则，账户独立决策。close 沿用原基金的每日收盘价。daily
按每日量价限制，hour 用开盘后第二个小时，quarter 只在后 49 天改用 15 分钟。
见 fund_trades.py。另在每种持仓上加入与 carry_study 相同的空档隔夜回购。
第二日只补买、不补卖。后两种时段选择是数据覆盖和保守成交假设，未按结果选时。

accounts 是全期、latest 是最后 49 日，均用前一日资产起算。日线作为正式收盘标记，
不可用日内终值覆盖。缺少真实委托、成交价、队列和冲击数据。相同市场上的
多次模拟并非独立检验，本脚本不拟合参数，不把小于一年的涨跌换算成年化收益。
输入由 carry_study 及 fund_trades 生成。另加 CACHE --pack 可用原始行情重建新增查询，
需已重建两个基础市场档案。显式加 --fetch 才获取所缺原档。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
from trading_cost import check_costs
import carry_inputs
import carry_study
import depth_inputs
import depth_study as depth
import fund_trades
import minute_inputs
import response_inputs
import window_study as study


CLOCKS = ("close", *fund_trades.CLOCKS)
RULES = ("guarded", "depth")
FILES = ("follow_bars.npz", "follow_prices.npz", "follow_capacity.npz")
KEY = ["capital", "cost_bps", "severe", "window", "level", "rule", "clock"]


def scenarios():
    for method, level in depth.orders.SCENARIOS:
        for rule in RULES:
            for clock in CLOCKS:
                yield method, level, rule, clock


def simulate(book, plan, job, market, capacity, quotes, method, level, rule, clock):
    if job[0] != "extension" or clock not in CLOCKS or rule not in RULES:
        raise ValueError("Unexpected continuation account")
    tag = dict(zip(KEY, (*job[3:], method, level, rule, clock), strict=True))
    dealer = None if clock == "close" else fund_trades.Dealer(quotes, book[0][0][0], job[3], level, method, clock)
    result, _, _ = depth.simulate(book, plan, job, market, capacity, method, level, rule, funds=dealer)
    path, extra, orders, _ = result[2]
    if (len(path) != 227 or not path.index.equals(quotes.days[-227:]) or path.index[177] != study.snap.END
            or extra["extra"] or path.cash.min() < -1.e-10):
        raise ArithmeticError("Unexpected follow-up calendar")
    events = fund_trades.audit(path, orders, quotes, job[3], dealer)
    active, stress, _ = carry_study.funded(path, orders, plan, job[3], quotes.days[-227:])

    def score(start):
        rows = []
        sample = events[events.date >= path.index[start]]
        for funding, account in (("original", path), ("additional", active)):
            stats = study.period(account, start)
            for column in ("gold", "bond"):
                x = account[column]/(account.nav+account.interest)
                stats[column] = x.iloc[start:].mean()
            stats.update(fund_traded=sample.notional.sum(), peak_day_share=sample.participation.max(),
                         above_one=int(sample.participation.gt(.01+1.e-10).sum()),
                         above_five=int(sample.participation.gt(.05+1.e-10).sum()))
            rows.append(dict(**tag, funding=funding, **stats))
        return pd.DataFrame(rows)

    daily = path.assign(surplus=active.interest-path.interest).rename_axis("date").reset_index()
    return dict(accounts=score(0), latest=score(178), daily=daily.assign(**tag),
                orders=events.assign(**tag), funding=stress.assign(**tag))


def prefix(daily, events):
    """换用短时段之前，逐日持仓、净值及已成交基金委托必须完全相同。"""
    records = []
    orders = events.groupby(KEY[:-1])
    for k, data in daily.groupby(KEY[:-1]):
        checks = {}
        for name, rows in (("sessions", data), ("orders", orders.get_group(k))):
            early = rows[rows.date <= study.snap.END]
            a, b = [early[early.clock.eq(c)].drop(columns="clock").reset_index(drop=True)
                    for c in ("hour", "quarter")]
            if a.empty or (name == "sessions" and (len(a) != 178 or not a.date.is_unique)):
                raise ValueError("Incomplete hourly comparison")
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            checks[name] = len(a)
        records.append(dict(**dict(zip(KEY[:-1], k, strict=True)), **checks))
    return pd.DataFrame(records)


def finish(items, output):
    tables = {k: pd.concat(v, ignore_index=True) for k, v in items.items()}
    wanted = {(*job[3:], *case) for job in study.jobs("extension") for case in scenarios()}
    extra = {"accounts": ["funding"], "latest": ["funding"], "daily": ["date"],
             "orders": ["date", "symbol"], "funding": ["stress"]}
    for name, frame in tables.items():
        if set(frame[KEY].itertuples(index=False, name=None)) != wanted or frame.duplicated(KEY+extra[name]).any():
            raise ValueError("Unexpected availability of fund trades")
    if len(tables["accounts"]) != 2*len(wanted) or len(tables["latest"]) != 2*len(wanted):
        raise ValueError("Missing cost or liquidity test")
    check_costs(tables["daily"])
    tables["prefix"] = prefix(tables["daily"], tables["orders"])
    save(tables, output)
    return tables


def run(data, output, cache=None, *, pack=False, fetch=False):
    if cache is None and (pack or fetch):
        raise ValueError("Need the original market archives")
    if cache is None:
        base, table = carry_inputs.part(data, "recent")
        market = minute_inputs.read(data, known=base, files=FILES[:2])
        capacity = response_inputs.append(table, depth_inputs.read(data, FILES[2]))
    else:
        market, capacity = response_inputs.raw(data, cache, fetch, period="recent", record=pack)
    quotes = fund_trades.read(data)
    items = {}
    for book, plan, job in study.forward(data):
        for case in scenarios():
            for name, frame in simulate(book, plan, job, market, capacity, quotes, *case).items():
                items.setdefault(name, []).append(frame)
        print(*job[3:], flush=True)
    results = finish(items, output)
    if pack:
        response_inputs.supplement(data, carry_inputs.part(data, "recent"), (market, capacity), FILES)
    return results


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_fund_follow")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output, args.cache, pack=args.pack, fetch=args.fetch)
