"""在韩国两个市场分别复验每日仓位规则。主回测不需要外部数据或网络。

首次运行 python code/diversified_transfer.py CACHE OUTPUT --fetch，另需 pyarrow。
已有本地缓存时省略 --fetch。取数版本、缺报和连续 20 日无记录的减记方法见
rotation_transfer.py，不分发原始日线。1999—2000、2006—2007、2016—2017
各为后续区间预热，分别独立建仓。第一段为本轮新引入的异地历史数据。

不移植 A 股财报、选股或基金。每月在当时可投资的股票中等权，按固定股票目标
60% 设置两组的起始预算。一组仅按月重设，另一组在此基础上应用相同日频信号、
触发幅度和最多三次尝试。每次只用已有现金，下一收盘撮合一次。
费用统一按每笔成交的万分之五计算，不含韩国股息、税制差异和实际排队顺序。

历史交易幅度的近似取值按普通交易日处理。主板资料见
https://www.kcmi.re.kr/kcmifile/oldreportdata/0000185_2.pdf#page=27
KOSDAQ 自 2005 年 3 月 28 日从 12% 调至 15%，见
https://www.mk.co.kr/news/etc/11881753
近年样本沿用 rotation_transfer.py。保留 0.2 个百分点余量，未还原特别复牌例外。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import daily_transfer as dt
import diversified as dv
import guard_transfer as gt
import rotation_transfer as kr
import unified_study as us
from breadth_study import save


EARLY = {
    1999: ("e6b8d791cdd40aeb8a4960ad842e762401c4c4fd4879690f05e668ba25bb5a72", 319535, 249),
    2000: ("2b130e1cfdbe475f25dd429fb8754a094d5c6ca3fbef376de14dde3093faca9c", 353843, 241),
    2001: ("995af4b9fb9d16640d2079ea4b75ef3c6fae2e779a0ff6c4378185af749eebf0", 379193, 246),
    2002: ("c43d2550b8cc81b2f8c0602ecbaa2754d2601405200ccc76ad4ee62b316fbf58", 410520, 244),
    2003: ("ab88a3937e8665f4690a5caadd291f80116cbaea829c0b4f609760e9d85526d8", 428493, 247),
    2004: ("a4443aa39a80b7ee0f22ac923102316690a5481d4b863d6067b8ea728ec1ed02", 434124, 249),
    2005: ("9e8e5e642c5e821eaf268703c347c5c444c529ba26b8b7c302e6ff95f3113344", 435994, 249),
}
BASE = .60


def bands(days, venue):
    if venue not in kr.VENUES:
        raise ValueError("Invalid board")
    historical = np.where(days < pd.Timestamp("2015-06-15"), .15, .30)
    if venue == "KSQ":
        return np.where(days < pd.Timestamp("2005-03-28"), .12, historical)
    return historical


def schedule(market, sections):
    obs = dt.universes(sections)
    samples = []
    for (i, ids, small), s in zip(obs, sections, strict=True):
        groups = np.array_split(ids[np.argsort(-s.small, kind="stable")], 5)
        samples.append((i, ids, small, np.concatenate(groups[3:])))
    tape = dv.market_path(market.marks, samples)
    anchors = pd.Series(BASE/.98, index=[s[0] for s in obs])
    return obs, dv.targets(tape, anchors)


def study(folder, output, *, fetch=False):
    summaries, daily, pairs = [], [], []
    for archive, start, months in ((EARLY, "2001-01-01", 60), (gt.ARCHIVE, "2008-01-01", 84),
                                   (kr.ARCHIVE, "2018-01-01", 96)):
        market = kr.load(folder, fetch, archive=archive)
        for board, venue in enumerate(kr.VENUES, 1):
            sections = kr.observations(market, board, start=start, months=months)
            obs, tape = schedule(market, sections)
            for fee, carry in ((BPS, False), (BPS, True)):
                key = dict(board=venue, start=start, end=str(market.days[-1].date()),
                           cost_bps=fee, assumption="carry" if carry else "loss")
                metrics, nav = [], []
                for name in ("monthly", "diversified"):
                    limits = tape.assign(limit=BASE) if name == "monthly" else tape
                    d = dt.account(market, obs, limits, fee, band=bands(market.days, venue),
                                   carry=carry, rule=name)
                    if (not (d.signal_date < d.index).all() or d.monthly.sum() != months
                            or (d.max_participation > .05+1e-10).any() or d.cash.min() < -1e-10):
                        raise ArithmeticError("Invalid transfer account")
                    item = us.metrics(d, kr.CAPITAL)
                    metrics.append(item)
                    nav.append(d.nav)
                    reported = {k: v for k, v in item.items()
                                if k not in ("stock_cost_rmb", "repo_profit_rmb", "stock_only_annualized")}
                    summaries.append(dict(**key, rule=name, **reported, cost_krw=item["stock_cost_rmb"],
                                          write_off_days=int(d.write_off.gt(0).sum()),
                                          extra_orders=int((d.adjusted & ~d.monthly).sum())))
                    daily.append(d.reset_index().assign(**key, rule=name))
                pairs.append(dict(**key, **us.contrast(*metrics, *nav)))
            print("KRX", venue, start, months, flush=True)
        del market
    comparison = pd.DataFrame(pairs).drop(columns="stock_only_annualized_change")
    save(dict(accounts=pd.DataFrame(summaries), daily=pd.concat(daily, ignore_index=True),
              comparisons=comparison), output)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    study(args.folder, args.output, fetch=args.fetch)
