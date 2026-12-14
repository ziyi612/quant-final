"""跨市场检验选股增量，缺少基本面和真实退市结算。各月独立持有，不含仓位信号。

重建命令 python code/peer_panels.py us-stocks.zip nse_dir au.zip br.zip data/peer_panels.npz
各数据来源、处理和已知局限见 us_pre1980.py、global_panels.py、extra_global.py。
印度数据来自 Timoth Dev A, NSE India Adjusted Equity Panel v3, CC BY-NC 4.0。
https://www.kaggle.com/datasets/timontunes/nse-india-adjusted-equity-panel/versions/3
https://creativecommons.org/licenses/by-nc/4.0/
仅保留每月当时能够计算的相对价格特征、匿名持有期涨跌幅及进出是否受阻。
日线来自历史快照，特别是早期美国和澳洲数据有严重的幸存者偏差，仅供非商业研究。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import COSTS

import extra_global
import global_check
import links
from adaptive import centered_rank
from market_data import month_ends
from stability import loss_tail


MARKETS = ("us_pre1980", *global_check.MARKETS, *extra_global.MARKETS)
SIZES = (25, 227, 117, 106, 189, 63)
DATES = ("date", "entry", "exit")
FEATURES = ("short", "stable", "market_short", "market_stable")
FLAGS = ("bought", "blocked")


def stock_features(prices):
    a, b = links.features(prices)
    r = np.diff(np.log(prices), axis=0)
    r -= np.median(r, axis=1)[:, None]
    return a, b, centered_rank(-r[-5:].sum(0)/(r[:-21].std(0)+1e-8)), centered_rank(-r[-63:].std(0))


def observations(x, market):
    marks, amount, dates = x["marks"], x["amount"], pd.DatetimeIndex(x["dates"])
    if (dates.has_duplicates or not dates.is_monotonic_increasing or dates[-1].year > 2025
            or marks.shape != amount.shape or marks.shape != (len(dates), len(set(x["codes"])))):
        raise ValueError("Invalid market or calendar")
    ends = month_ends(dates)
    for i, j in zip(ends[:-2], ends[1:-1], strict=True):
        if i < 252:
            continue
        p = marks[i-252:i+1]
        ids, state = global_check.past(p, amount[i-251:i+1], False)
        if state is None:
            continue
        a, b, c, d = stock_features(p[:, ids])
        held = marks[i+1:j+2, ids]
        bought = (amount[i+1, ids] > 0) & np.isfinite(held[0]) & (held[0] > 0)
        blocked = bought & ~((amount[j+1, ids] > 0) & np.isfinite(held[-1]))
        last = pd.DataFrame(held).ffill().to_numpy()[-1]
        ret = np.divide(last, held[0], out=np.ones(len(ids)), where=bought)-1
        yield pd.DataFrame(dict(market=market, date=dates[i], entry=dates[i+1], exit=dates[j+1],
                                short=a, stable=b, market_short=c, market_stable=d,
                                bought=bought, blocked=blocked, ret=ret))


def save(items, path):
    panel = pd.concat(items, ignore_index=True)
    fields = {k: panel[k].to_numpy("datetime64[D]" if k in DATES else str if k == "market" else None)
              for k in panel}
    np.savez_compressed(path, **fields)
    read(path)


def pack(us_zip, nse_dir, australia, brazil, destination):
    import global_panels
    import us_pre1980

    items = list(observations(us_pre1980.inputs(us_zip), "us_pre1980"))
    for market in global_check.MARKETS:
        x = global_panels.global_inputs(nse_dir if market == "india" else us_zip, market)
        items.extend(observations(x, market))
        del x
    for market, path in zip(extra_global.MARKETS, (australia, brazil), strict=True):
        for x in extra_global.panels(path, market):
            items.extend(observations(x, market))
    save(items, destination)


def read(path):
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"market", *DATES, *FEATURES, *FLAGS, "ret"}:
            raise ValueError("Wrong external inputs")
        frame = pd.DataFrame(dict(source))
    if (set(frame.market) != set(MARKETS) or frame.isna().any().any() or not np.isfinite(frame[[*FEATURES, "ret"]]).all().all()
            or any(frame[k].dtype != bool for k in FLAGS) or any(frame[k].dtype.kind != "M" for k in DATES)
            or (frame.ret < -1).any() or ((~frame.bought) & ((frame.ret != 0) | frame.blocked)).any()
            or not ((frame.entry > frame.date) & (frame.exit > frame.entry) & (frame.exit.dt.year <= 2025)).all()
            or not (frame.entry.dt.to_period("M") == frame.date.dt.to_period("M")+1).all()
            or not (frame.exit.dt.to_period("M") == frame.date.dt.to_period("M")+2).all()
            or frame.loc[frame.market.eq("us_pre1980"), "exit"].max().year >= 1980):
        raise ValueError("Invalid external observations")
    groups = frame.groupby(["market", "date"])
    if (frame.groupby("market").date.nunique().to_dict() != dict(zip(MARKETS, SIZES, strict=True))
            or groups.size().min() < 25
            or frame.groupby(["market", frame.date.dt.to_period("M")]).date.nunique().max() != 1
            or groups[["entry", "exit"]].nunique().max().max() != 1
            or groups[list(FEATURES)].mean().abs().max().max() > 1e-9
            or groups[list(FEATURES)].std(ddof=0).max().max() > 1+1e-9):
        raise ValueError("Wrong external coverage or ranks")
    times = groups[["entry", "exit"]].first()
    prior = times.groupby(level="market").exit.shift()
    if (times.entry < prior).any():
        raise ValueError("Overlapping external holding periods")
    return frame


def allocate(scores):
    """前五分之一等权，末位并列时平分剩余名额。"""
    n = (len(scores)+4)//5
    level = np.partition(scores, -n)[-n]
    chosen = (scores > level).astype(float)
    tied = scores == level
    chosen[tied] = (n-chosen.sum())/tied.sum()
    return chosen/n


def baskets(frame):
    for (market, day), g in frame.groupby(["market", "date"]):
        ret = g.ret.to_numpy()
        zero = np.where(g.blocked, -1., ret)
        graph = (g.short+g.stable).to_numpy()/2
        own = (g.market_short+g.market_stable).to_numpy()/2
        for arm, score in (("all", np.zeros(len(g))), ("individual", own), ("neighbors", graph)):
            w = allocate(score)
            yield dict(market=market, date=day, entry=g.entry.iat[0], exit=g.exit.iat[0], rule=arm,
                       count=len(g), active=int((w > 0).sum()), blocked=w@g.blocked.to_numpy(),
                       ic=np.mean(centered_rank(score)*centered_rank(ret)), gross=w@ret, zero=w@zero)


def checks(basket):
    """按目标仓位预留买卖各万分之五的费用。全部涨跌幅均为月度均值，尾部取最差 5% 月份。"""
    rows = []
    for market, group in basket.groupby("market"):
        for fee in COSTS:
            for arm, part in group.groupby("rule"):
                rate = 2*fee/10000
                rows.append(dict(market=market, cost_bps=fee, rule=arm, months=len(part), mean_ic=part.ic.mean(),
                                 avg_net=part.gross.mean()-rate, avg_zero=part.zero.mean()-rate,
                                 tail=loss_tail(part.gross-rate), mean_blocked=part.blocked.mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("us_zip", "nse_dir", "australia", "brazil", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pack(**vars(args))
