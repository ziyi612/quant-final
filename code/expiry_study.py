"""用交割日交易结束后的信息控制股票风险。只交易原来的股票、ETF 和逆回购。

运行 python run.py --expiry 或 python code/expiry_study.py。离线只需逐日对数差。
按原始历史包复验可运行 python code/expiry_study.py CACHE --fetch，已有缓存可省略
--fetch。加 --pack 只重建输入。输入不含 2026 年。2010 年 4 月开始有沪深 300 股指期货，至少观察 63 天，
此前回到正常仓位。交割日为第三个星期五，节假日顺延。观察同一时间次月合约的
收盘价与结算价的对数差，除以次月序列过去 63 个交易日含当日的样本标准差。
标准差包括日历滚动，但每天的两种价格属于同一合约。没有连续合约换月跳空收益。

这是开发样本发现的待检验关联。观察过持仓量、跨月价差、日内振幅、收盘与结算
偏离、多种期限、不同股票篮子及不同仓位映射，不能把选出的相关性作显著性证据。
开发时用 2011 至 2014 和 2016 至 2019，事前知道原策略后期表现。首个复验方案
只在正偏离时下调股票目标，减仓幅度以一个原月中触发单位即 25 个百分点为限。
信号保持十个交易日。保留 25% 股票目标下限，实仓可低于或高于目标。解除后
回补需要有现金且通过最新组合风险复核。风控单最快在次一交易日收盘执行。

short 和 long 分别用 5 和 21 天，first、second、fourth_friday 改用月内其他星期五；
reverse 将信号方向翻转，static 关闭交割信号。上述对照不能替换预定方案。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import balanced
import cffex_archive as exchange
import diversified
import funds


CONTROLS = ("short", "long", "first", "second", "fourth_friday", "reverse")


FILE = "expiry_spread.npz"


def spreads(quotes):
    x = quotes[quotes.symbol.eq("IF")].sort_values(["date", "delivery"])
    if (x.empty or x.duplicated(["date", "delivery"]).any() or not x.groupby("date").size().eq(4).all()
            or not np.isfinite(x[["close", "settle", "volume"]]).all().all()
            or not (x[["close", "settle", "volume"]] > 0.).all().all()):
        raise ValueError("Missing or duplicate futures quotes")
    next_month = x.loc[x.groupby("date").cumcount().eq(1)].set_index("date")
    ratio = np.log(next_month.close/next_month.settle)
    days = ratio.index
    check = days.isin(exchange.maturities(days)) & (np.arange(len(days)) >= 62)
    if not np.array_equal(next_month.delivery[check], (days[check].to_period("M")+1).strftime("%y%m")):
        raise ValueError("Unexpected next delivery month")
    return ratio


def standardize(ratio):
    if not np.isfinite(ratio).all():
        raise ValueError("Invalid daily spread")
    days = ratio.index
    sd = ratio.rolling(63).std()
    strength = (ratio/sd.where(sd > 1.e-10)).fillna(0.)
    expiry = days.isin(exchange.maturities(days))
    return pd.DataFrame(dict(strength=strength, expiry=expiry, ready=sd.notna()), index=days)


def features(quotes):
    return standardize(spreads(quotes))


def load(data, directory=None, fetch=False, *, pack=False):
    days = funds.calendar(data)
    days = days[days >= "2010-04-16"]
    if directory is None:
        if fetch or pack:
            raise ValueError("Supply an archive directory when fetching or packing")
        with np.load(data/FILE, allow_pickle=False) as src:
            values = src["spread"]
            if (not pd.DatetimeIndex(src["days"]).equals(days) or values.shape != (len(days),)
                    or values.dtype != np.float64):
                raise ValueError("Mismatched daily spread")
        return standardize(pd.Series(values, index=days.rename("date")))
    ratio = spreads(exchange.load(data, directory, days, fetch=fetch))
    if not ratio.index.equals(days):
        raise ValueError("Missing contract observations")
    if pack:
        np.savez_compressed(data/FILE, days=days.to_numpy("datetime64[D]"), spread=ratio.to_numpy())
    return standardize(ratio)


def align(dates, frame):
    if (not len(dates) or frame.empty or not dates.is_unique or dates.hasnans
            or not dates.is_monotonic_increasing or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing or not np.isfinite(frame.strength).all()
            or not dates[dates >= frame.index[0]].isin(frame.index).all()):
        raise ValueError("Misaligned equity and futures calendars")
    events = frame.index
    friday = events.dayofweek == 4
    by = {"expiry": frame.expiry, "first": friday & (events.day <= 7),
          "second": friday & (events.day >= 8) & (events.day <= 14),
          "fourth_friday": friday & (events.day >= 22) & (events.day <= 28)}
    paths = {}
    for name, length in (("expiry", 10), ("first", 10), ("second", 10), ("fourth_friday", 10),
                         ("short", 5), ("long", 21)):
        active = by.get(name, by["expiry"])
        score = frame.strength.where(frame.ready, 0.).where(active)
        paths[name] = score.ffill(limit=length-1).reindex(dates).fillna(0.).to_numpy()
    paths["reverse"] = -paths["expiry"]
    return pd.DataFrame(paths)


def targets(tape, anchors):
    if (anchors.empty or not anchors.index.is_unique or not anchors.index.is_monotonic_increasing
            or not tape.index.is_unique or not tape.index.is_monotonic_increasing
            or not anchors.index.isin(tape.index).all() or not anchors.between(.25, 1.).all()
            or not np.isfinite(tape.strength).all()):
        raise ValueError("Invalid exposure or futures signal")
    base = (.98*anchors.reindex(tape.index).ffill()).clip(lower=.25)
    limit = (base-.25*tape.strength.clip(0., 1.)).clip(lower=.25)
    return tape.assign(normal=base, limit=limit, floor=limit, braking=limit < base)


class Controller(diversified.Controller):
    def start(self, schedule):
        self.schedule = schedule
        if "static" not in self.tape:
            anchors = pd.Series([self.budgets.at[s.date] for s in schedule], index=[s.index for s in schedule])
            self.tape = targets(self.tape, anchors)


def account(prepared, table, inputs, tape, groups, state, start, end, capital, fee, severe, rates, *,
            enabled, explain, mode):
    signal = mode if mode in CONTROLS else "expiry"
    tape = tape.assign(strength=tape[signal])
    c = Controller(prepared, table, inputs, tape, capital, fee, severe, enabled, state,
                   risk=False, equal_funds=True)
    if explain:
        c.record_opening(prepared[0])
    d, t, e = balanced.replay(c, prepared, groups, state, start, end, capital, fee, severe, rates)
    if "static" not in tape:
        j = prepared[0][0].dates.get_indexer(d.index)-1
        d["normal"] = c.tape.loc[j, "normal"].to_numpy()
        d["braking"] = c.tape.loc[j, "braking"].to_numpy()
        if ((d["limit"] > d.normal+1.e-10).any() or (d.normal-d["limit"] > .25+1.e-10).any()
                or not d["limit"].between(.25, .98).all()):
            raise ArithmeticError("Invalid reduction in exposure")
    if explain:
        d.attrs["attribution"] = c.attribute(d)
    return d, t, e


if __name__ == "__main__":
    import balanced_study
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_expiry")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.cache is None and (args.pack or args.fetch):
        parser.error("Provide CACHE with --pack or --fetch")
    frame = load(args.data, args.cache, args.fetch, pack=args.pack)
    if not args.pack:
        balanced_study.study(args.data, args.output, rule="expiry", external=frame)
