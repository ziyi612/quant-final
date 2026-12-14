"""检验从来没有参与拟合的 IWM 与 SPY。运行 python run.py --risk-transfer。

模型和惩罚系数完全由 risk_path 的 A 股 2020 年以前记录确定。外部序列只提供
当时美国的 1、5、21、63、252 日输入及事后风险标签。small 对应 IWM，rest 对应
SPY。broad 是 1:4 的组合，spread 是前者减后者。只看风险和减仓行为的可迁移性，
不把美国两只基金当成中国可选股票池，不以今天的指数成份追溯历史。

将分钟起始标签转为纽约当地时间，常规 09:30 至 16:00，半日市截至 13:00，
不含终点。每五分钟取最高最低价中点，无成交的段延用上个标记。常规时段最后
一根的收价代理当日收盘，没有另行加回分红，也不能证明其为正式收盘竞价价格。
不是按基金净值计算的总回报。minute_coverage 按年度记录缺失。两个市场不同时区，
交易时间、分红和波动结构不同，且共同承受全球风险，检验不意味着独立样本外收益。

固定仓位对照首日收盘全额买入一种基金。应对账户最早第三个交易日按前一日风险
信号卖出，每月第一日恢复到全额。保留份额比例与费用缓冲见 risk_action.keep。
允许碎股，按买卖双方各自交易额扣费，不计冲击、利息、汇率和额外税负。所有结果
都从现金重新起算，最后按市值计，不提前卖出。这里只检验同一减仓逻辑在指数上的
影响，不模拟 A 股选股收益。2026 年只报告截至原档结束的累计变化。

可选原始核对与重建为 python code/risk_transfer.py CACHE --pack，另需 pyarrow 与
纽约时区数据库，加 --fetch 才下载。只打包每日变动及平方统计量，不打包原行情。
来源为 Syncster Historical Market Data 两只基金固定版本分钟记录，SHA256 如下。
https://huggingface.co/datasets/syncster-data/historical-market-data
https://www.nyse.com/trade/hours-calendars
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import COSTS

import numpy as np
import pandas as pd

import common_risk as risk
from market_snapshot import Archive
import risk_action
import risk_forecast
import risk_path


FILE = "transfer_risk.npz"
BASE = ("https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/"
        "eff0dac55d843b3b83caec819efa213021a3e3e5/data/stocks/1m/")
SOURCES = {
    "IWM": Archive(BASE+"I/IWM.parquet", 15_812_721, "c2a3d2f8f9ab12962e129061efdf135b638c48d05903b8e04595970fcf54e354"),
    "SPY": Archive(BASE+"S/SPY.parquet", 16_801_053, "267e48ab348dcf71003d73247e7ac692c5c73fab176db9bd2248cdd16f0a2f2a"),
}
# NYSE Group Holiday and Early Closings Calendars，截止 2026-10-23。
# https://ir.theice.com/press/news-details/2014/NYSE-Group-2016-Holiday-Calendar-and-Early-Closings/default.aspx
# https://ir.theice.com/press/news-details/2016/NYSE-Group-announces-2018-and-2019-holiday-and-early-closings-calendar/default.aspx
# https://ir.theice.com/press/news-details/2019/NYSE-Group-Announces-2020-2021-and-2022-Holiday-and-Early-Closings-Calendar/default.aspx
# https://s2.q4cdn.com/154085107/files/doc_news/NYSE-Group-Announces-2022-2023-and-2024-Holiday-and-Early-Closings-Calendar-2021.pdf
# https://ir.theice.com/press/news-details/2023/NYSE-Group-Announces-2024-2025-and-2026-Holiday-and-Early-Closings-Calendar/default.aspx
HALF = pd.to_datetime(["2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23", "2018-12-24",
                       "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24", "2021-11-26",
                       "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24",
                       "2025-07-03", "2025-11-28", "2025-12-24"])


def bars(frame, symbol):
    if (frame.empty or not frame.symbol.eq(symbol).all() or frame.ts.isna().any() or frame.ts.duplicated().any()
            or frame.ts.dt.tz is None or not frame.ts.dt.floor("min").equals(frame.ts)):
        raise ValueError("Missing symbol, repeated minute or unknown time zone")
    stamp = frame.ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    dates = stamp.dt.normalize()
    minutes = stamp.dt.hour*60+stamp.dt.minute
    keep = (minutes >= 570) & (minutes < np.where(dates.isin(HALF), 780, 960))
    core = frame.loc[keep, ["high", "low", "close", "volume"]].assign(
        date=dates[keep], minute=minutes[keep]-570).sort_values(["date", "minute"])
    if (core.empty or not np.isfinite(core.select_dtypes("number")).all().all()
            or (core.volume <= 0.).any() or (core.low <= 0.).any()
            or not core.close.between(core.low, core.high).all()):
        raise ValueError("Unusable ETF prices")
    daily = core.groupby("date", sort=True)
    days = pd.DatetimeIndex(daily.size().index)
    if not daily.minute.min().eq(0).all():
        raise ValueError("Missing opening minute")
    expected = np.where(days.isin(HALF), 210, 390)
    counted = daily.size().to_numpy()
    segments = core.groupby(["date", core.minute//5])
    mid = ((segments.high.max()+segments.low.min())*.5).unstack().reindex(columns=np.arange(78))
    final = daily.close.last().to_numpy()
    info = np.column_stack([expected, counted, mid.notna().sum(axis=1), daily.minute.max()+1])
    marks = np.column_stack([final[:-1], mid.ffill(axis=1).to_numpy()[1:], final[1:]])
    returns = np.diff(marks, axis=1)/marks[:, :1]
    np.testing.assert_allclose(returns.sum(1), final[1:]/final[:-1]-1., rtol=0., atol=1.e-12)
    return days[1:], returns, info[1:]


def aggregate(moves):
    if moves.ndim != 3 or moves.shape[1:] != (2, 79) or not np.isfinite(moves).all():
        raise ValueError("Missing intraday ETF observations")
    path = risk.WEIGHTS@moves
    day = path.sum(2)
    return np.stack([day, (path**2).sum(2), 2.*(np.minimum(path, 0.)**2).sum(2)], axis=2)


def build(cache, fetch):
    series, count = [], []
    days = None
    for code, file in SOURCES.items():
        frame = pd.read_parquet(file.local(cache, fetch))
        dates, paths, coverage = bars(frame, code)
        if days is not None and not dates.equals(days):
            raise ValueError("The two trading calendars differ")
        days = dates
        series.append(paths)
        count.append(coverage)
    return days, aggregate(np.stack(series, axis=1)), np.stack(count, axis=1)


def save_pack(data, dates, stats, counts):
    np.savez_compressed(data/FILE, dates=dates.to_numpy("datetime64[D]"), stats=stats,
                        counts=counts.astype(np.uint16), symbols=np.array(list(SOURCES)))


def read(data):
    with np.load(data/FILE, allow_pickle=False) as z:
        days = pd.DatetimeIndex(z["dates"])
        stats, counts, symbols = z["stats"], z["counts"], z["symbols"]
    if (len(days) != 2717 or days[0] != pd.Timestamp("2016-01-05") or days[-1] != pd.Timestamp("2026-10-23")
            or not np.array_equal(symbols, list(SOURCES)) or not days.is_unique or not days.is_monotonic_increasing
            or not HALF.isin(days).all() or counts.shape != (len(days), 2, 4) or counts.dtype != np.uint16
            or not (counts > 0).all() or not (counts[:, :, 0] == np.where(days.isin(HALF), 210, 390)[:, None]).all()
            or (counts[:, :, 3] > counts[:, :, 0]).any() or (counts[:, :, 1] > counts[:, :, 3]).any()
            or (counts[:, :, 2]*5 > counts[:, :, 0]).any() or (counts[:, :, 2]*5 < counts[:, :, 1]).any()
            or stats.shape != (len(days), len(risk.FACTORS), 3) or not np.isfinite(stats).all()
            or (stats[:, :, 1:] < 0.).any() or (stats[:, :, 2] > 2.*stats[:, :, 1]+1.e-12).any()):
        raise ValueError("Inconsistent external risk archive")
    np.testing.assert_allclose(stats[:, :, 0], stats[:, :2, 0]@risk.WEIGHTS.T, rtol=0., atol=1.e-12)
    return days, stats, counts


def prepared(stats):
    day = stats[:, :, 0]
    raw = np.stack([day**2, 2.*np.minimum(day, 0.)**2, stats[:, :, 1], stats[:, :, 2]], axis=2)
    return risk.scaled(day, raw)


def audit(days, counts):
    results = []
    for j, code in enumerate(SOURCES):
        for year in days.year.unique():
            planned, measured, bins, closing = counts[days.year == year, j].astype(int).T
            results.append(dict(symbol=code, year=year, days=len(planned), half_days=int((planned == 210).sum()),
                                minutes=int(measured.sum()), missing=int((planned-measured).sum()),
                                gaps=int((measured < planned).sum()), incomplete_close=int((closing < planned).sum()),
                                missing_blocks=int((planned//5-bins).sum())))
    return pd.DataFrame(results)


def hold(days, daily, fraction, fee):
    """首日与每月第一日按金额买，非例行日按上个收盘已经确定的份额卖。"""
    if (not days.is_unique or not days.is_monotonic_increasing or not len(days) or days.hasnans
            or daily.shape != fraction.shape or daily.shape != (len(days),)
            or not np.isfinite([daily, fraction]).all() or (daily <= -1.).any()
            or not ((fraction >= 0.) & (fraction <= 1.)).all() or not 0. <= fee < 1.):
        raise ValueError("Invalid ETF order")
    price, cash, units, anchor, since = 1., 1., 0., 0., 0
    rows = []
    for i, date in enumerate(days):
        initial = cash+units*price
        reset = not i or days[i-1].month != date.month
        request = max(0., units-anchor*fraction[i-1]) if not reset and since >= 2 else 0.
        price *= 1.+daily[i]
        buy, sell = (max(0., cash)/(1.+fee) if reset else 0.), request*price
        cost = (buy+sell)*fee
        units += buy/price-request
        cash += sell-buy-cost
        if reset:
            anchor, since = units, 0
        since += 1
        total = cash+units*price
        if min(cash, units) < -1.e-12 or not np.isfinite(total) or total <= 0.:
            raise ArithmeticError("Invalid cash ledger")
        rows.append(dict(date=date, nav=total, equity=units*price, cash=cash, change=total/initial-1.,
                         bought=buy, sold=sell, cost=cost))
    return pd.DataFrame(rows)


def accounts(calendar, daily, predictions):
    summary, paths = [], []
    base = np.maximum(predictions["year"], predictions["quarter"])
    for period, (start, end) in risk_forecast.PERIODS.items():
        ix = (calendar.year >= start) & (calendar.year <= end)
        for i, code in enumerate(SOURCES):
            for cost in COSTS:
                fee = cost/10000.
                for model in ("passive", "close", "intraday"):
                    keep = np.ones(ix.sum())
                    if model != "passive":
                        keep = risk_action.keep(base[ix, i], predictions[model+"_low"][ix, i], fee)
                    ledger = hold(calendar[ix], daily[ix, i], keep, fee)
                    tag = dict(sample=period, symbol=code, cost_bps=cost, model=model)
                    paths.append(ledger.assign(**tag))
                    values = np.r_[1., ledger.nav]
                    returns = ledger.change.to_numpy()
                    n = int(np.ceil(len(returns)*.05))
                    summary.append(dict(**tag, days=len(returns), total_return=values[-1]-1.,
                                        mean_exposure=(ledger.equity/ledger.nav).mean(),
                                        drawdown=(values/np.maximum.accumulate(values)-1.).min(),
                                        worst_5pct_loss=-np.sort(returns)[:n].mean(), cost=ledger.cost.sum(),
                                        reductions=int((ledger.sold > 1.e-10).sum())))
    return pd.DataFrame(summary), pd.concat(paths, ignore_index=True)


def run(data, output):
    home, moves, _ = risk_path.read(data)
    models = risk.fit(home, moves)
    days, stats, counts = read(data)
    results = risk.apply(days, prepared(stats), models)
    forecast, evaluation, metrics = risk_forecast.records(*results)
    table, daily = accounts(*results)
    output_tables = dict(minute_coverage=audit(days, counts), estimates=risk_forecast.estimates(models),
                         predictions=forecast, evaluation=evaluation, summary=metrics, accounts=table,
                         daily=daily, intervals=risk_forecast.uncertainty(evaluation))
    risk_forecast.save(output_tables, output)
    return output_tables


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_risk_transfer")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.cache is None and (args.pack or args.fetch):
        parser.error("Specify a folder for the original market data")
    if args.cache is not None:
        raw = build(args.cache, args.fetch)
        if args.pack:
            save_pack(args.data, *raw)
        for expected, actual in zip(raw, read(args.data), strict=True):
            np.testing.assert_array_equal(expected, actual)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output)
