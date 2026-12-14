"""上交所两只基金的实际股数、报价与撮合。用于 carry_study 和 fund_follow。

历史日线同 etf_inputs 和 extension_inputs。未复权价格以千分之一元计，份数按百份
成批取整。成交额和成交量均为历史市场总数，不是可立即获得的交易对手数量。
daily 在前收固定订单方向、份数和资金预算。可提交份数不超过前一日成交份数的
1% 或 5%，事后按当天同一参与率限制成交量。日线按手公布，保守减半手再求容量。
上一日收盘价将账户单位换算为实际份数。分红留在单独的现金账本中，除息不变更份额。

平均价为分段成交金额除以成交份数，买入向上、卖出向下取到厘。adverse 另用买入最高、
卖出最低。触及原 9.8% 缓冲的区间不成交。全天情景是大致估计，不假设在公布收盘价
时能按它足量交易。没有证据复原队列、盘口、市场自身的冲击、申赎或成交量形成过程。

2026 年另用新浪财经两只基金的 60 分钟与 15 分钟未复权记录交叉检查。只以盘中时段
成交量作为容量，不用它们决定收盘标记。hour 只交易 10:30 至 11:30。quarter 从
后段的第一天改用 15 分钟，跳过午前、午后第一段及最后一段。每段受前段和本段份数中
较低者限制。早期收盘机制和 2026 年变动见上交所规则。来源的成交量和正式日线有差异。
https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml
https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml
https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol=sh518880&scale=60&ma=no&datalen=1023

离线使用无需请求。重建需日线原始目录、扩展期日线目录与当时保存的四份新浪快照，
文件名为 sina_代码_周期.json，见 HASH。该接口返回滚动窗口，后续请求不能保证重取。
用 python code/fund_trades.py EARLY LATER INTRADAY --pack。只保留模拟需要的历史
价格、整手和区间成交量、价格边界。没有选股或收益标签。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import etf_inputs
import extension_inputs
import forward_assets
import funds
import snapshot_forward


FILE = "fund_quotes.npz"
HASH = {
    ("518880", 60): "8d1f1a52c0f24940430210d8390984bee8bcc45ba6cf16f72f724c916ac32ad4",
    ("511010", 60): "1ab30d7b194ba8dc4501a7b0b690984b8923090add329e081dcfa7e5fb5ed844",
    ("518880", 15): "45cd0c64ac88efacd582ec3ef311748157ad4c26192a5227f078f639b7696d9f",
    ("511010", 15): "c74883bbc409f760b26237284ec91ccb53d3c5486d843d878e7d1058940a7a3a",
}
CLOCKS = ("daily", "hour", "quarter")
RATES = {"one": 100, "five": 20}


def marks(prices):
    x = np.rint(1000.*prices)
    if (not np.isfinite(x).all() or np.max(np.abs(x-1000.*prices)) > 1.e-6 or
            x.min() <= 0. or x.max() >= 2**31):
        raise ValueError("Invalid fund price precision")
    return x.astype(np.int32)


def pack_bars(frame, *, rounded):
    """保留最高、最低、卖出均价下取整、买入均价上取整和可参考的成交份数。"""
    high, low = marks(frame[["high", "low"]].to_numpy()).T
    raw = frame.volume.to_numpy()
    if (not np.isfinite(raw).all() or (raw % 1 != 0.).any() or (raw <= 0).any()):
        raise ValueError("Non-integer or missing ETF volume")
    shares = raw.astype(np.int64)*(100 if rounded else 1)
    amount = frame.amount.to_numpy()
    average = amount*1000./shares
    if (not np.isfinite(average).all() or (average > high+1.e-6).any() or (average < low-1.e-6).any()
            or (high < low).any()):
        raise ValueError("Fund turnover is inconsistent with the price range")
    price = np.clip(average, low, high)
    return np.column_stack([high, low, np.floor(price+1.e-8), np.ceil(price-1.e-8),
                            shares-(50 if rounded else 0)]).astype(np.int64)


def read_source(directory, code, length, days, daily):
    payload = (directory/f"sina_{code}_{length}.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != HASH[code, length]:
        raise ValueError("Fund observations changed")
    bars = pd.DataFrame(json.loads(payload))
    bars = bars.set_index(pd.to_datetime(bars.pop("day"))).astype(float)
    bars = bars[bars.index.normalize().isin(days)]
    times = np.r_[np.arange(570+length, 691, length), np.arange(780+length, 901, length)]
    expected = days.repeat(len(times))+pd.to_timedelta(np.tile(times, len(days)), unit="m")
    if (not bars.index.equals(expected) or not np.isfinite(bars).all().all()
            or (bars.volume <= 0.).any() or (bars.amount <= 0.).any()
            or not bars.close.between(bars.low, bars.high).all()
            or not bars.open.between(bars.low, bars.high).all()):
        raise ValueError("Incomplete intraday fund record")
    actual = bars.groupby(bars.index.normalize()).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "amount": "sum", "volume": "sum"})
    comparison = daily.loc[days]
    for name in ("open", "high", "low"):
        np.testing.assert_array_equal(actual[name], comparison[name])
    changes = dict(code=code, minutes=length, days=len(days),
                   close_different=int((actual.close != comparison.close).sum()),
                   peak_close_error=(actual.close-comparison.close).abs().max(),
                   peak_volume_error=(actual.volume/(comparison.volume*100.)-1.).abs().max(),
                   peak_turnover_error=(actual.amount/comparison.amount-1.).abs().max())
    # 核对全日记录，价格和股数仅保留用来报单、结算的部分，末段不进入撮合。
    count = 2 if length == 60 else 15
    session = bars.iloc[np.arange(len(bars)) % len(times) < count]
    return pack_bars(session, rounded=False).reshape(len(days), count, 5), changes


def raw(early, later, intraday):
    old = etf_inputs.load(early)
    groups, coverage = [], []
    days = None
    for code in funds.CODES:
        previous = old[code].rename(columns={"volume_lot": "volume"}).loc["2019-12-31":]
        new = forward_assets.prices(later, "em0", code, False, stamp="20261210", count=470,
                                    digests=extension_inputs.HASHES, last=extension_inputs.END)
        overlap = previous.index.intersection(new.index)
        np.testing.assert_array_equal(previous.loc[overlap, new.columns], new.loc[overlap])
        daily = pd.concat([previous[new.columns], new.loc["2026":]])
        if days is not None and not daily.index.equals(days):
            raise ValueError("Different fund calendars")
        days = daily.index
        pieces = [marks(daily.close.to_numpy()), pack_bars(daily, rounded=True)]
        for period, dates in ((60, days[days >= "2026"]), (15, days[days > snapshot_forward.END])):
            series, row = read_source(intraday, code, period, dates, daily)
            coverage.append(row)
            pieces.append(series)
        groups.append(pieces)
    tables = [np.stack(cols, axis=1) for cols in zip(*groups, strict=True)]
    return Quotes(days, *tables), pd.DataFrame(coverage)


@dataclass(frozen=True)
class Quotes:
    days: pd.DatetimeIndex
    close: np.ndarray
    daily: np.ndarray
    hour: np.ndarray
    quarter: np.ndarray

    def __post_init__(self):
        d = self.days
        if (len(d) != 1683 or not d.is_unique or not d.is_monotonic_increasing or d.hasnans
                or d[0] != pd.Timestamp("2019-12-31") or d[-1] != extension_inputs.END
                or d[-50] != snapshot_forward.END or len(d[d >= "2026"]) != 227
                or self.close.shape != (len(d), 2) or self.close.dtype != np.int32
                or self.daily.shape != (len(d), 2, 5) or self.hour.shape != (227, 2, 2, 5)
                or self.quarter.shape != (49, 2, 15, 5) or np.any(self.close > self.daily[:, :, 0])
                or np.any(self.close < self.daily[:, :, 1])):
            raise ValueError("Inconsistent ETF calendars")
        for rows in (self.daily, self.hour, self.quarter):
            hi, lo, bid, ask, amount = np.moveaxis(rows, -1, 0)
            if (rows.dtype != np.int64 or (rows <= 0).any() or (bid < lo).any() or (bid > ask).any()
                    or (ask > hi).any() or (ask-bid > 1).any() or (amount > 10**11).any()):
                raise ValueError("Invalid ETF quote")

    def sessions(self, i, clock):
        if not 0 < i < len(self.days) or clock not in CLOCKS:
            raise ValueError("No market session")
        if clock == "daily":
            return self.daily[i-1:i+1].transpose(1, 0, 2), "daily"
        offset = i-len(self.days)
        if offset < -len(self.hour):
            raise ValueError("Intraday quotes not available at that date")
        if clock == "quarter" and offset >= -len(self.quarter):
            return self.quarter[offset], "quarter"
        return self.hour[offset], "hour"


def write(data, table):
    np.savez_compressed(data/FILE, days=table.days.to_numpy("datetime64[D]"), codes=np.array(funds.CODES),
                        close=table.close, daily=table.daily, hour=table.hour, quarter=table.quarter)


def read(data):
    with np.load(data/FILE, allow_pickle=False) as z:
        if not np.array_equal(z["codes"], funds.CODES):
            raise ValueError("Unexpected fund codes")
        return Quotes(pd.DatetimeIndex(z["days"]), z["close"], z["daily"], z["hour"], z["quarter"])

def execute(bars, requested, sell, prior, ceiling, divisor, method):
    """第一段只观察。其余每段的申报股数、成交股数、成交价分开确定。"""
    if (bars.shape not in ((2, 2, 5), (2, 15, 5)) or bars.dtype != np.int64
            or any(x.shape != (2,) for x in (requested, sell, prior, ceiling))
            or not np.isfinite([requested, prior, ceiling]).all() or not np.isin(divisor, list(RATES.values()))
            or (requested < 0).any() or (prior <= 0).any() or (ceiling <= 0).any()
            or sell.dtype != bool or method not in ("average", "adverse")):
        raise ValueError("Invalid fund order")
    hi, lo, bid, ask, shares = np.moveaxis(bars, -1, 0)
    if ((bars <= 0).any() or (bid > ask).any() or (ask > hi).any() or (bid < lo).any()):
        raise ValueError("Inconsistent fund quote")
    quote = np.where(sell[:, None], bid, ask) if method == "average" else np.where(sell[:, None], lo, hi)
    valid = ((hi <= ceiling[:, None]) & (hi*1000 < prior[:, None]*1098) & (lo*1000 > prior[:, None]*902))
    room = np.zeros_like(shares)
    room[:, 1:] = np.minimum(shares[:, :-1], shares[:, 1:])//(100*divisor)
    if shares.shape[1] == 15:
        room[:, 8] = 0
    room[~valid] = 0
    lots = np.floor(requested/100.+1.e-9).astype(np.int64)
    before = np.cumsum(room, axis=1)-room
    fill = np.minimum(room, np.maximum(lots[:, None]-before, 0))*100
    if (np.any(fill[:, 1:]*divisor > shares[:, :-1]) or np.any(fill*divisor > shares)
            or (fill.sum(1) > requested+1.e-6).any() or (fill[~valid] > 0).any()):
        raise ArithmeticError("Fund transaction exceeds available amount")
    return fill, quote


class Dealer:
    """基金撮合只读取昨日已经冻结的目标。交易收益按当天正式收盘价独立重估。"""

    def __init__(self, quotes, b, capital, level, method, clock):
        if level not in RATES or clock not in CLOCKS or method not in ("average", "adverse") or not capital > 0.:
            raise ValueError("Unknown fund execution assumptions")
        self.table = quotes
        self.capital, self.divisor = capital, RATES[level]
        self.method, self.clock = method, clock
        self.last, self.events = -1, []
        self.dates = b.dates
        self.rows = quotes.days.get_indexer(b.dates)
        if not np.array_equal(b.codes[-2:], [code+".SH" for code in funds.CODES]):
            raise ValueError("Fund symbols differ")
        used = np.flatnonzero(self.rows[1:] > 0)+1
        if (not len(used) or not (np.diff(self.rows[used]) == 1).all()
                or not np.array_equal(self.rows[used-1]+1, self.rows[used])):
            raise ValueError("Fund and stock calendars differ")
        current = quotes.close[self.rows[used]]/quotes.close[self.rows[used]-1]
        np.testing.assert_allclose(b.marks[used, -2:]/b.marks[used-1, -2:], current, atol=1.e-12, rtol=0.)

    def match(self, i, stage, mark, funded, sales, held, ended):
        if (not self.last < i < len(self.rows) or self.rows[i] < 1 or stage not in ("first", "next_close")
                or ended[-2:].any() or not (mark[-2:] > 0.).all() or (sales[-2:] < 0.).any()
                or (funded.units[-2:] < 0.).any() or (sales[-2:] > held[-2:]+1.e-12).any()
                or (sales[-2:]*funded.units[-2:] > 0.).any() or (stage == "next_close" and sales[-2:].any())):
            raise ArithmeticError("Invalid ETF order schedule or position")
        j = self.rows[i]
        previous = self.table.close[j-1].astype(np.int64)
        units = funded.units[-2:]+sales[-2:]
        factor = mark[-2:]*self.capital*1000./previous
        amount = units*factor
        side = sales[-2:] > 0.
        limit = funded.ceiling[-2:]/mark[-2:]*previous
        tape, source = self.table.sessions(j, self.clock)
        fill, price = execute(tape, amount, side, previous, limit, self.divisor, self.method)
        paid = (fill*price).sum(1)/(1000.*self.capital)
        traded = fill.sum(1)
        done = np.minimum(units, traded/factor)
        if ((paid > done*funded.ceiling[-2:]+1.e-11).any() or ((done > 0.) != (paid > 0.)).any()):
            raise ArithmeticError("Fund fill beyond order")
        self.last = i
        for k, code in enumerate(funds.CODES):
            observed = self.table.daily[j, k, -1]+50
            self.events.append(dict(date=self.dates[i], stage=stage, symbol=code, period=source, sell=side[k],
                                    requested=amount[k], shares=traded[k], day_shares=observed,
                                    participation=traded[k]/observed, peak=(fill[k]/tape[k, :, -1]).max(),
                                    notional=paid[k], segments=int((fill[k] > 0).sum())))
        return tuple(np.where(mask, values, 0.) for values in (done, paid) for mask in (~side, side))


def audit(path, orders, quotes, capital, dealer):
    """由每日基金收盘市值独立还原净份额。对照组只知道成交数，不推算未下的订单。"""
    ix = quotes.days.get_indexer(path.index)
    if (not len(ix) or ix.min() <= 0 or not (np.diff(ix) == 1).all()
            or not orders.date.is_unique or not path.index.is_unique
            or not orders.date.is_monotonic_increasing or not orders.date.isin(path.index).all()):
        raise ValueError("Misaligned daily holdings")
    holdings = path[["gold", "bond"]].to_numpy()*capital*1000./quotes.close[ix]
    change = np.diff(holdings, axis=0, prepend=np.zeros((1, 2)))
    base = orders.loc[orders.stage.ne("between"), ["date", "stage"]]
    days = path.index.get_indexer(base.date)
    inactive = np.ones(len(path), bool)
    inactive[days] = False
    if not np.isfinite(holdings).all() or (holdings < -1.e-5).any() or np.abs(change[inactive]).max(initial=0.) > 1.e-5:
        raise ArithmeticError("ETF holdings changed without an order")
    amount = change[days].ravel()
    amount[np.abs(amount) < 1.e-5] = 0.
    if dealer is None:
        shares = np.abs(amount)
        observed = quotes.daily[ix[days], :, 4].ravel()+50
        ratio = shares/observed
        cash = shares*quotes.close[ix[days]].ravel()/(capital*1000.)
        details = pd.DataFrame(dict(date=np.repeat(base.date.to_numpy(), 2), stage=np.repeat(base.stage.to_numpy(), 2),
                                    symbol=np.tile(funds.CODES, len(base)), period="close", sell=amount < 0.,
                                    requested=shares, shares=shares, day_shares=observed, participation=ratio,
                                    peak=ratio, notional=cash, segments=(shares > 0.).astype(int)))
    else:
        details = pd.DataFrame(dealer.events)
        if (len(details) != len(amount) or details.duplicated(["date", "symbol"]).any()
                or (details.peak > 1./dealer.divisor+1.e-10).any() or (details.shares % 100 != 0.).any()
                or (details.shares > details.requested+1.e-6).any()
                or not np.array_equal(details.date, np.repeat(base.date.to_numpy(), 2))
                or not np.array_equal(details.symbol, np.tile(funds.CODES, len(base)))):
            raise ArithmeticError("Invalid fund tape")
        np.testing.assert_allclose(amount, np.where(details.sell, -details.shares, details.shares),
                                   rtol=0., atol=1.e-5)
    for side, field, source in ((False, "bought", "cash_paid"), (True, "sold", "cash_received")):
        cash = details[details.sell.eq(side)].groupby("date").notional.sum()
        stocks = orders.set_index("date")[source]
        total = cash.reindex(path.index, fill_value=0.)+stocks.reindex(path.index, fill_value=0.)
        np.testing.assert_allclose(total, path[field], rtol=1.e-10, atol=1.e-10)
    return details


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("early", "later", "intraday"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    table, quality = raw(args.early, args.later, args.intraday)
    if args.pack:
        write(args.data, table)
    packed = read(args.data)
    for field in ("days", "close", "daily", "hour", "quarter"):
        np.testing.assert_array_equal(getattr(table, field), getattr(packed, field))
    print(quality.to_string(index=False))
