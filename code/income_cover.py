"""用实际已到账的分红和净回购利息负担指数看跌期权成本，不改变股票、基金和回购指令。

依次运行 python code/risk_response.py、python code/extension_study.py 和
python code/tail_pressure.py。python code/income_cover.py 读取这些账户与预警。
加 --intraday 可在 python run.py --order-window 后同时核实分段成交的两日账户。
回购现金与交易账户独立计息，已收基金分红不再投资，见 repo_cash、reserve。
只允许用前一日和决策日累计已到账收入中较少者，另留一次回购的最高费用。已付权利金
永久扣除，交割收入不滚入可用预算。不计未付红利、未到期利息、未来股票卖款或借款。
每日核对累计权利金不能使原账户无钱支付回购费用，所有成交都由上一日订单决定。
保护损益加入原净值时只加交割款、在手结算价值和已付费用的净差，防止双计利息。

沿用 option_cover 的权利金上界、前日和当日容量、合约选择、行权、磨损与费用假设。
每次换月重新分配初始本金的 1%/12，不足时少买或不买。regular 是交割收盘起的五次
下单机会，alarm 只在当日或此前四个交易日发生全池共同极端下跌时，最多尝试五次。
订单仅在下一日有效，交割日到期的未成交订单作废。两种方式分别使用沪深 300 期权
或在有中证 1000 期权后于换月日转入。每日买入前按已知持股市值检查名义覆盖，
后续变动仍可能使保护超过股票市值。持仓只到期结算，期末未到期价值仍有变现风险。

2026 年账户单独起算，不用前期盈利抵扣成本。另列后 49 日净值变化，未重置现有合约。
股票收益与部分期权历史已用于探索。本实验不能证明避险时机、真实可成交量或未来收益。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import cffex_archive
import option_cover as options
import option_extension
import repo_cash
import tail_pressure


BUFFER = round(float(repo_cash.CEILING*repo_cash.FEES.max()), 2)
KEY = ["sample", "window", "level", "capital", "cost_bps", "severe"]
TERMS = ("regular", "alarm")
INDICES = ("broad", "small_when_available")
FIELDS = ("stock", "nav", "cash", "interest", "uninvested_income", "entitlement", "receivable",
          "bought", "sold", "trading_cost", "gold", "bond")


def account_flow(path, capital):
    if (path.empty or not path.index.is_monotonic_increasing or path.index.has_duplicates or path.index.hasnans
            or not np.isfinite(capital) or capital <= 0. or not np.isfinite(path[list(FIELDS)]).all().all()
            or path.nav.le(0.).any() or (path[["cash", "stock", "receivable", "uninvested_income",
                                              "entitlement", "bought", "sold", "trading_cost"]] < -1.e-10).any().any()
            or path.uninvested_income.diff().lt(-1.e-10).any()):
        raise ValueError("Inconsistent account or paid income")
    np.testing.assert_allclose(path.entitlement.cumsum(), path.uninvested_income+path.receivable,
                               atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(path.nav, path.stock+path.cash+path.gold+path.bond+path.entitlement.cumsum(),
                               atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(path.cash, path.cash.shift(fill_value=1.)+path.sold-path.bought-path.trading_cost,
                               atol=2.e-10, rtol=0.)
    received = (path.uninvested_income+path.interest).to_numpy()*capital
    cleared = np.maximum(0., np.minimum(received, np.r_[0., received[:-1]])-BUFFER)
    return received, cleared


def chain(panels, dates, index):
    """首次可用后只在换月时选择中证 1000，旧合约仍按原标的结算。"""
    if index not in INDICES or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Unknown hedge or invalid contract calendar")
    expiry = set(cffex_archive.maturities(dates))
    broad, small = panels["IO"].loc[dates], panels["MO"]
    if not broad.index.equals(dates) or not small.index.is_unique:
        raise ValueError("Missing underlying dates")
    rows, symbol = [], "IO"
    for day in dates:
        roll = day in expiry
        old = symbol
        if roll and index == "small_when_available" and day in small.index and small.at[day, "name"] != "-":
            symbol = "MO"
        source = panels[symbol].loc[day]
        row = dict(source.items())
        row["roll"] = roll
        row["redemption"] = panels[old].at[day, "redemption"]
        if not roll and row["redemption"] != 0.:
            raise ArithmeticError("Unexpected early payout")
        rows.append(row)
    return pd.DataFrame(rows, index=dates)


def protect(path, stream, alarm, capital, timing, adverse, *, surplus=None):
    if (timing not in TERMS or not isinstance(adverse, bool) or not path.index.equals(stream.index)
            or not path.index.equals(alarm.index) or alarm.dtype != bool or alarm.isna().any()):
        raise ValueError("Invalid trigger or mismatched settlement dates")
    received, cleared = account_flow(path, capital)
    if surplus is not None:
        # 只花额外逆回购到期净收入。原利息与股息全部保留，另留一次隔夜费用。
        if not surplus.index.equals(path.index) or not np.isfinite(surplus).all():
            raise ValueError("Missing or unaligned overnight surplus")
        received = surplus.to_numpy()
        buffer = round(float(repo_cash.CEILING*repo_cash.FEES[0]), 2)
        cleared = np.maximum(0., np.minimum(received, np.r_[0., received[:-1]])-buffer)
    equity = np.maximum(path.stock.to_numpy()*capital, 0.)
    monthly = capital*.01/12
    enabled = alarm.to_numpy() if timing == "alarm" else np.ones(len(alarm), bool)
    bid = None
    contract = None
    held = attempts = 0
    spent = cost = 0.
    records = []
    for i, quote in enumerate(stream.itertuples()):
        opening = contract or "-"
        demand = bid.lots if bid is not None else 0
        reservation = bid.reserve if bid is not None else 0.
        trade, paid, payout = 0, 0., 0.
        if quote.roll:
            if quote.name == "-" or quote.name == contract:
                raise ArithmeticError("Invalid contract renewal")
            payout = held*quote.redemption
            held = attempts = 0
            spent = 0.
            contract = quote.name
        elif contract:
            if contract != quote.name:
                raise ArithmeticError("Unannounced contract change")
            if bid is not None:
                trade, paid = options.match(bid, quote.adverse if adverse else quote.normal, quote.cap)
                held += trade
                spent += paid
                cost += paid
        bid = None
        if (cost > max(0., received[i])+1.e-5 or spent > monthly+1.e-6 or held > 50
                or trade > demand or trade > quote.cap or paid > reservation+1.e-6):
            raise ArithmeticError("Unfunded trade or insufficient market volume")
        if contract and enabled[i] and attempts < 5:
            room = max(0., cleared[i]-cost)
            bid = options.reserve(quote.limit, quote.cap, quote.notional, equity[i], held, room, spent,
                                  monthly=monthly)
            if bid.reserve > room+1.e-6 or bid.lots > 10 or (bid.lots and (bid.lots+held)*quote.notional > equity[i]+1.e-6):
                raise ArithmeticError("Order exceeds budget or stock exposure")
            attempts += 1
        records.append((opening, demand, reservation, trade, paid, payout, held, held*quote.valuation,
                        held*quote.notional, 0 if bid is None else bid.lots))
    log = pd.DataFrame(records, index=path.index, columns=["contract", "ordered", "reserved", "lots", "paid",
                                                         "credited", "held", "mark", "notional", "next_order"])
    np.testing.assert_array_equal(log.ordered, log.next_order.shift(fill_value=0))
    log["income"] = received
    log["spendable"] = cleared
    log["pnl"] = log.mark+(log.credited-log.paid).cumsum()
    log["base"] = path.nav+path.interest
    if surplus is not None:
        log["base"] += surplus/capital
    log["wealth"] = log.base+log.pnl/capital
    log["above_equity"] = log.notional > equity+1.e-6
    if (not np.isfinite(log.wealth).all() or log.wealth.le(0.).any() or log.mark.lt(0.).any()
            or (log.paid.cumsum() > np.maximum(0., received)+1.e-5).any()
            or (log.wealth+1.e-10 < log.base-np.maximum(0., received)/capital).any()):
        raise ArithmeticError("Cumulative cash or wealth floor violated")
    return log


def describe(wealth, start=0):
    w = np.r_[1., wealth.to_numpy()][start:]
    if len(w) < 3 or (w <= 0.).any() or not np.isfinite(w).all():
        raise ValueError("Missing portfolio history")
    changes = w[1:]/w[:-1]-1.
    result = options.research.performance(changes, changes)
    return dict(days=len(changes), total_return=w[-1]/w[0]-1., max_drawdown=result["max_drawdown"],
                worst_5pct_loss=result["daily_cvar95_loss"], sharpe_rf0=result["sharpe_rf0"])


def comparison(log, tag, start=0):
    covered = describe(log.wealth, start)
    original = describe(log.base, start)
    part = log.iloc[start:]
    prior = log.pnl.iat[start-1] if start else 0.
    return dict(**tag, **covered, **{"base_"+k: v for k, v in original.items() if k != "days"},
                lots=int(part.lots.sum()), premium=part.paid.sum(), redemption=part.credited.sum(),
                end_mark=log.mark.iat[-1], net_effect=log.pnl.iat[-1]-prior, days_above=int(part.above_equity.sum()))


def read_cases(path, forward, intraday=None):
    history = pd.read_csv(path/"daily.csv", parse_dates=["date"])
    later = pd.read_csv(forward/"daily.csv", parse_dates=["date"])
    old = history[history["sample"].eq("frozen") & history.rule.eq("original")].assign(window="daily", level="model")
    new = later[later.funds.eq("both") & later.rule.eq("guarded")].assign(
        sample="extension", window="daily", level="model")
    parts = [old, new]
    if intraday is not None:
        bars = pd.read_csv(intraday/"daily.csv", parse_dates=["date"])
        parts.append(bars[bars.rule.eq("guarded")])
    combined = pd.concat([x[KEY+["date", *FIELDS]] for x in parts], ignore_index=True)
    if (combined.duplicated(KEY+["date"]).any() or combined.isna().any().any()
            or combined.groupby(KEY).ngroups != (6 if intraday is None else 38)):
        raise ValueError("Missing dates or duplicate stock accounts")
    return combined


def run(data, daily, signals, output):
    markets = {False: options.load(data), True: option_extension.load(data)}
    results, latest, histories, chains = [], [], [], {}
    for key, frame in daily.groupby(KEY):
        sample, window, level, capital, fee, severe = key
        future = sample == "extension"
        calendar = "extension" if future else "jitter" if sample == "jitter_review" else "regular"
        path = frame.set_index("date")
        expected = {"frozen": 1455, "extension": 227, "review": 969, "jitter_review": 967}
        dates = markets[future]["IO"].index[-expected[sample]:]
        if (not path.index.equals(dates) or (capital, fee, severe) not in options.study.base.cases("frozen")
                or (window, level) not in (("daily", "model"), ("average", "one"), ("average", "five"),
                                           ("adverse", "one"), ("adverse", "five"))):
            raise ValueError("Misaligned stock history")
        info = signals.loc[signals.calendar == calendar].set_index("date").loc[path.index]
        alarm = tail_pressure.active(info.all_shock, 0)
        for product in INDICES:
            if (sample, product) not in chains:
                chains[sample, product] = chain(markets[future], dates, product)
            for timing in TERMS:
                for adverse in (False, True):
                    tag = dict(zip(KEY, key, strict=True), index_choice=product, timing=timing, adverse=adverse)
                    log = protect(path, chains[sample, product], alarm, capital, timing, adverse)
                    results.append(comparison(log, tag))
                    if future:
                        latest.append(comparison(log, tag, 178))
                    histories.append(log.reset_index().assign(**tag))
        print(*key, flush=True)
    tables = dict(accounts=pd.DataFrame(results), latest=pd.DataFrame(latest), daily=pd.concat(histories, ignore_index=True))
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--source", type=Path, default=root/"results_risk_response")
    parser.add_argument("--forward", type=Path, default=root/"results_extension")
    parser.add_argument("--alerts", type=Path, default=root/"results_tail_pressure")
    parser.add_argument("--intraday", type=Path, nargs="?", const=root/"results_order_window")
    parser.add_argument("--output", type=Path, default=root/"results_income_cover")
    args = parser.parse_args()
    accounts = read_cases(args.source, args.forward, args.intraday)
    signals = pd.read_csv(args.alerts/"daily.csv", parse_dates=["date"])
    run(args.data, accounts, signals, args.output)
