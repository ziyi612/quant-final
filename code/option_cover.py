"""独立的看跌期权保护测试。离线运行 python code/option_cover.py。

离线数据是按固定行权价规则生成的每手成本、市场容量和结算价值，不含订单或账户业绩。
用 python code/option_cover.py CACHE --fetch 从原始快照复算，加 --pack 只重建输入。

使用中金所月度历史文件。已有校验相符的文件可省略 --fetch。股票、基金和逆回购
在冻结规则下运行。分别从一亿元及九千五百万元启动。后者加五百万元零息现金作为
持币对照，另用等额现金建立保护。股票账户不为期权追加资金，期权收益也不补给股票。
年费预算为初始总资金的 1%，按月均分，未花完不提高下月额度。现金用完即停买。

每到交割日收盘，选次月同到期股指期货结算价 95% 附近的看跌合约，五个交易日分批
按前收盘可用现金、股票市值及合约成交量下单，不超过每日 10 手或此前成交量的 1%。
权利金限价取前结算的 1.5 倍向下到 0.2 点。次日按当日成交量 1% 再限量，无有效报价
不成交。用收盘加一跳作为含摩擦的成本，压力情形用当日最高加一跳。买入按权利金、
行权按结算收入分别扣万分之五。只买不卖，到期按结算价值扣费，不足时放弃行权。未到期
按每日结算价记账。日线只能模拟成交，持有期间股价和仓位变化可能导致保护比例偏离。

合约资料见中国期货业协会沪深 300 股指期权品种手册及中金所中证 1000 股指期权合约表。
申报与成本假设参考 https://www.hicend.com/h5/CommonArticleDetail/4950 。
这是事后追加的可行性检验，期间与旧研究重合。投保导致的现金占用和指数错配均保留。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from trading_cost import RATE, COSTS

import numpy as np
import pandas as pd

import balanced_study as study
import cffex_archive as exchange
import funds
import net_portfolio as net
import research
import resilience_inputs as ri
import unified


CAPITAL = 100_000_000
RESERVE = 5_000_000
MONTHLY = CAPITAL*.01/12
MULTIPLIER = 100.
FUTURE = {"IO": "IF", "MO": "IM"}


def cores(panel, table, group, profiles, series, rates):
    prepared = funds.append(panel, series)
    out = []
    for start in ("2020-01-01", "2022-08-01"):
        state = study.consensus(panel, profiles, start)
        for capital in (100_000_000, 95_000_000):
            for fee in COSTS:
                d, t, _ = study.original(prepared, table, group, state, start, "2025-12-31", capital, fee,
                                         False, rates, True)
                if (d.cash.min() < -1.e-10 or (t.max_participation > .05+1.e-10).any()
                        or (t.risk_excess > 1.e-10).any() or not (t.selected <= 100).all()):
                    raise ArithmeticError("Invalid underlying stock account")
                out.append(d.reset_index().assign(start=start, stock_capital=capital, cost_bps=fee))
    return pd.concat(out, ignore_index=True)


def accounts(data):
    history = []
    for name in ("crisis", "archive", "regular"):
        entries = ri.load(data, name)
        panel, groups = ri.panel(entries, name)
        if name == "regular":
            profiles = [entry[1:] for entry in entries]
        del entries
        panel = unified.global_scores(panel)
        history.append(net.historical(panel))
        if name != "regular":
            del panel
    pool, table = net.prepare(panel, pd.concat(history, ignore_index=True))
    return cores(pool, table, groups, profiles, funds.read(data), study.base.cash_plans(data)[0])


def select(quotes, date, product):
    """只传入信号当日各合约的记录。与期货价格等距时选较低的行权价。"""
    if product not in FUTURE or quotes.empty or not quotes.date.eq(date).all() or quotes.code.duplicated().any():
        raise ValueError("Expected a single closing cross-section")
    delivery = (date.to_period("M")+1).strftime("%y%m")
    block = quotes[quotes.delivery.eq(delivery)]
    future = block.loc[block.symbol.eq(FUTURE[product]), "settle"]
    puts = block[block.symbol.eq(product)]
    if len(future) != 1 or puts.empty or not future.gt(0.).all() or not puts.strike.gt(0).all():
        raise ValueError("Unavailable next-month option")
    level = float(future.iloc[0])
    gap = (puts.strike-.95*level).abs()
    strike = int(puts.strike[gap == gap.min()].min())
    return puts.loc[puts.strike == strike, "code"].item(), FUTURE[product]+delivery, strike


@dataclass(frozen=True)
class Bid:
    lots: int
    ticks: int
    reserve: float


def ask(quote):
    """把报价换为含一跳摩擦的最低可取成交档。0 表示当天不满足成交条件。"""
    if (not np.isfinite([quote.volume, quote.low, quote.high, quote.close]).all()
            or not 0. < quote.low <= quote.close <= quote.high or quote.volume < 100):
        return 0, 0
    return tuple(int(np.ceil(5.*p-1.e-8))+1 for p in (quote.close, quote.high))


def terms(quote, underlying):
    if (not np.isfinite([quote.volume, quote.settle, underlying]).all()
            or min(quote.volume, quote.settle) < 0. or underlying <= 0.):
        raise ValueError("Invalid option quotation")
    return (int(np.floor(1.5*quote.settle*5.+1.e-8)), min(10, int(quote.volume//100)),
            underlying*MULTIPLIER)


def reserve(limit, cap, notional, equity, held, cash, spent, *, monthly=MONTHLY):
    if (not np.isfinite([equity, cash, spent, held, monthly, notional]).all() or min(equity, cash, spent, held) < 0.
            or int(held) != held or monthly < 0. or spent > monthly+1.e-6 or notional <= 0):
        raise ValueError("Invalid insurance budget")
    cost = limit*MULTIPLIER/5.*(1.+RATE)
    room = max(0., min(cash, monthly-spent))
    cover = max(0, int(equity/notional)-held)
    lots = min(cap, int(room//cost), cover) if limit else 0
    return Bid(lots, limit, lots*cost)


def order(previous, underlying, equity, held, cash, spent):
    """不因执行日的涨跌、成交量或股票成交结果增加订单。"""
    return reserve(*terms(previous, underlying), equity, held, cash, spent)


def match(bid, ticks, cap):
    if not ticks or ticks > bid.ticks:
        return 0, 0.
    lots = min(bid.lots, cap)
    spent = lots*(ticks*MULTIPLIER/5.*(1.+RATE))
    if spent > bid.reserve+1.e-6:
        raise ArithmeticError("Premium exceeded funded order")
    return lots, spent


def fill(bid, quote, adverse):
    ticks = ask(quote)[int(adverse)]
    return match(bid, ticks, int(quote.volume//100) if ticks else 0)


FILE = "put_terms.npz"
COLUMNS = ("name", "limit", "cap", "notional", "normal", "adverse", "valuation", "redemption")


def market_terms(panel, product):
    """构造只依赖当日及更早信息的换月序列，不读股票账户、现金余额或持有手数。"""
    days = pd.DatetimeIndex(panel.date.unique(), name="date")
    expiry = set(exchange.maturities(days))
    contract = future = ""
    active = strike = None
    rows = []
    for date, today in panel.groupby("date", sort=False):
        book = today.set_index("code", drop=False)
        redemption = 0.
        if date in expiry:
            if contract:
                last = book.loc[contract]
                if date.to_period("M") != active+1 or last.delivery != date.strftime("%y%m"):
                    raise ArithmeticError("Wrong delivery date")
                intrinsic = max(0., strike-book.at[future, "settle"])
                if abs(intrinsic-last.settle) > 1.e-8:
                    raise ArithmeticError("Option payout mismatch")
                redemption = max(0., intrinsic*MULTIPLIER*(1.-RATE))
            contract, future, strike = select(today, date, product)
            active = date.to_period("M")
        if not contract:
            rows.append(("-", 0, 0, 0., 0, 0, 0., 0.))
            continue
        quote = book.loc[contract]
        limit, cap, amount = terms(quote, book.at[future, "settle"])
        normal, adverse = ask(quote)
        rows.append((contract, limit, cap, amount, normal, adverse, quote.settle*MULTIPLIER, redemption))
    return pd.DataFrame(rows, columns=COLUMNS, index=days)


def validate(frame, product):
    days = frame.index
    roll = days.isin(exchange.maturities(days))
    numeric = frame.drop(columns="name")
    if (product not in FUTURE or not np.isfinite(numeric.to_numpy()).all() or (numeric < 0.).any().any()
            or not frame.cap.between(0, 10).all() or (frame.normal > frame.adverse).any()
            or not frame.normal.eq(0).equals(frame.adverse.eq(0)) or (frame.redemption[~roll] != 0.).any()
            or ((frame.normal > 0) & (frame.cap == 0)).any()
            or not all(pd.api.types.is_integer_dtype(frame[k]) for k in ("normal", "adverse", "limit", "cap"))
            or not np.array_equal(frame.name.ne(frame.name.shift(fill_value="-")), roll)
            or not np.array_equal(frame.notional.gt(0), frame.name.ne("-"))
            or not frame.name[roll].str.fullmatch(product+r"[0-9]{4}-P-[0-9]+").all()
            or not np.array_equal(frame.name[roll].str[2:6], (days[roll].to_period("M")+1).strftime("%y%m"))):
        raise ValueError("Invalid rolled contract or settlement")


def load(data, directory=None, *, fetch=False, pack=False):
    """只保留当时按 95% 规则选中的合约的下单限额、可成交档位和每手结算价值。"""
    dates = funds.calendar(data)
    days = dates[dates >= "2020-01-01"]
    raw = store = None
    if directory is not None:
        raw = exchange.load(data, directory, days, puts=True, fetch=fetch)
    elif fetch or pack:
        raise ValueError("Provide an archive directory for --fetch or --pack")
    else:
        with np.load(data/FILE, allow_pickle=False) as src:
            store = {k: src[k] for k in src.files}
    panels, arrays = {}, {}
    for key, start in (("IO", "2020-01-01"), ("MO", "2022-08-01")):
        dates = days[days >= start]
        if raw is not None:
            scope = raw.date.isin(dates) & raw.symbol.isin([key, FUTURE[key]])
            frame = market_terms(raw[scope], key)
        else:
            idx = pd.DatetimeIndex(store[key+"_dates"], name="date")
            frame = pd.DataFrame({k: store[key+"_"+k] for k in COLUMNS}, index=idx)
        if not frame.index.equals(dates):
            raise ValueError("Missing dates in put history")
        validate(frame, key)
        panels[key] = frame
        if pack:
            arrays[key+"_dates"] = dates.to_numpy("datetime64[D]")
            for k in COLUMNS:
                arrays[key+"_"+k] = frame[k].to_numpy(dtype="U24" if k == "name" else None)
    if pack:
        np.savez_compressed(data/FILE, **arrays)
    return panels


def insure(path, panel, product, *, adverse=False):
    """逐日结算。按旧合约结算交割款后，才用新合约确定下一日的限价与手数。"""
    calendar = path.index
    expiry = set(exchange.maturities(calendar))
    market = panel[product].loc[calendar] if isinstance(panel, dict) else market_terms(panel, product)
    if (not calendar.equals(market.index) or not path.stock.ge(-1.e-10).all()
            or not (path.stock_capital == CAPITAL-RESERVE).all()):
        raise ValueError("Mismatched underlying and hedge calendars")
    history = []
    cash = float(RESERVE)
    contract = ""
    held = attempts = 0
    spent = 0.
    bid = None
    for row in market.itertuples():
        date = row.Index
        traded = 0
        payment = payout = mark = 0.
        demand = 0 if bid is None else bid.lots
        request = 0. if bid is None else bid.reserve
        opening = contract
        if date in expiry:
            if bid is not None:
                raise ArithmeticError("Unsettled order at delivery")
            payout = held*row.redemption
            cash += payout
            held = attempts = 0
            spent = 0.
            contract = row.name
        elif contract:
            if contract != row.name:
                raise ArithmeticError("Contract changed between rolls")
            if bid is not None:
                traded, payment = match(bid, row.adverse if adverse else row.normal, row.cap)
                spent += payment
                cash -= payment
                held += traded
                bid = None
            mark = held*row.valuation
        if contract and attempts < 5:
            equity = max(0., path.at[date, "stock"]*(CAPITAL-RESERVE))
            bid = reserve(row.limit, row.cap, row.notional, equity, held, cash, spent)
            attempts += 1
        if (cash < -1.e-6 or spent > MONTHLY+1.e-6 or mark < 0. or held > 50
                or not np.isfinite([cash, mark, payment, payout]).all()):
            raise ArithmeticError("Invalid funded hedge")
        history.append(dict(date=date, contract=opening or "-", ordered=demand, reservation=request,
                            lots=traded, held=held, paid=payment, credited=payout, cash=cash, mark=mark))
    x = pd.DataFrame(history).set_index("date")
    np.testing.assert_allclose(x.cash, RESERVE+(x.credited-x.paid).cumsum(), atol=1.e-5, rtol=0.)
    if ((x.paid > x.reservation+1.e-6).any() or (x.lots > x.ordered).any() or (x.ordered > 10).any()
            or (x.groupby(calendar.to_period("M")).lots.sum() > 100).any()):
        raise ArithmeticError("Invalid option order history")
    return x


def stats(wealth, hedge=None):
    r = wealth.to_numpy()/np.r_[1., wealth.to_numpy()[:-1]]-1.
    if not np.isfinite(r).all() or (r <= -1.).any():
        raise ValueError("Invalid wealth history")
    row = research.performance(r, r)
    measures = {k: row[k] for k in ("total_return", "annualized_return", "sharpe_rf0", "max_drawdown",
                                      "annualized_volatility", "daily_cvar95_loss")}
    cost = dict(lots=0, contracts=0, premium_paid=0., proceeds=0., remaining_mark=0., hedge_pnl=0.)
    if hedge is not None:
        cost.update(lots=int(hedge.lots.sum()), contracts=hedge.contract[hedge.lots > 0].nunique(),
                    premium_paid=hedge.paid.sum(), proceeds=hedge.credited.sum(), remaining_mark=hedge.mark.iat[-1],
                    hedge_pnl=hedge.cash.iat[-1]+hedge.mark.iat[-1]-RESERVE)
    return dict(days=len(wealth), **measures, **cost)


def compare(core, panel):
    daily, report, ledgers = [], [], []
    for (start, fee), part in core.groupby(["start", "cost_bps"]):
        full = part[part.stock_capital.eq(CAPITAL)].set_index("date")
        lean = part[part.stock_capital.eq(CAPITAL-RESERVE)].set_index("date")
        if (full.empty or not full.index.equals(lean.index) or not full.index.is_unique
                or full.index[-1] != pd.Timestamp("2025-12-31")):
            raise ValueError("Unpaired original and ring-fenced accounts")
        key = dict(start=start, cost_bps=fee)
        stock = (lean.nav+lean.interest)*(CAPITAL-RESERVE)
        reference = full.nav+full.interest
        reserve = (stock+RESERVE)/CAPITAL
        products = ["IO"] if start == "2020-01-01" else ["IO", "MO"]
        paths = dict(guarded=(reference, None), reserve=(reserve, None))
        for product in products:
            history = (panel if isinstance(panel, dict) else
                       panel[panel.date.isin(lean.index) & panel.symbol.isin([product, FUTURE[product]])])
            for adverse in (False, True):
                name = product+("_high" if adverse else "")
                hedge = insure(lean, history, product, adverse=adverse)
                covered = (stock+hedge.cash+hedge.mark)/CAPITAL
                paths[name] = covered, hedge
                ledgers.append(hedge.reset_index().assign(**key, rule=name))
        for name, (wealth, hedge) in paths.items():
            daily.append(wealth.rename("wealth").reset_index().assign(**key, rule=name))
            for end in (["2023-12-31", "2025-12-31"] if start == "2020-01-01" else ["2025-12-31"]):
                h = hedge.loc[:end] if hedge is not None else None
                metrics = stats(wealth.loc[:end], h)
                if h is not None:
                    change = (wealth.loc[:end]-reserve.loc[:end]).iat[-1]*CAPITAL
                    if abs(change-metrics["hedge_pnl"]) > .01:
                        raise ArithmeticError("Hedge and stock P&L do not reconcile")
                report.append(dict(**key, end=end, rule=name, **metrics))
    return dict(accounts=pd.DataFrame(report), wealth=pd.concat(daily, ignore_index=True),
                options=pd.concat(ledgers, ignore_index=True))


def run(data, directory, output, *, fetch=False):
    core = accounts(data)
    quotes = load(data, directory, fetch=fetch)
    result = compare(core, quotes)
    study.base.save(result, output)
    print(result["accounts"].to_string(index=False))
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_option_cover")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.cache is None and (args.fetch or args.pack):
        parser.error("Provide CACHE with --pack or --fetch")
    if args.pack:
        load(args.data, args.cache, fetch=args.fetch, pack=True)
    else:
        run(args.data, args.cache, args.output, fetch=args.fetch)
