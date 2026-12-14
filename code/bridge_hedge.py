"""用全额预留资金的指数保护检验难卖库存。独立实验，运行 python code/bridge_hedge.py。

沿用看跌期权试验的 5% 零息现金预留。股票账户按 95% 本金重新下单，不向保护账户
补款，另列 100% 本金原策略及 95% 本金加零息现金对照。每天收盘，若两笔例行委托均
已结算、四项历史风险超出原限额 1 个基点，且估算按当时成交额一天内难以卖完股票，
才考虑短期保护。relative 还要求同一项风险超过按最新历史重估的参照。未训练择时模型。

在具备完整一年记录的中证 1000、中证 500、沪深 300 股指期货中依次取首个可用产品。
每天取第二近月，过去 252 日风险用每天该期限合约结算价除以同合约前结算价。只在
当时难卖金额内考虑整数手，名义本金另加 20% 缓冲不得超过保护现金。使四项超限额
最大值最小，已经达标则取最少手数。用收盘后才得到的信号，下一个交易日收盘才能
成交。不把换月差额当收益，换合约先平旧仓，下一交易日才可另开。仓位按每日结算
盯市，未平仓按结算价估值。价格跳变或风控单不能成交时实际覆盖可超出计划。

成交量取前一日和成交日各 1% 中较低者，至多 10 手。收盘偏离前结算达到 9.9%
或全天同价不成交。收盘成交时按金额扣万五，另计每手一跳的价格偏差，stress
把价格偏差乘五。自然交割按结算金额扣万五。每期另查最差当日高价对应的短仓资金。
仅用于研究指数错配、资金占用与执行时滞，不等同于实盘保证金、额度、排队或准入。
合约口径见 https://www.investor.org.cn/xxzx/tjzl/tjnrgmjytx/bk/kj/jyxl_3455/202303/P020230307502357584417.pdf#page=7
用 python code/bridge_hedge.py CACHE --fetch 从中金所原档复算，加 --pack 只重建输入。
无论使用原档或压缩输入，均不知道下一天行情时就已确定委托方向和最大手数。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from trading_cost import RATE

import numpy as np
import pandas as pd

import balanced_study as study
import cffex_archive as exchange
import funds
import guarded
import joint
import research
import risk_response as response
import risk_watch as watch
import rotation


FILE = "bridge_terms.npz"
MULTIPLIER = {"IM": 200, "IC": 200, "IF": 300}
SHARE = .05
CASES = ("fixed", "relative", "stress")


def terms(raw):
    x = raw.sort_values(["date", "symbol", "delivery"])
    x = x[x.groupby(["date", "symbol"]).cumcount() < 2]
    mult = x.symbol.map(MULTIPLIER)
    live = x.high.gt(x.low) & x.close.between(.901*x.previous, 1.099*x.previous, inclusive="neither")
    # 全部以元/手记，只保存两种期限及模拟成交所需的上限和价差。
    return pd.DataFrame(dict(date=x.date, code=x.code, settle=x.settle*mult,
                             short=(x.previous-x.settle)*mult, execution=(x.close-x.settle)*mult,
                             peak=(x.high-x.settle)*mult, cap=np.where(live, np.minimum(x.volume//100, 10), 0)
                             .astype(np.int8))).reset_index(drop=True)


@dataclass(frozen=True)
class Contract:
    code: str
    settle: float
    short: float
    execution: float
    peak: float
    cap: int

    @property
    def price(self):
        return self.settle+self.execution


def organize(x, days):
    if (not pd.DatetimeIndex(x.date.unique()).equals(days) or not days.is_monotonic_increasing
            or days.has_duplicates or not x.code.str.fullmatch(r"I[CFM][0-9]{4}").all()
            or x.duplicated(["date", "code"]).any() or not x.cap.between(0, 10).all() or x.cap.mod(1.).any()
            or not np.isfinite(x[["settle", "execution", "short", "peak", "cap"]]).all().all()
            or (x.settle <= 0.).any() or (x.settle+x.short <= 0.).any()
            or (x.settle+x.execution <= 0.).any() or (x.peak < x.execution-1.e-6).any()):
        raise ValueError("Invalid short futures terms")
    prev = x.groupby("code").settle.shift()
    if not (prev.isna() | (prev-x.settle-x.short).abs().lt(1.e-6)).all():
        raise ValueError("Mismatched prior contract valuation")
    # 只从所属日期及以前的合约记录形成历史冲击和可选合约。
    tape, series, choices = {}, {k: [] for k in MULTIPLIER}, {}
    for date, block in x.groupby("date", sort=False):
        book = {code: Contract(code, *line) for _, code, *line in block.itertuples(index=False, name=None)}
        tape[date] = book
        for key in MULTIPLIER:
            names = sorted(c for c in book if c[:2] == key)
            if not names and key != "IF" and not series[key]:
                continue
            if len(names) != 2:
                raise ValueError("Incomplete leading delivery pair")
            q = book[names[1]]
            series[key].append(-q.short/(q.settle+q.short))
            if len(series[key]) >= 252 and date not in choices:
                choices[date] = q, np.asarray(series[key][-252:])
    return tape, choices, set(exchange.maturities(days))


def load(data, directory=None, *, fetch=False, pack=False):
    dates = funds.calendar(data)
    days = dates[dates >= "2010-04-16"]
    if directory is None:
        if fetch or pack:
            raise ValueError("Provide the source archive directory")
        with np.load(data/FILE, allow_pickle=False) as z:
            x = pd.DataFrame({key: z[key] for key in z.files})
    else:
        x = terms(exchange.load(data, directory, days, fetch=fetch))
    result = organize(x, days)
    if pack:
        np.savez_compressed(data/FILE, **{k: x[k].to_numpy("datetime64[D]" if k == "date"
                            else "U6" if k == "code" else None) for k in x})
    return result


def size(portfolio, index, bound, lot, limit):
    """传入一个合约名义本金相对股票账户净值的比例和最多能覆盖的手数。"""
    if (portfolio.shape != (252,) or index.shape != (252,) or bound.shape != (4,)
            or not np.isfinite(bound).all() or not np.isfinite(index).all() or not 0. < lot < np.inf
            or not 0 <= limit <= 100 or int(limit) != limit):
        raise ValueError("Invalid hedge budget")
    before = float((joint.risk(portfolio)-bound).max())
    if limit == 0 or before <= watch.BASIS_POINT:
        return 0, before, before
    risks = guarded.risks(portfolio-np.arange(limit+1)[:, None]*lot*index)
    high = (risks-bound).max(1)
    n = int(np.argmin(np.maximum(high, 0.)))
    return n, before, float(high[n])


@dataclass(frozen=True)
class Holding:
    cash: float
    code: str = ""
    lots: int = 0


@dataclass(frozen=True)
class Order:
    code: str = ""
    change: int = 0


def order(state, choice, book, nominal, blocked, core, bound):
    """跨合约先平后开。原始现金、原股票头寸和保护资金不得互相补贴。"""
    if (not 0. <= blocked <= nominal or nominal <= 0. or state.cash < 0.
            or not np.isfinite([nominal, blocked, state.cash]).all() or (state.lots > 0) != bool(state.code)
            or state.lots < 0 or (state.code and state.code not in book)):
        raise ValueError("Invalid capital or unavailable inventory")
    target, before, after = 0, 0., 0.
    if choice is not None and core is not None:
        q, history = choice
        if book.get(q.code) != q:
            raise ValueError("Signal contract from a different day")
        if not state.code or q.code == state.code:
            available = min(blocked, state.cash/1.2)
            max_count = int(available/q.settle)
            target, before, after = size(core, history, bound, q.settle/nominal, max_count)
    name = state.code or (choice[0].code if target else "")
    cap = book[name].cap if name else 0
    change = int(np.clip(target-state.lots, -cap, cap))
    return Order(name, change), dict(goal=target, before=before, after=after)


def settle(state, ticket, book, expiry, *, stress=False):
    """先对隔夜仓逐日盯市，再计成交价与结算价的差及摩擦。空头用正手数。"""
    code = ticket.code
    if ((state.code and state.code != code) or (code and code not in book) or abs(ticket.change) > 10
            or int(ticket.change) != ticket.change or state.lots+ticket.change < 0
            or (not code and ticket.change) or (state.lots > 0) != bool(state.code)):
        raise ValueError("Invalid position or trade instruction")
    if not code:
        return state, dict(filled=0, variation=0., fee=0., friction=0., closed=0, notional=0., worst_cash=state.cash)
    q = book[code]
    rate = 5 if stress else 1
    due = code == expiry
    fill = 0 if due else int(np.clip(ticket.change, -q.cap, q.cap))
    variation = state.lots*q.short+fill*q.execution
    fee = (state.lots*q.settle if due else abs(fill)*q.price)*RATE
    friction = rate*abs(fill)*.2*MULTIPLIER[code[:2]]
    cash = state.cash+variation-fee-friction
    lots = 0 if due else state.lots+fill
    exposure = lots*q.settle
    # 考虑开盘旧仓在日内最高价的浮亏，新增仓位也按最高价试算。
    first = state.cash+state.lots*(q.short-q.peak)
    last = cash-lots*q.peak
    minimum = min(cash, first, last)
    if minimum <= 0. or minimum < max(lots, state.lots)*(q.settle+q.peak)*.4:
        raise ArithmeticError("Insufficient stressed collateral")
    return Holding(cash, code if lots else "", lots), dict(
        filled=fill, variation=variation, fee=fee, friction=friction, closed=state.lots if due else 0,
        notional=exposure, worst_cash=minimum)


def snapshots(prepared, positions, path, daily, capital):
    """本日只能看到例行成交后的实际仓位与本日收盘为止的收益。"""
    b, series = prepared[0][0], prepared[1]
    for offset, date in enumerate(path.index):
        row = daily.loc[date]
        if row.age < 2 or not row.alert:
            yield date, None
            continue
        slot = offset+2-int(row.age)+1
        start, idx, bound = positions.tickets[slot]
        i = b.dates.get_loc(date)
        if i != start+row.age or b.dates[start] != row.signal:
            raise ArithmeticError("Misaligned hedge observation")
        x = joint.trailing(b.marks[:i+1], series, idx)
        stock = positions.shares[offset+1][idx]*b.marks[i, idx]
        wealth = stock.sum()+path.cash.iat[offset]
        base = x@(stock/wealth)
        if (abs((joint.risk(base)-bound).max()-row.live_excess) > 1.e-10
                or row.left1 > stock[:-2].sum()/wealth+1.e-10):
            raise ArithmeticError("Hedge signal mismatches risk ledger")
        updated = np.maximum(bound, positions.revalue(start, x))
        yield date, (wealth*capital, row.left1*wealth*capital, base, bound, updated)


def replay(index, portfolio, market, reserve, *, method):
    if (method not in CASES or not index.is_unique or not index.is_monotonic_increasing
            or reserve <= 0. or list(portfolio) != list(index)):
        raise ValueError("Mismatched hedge calendar")
    tape, choices, expiries = market
    state, ticket, rows = Holding(reserve), Order(), []
    for date in index:
        book = tape.get(date, {})
        due = ticket.code[:2]+date.strftime("%y%m") if date in expiries else ""
        state, info = settle(state, ticket, book, due, stress=method == "stress")
        actual = dict(date=date, executed=ticket.code or "-", requested=ticket.change,
                      cash=state.cash, held=state.lots, **info)
        if portfolio[date] is None:
            nominal, blocked, core, original, updated = 1., 0., None, None, None
        else:
            nominal, blocked, core, original, updated = portfolio[date]
        choice = choices.get(date)
        ticket, audit = order(state, choice, book, nominal, blocked, core,
                              updated if method == "relative" else original)
        planned = (state.lots+ticket.change)*book[ticket.code].settle if ticket.code else 0.
        if (ticket.change > 0 and (planned*1.2 > state.cash+1.e-6 or planned > blocked+1.e-6)
                or audit["after"] > audit["before"]+1.e-12):
            raise ArithmeticError("Unsafe hedge order")
        rows.append(dict(**actual, **audit, signal=ticket.code or "-", instructed=ticket.change,
                         blocked=blocked, planned=planned))
    out = pd.DataFrame(rows).set_index("date")
    np.testing.assert_allclose(out.cash, reserve+(out.variation-out.fee-out.friction).cumsum(), atol=1.e-5, rtol=0.)
    if (not out.held.eq((out.filled-out.closed).cumsum()).all()
            or not out.instructed.shift(fill_value=0).eq(out.requested).all()
            or (out.filled.abs() > out.requested.abs()).any()
            or not out.signal.shift(fill_value="-").eq(out.executed).all() or (out.held < 0).any()):
        raise ArithmeticError("Inconsistent hedge execution")
    return out


def describe(x, ledger=None):
    r = x.to_numpy()/np.r_[1., x.to_numpy()[:-1]]-1.
    if not np.isfinite(r).all() or (r <= -1.).any():
        raise ValueError("Invalid joint wealth")
    stats = research.performance(r, r)
    trade = dict(active=0, contracts=0, friction=0., profit=0., final_lots=0, min_cover=0.)
    if ledger is not None:
        active = ledger.held.gt(0)
        trade.update(active=int(active.sum()), contracts=int(ledger.filled.abs().sum()+ledger.closed.sum()),
                     friction=(ledger.friction+ledger.fee).sum(), final_lots=int(ledger.held.iat[-1]),
                     profit=(ledger.variation-ledger.fee-ledger.friction).sum(),
                     min_cover=(ledger.cash[active]/ledger.notional[active]).min() if active.any() else 0.)
    return dict(days=len(x), **{k: stats[k] for k in ("total_return", "annualized_return", "sharpe_rf0",
                "max_drawdown", "annualized_volatility", "daily_cvar95_loss")}, **trade)


def compare(book, series, plans, job, market):
    panel, table, group, inputs, profiles = book
    sample, start, end, capital, fee, severe = job
    key = dict(sample=sample, capital=capital, cost_bps=fee, severe=severe)
    reserve = capital*SHARE
    stake = int(capital-reserve)
    prepared = funds.append(panel, series)
    state = study.consensus(panel, profiles, start)
    rates = plans[0] if plans else None
    full, _, _ = study.original(prepared, table, group, state, start, end, capital, fee, severe, rates, True)
    ledger = response.Ledger(prepared[1], prepared[0][3], table, stake, fee, True, severe)
    path, orders = rotation.account(prepared, group, state, start, end, stake, fee, severe, rates,
                                    model="net", joint=ledger, buy_policy=ledger.reserve)
    if (not path.index.equals(full.index) or path.cash.min() < -1.e-10
            or (orders.risk_excess > 1.e-10).any() or path.index[-1].year > 2025):
        raise ArithmeticError("Invalid paired stock portfolios")
    ledger.measure(prepared[0][0].marks, path, orders)
    daily = watch.inspect(prepared, inputs, ledger, path, orders, stake, severe)
    portfolio = dict(snapshots(prepared, ledger, path, daily, stake))
    core = (path.nav+path.interest)*stake
    wealth = dict(guarded=full.nav+full.interest, reserve=(core+reserve)/capital)
    accounts, records = [], {}
    for method in CASES:
        q = replay(path.index, portfolio, market, reserve, method=method)
        records[method] = q
        wealth[method] = (core+q.cash)/capital
    for name, values in wealth.items():
        stats = describe(values, records.get(name))
        if name in records and abs(stats["profit"]-capital*(values-wealth["reserve"]).iat[-1]) > .01:
            raise ArithmeticError("Hedge does not reconcile with zero-interest reserve")
        accounts.append(dict(**key, rule=name, **stats))
    return dict(accounts=pd.DataFrame(accounts), wealth=pd.DataFrame(wealth).reset_index().assign(**key),
                hedge=pd.concat([q.reset_index().assign(**key, rule=k) for k, q in records.items()], ignore_index=True))


def finish(parts, output):
    results = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in ("accounts", "wealth", "hedge")}
    cols = ["sample", "capital", "cost_bps", "severe"]
    wanted = [(j[0], *j[3:]) for sample in ("crisis", "archive", "regular", "jitter") for j in watch.cases(sample)]
    for k in ("accounts", "wealth", "hedge"):
        x = results[k]
        ids = cols if k == "wealth" else cols+["rule"]
        methods = ((),) if k == "wealth" else [(m,) for m in (CASES if k == "hedge" else ("guarded", "reserve", *CASES))]
        if (x.duplicated(ids+([] if k == "accounts" else ["date"])).any()
                or sorted(x[ids].drop_duplicates().itertuples(index=False, name=None))
                != sorted(j+m for j in wanted for m in methods)):
            raise ArithmeticError("Incomplete paired hedging accounts")
    study.base.save(results, output)
    print(results["accounts"].to_string(index=False))
    return results


def run(data, directory, output, *, fetch=False):
    market = load(data, directory, fetch=fetch)
    parts = []
    for book, series, plans, job, _ in watch.books(data):
        parts.append(compare(book, series, plans, job, market))
        print(*job, flush=True)
    return finish(parts, output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_bridge_hedge")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.cache is None and (args.fetch or args.pack):
        parser.error("Provide CACHE with --pack or --fetch")
    if args.pack:
        load(args.data, args.cache, fetch=args.fetch, pack=True)
    else:
        run(args.data, args.cache, args.output, fetch=args.fetch)
