"""雪球沪深模拟组合。运行 python run.py --xueqiu，无需联网或雪球账号。

latest.csv 是最后一个收盘日新建组合时用的目标，含现金。targets.csv 是跟踪期间
原账户每轮两日交易结束后的目标（包括月中风控）。两者用途不同，不用今天的名单回填过去。
daily.csv 独立记账，第一笔从现金开始，目标产生后最早在下一交易日收盘模拟执行。
2020 至 2025 年连续运行，2026 年以现金重新开始，与原研究的两个账户起点一致。
这些数据都已看过，不是新留出检验。仅做课程模拟，不连接交易接口。

股票按沪深四板块市值占比分配至多28个位置，各板块内优先保留原持仓权重较高者。
板块目标按整数百分点分配，每股至多2%，无法分配的部分留现金。另留两席给原国债和
黄金基金。两只基金及股票总额按最接近的整数百分点取整，超额先缩股票，不借款。
建仓与调仓按模拟盘的比例委托，不模拟整手或实际排队。日线涨跌停、停牌、退市约束
沿用研究配置，无法卖出的旧仓继续占位，次日重试；未买入部分留现金，不追买。
基金分红单列，不再投资。现金不计息，成交按买卖各万五。源账户的分时成交量约束
影响选股，跟踪账户只用日线撮合，不能用其收益推断大额资金的成交能力或平台净值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fund_follow as follow
import research
from trading_cost import BPS, RATE, check_costs


def reference(data, recent):
    """复用一亿元、成交量上限 1% 的 guarded 参照账户，不读取已生成的结果表。"""
    if recent:
        base, _ = follow.carry_inputs.part(data, "recent")
        market = follow.minute_inputs.read(data, known=base, files=follow.FILES[:2])
        cases = follow.study.forward(data)
    else:
        market, _ = follow.carry_inputs.read(data)
        cases = follow.carry_study.histories(data, primary=True)
    book, plan, job = next(case for case in cases if case[2][3:] == (100_000_000, BPS, False))
    b, funds = book[0][0][0], book[0][1]
    dealer = follow.fund_trades.Dealer(follow.fund_trades.read(data), b, job[3], "one", "average",
                                      "quarter" if recent else "daily")
    opening, closing = [], []
    path, _, orders, _ = follow.depth.orders.trial(
        book, plan, job, market.tape, "one", "guarded", market, funds=dealer,
        on_openings=lambda _, units: opening.append(units), capture=closing.append)
    check_costs(path)
    units = np.vstack([opening[0][1:], closing[0][:-2]])
    return b, funds, path, orders, units, book[-1].status

BOARDS = (("0", "SZ_main"), ("3", "ChiNext"), ("60", "SH_main"), ("68", "STAR"))
ETF = ("518880.SH", "511010.SH")
SLOTS = 28


def apportion(weights, total, limits, *, normalize=True):
    """按最大余数分配，达到上限后把余量交给尚有容量的组。相同余数按固定顺序。"""
    weights = np.asarray(weights, dtype=float)
    limits = np.asarray(limits, dtype=int)
    if total < 0 or (weights < 0).any() or (limits < 0).any() or not np.isfinite(weights).all():
        raise ValueError("Invalid allocation")
    limits = np.where(weights > 0, limits, 0)
    total = min(int(total), int(limits.sum()))
    if not total:
        return np.zeros_like(limits)
    ideal = weights * (total / weights.sum()) if normalize else weights
    counts = np.minimum(limits, np.floor(ideal).astype(int))
    while counts.sum() > total:
        counts[np.argmax(np.where(counts > 0, counts-ideal, -np.inf))] -= 1
    while counts.sum() < total:
        counts[np.argmax(np.where(counts < limits, ideal-counts, -np.inf))] += 1
    return counts


def target(weights):
    """输入收盘持仓占净值比例，输出含现金、合计100的整数百分比。"""
    if (not weights.index.is_unique or not set(ETF).issubset(weights.index)
            or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1+1e-9):
        raise ValueError("Invalid reference weights")
    shares = weights.drop(list(ETF))
    shares = shares[shares > 0].sort_index().sort_values(ascending=False, kind="stable")
    groups = [shares[shares.index.str.startswith(prefix)] for prefix, _ in BOARDS]
    if sum(map(len, groups)) != len(shares):
        raise ValueError("Unsupported stock board")
    sizes = np.array([group.sum() for group in groups])
    funds = {code: int(np.floor(weights[code]*100+.5)) for code in ETF}
    available = 100-sum(funds.values())
    if available < 0:
        funds[ETF[0]] += available
        available = 0
    budget = min(available, int(np.floor(sizes.sum()*100+.5)))
    seats = apportion(sizes, min(SLOTS, budget), list(map(len, groups)))
    # 先按原板块占比分配百分点；持仓上限不足时不向其他板块额外转入风险。
    amounts = apportion(100*sizes, budget, np.full(len(groups), budget), normalize=False)
    result = {k: v for k, v in funds.items() if v}
    for group, n, amount in zip(groups, seats, amounts, strict=True):
        count = min(n, amount)
        for rank, code in enumerate(group.index[:count]):
            result[code] = 2 if rank < amount-count else 1
    result["CASH"] = 100-sum(result.values())
    if len(result) > 31 or result["CASH"] < 0:
        raise ArithmeticError("Invalid simulated portfolio")
    return pd.Series(result, dtype=int, name="percent")


def execute(value, cash, goal, buyable, sellable):
    """按金额卖出后再买入，两只基金专用名额不挪用，保留无法卖出的旧仓。"""
    sales = np.where(sellable, np.maximum(value-goal, 0.), 0.)
    remaining = value-sales
    cash += sales.sum()*(1-RATE)
    buys = np.where(buyable, np.maximum(goal-remaining, 0.), 0.)
    slots = SLOTS - np.count_nonzero(remaining[:-2])
    new = np.flatnonzero((buys[:-2] > 0) & (remaining[:-2] == 0))
    if slots < 0:
        raise ArithmeticError("Too many legacy holdings")
    if len(new) > slots:
        buys[new[np.argsort(-buys[new], kind="stable")[slots:]]] = 0.
    if buys.sum():
        buys *= min(1., cash/((1+RATE)*buys.sum()))
    cash -= buys.sum()*(1+RATE)
    pending = (~sellable) & (remaining > goal)
    return remaining+buys, cash, buys.sum(), sales.sum(), pending

def replay(b, funds, path, orders, units, status):
    dates = path.index
    ix = b.dates.get_indexer(dates)
    if (not b.dates.equals(funds.dates) or ix[0] < 1 or not (np.diff(ix) == 1).all()
            or status.shape != b.marks[:, :-2].shape or tuple(b.codes[-2:]) != ETF or not dates.is_unique):
        raise ValueError("Misaligned calendar or funds")
    rebalance = pd.DatetimeIndex(orders.loc[orders.stage.eq("next_close"), "date"])
    if not rebalance.isin(dates).all() or not rebalance.is_unique or len(rebalance)*2 != len(orders):
        raise ValueError("Incomplete reference orders")
    stocks = units*b.marks[ix, :-2]
    np.testing.assert_allclose(stocks.sum(axis=1), path.stock, atol=1e-9, rtol=0)

    def snapshot(t):
        row = path.iloc[t]
        values = pd.Series(np.r_[stocks[t], row.gold, row.bond], index=b.codes)
        return target(values/row.nav)

    bands = research.auction_bands(b.codes)
    positions = np.zeros(len(b.codes))
    cash, income = 1., 0.
    pending = np.zeros(len(b.codes), dtype=bool)
    plan = None
    rows, history = [], []
    for t, i in enumerate(ix):
        date, marks = dates[t], b.marks[i]
        ended = b.out <= date.to_datetime64()
        positions[ended] = 0.
        income += positions[-2:] @ funds.income[i]
        value = positions*marks
        before = cash+value.sum()+income
        bought = sold = 0.
        signal = pd.NaT
        if plan is not None or pending.any():
            # 旧深市面板的 vol 只覆盖指定撮合日。此处使用逐日状态表，不能把空档当成停牌。
            flags = np.r_[status[i], funds.traded[i].astype(int)]
            previous = b.marks[i-1]
            live = (flags > 0) & (marks > 0) & (previous > 0) & ~ended
            change = np.divide(marks, previous, out=np.ones_like(marks), where=previous > 0)-1
            limits = research.price_limits(bands, date, flags == 3, research.DEFAULT_CONFIG)
            buy = live & (flags == 1) & (change < limits)
            sell = live & (change > -limits)
            if plan is not None:
                signal = dates[t-1]
                goal = plan.reindex(b.codes, fill_value=0).to_numpy()*before/100
                plan = None
            else:
                # 仅续卖上次未完成部分，不把价格波动作为新的买入信号。
                goal = np.where(pending, np.minimum(value, goal), value)
            value, cash, bought, sold, pending = execute(value, cash, goal, buy, sell)
            if (marks[value > 0] <= 0).any():
                raise ArithmeticError("Invalid trade mark")
            positions = np.divide(value, marks, out=np.zeros_like(value), where=marks > 0)
        nav = cash+value.sum()+income
        cost = (sold+bought)*RATE
        if (abs(before-nav-cost) > 1e-10 or cash < -1e-10 or not np.isfinite(nav) or nav <= 0
                or np.count_nonzero(positions[:-2]) > SLOTS or (positions < 0).any()):
            raise ArithmeticError("Invalid portfolio ledger")
        rows.append(dict(date=date, nav=nav, cash=cash, stock=value[:-2].sum(), gold=value[-2],
                         bond=value[-1], income=income, signal=signal, bought=bought, sold=sold,
                         trading_cost=cost, holdings=np.count_nonzero(positions), blocked=pending.sum(),
                         reference_nav=path.nav.iloc[t]+path.interest.iloc[t]))
        if date in rebalance:
            plan = snapshot(t)
            history.append(plan.rename_axis("code").reset_index().assign(date=date))
    daily = pd.DataFrame(rows).set_index("date")
    check_costs(daily)
    latest = snapshot(-1).rename_axis("code").reset_index().assign(date=dates[-1])
    return daily, pd.concat(history, ignore_index=True), latest


def metrics(nav):
    wealth = np.r_[1., nav]
    returns = wealth[1:]/wealth[:-1]-1.
    return dict(days=len(returns), cumulative=wealth[-1]-1,
                max_drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),
                sharpe_rf0=np.sqrt(252)*returns.mean()/returns.std(ddof=1) if returns.std() else np.nan)


def run(data, output):
    accounts, daily, targets = [], [], []
    for recent in (False, True):
        d, weights, latest = replay(*reference(data, recent))
        sample = "forward" if recent else "history"
        daily.append(d.assign(sample=sample))
        targets.append(weights.assign(sample=sample))
        for name, wealth in (("xueqiu", d.nav), ("reference", d.reference_nav)):
            accounts.append(dict(sample=sample, account=name, **metrics(wealth)))
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(accounts)
    for name, frame in (("accounts", summary), ("daily", pd.concat(daily).reset_index()),
                        ("targets", pd.concat(targets, ignore_index=True)), ("latest", latest)):
        frame.to_csv(output/(name+".csv"), index=False, float_format="%.12g")
    print(summary.to_string(index=False))
    print(latest.to_string(index=False))
