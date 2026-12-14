"""事后给独立保护账户的效果求上界。先运行 bridge_hedge.py，再运行 python code/hedge_bound.py。

此脚本读取已结算的账户，允许事后知道未来，不导出交易指令。禁止把结果作为策略输入。
保留原有 5% 隔离资金、允许开仓的日期、难卖金额、合约、现金缓冲、成交手数、结算
与换月规则。忽略所有交易摩擦和追保，放宽为可以事后任取合规的目标手数，包括零。
没有风险警报时仍须提交平仓。该上界只适用于这组假设及相同的 95% 股票和基金账户。

动态规划的状态为收盘合约和手数。相同状态在同一天，较大现金能复制较小现金下的
所有决策，之后的盯市差额也相同，故只需保留最大余额。若现金超过当日持仓所需，
超出部分仍留在账户。终点最大余额给出相同基础账户下总收益的上界。

取预留现金对照的一个峰谷对 p、t。限回撤为 d 的必要条件是 Vt >= (1-d) Vp。
对每个峰日状态分别最大化谷日余额。同一状态的峰日现金若增加 x，复制相同动作，
差额 Vt-(1-d)Vp 至少增加 d*x。故只需从每个状态的峰日最大余额继续。若所有状态的
最大差额仍为负，任意允许的保护均无法达标。按此峰谷对算出的回撤下界不保证能达到，
也没有要求同一组动作同时取得最大期末收益。最高余额和最小回撤各自都偏乐观。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bridge_hedge as hedge


EMPTY = ("", 0)
KEYS = ["sample", "capital", "cost_bps", "severe"]


def step(states, blocked, book, choice, quotes, expiry):
    """接受任意事后目标，保留实际可成交量。1 分钱的余量向有利方向覆盖输入取整。"""
    if not np.isfinite(blocked) or blocked < 0. or not states:
        raise ValueError("Missing portfolio constraint")
    result = {}
    for (code, lots), cash in states.items():
        if ((lots > 0) != bool(code) or lots < 0 or int(lots) != lots or not np.isfinite(cash)
                or code and code not in book):
            raise ValueError("Invalid previous settlement")
        target = 0
        if choice is not None and (not code or code == choice.code):
            if book.get(choice.code) != choice:
                raise ValueError("Misaligned authorization date")
            target = max(0, int((min(blocked, cash/1.2)+.01)/choice.settle))
        name = code or (choice.code if target else "")
        if not name:
            result[EMPTY] = max(result.get(EMPTY, -np.inf), cash)
            continue
        q = quotes[name]
        capacity = min(book[name].cap, q.cap)
        due = name[2:] == expiry
        lo = max(0, lots-capacity)
        hi = max(lo, min(lots+capacity, target))
        for held in ([0] if due else range(lo, hi+1)):
            key = (name, held) if held else EMPTY
            marked = cash+lots*q.short
            if not due:
                marked += (held-lots)*q.execution
            result[key] = max(result.get(key, -np.inf), marked)
    return result


def interval(states, first, last, calendar, limits, market, *, track=None):
    tape, choices, expiries = market
    for i in range(max(first, 0), last):
        today, tomorrow = calendar[i], calendar[i+1]
        choice = choices.get(today)
        expiry = tomorrow.strftime("%y%m") if tomorrow in expiries else ""
        states = step(states, limits[i], tape.get(today, {}), None if choice is None else choice[0],
                      tape.get(tomorrow, {}), expiry)
        if track is not None:
            track.append(max(states.values()))
    return states


def peak_trough(values):
    if (values.ndim != 1 or len(values) < 2 or values[0] <= 0. or not np.isfinite(values).all()
            or (values <= 0.).any()):
        raise ValueError("Invalid account")
    trough = int(np.argmax(1.-values/np.maximum.accumulate(values)))
    peak = int(np.argmax(values[:trough+1]))
    return peak-1, trough-1, float(1.-values[trough]/values[peak])


def evaluate(wealth, tickets, capital, market):
    index = wealth.index
    if (not index.equals(tickets.index) or not index.is_unique or not index.is_monotonic_increasing
            or capital <= 0 or not len(index)):
        raise ValueError("Mismatched account dates")
    reserve = capital*hedge.SHARE
    core = np.r_[1., wealth.reserve.to_numpy()]*capital-reserve
    p, t, cash_dd = peak_trough(core+reserve)
    _, _, original_dd = peak_trough(np.r_[1., wealth.guarded.to_numpy()])
    goal = original_dd*.75
    blocked = tickets.blocked.to_numpy()
    if not np.isfinite(blocked).all() or (blocked < 0.).any():
        raise ValueError("Missing opportunities")
    args = index, blocked, market
    ceilings = [reserve]
    states = interval({EMPTY: reserve}, -1, p, *args, track=ceilings)
    final = interval(states, p, len(index)-1, *args, track=ceilings)
    best, ratios = [], []
    for key, initial in states.items():
        ending = max(interval({key: initial}, p, t, *args).values())
        high = core[p+1]+initial
        low = core[t+1]+ending
        best.append(low-(1.-goal)*high)
        ratios.append(low/high)
    # 对照原有三种执行下的每日价值。实际可行解不应突破宽松约束的上界。
    actual = wealth[list(hedge.CASES)].to_numpy()*capital
    if ((actual > (core[1:]+ceilings)[:, None]+.05).any()
            or abs(max(final.values())-ceilings[-1]) > .01):
        raise ArithmeticError("Realized hedge exceeded relaxed bound")
    required = (1.-goal)*(core[p+1]+reserve)-(core[t+1]+reserve)
    upper = core[-1]+max(final.values())
    floor = max(0., 1.-max(ratios))
    if floor > cash_dd+1.e-10 or (max(best) < -.05 and floor <= goal-1.e-10):
        raise ArithmeticError("Inconsistent drawdown bound")
    return dict(peak="initial" if p < 0 else str(index[p].date()),
                trough="initial" if t < 0 else str(index[t].date()),
                original_drawdown=original_dd, reserve_drawdown=cash_dd, target_drawdown=goal,
                minimum_drawdown=floor, required_improvement=required,
                maximum_improvement=required+max(best), unavoidable_shortfall=max(0., -max(best)),
                drawdown_ruled_out=bool(max(best) < -.05), original_end=capital*wealth.guarded.iat[-1],
                reserve_end=capital*wealth.reserve.iat[-1], maximum_end=upper,
                annual_upper=(upper/capital)**(252./len(index))-1.,
                return_ruled_out=bool(upper < capital*wealth.guarded.iat[-1]-.05))


def run(data, directory, output):
    market = hedge.load(data)
    wealth, orders = (pd.read_csv(directory/(k+".csv"), parse_dates=["date"]) for k in ("wealth", "hedge"))
    groups = orders.loc[orders.rule.eq("fixed")].groupby(KEYS)
    results = []
    for keys, part in wealth.groupby(KEYS, sort=False):
        tickets = groups.get_group(keys).set_index("date")
        results.append(dict(**dict(zip(KEYS, keys, strict=True)),
                            **evaluate(part.set_index("date"), tickets, keys[1], market)))
    wanted = [(j[0], *j[3:]) for sample in ("crisis", "archive", "regular", "jitter")
              for j in hedge.watch.cases(sample)]
    result = pd.DataFrame(results)
    if set(groups.groups) != set(wanted) or sorted(result[KEYS].itertuples(index=False, name=None)) != sorted(wanted):
        raise ValueError("Incomplete stock ledger")
    hedge.study.base.save(dict(bounds=result), output)
    print(result.to_string(index=False))
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--directory", type=Path, default=root/"results_bridge_hedge")
    parser.add_argument("--output", type=Path, default=root/"results_hedge_bound")
    args = parser.parse_args()
    run(args.data, args.directory, args.output)
