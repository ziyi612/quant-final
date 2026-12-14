"""用另一个行情库按实际交易日成交量复核，运行 python code/execution_study.py。

固定实验默认使用结算时所需的最小输入表，详情见 auction_capacity。改动策略或发生
未覆盖的委托时，用 python code/execution_study.py CACHE --fetch 从完整数据重跑。
已有缓存可省略 --fetch，另加 --pack 可在完整模拟结束后重建结算数据表。
命令行复验只在本进程的计算阶段使用单线程 BLAS，减少线性代数舍入差异引发的委托变动。

适用 2010 年后有日线流动性记录的区间。所有组第二次买入均等到收盘，避免在开盘时
使用全天交易量。close 仍只限制事前 20 日均额。five、one 在此基础上要求成交不超过
当日股数的 5%、1%，同时增加涨跌停报价与整手约束。两笔交易的均额上限不变，
追加卖出每个交易日再独立限量。成交日信息只能减少本次成交。ETF 不加额外约束。
逆回购只用隔夜，当天存在额外委托时不出借现金。

每个场景重建八个独立账户。guarded 只执行原两笔，exit 只加跨日卖单，growth 只换
收益预测，earnings 两者都用。completion 在 exit 上加限时补买，沿用旧预测。
all_starts 和 exit_budget 保留原两笔，在原名单内按预估退出时间分配金额，见 exit_budget.py。
elastic 另在原股票名单承接不了计划时启用随资产变化的候补名额，仍按两笔撮合。
没有用收益大小选择撮合模型。按每次目标发出两天后
仍应卖出的份额，记录第 5 天剩余数量，统一按第 2 天收盘标价并相对于当时净值计量。
如果下一次调仓已经覆盖旧信号，或区间已结束，该次不进入五日配对。无法成交和后续
退市依旧可能造成损失。旧代码曾成交但第二个行情库没有有效报价时一律拒单。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import auction_capacity as volume
import balanced_study as study
import earnings
import elastic
import exit_budget
import funds
import net_portfolio as net
import resilience_inputs as ri
import unified
from working_orders import Sales
from completion import Completion


ARMS = ("guarded", "exit", "growth", "earnings", "completion", "all_starts", "exit_budget", "elastic")
PAIRS = (("guarded", "exit"), ("guarded", "growth"), ("guarded", "earnings"),
         ("growth", "earnings"), ("guarded", "completion"), ("exit", "completion"),
         ("guarded", "all_starts"), ("guarded", "exit_budget"), ("guarded", "elastic"),
         ("exit_budget", "elastic"))
LEVELS = {"close": None, "five": .05, "one": .01}


class Tracker(Sales):
    """不交易的对照也按相同方式记录残余卖单。"""
    def __init__(self, inputs, auction, enabled):
        super().__init__(inputs, auction=auction)
        self.enabled = enabled
        self.vintages = []

    def record_progress(self, i, units, history):
        age = i-self.signal
        if age == 2:
            self.anchor = history[-1]/self.wealth
        if age in (2, 5):
            amount = np.maximum(0., units-self.goal)
            missing = np.maximum(0., self.wanted-units)
            self.vintages.append(dict(index=self.signal, age=age, value=amount@self.anchor, buy=missing@self.anchor))

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        self.record_progress(i, units, history)
        if self.enabled:
            return super().prepare(i, units, cash, history, spec, cfg, upper)
        return None

    def paired(self, days):
        rows = pd.DataFrame(self.vintages)
        result = rows.pivot(index="index", columns="age", values="value").dropna()
        if (result.empty or set(result) != {2, 5} or (result[5] > result[2]+1.e-10).any()
                or (result[5] < 0.).any()):
            raise ArithmeticError("Unreconciled outstanding exits")
        buys = rows.pivot(index="index", columns="age", values="buy").loc[result.index]
        return pd.DataFrame(dict(signal_date=days[result.index], pending2=result[2].to_numpy(),
                                 pending5=result[5].to_numpy(), buy2=buys[2].to_numpy(), buy5=buys[5].to_numpy()))


class Completing(Tracker, Completion):
    """同一记录方式应用于允许双向补单的账户。"""


def jobs(sample):
    periods = {"archive": ("early", "archive"), "regular": ("development", "frozen", "prior"),
               "jitter": ("jitter_frozen",)}
    for row in study.jobs(sample, rule="earnings"):
        if row[0] in periods[sample] and (not row[5] or row[0] == "frozen"):
            yield row


def trial(pool, table, group, state, inputs, tape, plan, job, level, rule, *,
          inventory=None, complete=False, venue=None, explain=False, tracker=None, on_openings=None, enabled=True, capture=None):
    if enabled is not True and rule != "guarded":
        raise ValueError("Use the two-session control for asset exclusion")
    label, start, end, capital, fee, severe = job
    auction = volume.Auction(tape, LEVELS[level]) if venue is None else venue
    pending = tracker
    if pending is None:
        pending = (Completing(inputs, auction, True) if rule == "completion" or complete else
                   Tracker(inputs, auction, rule in ("exit", "earnings")))
    if inventory is None and rule in ("all_starts", "exit_budget", "elastic"):
        if explain or on_openings is not None or capture is not None:
            raise ValueError("Pass the inventory policy explicitly to retain attribution")
        if rule == "elastic":
            d, t, _, obs = elastic.account(pool, table, group, state, job, inputs, plan, rule,
                                           auction=auction, tracker=pending)
        else:
            d, t, _, obs = exit_budget.account(pool, table, inputs, group, state, job, plan, rule,
                                               auction=auction, tracker=pending)
        d["small_two"] = obs.two_value
        e = pending.audit(pool[0][0].dates, t, severe)
    else:
        ranking = None
        if rule == "marginal":
            from marginal import Ranking
            ranking = Ranking()
        d, t, e = study.original(pool, table, group, state, start, end, capital, fee, severe, plan, enabled,
                                 auction=auction, sales=pending, inventory=inventory, ranking=ranking, explain=explain,
                                 on_openings=on_openings, capture=capture)
    if (d[["small", "small_two", "stock"]].isna().any().any() or (d.small < -1.e-10).any()
            or (d.small > d.small_two+1.e-10).any() or (d.small_two > d.stock+1.e-10).any()
            or d.cash.min() < -1.e-10 or (t.risk_excess > 1.e-10).any()
            or t.max_participation.max() > (.025 if severe else .05)+1.e-10):
        raise ArithmeticError("Overdrawn, unfunded or over-limit")
    np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)-d.bought+d.sold-d.trading_cost,
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(d.nav, d.cash+d.stock+d.gold+d.bond+d.entitlement.cumsum(), atol=1.e-10, rtol=0.)
    key = dict(sample=label, rule=rule, cost_bps=fee, severe=severe, capital=capital, level=level)
    logs = pd.DataFrame(auction.events)
    original = logs.loc[logs.stage != "between"]
    if not (len(logs) == 2*len(t)+len(e) and logs.date.is_unique and logs.date.is_monotonic_increasing):
        raise ArithmeticError("Invalid auction trace")
    vintage = pending.paired(pool[0][0].dates)
    requested = original.requested.sum()
    s = dict(**key, **study.ledger.describe(d, capital), extra=len(e), breaches=int(t.drift_above_one_bp.sum()),
             small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-10), stocks_requested=requested,
             missing=int(original.missing.sum()), above_five_pct=int(original.above_five_pct.sum()),
             clipped=int(original.clipped.sum()), peak_filled=logs.peak_filled.max(),
             share_sell_cut=original.sell_cut.sum()/max(1.e-12, original.requested_sell.sum()),
             share_buy_cut=original.buy_cut.sum()/max(1.e-12, original.requested_buy.sum()),
             paired=len(vintage), pending2=vintage.pending2.mean(), pending5=vintage.pending5.mean(),
             buy2=vintage.buy2.mean(), buy5=vintage.buy5.mean(),
             added_buys=float(e.bought.sum()) if len(e) else 0.)
    return d, s, logs.assign(**key), vintage.assign(**key)


def compare(book, tape, series, plans, job):
    label, start, _, capital, fee, severe = job
    selected, table, ref, old_table, groups, inputs, profiles, _ = book
    state = study.consensus(selected, profiles, start)
    plan = plans[1] if plans is not None and start >= "2018" else None
    summary, daily, orders, residues, changes = [], [], [], [], []
    prepared = [funds.append(p, series) for p in (ref, selected)]
    for level in LEVELS:
        accounts = {}
        for arm in ARMS:
            modified = arm in ("growth", "earnings")
            pool = prepared[int(modified)]
            d, metrics, logs, vintages = trial(pool, table if modified else old_table, groups, state, inputs,
                                               tape, plan, job, level, arm)
            accounts[arm] = d
            summary.append(metrics)
            daily.append(d.reset_index().assign(sample=label, rule=arm, capital=capital,
                                                cost_bps=fee, severe=severe, level=level))
            orders.append(logs)
            residues.append(vintages)
        for base, alt in PAIRS:
            change = study.base.compare(accounts[base], accounts[alt], capital)
            changes.append(dict(sample=label, reference=base, rule=alt, capital=capital,
                                cost_bps=fee, severe=severe, level=level, **change))
    return dict(accounts=pd.DataFrame(summary), daily=pd.concat(daily, ignore_index=True),
                orders=pd.concat(orders, ignore_index=True), pending=pd.concat(residues, ignore_index=True),
                comparisons=pd.DataFrame(changes))


def finish(parts, output):
    tables = {key: pd.concat([part[key] for part in parts], ignore_index=True) for key in parts[0]}
    accounts = tables["accounts"]
    expected = [(label, cap, fee, tight, level, arm) for sample in ("archive", "regular", "jitter")
                for label, _, _, cap, fee, tight in jobs(sample) for level in LEVELS for arm in ARMS]
    columns = ["sample", "capital", "cost_bps", "severe", "level", "rule"]
    if (sorted(accounts[columns].itertuples(index=False, name=None)) != sorted(expected)
            or tables["daily"].duplicated(columns+["date"]).any()
            or len(tables["comparisons"])*len(ARMS) != len(expected)*len(PAIRS)):
        raise ValueError("Incomplete or duplicated study")
    for level, cap in LEVELS.items():
        x = accounts[accounts.level == level]
        if (cap is None and x.clipped.any()) or (cap is not None and (x.peak_filled > cap+1e-8).any()):
            raise ArithmeticError("Unexpected fill or breached volume budget")
    study.base.save(tables, output)
    return tables


def run(data, cache, output, fetch, *, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply a source directory with --fetch or --pack")
    tape = volume.read(data) if cache is None else volume.load(cache, fetch, record=pack)
    plans = study.base.cash_plans(data)
    series, reports, growth = funds.read(data), study.disclosures.read(data), earnings.read(data)
    history, filtered, parts = [], [], []
    for sample in ("crisis", "archive", "regular", "jitter"):
        entries = ri.load(data, sample)
        panel, group = ri.panel(entries, sample)
        profiles = [e[1:] for e in entries]
        del entries
        panel = unified.global_scores(panel)
        if sample != "jitter":
            history.append(net.historical(panel))
            filtered.append(study.bd.calibration(panel))
        if sample == "crisis":
            del panel
            continue
        inputs = ri.read(data, sample, panel, reports)
        book = study.prepare(panel, group, inputs, profiles, history, filtered, rule="earnings", reports=growth)
        for job in jobs(sample):
            parts.append(compare(book, tape, series, plans if sample == "regular" else None, job))
            print(*job, flush=True)
        del book, panel, inputs, profiles
    result = finish(parts, output)
    if pack:
        volume.pack(tape, data/volume.FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_execution")
    parser.add_argument("--fetch", action="store_true")
    opt = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opt.data, opt.cache, opt.output, opt.fetch, pack=opt.pack)
