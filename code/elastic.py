"""在总库存限额生效后按当前资产增加候补名额。python code/elastic.py 复核三组账户，
python run.py --elastic 另作完整的收益、错日、费率、股票分组和黄金压力比较。

Guarded 用初始本金决定名额。exit_budget 沿用名单，若所有成员可接受的金额
都不足以承接原股票计划，就留下现金。elastic 只在这种情况下考虑候补股票。
按当前可交易资产重算统一账户名额，每百万元一个，仍为 100 至 300 个。
新名额只能用原来的预测、交易费和市场只数限制排序。原名单不删、不重新评分。
只数上限用于可选目标名单，停牌、跌停、交易未完成等遗留库存另计。

每个候补名额最多承担原名单一个名额平均的波动风险、原 2% 上限、一天退出量
和五天压力退出量四者的最小值。按扣除换股成本后的排名依次承接剩余金额。
若已持有但不能出售的份额已达到上限，不得新增。原来不能卖出的持仓不重复记账。
先沿用原名单在同一账户的股票风险参照，再对全部可交易部分执行原联合预算和
成交保护。回收金额不能扩大原先的股票预算、基金预算或风险参照。

规则源于对已看过的容量与收益归因的分析。比较均为事后探索，无独立留出。
不改变历史持仓，不用未来行情决定成交，事后持仓与假设清仓另见 clearance.py。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import exit_budget as inventory
import funds
import net_portfolio as net
import risk_watch as watch
import unified


RULES = ("guarded", "exit_budget", "elastic")


def distribute(gap, count, risk, volatility, locked, day, week):
    """候补已按净预测降序排列。给定排名，返回字典序最大的可分配金额增量。"""
    if (volatility.ndim != 1 or not volatility.shape == locked.shape == day.shape == week.shape
            or not np.isfinite([gap, risk]).all() or not 0. <= gap <= 1.+1.e-10 or risk <= 0.
            or not isinstance(count, (int, np.integer)) or count < 0
            or not np.isfinite([volatility, locked, day, week]).all()
            or (volatility <= 0.).any() or (locked < 0.).any() or (day < 0.).any() or (week < 0.).any()):
        raise ValueError("Invalid reserve roster or capacity")
    ceiling = np.minimum(np.minimum(.02, risk/volatility), np.minimum(day, week))
    room = np.maximum(ceiling-locked, 0.)
    room[count:] = 0.
    take = np.minimum(room, np.maximum(gap-(np.cumsum(room)-room), 0.))
    if take.sum() > gap+1.e-10 or (take > np.maximum(ceiling-locked, 0.)+1.e-12).any():
        raise ArithmeticError("Excess assignment")
    return take


class Equity(inventory.Equity):
    def __init__(self, forecasts, table, capital, fee, inputs, codes, dates, severe, groups, *, expand=True):
        super().__init__(forecasts, table, capital, fee, inputs, codes, dates, severe, "exit_budget")
        if groups.shape != (len(codes)-2,):
            raise ValueError("Inconsistent venue membership")
        self.groups = groups
        self.expand = expand

    def slots(self, nav):
        return max(self.n, unified.count(nav*self.capital)) if self.expand else self.n

    def __call__(self, s, history, units, cash, target, limits, upper):
        plan = super().__call__(s, history, units, cash, target, limits, upper)
        audit = self.diagnostics[-1]
        gap = max(0., audit["before"]-audit["after"])
        nav = cash+history[-1]@units
        slots = self.slots(nav)
        audit.update(nav=nav, initial_slots=self.n, slots=slots, missing=gap, routed=0.,
                     extra_names=0, largest=0., final_budget=audit["after"])
        if gap <= 1.e-10 or slots == self.n:
            return plan
        scores = self.forecasts[s.index].scores["net"][:-2]
        original = np.flatnonzero(target[:-2] > 0.)
        selected = net.select(scores, s.eligible[:-2], units[:-2] > 0., slots, self.groups, self.fee)
        if (not np.isin(original, selected).all() or len(selected) > slots
                or (np.bincount(self.groups[selected]) > slots//2).any()):
            raise ArithmeticError("Original selection dropped or enlarged venue quota exceeded")
        extra = selected[target[selected] == 0.]
        if not len(extra):
            return plan
        frozen = np.maximum(units*history[-1]-limits/upper, 0.)/nav
        week = self.weekly(s, history, extra)/(nav*self.capital)
        day = limits[extra]/upper[extra]/nav
        risk = target[original]@s.volatility[original]/len(original)
        take = distribute(gap, slots-self.n, risk, s.volatility[extra], frozen[extra], day, week)
        kept = take > 1.e-12
        names = extra[kept]
        plan[names] = frozen[names]+take[kept]
        budget = np.maximum(plan, frozen).sum()
        if (budget > audit["before"]+1.e-9 or abs(budget-audit["after"]-take[kept].sum()) > 1.e-9
                or self.reference[extra].any() or (plan[extra] > .02+1.e-10).any()
                or not s.eligible[names].all() or plan[-2:].any()):
            raise ArithmeticError("Unauthorised equity or risk increase")
        audit.update(routed=take[kept].sum(), extra_names=len(names), largest=plan[extra].max(initial=0.),
                     final_budget=budget)
        return plan


def account(pool, table, group, state, job, inputs, rates, method, *, auction=None, tracker=None):
    if method not in RULES:
        raise ValueError("Unknown inventory method")
    special = None
    if method == "elastic":
        _, _, _, capital, fee, severe = job
        b, _, _, fs, _ = pool[0]
        special = Equity(fs, table, capital, fee, inputs, b.codes, b.dates, severe, group)
    return inventory.account(pool, table, inputs, group, state, job, rates,
                             "guarded" if method == "guarded" else "exit_budget",
                             auction=auction, tracker=tracker, equity=special)


def compare(book, series, plans, job):
    panel, table, group, inputs, profiles = book
    sample, start, _, capital, fee, severe = job
    state = inventory.study.consensus(panel, profiles, start)
    pool = funds.append(panel, series)
    b = pool[0][0]
    rows, paths, pairs, effects = [], [], [], []
    book = {}
    for method in RULES:
        tag = dict(sample=sample, capital=capital, cost_bps=fee, severe=severe, rule=method)
        d, t, ledger, obs = account(pool, table, group, state, job, inputs, plans[0] if plans else None, method)
        actions = inventory.ex_post(b, inputs, ledger, d, capital, severe)
        components = inventory.legs(b, ledger, d)
        if method == "elastic":
            audit = pd.DataFrame(ledger.equity.diagnostics)
            if (not audit.signal_date.equals(t.signal_date) or (audit.final_budget > audit.before+1.e-9).any()
                    or (audit.routed > audit.missing+1.e-10).any()
                    or (audit.initial_slots+audit.extra_names > audit.slots).any()
                    or (audit.largest > .02+1.e-10).any() or (audit.slots > 300).any()):
                raise ArithmeticError("Invalid reserve budget or target size")
            audit["approved"] = t.stock_target
            audit["after_guard"] = t.guard
            audit["remaining_risk_gap"] = t.risk_excess
            audit = audit.assign(**tag)
            for reference, (baseline, legs) in book.items():
                pairs.append(dict(**tag, reference=reference, **inventory.study.base.compare(baseline, d, capital)))
                effects.append(inventory.effects(legs, components).assign(reference=reference, **tag))
        else:
            book[method] = d, components
        rows.append(dict(**tag, **inventory.study.ledger.describe(d, capital),
                         small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
                         two_fraction=obs.two_value.sum()/max(d.stock.sum(), 1.e-12),
                         breaches=int(t.drift_above_one_bp.sum()), alerts=int((obs.alert & obs.age.ge(2)).sum()),
                         left1=obs.left1.mean(), left5=obs.left5.mean(), realized5=actions.remaining.mean(),
                         peak_realized5=actions.remaining.max()))
        paths.append(d.join(obs[["age", "left1", "left5", "live_excess"]]).reset_index().assign(**tag))
    return dict(accounts=pd.DataFrame(rows), daily=pd.concat(paths), scheduled=audit,
                comparisons=pd.DataFrame(pairs), effects=pd.concat(effects))


def finish(parts, output):
    tables = {key: pd.concat([p[key] for p in parts], ignore_index=True) for key in parts[0]}
    cases = [(j[0], *j[3:]) for sample in ("crisis", "archive", "regular", "jitter") for j in watch.cases(sample)]
    keys = ["sample", "capital", "cost_bps", "severe", "rule"]
    for name, d in tables.items():
        extra = dict(scheduled=["signal_date"], daily=["date"], accounts=[], comparisons=["reference"],
                     effects=["reference", "measure"])[name]
        rules = RULES if name in ("accounts", "daily") else ("elastic",)
        expected = sorted((*j, arm) for j in cases for arm in rules)
        if d.duplicated(keys+extra).any() or sorted(d[keys].drop_duplicates().itertuples(index=False, name=None)) != expected:
            raise ArithmeticError("Incomplete funding study")
    if len(tables["comparisons"]) != 2*len(cases) or len(tables["effects"]) != 6*len(cases):
        raise ArithmeticError("Incomplete paired study")
    inventory.study.base.save(tables, output)
    print(tables["accounts"].to_string(index=False))
    return tables


def run(data, output):
    parts = []
    for book, series, plans, job, _ in watch.books(data):
        parts.append(compare(book, series, plans, job))
        print(*job, flush=True)
    return finish(parts, output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_roster")
    args = parser.parse_args()
    run(args.data, args.output)
