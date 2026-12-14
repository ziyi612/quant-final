"""用新旧持仓成本调整股票仓位，在项目根目录运行 python run.py --ownership。

持仓分布由过去 253 日换手与复权收盘估计。近期五日买入份额多数亏损，且现存旧份额
的盈利占比低于用 21 个交易日前的价格估计的占比时，先收缩原股票目标。新买入份额
盈利但旧份额尚未解套时，允许回补，幅度最多为此前 6 个观察点减仓幅度之和。
按同一批股票与成本分别比较新旧价格。每股先按持有期内权重归一，再对股票等权。
该约束在各期重新计算，观察点为月末与月中，错日样本每月只有一次。新开账户没有历史减仓。
股票目标仍为 25% 到 100%，再经原有资产规模、容量与委托规则处理，实际持有仓位可能偏离。
只基于信号收盘前已知记录，不利用后续涨跌调整估算。详见 ownership.py。

对照为原近邻组合。defensive 只减仓、recovery 只回补、unbounded 同时使用两种信号
但取消 6 次回补幅度限制。开发时检验过价格、季报、持有成本、13 种仓位调整和 14 种组合，
2018–2025 三个市场及成交压力都用于研究。早期历史、错日也用于过往其他模型。
报告三年重叠起点、逐年剔除和连续月块抽样。joint_wins 沿用三指标口径，
four_wins 同时要求收益及夏普提高，回撤和最差 5% 日均损失不恶化。不能解读为独立试验。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import COSTS

import inventory
import intramonth
import neighbors
import ownership
import pressure_study as ps
from breadth_study import save
from market_data import describe

TRIAL = "ownership"
REF = "neighbors"
EXTRA = ("defensive", "recovery", "unbounded")
KEYS = ["market", "sample", "start_year", "cost_bps"]


def cases(group):
    market = group.split("_")[0] if group != "archive" else "chinext"
    if group.endswith("_tenth"):
        from tenth import FIRST, LAST
        for fee in COSTS:
            yield market, "tenth", FIRST, LAST, fee
    else:
        for sample, start, end, fee in neighbors.samples(market):
            if (group == "archive") == (sample == "archive"):
                yield market, sample, start, end, fee
        if group != "archive":
            for fee in COSTS:
                yield market, "until_2024", "2018-01-01", "2024-12-31", fee


def rules(sample):
    return (REF, TRIAL) + (EXTRA if sample in ("course", "tight", "earlier", "past", "archive", "tenth") else ())


def simulate(group, panels, q, raw):
    dated = {b.dates[s.execute_index]: s.date for b, main, *_ in panels for s in main}
    shifted = group.endswith("_tenth")
    rows, contrasts, orders, ledger = [], [], [], []
    for market, sample, start, end, fee in cases(group):
        key = dict(market=market, sample=sample, start_year=int(start[:4]), cost_bps=fee)
        first = dated[min(date for date in dated if date >= pd.Timestamp(start))]
        signals = ownership.budgets(q, raw, first)
        results = {}
        for rule in rules(sample):
            state = q.copy()
            state.loc[signals.index, "ordered"] = signals[rule]
            a, d, t = inventory.account(panels, state, REF, fee, start, end, shifted=shifted, severe=sample=="tight")
            rows.append(dict(rule=rule, **key, **a))
            results[rule] = a, d.set_index("date").return_net
            if sample not in ("history", "launch"):
                columns = ["date", "prior", "nav", "return_net", "cash_before", "cash", "trading_cost",
                           "sold", "bought", "reserved", "close_before_trades", "intraday"]
                ledger.append(d[columns].assign(rule=rule, **key))
                if rule == TRIAL:
                    t = t.join(signals.add_prefix("budget_"), on="signal_date", validate="one_to_one")
                    orders.append(t.assign(rule=rule, **key))
        for name in rules(sample)[1:]:
            contrasts.extend(ps.compare_one(results, key, name, (REF,)))
    source = raw.join(q[["ordered"]]).reset_index().assign(group=group)
    return dict(accounts=pd.DataFrame(rows), comparisons=pd.DataFrame(contrasts),
                orders=pd.concat(orders, ignore_index=True), daily=pd.concat(ledger, ignore_index=True),
                profiles=source)


def run(job):
    data, group = job
    if group.endswith("_tenth"):
        _, panels, q, *_ = next(inventory.outside(data, group.split("_")[0]))
    else:
        base, q = ownership.sources(data, group)
        panels = neighbors.enrich(base, q, all_signals=True)[0]
    result = simulate(group, panels, q, ownership.read(data, group, q))
    print("Completed", group, flush=True)
    return result


def decide(tables):
    a, c = tables["accounts"], tables["comparisons"]
    expected = [(m, s, int(start[:4]), fee, rule) for g in ownership.GROUPS
                for m, s, start, _, fee in cases(g) for rule in rules(s)]
    for df, field, required in ((a, "rule", expected), (c, "strategy", [k for k in expected if k[-1] != REF])):
        if (len(df) != len(required) or set(df[KEYS+[field]].itertuples(index=False, name=None)) != set(required)
                or not df.start.dt.year.eq(df.start_year).all() or not df.end.le(ps.CUTOFF).all()):
            raise ValueError("Missing or unexpected accounts")
    if not c.reference.eq(REF).all() or (a.max_participation > np.where(a["sample"].eq("tight"), .025, .05)+1e-9).any():
        raise ValueError("Invalid comparison or participation")
    t = tables["orders"]
    if ((t.budget_restored > t.budget_limit+1e-10).any() or not t.budget_ownership.between(.25, 1.).all()
            or not (t.signal_date < t.date).all() or not (t.date < t.completion).all()):
        raise ValueError("Invalid timing or restoration budget")
    eps = 1e-10
    c["joint"] = (c.net_change.gt(eps) & c.sharpe_change.gt(eps) & c.drawdown_change.ge(-eps)
                  & c.tail_change.le(eps))
    trial = c[c.strategy.eq(TRIAL)]
    launches = ps.launches(trial)
    def count(row):
        x = trial[trial["sample"].eq("launch") & trial.cost_bps.eq(row.cost_bps)]
        if row.phase == "since_2018":
            x = x[x.start_year >= 2018]
        elif row.phase != "all":
            x = x[x.start_year % 3 == int(row.phase)]
        return int(x.joint.sum())
    launches["four_wins"] = launches.apply(count, axis=1)
    tables["launches"] = launches
    total = launches[launches.phase.eq("all")]
    checks = {name: bool(x.joint.all()) for name, x in trial.groupby("sample") if name != "launch"}
    checks["windows"] = bool(len(total) == len(COSTS) and set(total.cost_bps) == set(COSTS) and total.four_wins.ge(22).all() and total.matched_median.gt(0).all())
    return dict(accepted=all(checks.values()), criteria=checks)


def study(data, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(run, [(data, g) for g in ownership.GROUPS]))
    tables = {k: pd.concat([r[k] for r in runs], ignore_index=True) for k in runs[0]}
    checks = decide(tables)
    tables["intervals"], tables["omissions"] = intramonth.diagnostics(tables["daily"], trial=TRIAL, references=(REF,))
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "chinext_early", "gem_mid", "tenth", "ownership")
    ps.r.write_json(output/"validation.json", dict(
        checks=checks, candidate=TRIAL, reference=REF, cutoff=str(ps.CUTOFF.date()),
        inputs=[describe(data/(f+".npz")) for f in files], rows={k: len(v) for k, v in tables.items()},
        development="2018-2025 all three markets, ordinary and stress tests at 5 bps per fill. Repeated use of historical returns.",
        limitations="Ownership is inferred, not observed. Overlapping windows share returns. "
                    "Historical volumes and adjusted prices may be revised. No live fill guarantees."))
    c = tables["comparisons"]
    print(c.loc[c.strategy.eq(TRIAL)].groupby("sample").joint.agg(["sum", "size"]))
    print("Research gates passed", checks["accepted"], output)
