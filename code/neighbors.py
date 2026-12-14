"""以近邻股票的相对涨跌与稳定性改进选股。在仓库根目录运行 python run.py --neighbors。

以信号日合格股票过去 252 个交易日收盘价的日对数收益构图，逐日减去截面中位数。
只用前 231 日估计正相关邻股和权重。每股扣除相邻股票加权收益后，按最近 5 日累积
相对弱势与 63 日相对低波动的截面标准秩平均打分。前者用前 231 日的相对波动标准化。
在原评分上加新分数的四分之一。新分数影响容量测算、留仓名单及逆波动率权重。
新旧组合保持相同的成交规则。交易日受阻的旧仓和现金连续结转。

主检验 neighbors 以 3a33516 的 ordered_trigger 为基础，月末和月中同样处理。
comparisons 对照旧月度策略 monthly、前轮候选 ordered_trigger、关闭月中调仓的 neighbors_monthly。
拆解表 ablations 另测月度版对旧月度策略，以及保留原仓位控制和留仓缓冲、只改变选股评分
的 neighbors_retention。后者是看过主要比较后增加的归因，不能当未见数据或升版依据。
每笔成交收取万分之五，净收益已扣交易成本，产品费用另列。换手按月合并两次调仓。
回撤差为正、尾部损失差为负代表改善。相邻三年起点重叠。区间与逐年剔除见 intramonth.py。

2018–2025 月末筛过 14 种方向和 8 种混合。月中和其他主要历史样本也在旧研究中使用过。
早期创业板补取 60 个月中截面，与已用日收益重合。海外只验证两个新增价格特征的选股能力，
不含国内的估值、仓位、容量和留仓限制。按上一个收盘信号选前 1/5 等权，首个交易日收盘进出。
all 为全部合格股票等权，individual 在去掉市场中位数后不再扣除邻股收益。ic 为当月秩相关，
全体等权记零。最差 5% 月收益与国内的日度风险分开。1970 年代新增样本仅 25 个合格月份，
存在明显幸存者偏差。各个境外篮子一律预扣双边成本，费率不影响相对排名，不能检验换手。
三年窗口的 joint_wins 按收益提高、回撤和最差 5% 日均损失均不恶化计数，夏普另列。
较早样本和连续账户以不降低收益、夏普及风险表现为最低条件。开发期和压力账户另要求
收益、夏普严格提高。所有对照均需过关，单一指标或历史期间的优势不足以证明未来效果。
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import breadth
import gem_mid
import intramonth as im
import links
import pressure_study as ps

TRIAL = "neighbors"
REFERENCES = ("monthly", "ordered_trigger", "neighbors_monthly")
RULES = (*REFERENCES, TRIAL, "neighbors_retention")


def archived(data):
    panel, q = breadth.setup(data, "chinext", "archive")
    b, ss, px, x = gem_mid.inputs(data)
    fs, rows = ps.signals(b, ss, x)
    added = breadth.augment(b, ss, rows).set_index("signal_date", verify_integrity=True)
    pair = im.combine(panel[0], (b, ss, fs, px), gem_mid.FIRST, gem_mid.LAST)
    return [pair], pd.concat([q, added], verify_integrity=True).sort_index()


def enrich(panels, stats, *, all_signals=False):
    """仅改入选打分，重新计算可买比例、留仓、选股及实际仓位。不改动参照账户。"""
    result, rows = [], []
    for b, main, mid, fs, px in panels:
        # 仓位规则会改变触发日期，须提前给所有候选观察点打分。
        chosen = [*main, *mid] if all_signals else im.routine(main, mid, stats.ordered.to_dict())
        scores = {}
        for s in chosen:
            i = s.index
            if s.date != b.dates[i] or i < 252 or s.date > ps.CUTOFF:
                raise ValueError("Incorrect peer signal horizon")
            ids = np.flatnonzero(s.eligible)
            x, y = links.features(b.marks[i-252:i+1, ids])
            add = np.zeros(len(s.eligible))
            add[ids] = (x+y)/8
            updated = dict(fs[i].scores)
            for model in ("tilt", "pressure"):
                updated[model] = updated[model]+add
            scores[i] = replace(fs[i], scores=updated)
            rows.append(dict(signal_date=s.date, eligible=len(ids), agreement=(x*y > 0).mean(),
                             score_std=add[ids].std(), short_std=x.std(), stability_std=y.std()))
        result.append((b, main, mid, scores, px))
    return result, pd.DataFrame(rows)


def samples(market):
    yield from ((s, a, b, fee) for (s, a, b), fee in product(ps.periods(market, "regular"), COSTS))
    yield "tight", *ps.p.PERIODS["course"], BPS
    if market == "chinext":
        for fee in COSTS:
            yield "archive", gem_mid.FIRST, gem_mid.LAST, fee


def pool(args):
    data, market = args
    panels, q = im.setup(data, market)
    new, diag = enrich(panels, q)
    accounts, changes, ledgers, orders, signals, effects = [], [], [], [], [diag], []
    print(market, "signals", len(diag), flush=True)
    hist = None
    for sample, start, end, fee in samples(market):
        if sample == "archive" and hist is None:
            hist, past = archived(data)
            extra, row = enrich(hist, past)
            signals.append(row)
        a, b, stats = (hist, extra, past) if sample == "archive" else (panels, new, q)
        key = dict(market=market, sample=sample, start_year=int(start[:4]), cost_bps=fee)
        outcomes = {}
        for arm in RULES:
            source = b if arm.startswith("neighbors") else a
            old = {TRIAL: "ordered_trigger", "neighbors_monthly": "ordered_monthly",
                   "neighbors_retention": "monthly"}.get(arm, arm)
            row, d, t = im.replay(source, stats, old, fee, start, end, severe=sample == "tight")
            accounts.append(dict(**key, rule=arm, **row))
            outcomes[arm] = row, d.set_index("date").return_net
            if sample not in ("launch", "history"):
                orders.append(t.assign(**key, rule=arm))
                cols = ["date", "nav", "return_net", "cash", "cash_before", "trading_cost", "bought", "sold"]
                ledgers.append(d[cols].assign(**key, rule=arm))
            if arm == "ordered_trigger":
                schedule = t.signal_date.to_numpy()
            if arm == TRIAL and not np.array_equal(schedule, t.signal_date):
                raise ValueError("Stock selection changed the trade dates")
        changes.extend(ps.compare_one(outcomes, key, TRIAL, REFERENCES))
        for rule in ("neighbors_monthly", "neighbors_retention"):
            effects.extend(ps.compare_one(outcomes, key, rule, ("monthly",)))
    return dict(ablations=pd.DataFrame(effects), accounts=pd.DataFrame(accounts), comparisons=pd.DataFrame(changes),
                orders=pd.concat(orders, ignore_index=True), daily=pd.concat(ledgers, ignore_index=True),
                signals=pd.concat(signals, ignore_index=True).sort_values("signal_date").assign(market=market))


def decide(tables):
    """每一项分别检查。较好的市场不能抵消其他市场的风险增加。"""
    accounts, changes = tables["accounts"], tables["comparisons"]
    launches, probes = tables["launches"], tables["probes"]
    expected = {(m, s, int(first[:4]), fee) for m in ps.p.MARKETS for s, first, _, fee in samples(m)}
    keys = ["market", "sample", "start_year", "cost_bps"]
    for df, name, choices in ((accounts, "rule", RULES), (changes, "reference", REFERENCES)):
        values = set(df[keys+[name]].itertuples(index=False, name=None))
        if (len(values) != len(df) or values != {(*key, label) for key in expected for label in choices}
                or df.end.max() > ps.CUTOFF):
            raise ValueError("Missing, duplicate or misdated domestic run")
    if not changes.strategy.eq(TRIAL).all() or not launches.strategy.eq(TRIAL).all():
        raise ValueError("Unexpected main candidate")
    effects = tables["ablations"]
    labels = ("neighbors_monthly", "neighbors_retention")
    found = set(effects[keys+["strategy"]].itertuples(index=False, name=None))
    if (not effects.reference.eq("monthly").all() or len(effects) != len(found)
            or found != {(*key, label) for key in expected for label in labels}):
        raise ValueError("Incomplete selection diagnostics")
    tests = {}
    for reference in REFERENCES:
        x = changes[changes.reference.eq(reference)]
        risk = (x.drawdown_change >= 0) & (x.tail_change <= 0)
        gains = risk & (x.net_change > 0) & (x.sharpe_change > 0)
        preserved = risk & (x.net_change >= 0) & (x.sharpe_change >= 0)
        for name in ("course", "earlier", "past", "archive", "history", "tight"):
            wins = gains if name in ("course", "tight") else preserved
            tests[f"{reference}_{name}"] = bool(wins[x["sample"].eq(name)].all())
        cohorts = launches[launches.phase.eq("all") & launches.reference.eq(reference)]
        if len(cohorts) != len(COSTS) or set(cohorts.cost_bps) != set(COSTS) or not cohorts.windows.eq(43).all():
            raise ValueError("Missing three-year cohorts")
        tests[reference+"_cohorts"] = bool((cohorts.joint_wins.ge(22) & cohorts.matched_median.gt(0)).all())
    from peer_panels import MARKETS, SIZES
    expected = set(product(MARKETS, COSTS, ("all", "individual", TRIAL)))
    got = set(probes[["market", "cost_bps", "rule"]].itertuples(index=False, name=None))
    if (expected != got or len(got) != len(probes)
            or not probes.months.eq(probes.market.map(dict(zip(MARKETS, SIZES, strict=True)))).all()):
        raise ValueError("Incomplete external stock checks")
    items = probes.set_index(["market", "cost_bps", "rule"])
    passing = []
    for m in MARKETS:
        holds = []
        for fee in COSTS:
            a = items.loc[m, fee, TRIAL]
            for ref in ("all", "individual"):
                b = items.loc[m, fee, ref]
                holds.append(a.avg_net > b.avg_net and a.avg_zero >= b.avg_zero and a["tail"] <= b["tail"])
        if all(holds):
            passing.append(m)
    tests["new_us_months"] = "us_pre1980" in passing
    tests["other_samples"] = len(set(passing)-{"us_pre1980"}) >= 3
    return dict(criteria=tests, external_passed=passing, accepted=all(tests.values()))


def study(data, output):
    from concurrent.futures import ProcessPoolExecutor
    from breadth_study import save
    from market_data import describe
    import peer_panels

    with ProcessPoolExecutor(max_workers=3) as executor:
        groups = list(executor.map(pool, [(data, m) for m in ps.p.MARKETS]))
    tables = {key: pd.concat([group[key] for group in groups], ignore_index=True) for key in groups[0]}
    tables["launches"] = ps.launches(tables["comparisons"])
    tables["ablation_launches"] = ps.launches(tables["ablations"])
    tables["intervals"], tables["omissions"] = im.diagnostics(tables["daily"], trial=TRIAL, references=REFERENCES)
    tables["baskets"] = pd.DataFrame(peer_panels.baskets(peer_panels.read(data/"peer_panels.npz")))
    tables["probes"] = peer_panels.checks(tables["baskets"])
    decision = decide(tables)
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "chinext_early", "gem_mid", "peer_panels")
    ps.r.write_json(output/"validation.json", dict(checks=decision, candidate=TRIAL,
                     reference_revision="3a33516956dfbd8da02b93981c40c6089e588718", cutoff=str(ps.CUTOFF.date()),
                     inputs=[describe(data/(f+".npz")) for f in files], rows={k: len(t) for k, t in tables.items()}))
    x = tables["accounts"]
    cols = ["market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover"]
    print(x.loc[x["sample"].eq("course") & x.cost_bps.eq(BPS), cols].round(5).to_string(index=False))
    print("Research gates", decision, output)
