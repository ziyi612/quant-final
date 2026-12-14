"""比较股票优先买入、波动限价和基金退出额度。运行 python run.py --priority。

研究期只到 2025 年末。2018 至 2025 年的三个市场用过多次。开发时比较过 4 档报价宽度、
两个委托阶段、优先顺序和两种配置。规则冻结后再配对替代基金，股票和宏观周期仍然相同。
替代基金的上市期与债券期限不同。韩国行情只检验股票限价，沿用旧数据的样本偏差和交易假设。

priority 基于 static，对挂单报价取原上限与最近收盘上浮半个 63 日波动率的较低者，
成交按日线近似，两次买入均先预留股票资金。每只基金目标不超过按当时成交能力估计的
单次可卖额度。no_exit、pro_rata、wide 分别撤销退出约束、股票优先或限价调整。
stock_bid 为 neighbors 的纯股票限价版本。voted 保留原 reserve 的趋势投票。
orders 只记主方案，stock_priority_gain 是相同买单按同价平均缩量与优先预留的标记金额差，
不能当收益。实际成交和股票仓位另列。分红不复投。归因按年化对数差，含冲击的 tight 不拆。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import alternate_inputs
import fund_attribution as fa
import inventory as inv
import reserve as rv
from priority import Bids, ExitCap

TRIAL = "priority"
REFS = ("neighbors", "reserve", "static", "inventory", "monthly")
EXTRA = ("no_exit", "pro_rata", "wide", "voted")
STOCK = "stock_bid"
KEYS = ["market", "sample", "start_year", "cost_bps"]
DAYS = ["date", "nav", "prior", "return_net", "trading_nav", "cash", "cash_before",
        "stocks", "gold", "bond", "entitlement", "paid", "receivable", "uninvested_income",
        "trading_cost", "sold", "bought", "reserved", "close_before_trades", "intraday"]


def rules(sample):
    return (*REFS, TRIAL, STOCK) + (EXTRA if sample in ("course", "earlier", "tight", "recent") else ())


def scenarios(data, market, shifted):
    yield from extend(rv.scenarios(data, market, shifted), data, shifted)


def extend(cases, data, shifted):
    pair = None
    for key, start, end, base, enriched, batch, q in cases:
        yield "tenth" if shifted else "primary", key, start, end, base, enriched, batch, q
        if shifted or key["sample"] not in ("earlier", "course", "until_2024", "tight"):
            continue
        if pair is None:
            pair = rv.prepare(enriched, alternate_inputs.read(data))
        yield "alternate", key, start, end, base, enriched, pair, q
        if key["sample"] == "course":
            recent = dict(key, sample="recent", start_year=2020)
            yield "alternate", recent, "2020-01-01", end, base, enriched, pair, q


def single(rule, fee, start, end, base, enriched, batch, q, **flags):
    if rule in ("monthly", "inventory"):
        source = base if rule == "monthly" else enriched
        row, d, t = inv.account(source, q, rule, fee, start, end, **flags)
        row.update(dict.fromkeys(rv.ATTRIBUTION, 0.))
        row["mean_cash"] = (d.cash/d.nav).mean()
        return row, d.assign(trading_nav=d.nav, stocks=d.nav-d.cash, gold=0., bond=0., paid=0.,
                             entitlement=0., uninvested_income=0., receivable=0.), t
    if rule in ("neighbors", "reserve", "static"):
        name = "cash" if rule == "neighbors" else rule
        return rv.simulate(batch, q, name, fee, start, end, **flags)
    if rule not in (TRIAL, STOCK, *EXTRA):
        raise ValueError("Unexpected portfolio")
    bids = Bids(priority=rule != "pro_rata", narrow=rule != "wide")
    allocator = rv.FundOrders if rule in ("no_exit", STOCK) else ExitCap
    name = {STOCK: "cash", "voted": "reserve"}.get(rule, "static")
    row, d, t = rv.simulate(batch, q, name, fee, start, end, **flags, allocator=allocator, buy_policy=bids)
    if rule == TRIAL:
        t = bids.audit(t)
        if ((t.gold_target > t.gold_exit+1e-10).any() or (t.bond_target > t.bond_exit+1e-10).any()
                or (t[["gold_target", "bond_target"]] > .1+1e-10).any().any()):
            raise ArithmeticError("Oversized fund target")
        end_day = d.set_index("date").loc[t.completion]
        for field in ("gold", "bond", "stocks"):
            t[field+"_weight"] = (end_day[field]/end_day.nav).to_numpy()
        t["gap"] = (t.stock_target-t.stocks_weight).clip(lower=0.)
        t["excess_bond"] = (t.bond_weight-t.bond_target).clip(lower=0.)
        t["excess_gold"] = (t.gold_weight-t.gold_target).clip(lower=0.)
        for when, date in (("first", t.date), ("second", t.completion)):
            quoted = t[when+"_buy_reserve"].to_numpy()
            np.testing.assert_allclose(quoted, d.set_index("date").loc[date, "reserved"], atol=1e-11, rtol=0)
    return row, d, t


def run_cases(cases, data):
    records, contrasts, ledgers, orders, attribution = [], [], [], [], []
    series = {}
    for pool, tags, start, end, base, enriched, batch, q in cases:
        sample, fee = tags["sample"], tags["cost_bps"]
        flags = dict(severe=sample == "tight", shifted=sample == "tenth")
        results, pieces = {}, {}
        save = sample not in ("history", "launch")
        for rule in rules(sample):
            row, d, t = single(rule, fee, start, end, base, enriched, batch, q, **flags)
            results[rule] = row, d.set_index("date").return_net
            records.append(dict(pool=pool, rule=rule, **tags, **{k: row[k] for k in rv.SUMMARY+rv.ATTRIBUTION}))
            if rule == "neighbors":
                schedule = t.signal_date.to_numpy()
            elif rule != "monthly" and not np.array_equal(t.signal_date, schedule):
                raise ValueError("Buy policy changed the decision dates")
            if save:
                ledgers.append(d[DAYS].assign(pool=pool, rule=rule, **tags))
                if rule == TRIAL:
                    orders.append(t.assign(pool=pool, rule=rule, **tags))
                if sample != "tight":
                    if pool not in series:
                        series[pool] = (alternate_inputs if pool == "alternate" else rv.funds).read(data)
                    pieces[rule] = fa.decompose(d, t, series[pool], fee/10000)
        for name in (TRIAL, STOCK):
            refs = (*REFS, STOCK) if name == TRIAL else ("neighbors",)
            contrasts.extend(rv.ps.compare_one(results, dict(pool=pool, **tags), name, refs))
        if pieces:
            for ref in (*REFS, STOCK):
                g, b, s = pieces[TRIAL]-pieces[ref]
                attribution.append(dict(pool=pool, **tags, reference=ref, gold=g, bond=b, stocks=s,
                                        annual_log_gap=g+b+s))
    return dict(accounts=pd.DataFrame(records), comparisons=pd.DataFrame(contrasts),
                daily=pd.concat(ledgers, ignore_index=True), orders=pd.concat(orders, ignore_index=True),
                attribution=pd.DataFrame(attribution))


def korea(data):
    records, comparisons = [], []
    for _, panels, q, key, start, end, _, _, flags in inv.outside(data, "kr"):
        results = {}
        for name in ("neighbors", STOCK):
            policy = Bids(with_funds=False) if name == STOCK else None
            row, d, t = inv.account(panels, q, "neighbors", key["cost_bps"], start, end,
                                    **flags, buy_policy=policy)
            records.append(dict(rule=name, **key, **row))
            results[name] = row, d.set_index("date").return_net
        comparisons.extend(rv.ps.compare_one(results, key, STOCK, ("neighbors",)))
    return dict(korea_accounts=pd.DataFrame(records), korea_comparisons=pd.DataFrame(comparisons))


def group(args):
    data, m, shifted = args
    result = korea(data) if m == "kr" else run_cases(scenarios(data, m, shifted), data)
    print("Completed", m, "tenth day" if shifted else "regular", flush=True)
    return result


def expected_sets():
    for market in rv.ps.p.MARKETS:
        for name, start, _, fee in rv.samples(market):
            key = market, name, int(start[:4]), fee
            yield "primary", *key
            if name in ("earlier", "course", "until_2024", "tight"):
                yield "alternate", *key
            if name == "course":
                yield "alternate", market, "recent", 2020, fee
    for m in ("sh", "sz"):
        for fee in COSTS:
            yield "tenth", m, "tenth", 2005, fee


def check_keys(df, keys, expected):
    real = set(df[keys].itertuples(index=False, name=None))
    if len(real) != len(df) or real != expected:
        raise ValueError(f"Unexpected or missing accounts for {keys}")
    if (not df.start.dt.year.eq(df.start_year).all() or not df.start.lt(df.end).all()
            or not df.end.le(rv.ps.CUTOFF).all()):
        raise ValueError("Invalid evaluation period")


def decide(tables):
    """保留所有账户。不以某个市场的改善抵消其余风险。"""
    keys = ["pool", *KEYS]
    expected = list(expected_sets())
    a, c = tables["accounts"], tables["comparisons"]
    check_keys(a, keys+["rule"], {(*k, name) for k in expected for name in rules(k[2])})
    check_keys(c, keys+["strategy", "reference"],
               {(*k, TRIAL, ref) for k in expected for ref in (*REFS, STOCK)}
               | {(*k, STOCK, "neighbors") for k in expected})
    exposure = a.mean_stock_weight+a.mean_bond+a.mean_gold+a.mean_cash+a.mean_receivable
    if not np.allclose(exposure, 1., atol=1e-9, rtol=0):
        raise ArithmeticError("Incomplete holdings")
    k, y = tables["korea_accounts"], tables["korea_comparisons"]
    kr = {("kr", sample, year, fee) for sample in ("regular", "strict")
          for year in (2008, 2009) for fee in COSTS}
    check_keys(k, KEYS+["rule"], {(*tag, r) for tag in kr for r in (STOCK, "neighbors")})
    check_keys(y, KEYS+["strategy", "reference"], {(*tag, STOCK, "neighbors") for tag in kr})
    zero = k.pivot(index=KEYS, columns="rule", values="annual_zero")
    eps = 1e-10

    def passed(x, improve):
        gain = eps if improve else -eps
        return bool((x.net_change.gt(gain) & x.sharpe_change.gt(gain) & x.tail_change.le(eps)
                     & x.drawdown_change.ge(-eps)).all())

    tests = {"korea": passed(y, False) and bool((zero[STOCK] >= zero.neighbors-eps).all())}
    launches = rv.ps.launches(c[c.pool.eq("primary")])
    for (name, ref), block in c.groupby(["strategy", "reference"]):
        pair = name+"_vs_"+ref
        for (pool, sample), df in block.groupby(["pool", "sample"]):
            if sample == "launch":
                continue
            tests[pair+"_"+pool+"_"+sample] = passed(df, sample in ("course", "tight", "recent", "until_2024"))
        s = launches[launches.phase.eq("all") & launches.strategy.eq(name) & launches.reference.eq(ref)]
        if len(s) != len(COSTS) or set(s.cost_bps) != set(COSTS) or not s.windows.eq(43).all():
            raise ValueError("Unexpected launch years")
        tests[pair+"_windows"] = bool((s.joint_wins.ge(22) & s.matched_median.gt(0)).all())
    return dict(criteria=tests, accepted=all(tests.values()))


def report(runs, data, output):
    from breadth_study import save
    from market_data import describe

    tables = {key: pd.concat([group[key] for group in runs[:-1]], ignore_index=True) for key in runs[0]}
    tables.update(runs[-1])
    changes, daily = tables["comparisons"], tables["daily"]
    tables["launches"] = rv.ps.launches(changes[changes.pool.eq("primary")])
    tables["intervals"], tables["omissions"] = rv.im.diagnostics(
        daily[daily.pool.eq("primary")], trial=TRIAL, references=(*REFS, STOCK))
    checks = decide(tables)
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "chinext_early", "gem_mid", "tenth", "funds", "alternate", "korea")
    rv.ps.r.write_json(output/"validation.json", dict(
        checks=checks, candidate=TRIAL, reference_revision="705d0bf70aeb5eba92e830ee092f4b478d072fac", cutoff=str(rv.ps.CUTOFF.date()),
        inputs=[describe(data/(f+".npz")) for f in files], rows={k: len(v) for k, v in tables.items()},
        development="2018-2025, 5 bps per fill. Repeated research. Overlapping launch periods.",
        limits="Quotes are hypothetical. No queue, tick size, board lot, or intraday depth. "
               "Stock and fund purchases share actual available cash. Exit capacity can disappear.",
        samples="Primary and alternate pairs share equity series and gold exposure. "
                "The latter changes fund liquidity and bond maturity. Korea tests only the stock bid."))
    x = tables["accounts"]
    cols = ["pool", "market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown",
            "worst_5pct_loss", "mean_turnover"]
    select = x["sample"].eq("course") & x.cost_bps.eq(BPS) & x.rule.isin((TRIAL, STOCK, "neighbors", "static"))
    print(x.loc[select, cols].round(5).to_string(index=False))
    print("Research gates passed", checks["accepted"], output)


def study(data, output):
    jobs = [(data, m, False) for m in rv.ps.p.MARKETS]+[(data, m, True) for m in ("sh", "sz", "kr")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(group, jobs))
    report(runs, data, output)
