"""股票与两类 ETF 使用同一笔资金、相同的限额及费用，基金只使用未分配的仓位。

股票选股和交易日沿用 neighbors。先预留目标股票组合及按信号日额度无法卖出的旧仓。
剩下的空间平分给黄金和国债，每类最多占交易净值的 10%，不互相借用。每只基金
上市满 253 个有效收盘后，以上一季、半年和一年总回报是否覆盖往返费用投票。
再按股票最差 5% 交易日的同跌幅度缩减目标。分红只计入资产，不复投或资助买单。

基金交易也使用成交额约束、委托上界和股票的涨跌停近似。未能成交或涨跌后仓位可漂移。
研究使用历史数据，不检验成交队列。

python run.py --reserve 执行比较。neighbors 是上轮近邻选股留现金，inventory 为旧仓限额版，
monthly 是原月度对照。static 仅看上市时长和可用仓位，gold 和 bond 分别只留一个品种。
三年窗口相互重叠。每笔成交按万分之五收费，年化收益已扣交易费，产品费另列。三地使用相同的两只
基金，无法当成互相独立的三份基金收益。历史行情与开发期有交集，不代表实际收益。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import breadth
import funds
import intramonth as im
import inventory as inv
import neighbors as ng
import pressure_study as ps
from continuity import handoff
from settlement import replay

TRIAL = "reserve"
CONTROLS = ("neighbors", "inventory", "monthly")
BREAKDOWN = ("gold", "bond", "static")


def reserve(held, target, movable, strength):
    if (held.shape != target.shape or movable.shape != target.shape or held.ndim != 1
            or any(not np.isfinite(v).all() or (v < 0).any() for v in (held, target, movable, strength))
            or max(held.sum(), target.sum()) > 1+1e-9 or strength.shape != (2,) or (strength > 1).any()):
        raise ValueError("Invalid stock exposure or fund weight")
    reserved = np.maximum(target, held-movable).sum()
    return min(.1, max(0., (1-reserved)/2))*strength


class FundOrders:
    def __init__(self, strength, rule):
        if rule not in (TRIAL, *BREAKDOWN, "cash"):
            raise ValueError("Unknown allocation")
        self.strength, self.rule = strength, rule
        self.audit = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        if len(history) != signal.index+1 or target[-2:].any():
            raise ValueError("Fund entered equity ranking or wrong cutoff")
        value = history[-1]*units
        nav = value.sum()+cash
        vote, active = self.strength[signal.index]
        coef = {"cash": np.zeros(2), "static": active, "gold": vote*[1, 0],
                "bond": vote*[0, 1], TRIAL: vote}[self.rule]
        held = value[:-2]/nav
        desired = target[:-2]
        allocation = reserve(held, desired, (limits/upper)[:-2]/nav, coef)
        self.audit.append(dict(signal_date=signal.date, stock_target=desired.sum(), stock_held=held.sum(),
                               gold_target=allocation[0], bond_target=allocation[1],
                               gold_vote=coef[0], bond_vote=coef[1]))
        return np.r_[desired, allocation]

    @staticmethod
    def after_close(units, mark, cash, order, fee):
        return order


def prepare(panels, series):
    prepared = []
    for p in panels:
        panel, f = funds.append(p, series)
        b, main, mid, fs, px = p
        strength = {fee: {} for fee in COSTS}
        for s in [*main, *mid]:
            i = s.index
            if i not in fs:
                continue
            history = b.marks[i-252:i+1, s.eligible]
            if not np.isfinite(history).all() or (history <= 0).any() or s.date != f.dates[i]:
                raise ValueError("Invalid stock returns")
            stock = (history[1:]/history[:-1]).mean(1)-1
            active = f.traded[i-252:i+1].all(0)
            for fee in COSTS:
                scale = funds.tail_multiplier(stock, f.returns[i-251:i+1], fee/10000)
                strength[fee][i] = scale*active, active.astype(float)
        prepared.append((panel, f, strength))
    return prepared


class Book:
    def __init__(self):
        self.units = []

    def append(self, units):
        self.units.append(units[-2:].copy())


def add_income(d, t):
    """红利应收和已收都留在账户内，均与交易现金分开。"""
    inc = d.entitlement.to_numpy()
    wait = d.wait.to_numpy()
    pay = np.arange(len(d))+wait
    settled = np.zeros(len(d))
    included = pay < len(d)
    np.add.at(settled, pay[included], inc[included])
    balance = inc.cumsum()
    d["paid"] = settled
    d["uninvested_income"] = settled.cumsum()
    d["receivable"] = balance-d.uninvested_income
    d["trading_nav"] = d.nav
    d["nav"] += balance
    d["prior"] = np.r_[1., d.nav.to_numpy()[:-1]]
    d["return_net"] = d.nav/d.prior-1
    first = pd.DatetimeIndex(d.date).get_indexer(t.date)
    t["turnover"] = (t.first_buys+t.first_sales+t.second_buys)/(2*d.prior.to_numpy()[first])
    if ((d.receivable < -1e-10).any() or (d.cash < -1e-10).any()
            or not np.allclose(d.nav, d.close_before_trades+d.intraday-d.trading_cost+balance, atol=1e-10, rtol=0)):
        raise ArithmeticError("Unbalanced cash or income ledger")


def simulate(prepared, q, rule, fee, start, end, *, severe=False, shifted=False,
             allocator=FundOrders, buy_policy=None, usd=False):
    capital = (3 if severe else 1)*(10_000_000 if usd else 100_000_000)
    part = .025 if severe else .05
    spec, _, by = breadth.settings("ordered", fee, q)
    spec.update(initial_capital=capital, impact_coefficient=1. if severe else 0.)
    previous, state, days, reports = None, None, [], []
    for (b, regular, mid, fs, px), f, strength in prepared:
        ids = [j for j, s in enumerate(regular) if pd.Timestamp(start) <= b.dates[s.index+1] <= pd.Timestamp(end)]
        if not ids:
            continue
        main = [regular[j] for j in ids]
        ss = main if shifted else im.routine(main, [mid[j] for j in ids], by)
        if previous is not None:
            state = handoff(previous, b, ss[0].index, state[0])[0], state[1]
        cfg = dict(ps.r.DEFAULT_CONFIG, initial_capital_rmb=capital, capacity_participation=part,
                   backtest_start=str(b.dates[ss[0].index+1].date()), backtest_end=min(end, str(b.dates[-1].date())))
        if usd:
            cfg["approximate_price_limit_filter"] = False
        spec["confirmed_exposure"] = {s.index: by[s.date] for s in ss}
        policy, track = allocator(strength[fee], rule), Book()
        d, t, state = replay(b, ss, fs, spec, cfg, px, "next_close" if severe else "next_open",
                             state, opening_positions=track, target_rule=policy, buy_policy=buy_policy)
        ix = f.dates.get_indexer(d.date)
        opening = np.asarray(track.units)
        close = np.vstack([opening[1:], state[0][-2:]])
        if (ix < 0).any() or (close < -1e-12).any() or not np.all(np.diff(ix) == 1):
            raise ValueError("Invalid fund ledger")
        d[["gold", "bond"]] = close*f.price[ix]
        d["entitlement"] = (opening*f.income[ix]).sum(1)
        d["wait"] = f.wait[ix, 1]
        d["stock_count"] = d.holdings-(close > 0).sum(1)
        d["stocks"] = d.nav-d.cash-d.gold-d.bond
        audit = pd.DataFrame(policy.audit)
        if not t.signal_date.equals(audit.signal_date):
            raise ValueError("Missing signal")
        t = pd.concat([t, audit.drop(columns="signal_date")], axis=1)
        t["mid"] = ~t.signal_date.isin([s.date for s in main])
        previous = b
        days.append(d)
        reports.append(t)
    d, t = (pd.concat(rows, ignore_index=True) for rows in (days, reports))
    dates = pd.DatetimeIndex(d.date)
    ix = dates.get_indexer(t.date)
    months = pd.period_range(start, end, freq="M")
    regular_dates = pd.DatetimeIndex(t.date[~t.mid])
    if (dates.has_duplicates or not dates.is_monotonic_increasing or dates[-1] > ps.CUTOFF
            or not regular_dates.to_period("M").equals(months) or ix[0] != 0 or (np.diff(ix) < 2).any()
            or not np.array_equal(t.completion, dates[ix+1])
            or not np.array_equal(t.signal_date.iloc[1:], dates[ix[1:]-1])
            or not (t.signal_date < t.date).all() or (t.max_participation > part+1e-9).any()
            or (d.stocks < -1e-10).any() or (t.target > 1+1e-9).any()
            or not np.allclose(t.stock_target+t.gold_target+t.bond_target, t.target, atol=1e-10, rtol=0)):
        raise ValueError("Misaligned or unfunded account")
    if severe:
        ps.check_costs(d, fee, 1.)
    else:
        ps.h.check_funding(d, t, ix, fee, 1., 1.)
    add_income(d, t)
    result = ps.st.account(d, t, False, cfg=cfg)
    result.update(mean_turnover=t.turnover.sum()/len(months), mean_stock_weight=(d.stocks/d.nav).mean(),
                  mean_holdings=d.stock_count.mean(), mean_gold=(d.gold/d.nav).mean(),
                  mean_bond=(d.bond/d.nav).mean(), mean_cash=((d.cash+d.uninvested_income)/d.nav).mean(),
                  total_income=d.entitlement.sum(), ending_receivable=d.receivable.iat[-1],
                  mean_receivable=(d.receivable/d.nav).mean())
    if shifted:
        mon = d.groupby(d.date.dt.to_period("M"))
        result["positive_month_share"] = (mon.nav.last() > mon.prior.first()).iloc[1:].mean()
    if usd:
        # 美股缺报持仓按末次估值留存。期末视为零的敏感性独立列出，持仓决策不受影响。
        pos = previous.dates.get_loc(dates[-1])
        stale = previous.frames["vol"].iloc[pos].to_numpy() <= 0
        residual = state[0][stale] @ previous.marks[pos, stale]
        result.update(terminal_stale=residual/d.nav.iat[-1],
                      annual_zero=(d.nav.iat[-1]-residual)**(252/len(d))-1)
        result.pop("after_product_fees")
        for key in ("starting_assets", "ending_assets", "trading_cost"):
            result[key+"_usd"] = result.pop(key+"_rmb")
    return result, d, t


def samples(market):
    yield from ng.samples(market)
    for fee in COSTS:
        yield "until_2024", "2018-01-01", "2024-12-31", fee


def arms(sample):
    return (*CONTROLS, TRIAL, "static") if sample in ("history", "launch") else (*CONTROLS, TRIAL, *BREAKDOWN)


def scenarios(data, market, shifted):
    series = funds.read(data)
    if shifted:
        batch = None
        for base, enriched, q, key, start, end, *_ in inv.outside(data, market):
            if batch is None:
                batch = prepare(enriched, series)
            yield (key, start, end, base, enriched, batch, q)
        return
    archive = None
    base, q = im.setup(data, market)
    enriched = ng.enrich(base, q)[0]
    regular = (base, enriched, prepare(enriched, series), q)
    for sample, start, end, fee in samples(market):
        if sample == "archive" and archive is None:
            old, stats = ng.archived(data)
            other = ng.enrich(old, stats)[0]
            archive = (old, other, prepare(other, series), stats)
        key = dict(market=market, sample=sample, start_year=int(start[:4]), cost_bps=fee)
        yield key, start, end, *(archive if sample == "archive" else regular)


SUMMARY = ("start", "end", "observations", "rebalances", "starting_assets_rmb", "ending_assets_rmb",
           "annualized_return", "total_return", "annualized_volatility", "sharpe_rf0", "max_drawdown",
           "mean_stock_weight", "mean_holdings", "mean_turnover", "max_participation", "trading_cost_rmb",
           "sum_daily_cost_rates", "after_product_fees", "worst_5pct_loss", "positive_month_share")
ATTRIBUTION = ("mean_gold", "mean_bond", "mean_cash", "mean_receivable", "total_income", "ending_receivable")


def run_cases(cases):
    records, contrasts, ledgers, orders = [], [], [], []
    for key, start, end, base, enriched, batch, q in cases:
        sample, fee = key["sample"], key["cost_bps"]
        flags = dict(severe=sample == "tight", shifted=sample == "tenth")
        results = {}
        for rule in arms(sample):
            if rule in ("monthly", "inventory"):
                panel = base if rule == "monthly" else enriched
                a, d, t = inv.account(panel, q, rule, fee, start, end, **flags)
                a.update(dict.fromkeys(ATTRIBUTION, 0.))
                a["mean_cash"] = (d.cash/d.nav).mean()
                d = d.assign(trading_nav=d.nav, stocks=d.nav-d.cash, gold=0., bond=0., paid=0.,
                             entitlement=0., uninvested_income=0., receivable=0.)
            else:
                name = "cash" if rule == "neighbors" else rule
                a, d, t = simulate(batch, q, name, fee, start, end, **flags)
                if rule == "neighbors":
                    schedule = t.signal_date.to_numpy()
                elif not np.array_equal(schedule, t.signal_date):
                    raise ValueError("Fund trade changed equity dates")
                if sample not in ("launch", "history"):
                    orders.append(t.assign(rule=rule, **key))
            results[rule] = a, d.set_index("date").return_net
            records.append(dict(rule=rule, **key, **{k: a[k] for k in SUMMARY+ATTRIBUTION}))
            if sample not in ("launch", "history"):
                cols = ["date", "nav", "prior", "return_net", "trading_nav", "cash", "cash_before",
                        "stocks", "gold", "bond", "entitlement", "paid", "receivable", "uninvested_income",
                        "trading_cost", "sold", "bought", "reserved", "close_before_trades", "intraday"]
                ledgers.append(d[cols].assign(rule=rule, **key))
        contrasts.extend(ps.compare_one(results, key, TRIAL, (*CONTROLS, "static")))
    return dict(accounts=pd.DataFrame(records), comparisons=pd.DataFrame(contrasts),
                daily=pd.concat(ledgers, ignore_index=True), orders=pd.concat(orders, ignore_index=True))


def group(args):
    data, market, shifted = args
    result = run_cases(scenarios(data, market, shifted))
    print("Completed", market, "tenth trading day" if shifted else "month end", flush=True)
    return result


def decide(tables):
    refs = (*CONTROLS, "static")
    expected = {(m, s, int(first[:4]), fee) for m in ps.p.MARKETS for s, first, _, fee in samples(m)}
    shifted = {(m, "tenth", 2005, fee) for m in ("sh", "sz") for fee in COSTS}
    keys = ["market", "sample", "start_year", "cost_bps"]
    for prefix, wanted in (("", expected), ("tenth_", shifted)):
        for name, field in (("accounts", "rule"), ("comparisons", "reference")):
            x = tables[prefix+name]
            required = {(*tag, arm) for tag in wanted for arm in (refs if name == "comparisons" else arms(tag[1]))}
            observed = set(x[keys+[field]].itertuples(index=False, name=None))
            if (observed != required or len(x) != len(required) or not x.start.dt.year.eq(x.start_year).all()
                    or not x.end.le(ps.CUTOFF).all() or not x.end.gt(x.start).all()
                    or (name == "comparisons" and not x.strategy.eq(TRIAL).all())):
                raise ValueError("Missing or invalid runs in "+prefix+name)
        a = tables[prefix+"accounts"]
        total = a.mean_stock_weight+a.mean_gold+a.mean_bond+a.mean_cash+a.mean_receivable
        if not np.allclose(total, 1., atol=1e-9, rtol=0):
            raise ArithmeticError("Incomplete allocation")
    tests = {}
    changes = tables["comparisons"]
    launches = ps.launches(changes)
    for ref in refs:
        x = changes[changes.reference.eq(ref)]
        risk = x.drawdown_change.ge(-1e-10) & x.tail_change.le(1e-10)
        gains = risk & x.net_change.gt(1e-10) & x.sharpe_change.gt(1e-10)
        keep = risk & x.net_change.ge(-1e-10) & x.sharpe_change.ge(-1e-10)
        for sample in ("course", "tight", "earlier", "history", "archive", "past", "until_2024"):
            test = gains if sample in ("course", "tight", "until_2024") else keep
            tests[ref+"_"+sample] = bool(test[x["sample"].eq(sample)].all())
        rows = launches[launches.reference.eq(ref) & launches.phase.eq("all")]
        if len(rows) != len(COSTS) or set(rows.cost_bps) != set(COSTS) or not rows.windows.eq(43).all():
            raise ValueError("Missing three-year windows")
        tests[ref+"_windows"] = bool((rows.joint_wins.ge(22) & rows.matched_median.gt(0)).all())
        z = tables["tenth_comparisons"]
        z = z[z.reference.eq(ref)]
        tests[ref+"_shifted"] = bool((z.net_change.gt(0) & z.sharpe_change.ge(0)
                                      & z.drawdown_change.ge(-1e-10) & z.tail_change.le(1e-10)).all())
    return dict(criteria=tests, accepted=all(tests.values()))


def report(results, data, output):
    from breadth_study import save
    from market_data import describe

    tables = {}
    for prefix, runs in (("", results[:-2]), ("tenth_", results[-2:])):
        for k in runs[0]:
            tables[prefix+k] = pd.concat([d[k] for d in runs], ignore_index=True)
    tables["launches"] = ps.launches(tables["comparisons"])
    tables["intervals"], tables["omissions"] = im.diagnostics(tables["daily"], trial=TRIAL,
                                                              references=(*CONTROLS, "static"))
    checks = decide(tables)
    save(tables, output)
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext", "sh_status",
             "sh_recent", "auctions", "pressure", "chinext_early", "gem_mid", "tenth", "funds")
    ps.r.write_json(output/"validation.json", dict(
        checks=checks, candidate=TRIAL, reference_revision="bcaf6168e9a4f9a7c4057e22398651084926d2ef", cutoff=str(ps.CUTOFF.date()),
        inputs=[describe(data/(f+".npz")) for f in files], rows={k: len(v) for k, v in tables.items()},
        scope="Historical tests only. Same two funds in all markets. No holdings until 253 listed sessions. "
              "Overlapping three-year starts include dates before launch. Fees apply to all fills.",
        controls="Monthly and inventory stock ledgers in daily, fund-capable strategies also in orders. "
                 "Gold or bond alone preserve their own votes. Static holds either when eligible without votes.",
        accounting="One cash pool. Redemptions unavailable to same-close buys. No dividend reinvestment. "
                   "Volume and price constraints approximate execution. No annual return is a live result."))
    frame = tables["accounts"]
    cols = ["market", "rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover"]
    print(frame.loc[frame["sample"].eq("course") & frame.cost_bps.eq(BPS), cols].round(5).to_string(index=False))
    print("Research gates", checks, output)


def study(data, output):
    jobs = [(data, m, False) for m in ps.p.MARKETS]+[(data, m, True) for m in ("sh", "sz")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(group, jobs))
    report(results, data, output)
