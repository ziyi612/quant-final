"""原股票与基金账户延续到 2026 年 12 月 10 日。运行 python code/extension_study.py --check-timing。

先在 9 月 24 日前 178 个交易日独立复验，再从同一初始资金逐笔重放到 12 月 10 日。
前缀的所有仓位、订单、成交、费用、分红、逆回购和净值均须相同。沿用此前的逆回购
到期安排，分界日前不新开跨越分界的回购。后三个月没有新基金分红。
加 --check-timing 把增量输入副本中的股票和基金收益、压力、估值、回购报价打乱后再复验。
交易信号仅使用截至上个收盘的材料，原调仓两次成交。月中尚未到观察日时不虚构观察。

在取得这 49 个交易日的数据之前确定 guarded、exit_budget 和 elastic、三组费用和
三种基金设置。旧 178 日已经看过。最近一段不年化，接续仓位，回撤从 9 月 24 日收盘
净值重新计峰。两层库存规则使用相同初始股票排序、原风险参照及成交算法，账户各自演进。
attribution 按各段期初净值分解实际盈亏，回撤分解仅覆盖相应的峰谷区间。
股票池、价格、股本和报告的口径差异见 extension_inputs.py。约两个月无法证明跨周期泛化。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import balanced_study as study
import elastic
import exit_budget as budget
import extension_inputs as additions
import forward_assets
import funds
import mixed_forward as prior
import net_portfolio as net
import repo_cash
import portfolio_attribution as attribution
import resilience_inputs as ri
import risk_watch as watch
import rotation
import snapshot_forward as snap
import stock_forward as stock
import unified


def load(data, filename):
    with np.load(data/filename, allow_pickle=False) as src:
        return {key: src[key] for key in src.files}


def extend(book, past, extra):
    base, groups = book[0][0], book[1]
    days = pd.DatetimeIndex(np.r_[past["days"], extra["days"]], name="date")
    main, mid = additions.schedule(days)
    dates = main.union(mid)
    new = dates[dates > snap.END]
    n, length = len(base.codes), len(extra["days"])
    fields = ("open_ratio", "adv", "total_mv", "pb", "pe")
    quoted, status, capacity = (extra[k] for k in ("quoted", "status", "capacity"))
    out, changes, known = extra["out"], extra["returns_e8"], extra["announced"]
    if (not np.array_equal(past["codes"], base.codes) or length != 49 or len(new) != 5
            or any(a.shape != (length, n) for a in (quoted, status, capacity, changes))
            or quoted.dtype != bool or status.dtype != np.uint8 or capacity.dtype != np.uint16
            or not np.isin(status, [0, 1, 3]).all() or ((status > 0) & ~quoted).any()
            or capacity[status == 0].any() or changes[status == 0].any()
            or any(extra[k].shape != (len(new), n) or np.isinf(extra[k]).any()
                   or (extra[k] <= 0.).any() for k in fields)
            or out.dtype.kind != "M" or known.dtype.kind != "M" or out.shape != (n,) or known.shape != (n,)
            or ((~np.isnat(out)) & (~np.isnat(past["out"]))).any()
            or (out <= snap.END.to_datetime64()).any() or (out > additions.END.to_datetime64()).any()
            or np.isnat(known).all() or (known > additions.END.to_datetime64()).any()
            or (known <= additions.SHARES_DATE.to_datetime64()).any()
            or extra["pressure"].shape != (len(new), 2, n) or np.isinf(extra["pressure"]).any()
            or extra["profiles"].shape != (3, len(new), 3)
            or not ((extra["profiles"] >= 0.) & (extra["profiles"] <= 1.)).all()
            or changes.dtype != np.int32 or (changes <= -1.e8).any()):
        raise ValueError("Incomplete or inconsistent follow-up inputs")
    out = np.where(np.isnat(out), past["out"], out)
    live = (extra["days"][:, None] >= base.ipo) & ~(extra["days"][:, None] >= out)
    if not np.array_equal(live, quoted) or (status[~live] > 0).any():
        raise ValueError("Ambiguous listing interval")
    combined = {k: np.concatenate((past[k], extra[k])) for k in
                (*fields, "pressure", "quoted", "returns_e8", "capacity", "status")}
    profiles = np.concatenate((past["profiles"], extra["profiles"]), axis=1)
    changes = combined["returns_e8"].astype(float)*1.e-8
    records = []
    for g in range(3):
        ids = np.flatnonzero(groups == g)
        if not len(ids) or not (np.diff(ids) == 1).all():
            raise ArithmeticError("Misaligned venues")
        section = slice(ids[0], ids[-1]+1)
        records.append(snap.update(base, section, days, out, changes, combined["quoted"], combined["status"],
                                   combined["open_ratio"], combined["pressure"], combined["total_mv"],
                                   combined["pb"], combined["pe"], combined["adv"], main, mid, profiles=profiles[g]))
    panel, group = unified.merge([row[0] for row in records])
    if not np.array_equal(group, groups):
        raise ArithmeticError("Stock universe changed")
    panel = unified.global_scores(panel)
    coverage = pd.DataFrame(dict(signal_date=new, book=(extra["pb"] > 0.).sum(1),
                                 positive_capital=(extra["total_mv"] > 0.).sum(1),
                                 shares_as_of=additions.SHARES_DATE,
                                 disclosed=(new.to_numpy()[:, None] > known).sum(1)))
    signals = {s.date: s for s in panel[1]+panel[2]}
    coverage["eligible"] = [signals[day].eligible.sum() for day in new]
    inputs = ri.Inputs(combined["status"], combined["capacity"], {}, coverage)
    return panel, [r[1] for r in records], inputs


def instruments(data, days, extra):
    old = days[days <= snap.END]
    history, plans = forward_assets.read(data, old, overnight=False)
    if extra is None:
        if not days.equals(old):
            raise ValueError("Incomplete fund history")
        return history, plans
    ret, op, cap, rates = (extra[k] for k in ("fund_change", "fund_opening", "fund_capacity", "rates"))
    n = len(days)-len(old)
    if (any(x.shape != (n, 2) or not np.isfinite(x).all() for x in (ret, op, cap))
            or not days[len(old):].equals(pd.DatetimeIndex(extra["days"]))
            or rates.shape != (n, 5) or not np.isfinite(rates).all() or not (rates > 0.).all()
            or (ret <= -1.).any() or (op <= 0.).any() or (cap <= 0.).any()):
        raise ValueError("Invalid extension cash or fund prices")
    price = history.price[-1]*(1.+ret).cumprod(axis=0)
    extension = [price, op, np.zeros_like(ret), np.zeros_like(ret, dtype=history.wait.dtype),
                 cap*1000, ret, np.ones_like(ret, bool)]
    arrays = [history.price, history.opening, history.income, history.wait, history.adv, history.returns, history.traded]
    series = funds.Series(days, *(np.vstack([x, y]) for x, y in zip(arrays, extension, strict=True)))
    quotes = {"open": np.vstack([plans[1]["open"], rates])}
    future = [row for row in repo_cash.plans(days, quotes["open"]) if row[0] >= len(old)]
    return series, (days, quotes, plans[2]+future)


def period(d, cut, section, label):
    x = d.iloc[cut:section]
    wealth = d.nav+d.interest
    initial = wealth.iat[cut-1] if cut else 1.
    w = np.r_[initial, wealth.iloc[cut:section].to_numpy()]
    r = w[1:]/w[:-1]-1.
    if (not len(x) or not np.isfinite(w).all() or w.min() <= 0. or not x.index.is_monotonic_increasing
            or not x.index.is_unique or (x.cash < -1.e-10).any() or (x.trading_cost < 0.).any()):
        raise ValueError("Invalid return or holding period")
    settled = x.age >= 2
    return dict(period=label, start=x.index[0], end=x.index[-1], days=len(x), total_return=w[-1]/initial-1.,
                max_drawdown=(w/np.maximum.accumulate(w)-1.).min(),
                worst_5pct_loss=-np.sort(r)[:int(np.ceil(.05*len(r)))].mean(),
                starting_wealth=initial, ending_wealth=w[-1], equity_weight=(x.stock/w[1:]).mean(),
                gold_weight=(x.gold/w[1:]).mean(), bond_weight=(x.bond/w[1:]).mean(),
                small_fraction=x.small.sum()/max(1.e-12, x.stock.sum()),
                turnover=((x.bought+x.sold)/w[:-1]).sum()/2., cost=x.trading_cost.sum()/initial,
                repo=(x.interest.iat[-1]-(d.interest.iat[cut-1] if cut else 0.))/initial,
                alerts=int((settled & x.alert).sum()), monitored=int(settled.sum()),
                left1=x.left1.mean(), left5=x.left5.mean())


class Recorded(attribution.Trace, budget.Ledger):
    """仅在账户结算后读取期初持仓，交易函数与原账户相同。"""


def decompose(pnl, start, stop, period):
    """按期初资金计量各部分的盈亏，和等于区间简单收益率。"""
    x = pnl.iloc[start:stop]
    if (not len(x) or not x.index.is_unique or not x.index.is_monotonic_increasing
            or (x.net <= -1.).any() or not np.isfinite(x.to_numpy()).all()):
        raise ValueError("Invalid return attribution interval")
    values = x[list(attribution.LEGS)]
    np.testing.assert_allclose(values.sum(axis=1), x.net, rtol=0., atol=1.e-10)
    wealth = np.r_[1., (1.+x.net.to_numpy()).cumprod()]
    low = int((wealth/np.maximum.accumulate(wealth)).argmin())
    high = int(wealth[:low+1].argmax())
    rows = []
    for measure, i, j in (("return", 0, len(x)), ("drawdown", high, low)):
        effect = values.iloc[i:j].mul(wealth[i:j]/wealth[i], axis=0).sum()
        change = wealth[j]/wealth[i]-1.
        np.testing.assert_allclose(effect.sum(), change, rtol=0., atol=1.e-10)
        rows.append(dict(period=period, measure=measure, days=j-i, total=change, **effect.to_dict()))
    return rows


def evaluate(data, book, panel, profiles, inputs, history, extra=None):
    import hashlib

    group = book[1]
    b = panel[0]
    start = "2026-01-01"
    end = str(b.dates[-1].date())
    if (not history.maturity.lt(net.FREEZE).all() or not history.date.lt(history.maturity).all()
            or not history.date.is_unique or b.dates[-1] != (snap.END if extra is None else additions.END)):
        raise ValueError("Incompatible calibration or account period")
    prepared, table = net.prepare(panel, history)
    state = study.consensus(panel, profiles, start)
    series, rates = instruments(data, b.dates, extra)
    pool = funds.append(prepared, series)
    wide, _, _, fs, _ = pool[0]
    accounts, orders, paths, rosters, effects = [], [], [], [], []
    for capital, fee, severe in study.base.cases("frozen"):
        job = (capital, fee, severe)
        for rule in elastic.RULES:
            for enabled, limits in prior.FUNDS.items():
                tag = dict(rule=rule, funds=enabled, capital=capital, cost_bps=fee, severe=severe)
                custom = (elastic.Equity(fs, table, capital, fee, inputs, wide.codes, wide.dates, severe, group)
                          if rule == "elastic" else None)
                method = rule if custom is None else "exit_budget"
                ledger = Recorded(pool, table, inputs, *job, method, None, equity=custom)
                ledger.record_opening(pool[0])
                ledger.enabled = limits
                d, t = rotation.account(pool, group, state, start, end, *job, rates, model="net",
                                        joint=ledger, buy_policy=ledger.reserve)
                ledger.measure(wide.marks, d, t)
                obs = watch.inspect(pool, inputs, ledger, d, t, capital, severe)
                if (not d.index.equals(b.dates[253:]) or not t.signal_date.lt(t.date).all()
                        or not t.date.lt(t.completion).all() or t.completion.max() > b.dates[-1]
                        or t.risk_excess.max() > 1.e-10 or t.max_participation.max() > (.025 if severe else .05)+1.e-10
                        or (not limits[0] and d.gold.abs().max() > 1.e-10)
                        or (not limits[1] and d.bond.abs().max() > 1.e-10)):
                    raise ArithmeticError("Invalid follow-up order or target")
                np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost,
                                           rtol=0., atol=1.e-10)
                np.testing.assert_allclose(d.nav, d.stock+d.gold+d.bond+d.cash+d.entitlement.cumsum(),
                                           rtol=0., atol=1.e-10)
                d = d.join(obs[["age", "alert", "left1", "left5"]]).assign(small=obs.small_value)
                d["holdings_sha256"] = [hashlib.sha256(np.ascontiguousarray(u, dtype="<f8").tobytes()).hexdigest()
                                        for u in ledger.shares[1:]]
                old = period(d, 0, 178, "prior")
                accounts.append(dict(**tag, **old))
                if extra is not None:
                    new = period(d, 178, 227, "new")
                    full = period(d, 0, 227, "all")
                    if abs((1.+old["total_return"])*(1.+new["total_return"])-1.-full["total_return"]) > 1.e-12:
                        raise ArithmeticError("Disconnected growth series")
                    accounts.extend([dict(**tag, **p) for p in (new, full)])
                pnl = ledger.attribute(d)
                periods = [old] if extra is None else [old, new, full]
                for summary in periods:
                    name = summary["period"]
                    start_at = 178 if name == "new" else 0
                    pieces = decompose(pnl, start_at, start_at+summary["days"], name)
                    np.testing.assert_allclose([p["total"] for p in pieces],
                                               [summary["total_return"], summary["max_drawdown"]],
                                               rtol=0., atol=1.e-10)
                    effects.extend(dict(**tag, **piece) for piece in pieces)
                paths.append(d.reset_index().assign(**tag))
                orders.append(t.assign(**tag))
                if custom is not None:
                    roster = pd.DataFrame(custom.diagnostics)
                    if (not roster.signal_date.equals(t.signal_date)
                            or (roster.routed > roster.missing+1.e-10).any()
                            or (roster.final_budget > roster.before+1.e-9).any()):
                        raise ArithmeticError("Misaligned funding instructions")
                    rosters.append(roster.assign(**tag))
    result = dict(accounts=pd.DataFrame(accounts), daily=pd.concat(paths, ignore_index=True),
                  scheduled=pd.concat(orders, ignore_index=True), roster=pd.concat(rosters, ignore_index=True),
                  attribution=pd.DataFrame(effects))
    for name, field in (("accounts", "period"), ("daily", "date"), ("scheduled", "signal_date"),
                        ("roster", "signal_date")):
        if result[name].duplicated(prior.KEYS+[field]).any() or result[name].isna().any().any():
            raise ArithmeticError("Duplicate or missing records in "+name)
    if (result["attribution"].duplicated(prior.KEYS+["period", "measure"]).any()
            or len(result["attribution"]) != 2*len(accounts)):
        raise ArithmeticError("Incomplete period attribution")
    return result


def compare_history(before, after):
    checks = []
    for table, date in FIELDS:
        earlier = after[table].loc[after[table][date] <= snap.END].reset_index(drop=True)
        pd.testing.assert_frame_equal(before[table], earlier, check_exact=True)
        checks.append(dict(table=table, through=snap.END, identical_rows=len(earlier),
                           later_rows=len(after[table])-len(earlier)))
    a, b = before["accounts"], after["accounts"]
    pd.testing.assert_frame_equal(a, b[b.period == "prior"].reset_index(drop=True), check_exact=True)
    effects = after["attribution"]
    pd.testing.assert_frame_equal(before["attribution"], effects[effects.period == "prior"].reset_index(drop=True),
                                  check_exact=True)
    n = 9*len(list(study.base.cases("frozen")))
    if len(a) != n or len(b) != 3*n or len(before["daily"]) != n*178 or len(after["daily"]) != n*227:
        raise ArithmeticError("Missing follow-up comparison")
    return pd.DataFrame(checks)


FIELDS = (("daily", "date"), ("scheduled", "completion"), ("roster", "signal_date"))


def perturb(extra):
    copy = {k: v.copy() for k, v in extra.items()}
    # 对每个有观测的股票日独立保留有效域，极端上涨也不能变成低于 -100% 的回报。
    copy["returns_e8"] = np.clip(-copy["returns_e8"].astype(np.int64), -99_999_999, 99_999_999).astype(np.int32)
    copy["fund_change"] *= -1
    copy["fund_opening"] = 1./copy["fund_opening"]
    copy["rates"] *= .5
    copy["total_mv"] *= np.linspace(.5, 1.5, copy["total_mv"].shape[1])
    for name in ("pb", "pe", "open_ratio"):
        copy[name] = 1./copy[name]
    copy["pressure"] *= -1.
    copy["profiles"] = 1.-copy["profiles"]
    copy["capacity"] //= 2
    copy["adv"] *= .5
    return copy


def run(data, output, *, check_timing=False):
    history, _ = stock.histories(data)
    book, original = snap.load(data)
    panel, profiles, _, inputs = original[:4]
    before = evaluate(data, book, panel, profiles, inputs, history)
    past, extra = load(data, snap.FILE), load(data, additions.FILE)
    panel, profiles, inputs = extend(book, past, extra)
    result = evaluate(data, book, panel, profiles, inputs, history, extra)
    result["coverage"] = inputs.coverage
    result["overlap"] = compare_history(before, result)
    if check_timing:
        trial = perturb(extra)
        other = evaluate(data, book, *extend(book, past, trial), history, trial)
        result["timing"] = prior.check_prefix(result, other, snap.END, fields=FIELDS)
        print(result["timing"].to_string(index=False))
    study.base.save(result, output)
    a = result["accounts"]
    print(a[a.period.eq("new") & a.funds.eq("both")].to_string(index=False))
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_extension")
    parser.add_argument("--check-timing", action="store_true")
    opts = parser.parse_args()
    run(opts.data, opts.output, check_timing=opts.check_timing)
