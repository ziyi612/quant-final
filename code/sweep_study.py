"""在股票组合下一次可能下单前收回闲置现金。运行 python run.py --sweep。

仅使用 2018–2025 年的股票账户和此前 20 个交易日起的上交所逆回购历史利率。
每半月预留头两个交易日用于建仓和补单。计划到期日之后同半月还须有一个交易日。
逆回购按成交本金收万分之五。用各期限前 20 日开盘报价的下四分位数扣除按预计实占天数
摊分的费用，选净日利率为正的最高者，同分先取短期。真实占款用最终日历，春节临时延市见 repo_cash.py。
无报价不成交，当日不换期限。每次仅持一个期限，利息留在账上，股票仓位和费用保持原样。
idle 不出借，night 仅隔夜，term 可选 1、2、3、4、7 日。开盘是首笔成交代理，无深度信息。
low 全按最低利率，thin 只成交半量，late 延后一个交易日到账，后两者保持相同期限计划。
comparisons 的股票交易不变。equity_pairs 对照新旧仓位模型，reference 为旧模型的现金规则。股票换手与逆回购本金周转分别披露。缺报、流动性、
真实券商结算与利息纳税差异都可能影响结果。重叠三年窗口不能视为独立样本。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS, RATE

import inventory
import neighbors
import ownership
import pressure_study as ps
import repo_cash
import repo_inputs
from breadth_study import save
from market_data import describe


METHODS = ("idle", "night", "term", "low", "thin", "late")
EQUITY = ("neighbors", "ownership")
KEYS = ["market", "sample", "start_year", "cost_bps", "equity"]


def scenarios():
    for fee in COSTS:
        yield "course", 2018, 2025, fee
        yield "until_2024", 2018, 2024, fee
        for year in range(2018, 2024):
            yield "launch", year, year+2, fee
    yield "tight", 2018, 2025, BPS


def metrics(book, capital):
    nav = np.r_[1., book.nav.to_numpy()]
    if (nav <= 0).any() or not np.isfinite(nav).all():
        raise ArithmeticError("Invalid funded NAV")
    y = nav[1:]/nav[:-1]-1
    return dict(annualized_return=nav[-1]**(252/len(y))-1, annualized_volatility=np.sqrt(252)*y.std(ddof=1),
                sharpe_rf0=np.sqrt(252)*y.mean()/y.std(ddof=1),
                max_drawdown=(nav/np.maximum.accumulate(nav)).min()-1,
                worst_5pct_loss=-np.sort(y)[:int(np.ceil(.05*len(y)))].mean(),
                ending_assets_rmb=nav[-1]*capital, start=book.date.iat[0], end=book.date.iat[-1],
                repo_fee_rmb=book.fee.sum(), repo_income_rmb=book.interest.sum(),
                mean_locked_share=(book.locked/book.nav).mean()/capital,
                minimum_free_rmb=book.free.min(), observations=len(y))


def run_market(market, panels, q, raw, days, quotes):
    plans = {k: repo_cash.plans(days, quotes["open"], overnight=k == "night") for k in ("night", "term")}
    rows, diffs, trades, paths, stocks = [], [], [], [], []
    b, main, *_ = panels[-1]
    for sample, year, last, fee in scenarios():
        start, end = f"{year}-01-01", f"{last}-12-31"
        first = next(s.date for s in main if b.dates[s.execute_index] >= pd.Timestamp(start))
        budgets = ownership.budgets(q, raw, first)
        for strategy in EQUITY:
            state = q.copy()
            state.loc[budgets.index, "ordered"] = budgets[strategy]
            key = dict(market=market, sample=sample, start_year=year, cost_bps=fee, equity=strategy)
            a, d, _ = inventory.account(panels[-1:], state, "neighbors", fee, start, end, severe=sample == "tight")
            capital = a["starting_assets_rmb"]
            mark = d.set_index("date")
            save_path = sample != "launch"
            if save_path:
                keep = ["date", "nav", "cash_before", "cash", "sold", "bought", "trading_cost", "reserved"]
                stocks.append(d[keep].assign(**key))
            results = {}
            for name in METHODS:
                plan = [] if name == "idle" else plans["night" if name == "night" else "term"]
                stress = name if name in ("low", "late", "thin") else "open"
                book, t = repo_cash.sweep(mark, days, quotes, plan, capital, stress)
                # 固定万五后，部分期限可能没有可覆盖费用的报价。零成交账户也要核对总费用。
                expected = t.principal.to_numpy(float)*RATE
                np.testing.assert_allclose(t.fee.to_numpy(float), expected, atol=1e-8, rtol=0.)
                np.testing.assert_allclose(book.fee.sum(), expected.sum(), atol=1e-8, rtol=1e-12)
                result = metrics(book, capital)
                if name == "idle":
                    for col in ("annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss"):
                        np.testing.assert_allclose(result[col], a[col], atol=1e-10, rtol=0)
                result.update(starting_assets_rmb=capital, stock_turnover=a["mean_turnover"],
                              stock_cost_rmb=a["trading_cost_rmb"], max_participation=a["max_participation"],
                              repo_count=len(t), repo_principal_rmb=float(t.principal.sum()))
                rows.append(dict(rule=name, **key, **result))
                results[name] = result
                if save_path and name != "idle":
                    paths.append(book.assign(**key, rule=name))
                    trades.append(t.assign(**key, rule=name))
            for name in METHODS[1:]:
                for ref in (("idle", "night") if name == "term" else ("idle",)):
                    row = dict(strategy=name, reference=ref, **key)
                    for k, v in (("net", "annualized_return"), ("sharpe", "sharpe_rf0"), ("tail", "worst_5pct_loss"),
                                 ("drawdown", "max_drawdown"), ("volatility", "annualized_volatility")):
                        row[k+"_change"] = results[name][v]-results[ref][v]
                    diffs.append(row)
    return dict(accounts=pd.DataFrame(rows), comparisons=pd.DataFrame(diffs), daily=pd.concat(paths, ignore_index=True),
                transactions=pd.concat(trades, ignore_index=True), stocks=pd.concat(stocks, ignore_index=True))


def run(job):
    data, market = job
    days, quotes = repo_inputs.read(data)
    base, q = ownership.sources(data, market)
    panels, _ = neighbors.enrich(base[-1:], q, all_signals=True)
    tables = run_market(market, panels, q, ownership.read(data, market, q), days, quotes)
    print("Completed cash scenarios", market, flush=True)
    return tables


def equity_pairs(accounts):
    """归因时另给旧选股账户同样的现金管理，避免把利息归入选股。"""
    labels = KEYS[:-1]
    fields = ("annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss")
    new = accounts[accounts.equity.eq("ownership")].set_index(labels+["rule"])
    old = accounts[accounts.equity.eq("neighbors")].set_index(labels+["rule"])
    rows = []
    for tag, a in new.iterrows():
        for ref in dict.fromkeys((tag[-1], "idle")):
            b = old.loc[(*tag[:-1], ref)]
            gain, sharpe, dd, tail = (a[col]-b[col] for col in fields)
            rows.append(dict(zip(labels, tag[:-1], strict=True), strategy=tag[-1], reference=ref,
                             net_change=gain, sharpe_change=sharpe, drawdown_change=dd, tail_change=tail,
                             joint=gain > 1e-10 and sharpe > 1e-10 and dd >= -1e-10 and tail <= 1e-10))
    return pd.DataFrame(rows)


def report(tables, data, output):
    a, c = tables["accounts"], tables["comparisons"]
    tags = [(m, s, y, fee, stock) for m, (s, y, _, fee), stock in product(ps.p.MARKETS, scenarios(), EQUITY)]
    expected = {(*tag, name) for tag in tags for name in METHODS}
    pairs = {(*tag, name, "idle") for tag in tags for name in METHODS[1:]} | {(*tag, "term", "night") for tag in tags}
    for df, fields, required in ((a, ["rule"], expected), (c, ["strategy", "reference"], pairs)):
        if len(df) != len(required) or set(df[KEYS+fields].itertuples(index=False, name=None)) != required:
            raise ValueError("Incomplete cash comparison")
    if ((a.start.dt.year != a.start_year).any() or (a.end > ps.CUTOFF).any() or (a.minimum_free_rmb < -.01).any()
            or (a.max_participation > np.where(a["sample"].eq("tight"), .025, .05)+1e-9).any()):
        raise ArithmeticError("Unexpected stock or cash constraints")
    eps = 1e-10
    c["joint"] = (c.net_change.gt(eps) & c.sharpe_change.gt(eps) & c.drawdown_change.ge(-eps)
                  & c.tail_change.le(eps))
    checks = {k+"_vs_"+v: bool(g.joint.all()) for (k, v), g in c.groupby(["strategy", "reference"])}
    tables["equity_pairs"] = equity_pairs(a)
    save(tables, output, allow_empty=("transactions",))
    files = ("history", "early_mid", "midmonth", "extra_mid", "market", "transfer", "chinext",
             "sh_status", "sh_recent", "auctions", "pressure", "ownership", "repo_rates")
    ps.r.write_json(output/"validation.json", dict(
        checks=checks, accepted=all(checks.values()), cutoff=str(ps.CUTOFF.date()),
        inputs=[describe(data/(f+".npz")) for f in files], rows={k: len(v) for k, v in tables.items()},
        limitations="Overlapping historical windows and repeated equity inputs. No quote depth or guaranteed fills. "
                    "Income is not reinvested. Gross of tax. Stock trades do not use repo income. "
                    "Cash management cannot validate the underlying stock selection."))
    print(c.groupby(["strategy", "reference"]).joint.agg(["sum", "size"]))
    print("All cash comparisons passed", all(checks.values()), output)


def study(data, output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(run, [(data, m) for m in ps.p.MARKETS]))
    tables = {k: pd.concat([r[k] for r in runs], ignore_index=True) for k in runs[0]}
    report(tables, data, output)
