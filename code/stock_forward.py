"""股票端另行复验，运行 python code/stock_forward.py。主研究不读本程序的输入。

同一笔初始现金，2025 年 12 月底起共 6 个自然月末信号，下一交易日收盘及再下一日
按情景补单。估值截至三个市场共同终点 2026 年 6 月 2 日。共 97 个交易日，最后一次
调仓仅覆盖两天，只报区间值。原仓库已有这段行情和先前模型结果，不能算独立盲测。
规则在本次复验前已固定。该区间不进入模型校准或升版判定。

沿用 persistence_forward 的报价、终止上市和当时可用的市值估计，额外核对信号日交易
和风险警示状态。为延续原股票账户口径，这里只用月末信号、股票和零息现金。
另见 mixed_forward.py 补充的月中估值、防御基金及逆回购。股本和报表按公告滞后使用，数据商历史修订仍无法完全排除。
可由原始只读库重建补充文件，运行 python code/stock_forward.py --pack bars.sqlite financial.sqlite。
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

import balanced as bd
import balanced_study as study
import breadth
import cost_basis
import disclosures
import funds
import links
import matched
import net_portfolio as net
import ownership
import persistence_forward as pf
import pressure
import reallocate as ra
import regime
import resilience_inputs as ri
import stability
import unified as u
from continuation import readonly
from market_data import dated_rows


FILE = "stock_forward.npz"
END = pd.Timestamp("2026-06-02")
SIGNALS = pd.to_datetime(["2025-12-31", "2026-01-30", "2026-02-27", "2026-03-31", "2026-04-30", "2026-05-29"])


def trim(b, signals, prices):
    main = [s for s in signals if s.date >= SIGNALS[0]]
    if (not pd.DatetimeIndex([s.date for s in main]).equals(SIGNALS)
            or any(s.index+1 != s.execute_index or b.dates[s.index] != s.date for s in main)):
        raise ValueError("Unexpected stock evaluation calendar")
    offset = main[0].index-252
    window = slice(offset, b.dates.get_loc(END)+1)
    days = b.dates[window]
    if offset < 0 or len(days) != 350 or days[253] != pd.Timestamp("2026-01-05"):
        raise ValueError("Incomplete evaluation history")
    short = replace(b, dates=days, frames={k: v.iloc[window].copy() for k, v in b.frames.items()},
                    adjusted=b.adjusted.iloc[window].copy(), marks=b.marks[window].copy(),
                    benchmark=b.benchmark.reindex(days))
    items = [replace(s, index=s.index-offset, execute_index=s.execute_index-offset) for s in main]
    return short, items, {days[s.index+2]: prices[days[s.index+2]] for s in items}


def panels(data):
    return [trim(*pf.prepare(data, name)) for name in u.MARKETS]


def quotes(db, dates, codes):
    stop = SIGNALS[-1]
    days = dates[dates <= stop]
    lookup = {str(d.date()): j for j, d in enumerate(days)}
    fields = np.full((9, len(days), len(codes)), np.nan, dtype=np.float32)
    sql = ("SELECT date,open,high,low,close,amount,turn,volume,preclose,isST FROM daily_bars "
           "WHERE code=? AND adjustflag='3' AND date BETWEEN ? AND ? AND tradestatus=1 AND volume>0 ORDER BY date")
    for j, code in enumerate(codes):
        name = code[-2:].lower()+"."+code[:6]
        rows = dated_rows(db, sql, name, str(days[0].date()), str(stop.date()))
        if not rows:
            continue
        ix = np.asarray([lookup[r[0]] for r in rows])
        if (np.diff(ix) <= 0).any():
            raise ValueError("Duplicate close")
        fields[:, ix, j] = np.array([r[1:] for r in rows], dtype=np.float32).T
    return fields


def extra_reports(db, codes):
    # 本期另外使用的仅有 2025 年年报和 2026 年一季报。不更改原研究的公告截止日。
    sql = ("SELECT code, report_date, announce_date, data_json FROM qmt_financial_data WHERE table_name=? "
           "AND report_date IN ('2025-12-31','2026-03-31') AND announce_date>report_date "
           "AND announce_date<? ORDER BY code, report_date, announce_date")
    frames = {}
    for table, fields in disclosures.SOURCES.items():
        previous, rows = None, []
        for code, period, day, payload in db.execute(sql, (table, str(SIGNALS[-1].date()))):
            if previous == (code, period):
                continue
            previous = code, period
            r = json.loads(payload)
            if (str(r.get("m_timetag")) == period.replace("-", "")
                    and str(r.get("m_anntime")) == day.replace("-", "")):
                rows.append((code, period, day, *(r.get(k) for k in fields)))
        frames[table] = pd.DataFrame(rows, columns=["code", "period", "day", *fields])
    extra = disclosures.reports(frames, codes)
    return extra[["ticker", "period", "known", "profit", "operating", "assets"]]


def screen(items, valid):
    if valid.shape != (len(items), len(items[0].eligible)) or valid.dtype != bool:
        raise ValueError("Invalid active shares")
    return [replace(s, eligible=s.eligible & ok) for s, ok in zip(items, valid, strict=True)]


def generate(items, raw, reports):
    codes = np.concatenate([b.codes for b, _, _ in items])
    dates = items[0][0].dates
    if not all(b.dates.equals(dates) for b, _, _ in items) or len(set(codes)) != len(codes):
        raise ValueError("Invalid three-market sample")
    indexes = dates.get_indexer(SIGNALS)
    if raw.shape != (9, indexes[-1]+1, len(codes)):
        raise ValueError("Incomplete price and volume history")
    op, high, low, close, amount, turn, volume, prior, special = raw.astype(float)
    usable = (special[indexes] == 0) & (volume[indexes] > 0.) & (close[indexes] > 0.)
    prior[prior <= 0.] = np.nan
    signals = pressure.screens((op-close)/prior, (high-low)/prior, indexes).astype(np.float32)
    flow = np.zeros((len(SIGNALS), 5, len(codes)), dtype=np.uint16)
    profiles = []
    start = 0
    batch = []
    for b, main, _ in items:
        stop = start+len(b.codes)
        group = slice(start, stop)
        live = screen(main, usable[:, group])
        history = []
        for s in live:
            ids = np.flatnonzero(s.eligible)
            span = slice(s.index-252, s.index+1)
            history.append(ownership.estimate(b.marks[span, ids], turn[span, group][:, ids],
                                              volume[span, group][:, ids] > 0))
        profiles.append(history)
        batch.append(live)
        start = stop
    marks = np.column_stack([b.marks for b, _, _ in items])
    for j, parts in enumerate(zip(*batch, strict=True)):
        i = indexes[j]
        ids = np.flatnonzero(np.concatenate([s.eligible for s in parts]))
        size = np.concatenate([s.raw[:, 1] for s in parts])[ids]
        z = ri.indicators(marks[i-63:i+1, ids], raw[1:8, i-62:i+1][:, :, ids], size)
        span = slice(i-251, i+1)
        cost = cost_basis.estimates(marks[span, ids], *(f[span, ids] for f in (close, amount, turn, volume)))
        flow[j][:, ids] = ri.encode(np.vstack([z[[0, 2, 3]], cost]))
    return dict(days=SIGNALS.to_numpy("datetime64[D]"), codes=codes.astype("U9"), active=usable,
                pressure=signals, flow=flow, profiles=np.asarray(profiles),
                ticker=pd.Index(codes).get_indexer(reports.ticker).astype(np.int16),
                period=reports.period.to_numpy("datetime64[D]"), known=reports.known.to_numpy("datetime64[D]"),
                **{k: reports[k].to_numpy(float) for k in ("profit", "operating", "assets")})


def pack(data, bars, financial, destination):
    items = panels(data)
    codes = np.concatenate([b.codes for b, _, _ in items])
    with closing(readonly(bars)) as db:
        raw = quotes(db, items[0][0].dates, codes)
    with closing(readonly(financial)) as db:
        additional = extra_reports(db, codes)
    np.savez_compressed(destination, **generate(items, raw, additional))


def market_panel(b, ss, prices, pressure_data, profiles):
    """复用冻结的计算函数，价格输入逐观察日截断。旧研究的截止日检查保持不变。"""
    fs, stats = stability.signals(b, ss)
    states = regime.augment(b, ss, stats)
    amounts = []
    for j, s in enumerate(ss):
        ids = np.flatnonzero(s.eligible)
        prices_held = b.marks[s.index-252:s.index+1, ids]
        relative, stable = links.features(prices_held)
        values = fs[s.index].scores
        values["pressure"] = pressure.overlay(pressure_data[j], s.eligible, values["tilt"])
        for key in ("tilt", "pressure"):
            values[key][ids] += (relative+stable)/8.
        features = breadth.describe_market(prices_held[-64:])
        amounts.append(breadth.budgets(states.confirmed.iat[j], **features)["ordered"])
    days = pd.DatetimeIndex([s.date for s in ss])
    budgets = pd.DataFrame(dict(ordered=amounts), index=days)
    raw = pd.DataFrame(profiles, index=days, columns=ownership.FIELDS)
    return (b, ss, [], fs, prices), (budgets, raw)


def history_reports(data, codes, src):
    """常规公告和 2025 年报、2026 一季报的首次可用资料。"""
    names = len(codes)
    if not np.array_equal(codes, src["codes"]):
        raise ValueError("Mismatched disclosure identifiers")
    tickers = src["ticker"]
    if tickers.dtype != np.int16 or not ((tickers >= 0) & (tickers < names)).all():
        raise ValueError("Invalid disclosure issuer")
    additional = pd.DataFrame(dict(ticker=codes[tickers],
                                    **{k: src[k] for k in ("period", "known", "operating", "profit", "assets")}))
    if (not additional.period.isin(pd.to_datetime(["2025-12-31", "2026-03-31"])).all()
            or not additional.known.lt(SIGNALS[-1]).all() or not additional.assets.gt(0).all()
            or not (additional.known-additional.period).dt.days.between(1, 130).all()):
        raise ValueError("Unexpected additional disclosures")
    return pd.concat([disclosures.read(data)[additional.columns], additional], ignore_index=True)


def prepare(data, items, src):
    codes = np.concatenate([b.codes for b, _, _ in items])
    count, names = len(SIGNALS), len(codes)
    signal, flow, profiles = src["pressure"], src["flow"], src["profiles"]
    active = src["active"]
    if (not np.array_equal(codes, src["codes"]) or not pd.DatetimeIndex(src["days"]).equals(SIGNALS)
            or active.shape != (count, names) or signal.shape != (count, 2, names)
            or flow.shape != (count, 5, names) or flow.dtype != np.uint16 or np.isinf(signal).any()
            or profiles.shape != (3, count, 3) or not ((profiles >= 0) & (profiles <= 1)).all()):
        raise ValueError("Mismatched evaluation data")
    reports = history_reports(data, codes, src)
    markets, regime_inputs = [], []
    start = 0
    for j, (b, ss, prices) in enumerate(items):
        stop = start+len(b.codes)
        use = screen(ss, active[:, start:stop])
        one, info = market_panel(b, use, prices, signal[:, :, start:stop], profiles[j])
        markets.append(one)
        regime_inputs.append(info)
        start = stop
    panel, group = u.merge(markets)
    panel = u.global_scores(panel)
    profit, _ = disclosures.snapshots(reports, SIGNALS, codes)
    features, secondary, costs = {}, {}, {}
    for j, s in enumerate(panel[1]):
        if flow[j][:, ~s.eligible].any() or flow[j].max() > 2*s.eligible.sum():
            raise ValueError("Ineligible stock in observation")
        x = flow[j][:, s.eligible].astype(float)
        x[x == 0.] = np.nan
        features[s.index] = np.column_stack([x[0], np.full(x.shape[1], np.nan), profit[j, s.eligible]])
        secondary[s.index] = x[1:3].T
        costs[s.index] = x[3:].T
    inputs = ri.Inputs(None, None, features, pd.DataFrame(), secondary)
    return panel, group, regime_inputs, ra.observations(panel, inputs, costs, reports)


def histories(data, *, moments=None):
    """与主研究同口径，重新构造冻结日前已结算的月度标签。"""
    original, filtered = [], []
    if moments is not None:
        import earnings
        import invariant
        reports = earnings.read(data)
    for name in ("crisis", "archive", "regular"):
        panel, groups = ri.panel(ri.load(data, name), name)
        panel = u.global_scores(panel)
        if moments is not None:
            moments.extend(invariant.historical(panel, groups, reports))
        original.append(net.historical(panel))
        filtered.append(bd.calibration(panel))
        del panel
    return pd.concat(original, ignore_index=True), pd.concat(filtered, ignore_index=True)


def stock_only(days):
    """共同的交易代码需要预留两个基金位置，禁止交易并逐日核对该部分市值为零。"""
    shape = len(days), 2
    z = np.zeros(shape)
    return funds.Series(days, np.ones(shape), np.ones(shape), z, z.astype(int), z, z, z.astype(bool))


def evaluate(book, original, filtered, *, holdings=None):
    panel, groups, profiles, tape = book
    b = panel[0]
    if (not original.maturity.lt(net.FREEZE).all() or not filtered.maturity.lt(net.FREEZE).all()
            or not original.date.lt(original.maturity).all() or not filtered.date.lt(filtered.maturity).all()
            or ((filtered.date.dt.year <= 2015) & (filtered.maturity.dt.year >= 2015)).any()):
        raise ValueError("Invalid calibration timeline")
    ref, old_table = net.prepare(panel, original)
    new, table = net.prepare(panel, filtered)
    start, end = "2026-01-01", str(END.date())
    state = study.consensus(panel, profiles, start)
    quotes = stock_only(b.dates)
    pools = [funds.append(p, quotes) for p in (ref, new)]
    accounts, daily, scheduled = [], [], []
    for capital, fee, severe in study.base.cases("frozen"):
        for name in ("guarded", "selection", "matched", "reallocate"):
            base = name == "guarded"
            signals = tape.updated if name == "reallocate" else tape.base
            picker = None if base else matched.Selector(signals, fee, b.codes)
            final = []
            d, t, _ = study.original(pools[0 if base else 1], old_table if base else table, groups, state,
                                     start, end, capital, fee, severe, None, (False, False), substitute=picker,
                                     limit_drawdown=name == "matched", reallocate=name == "reallocate",
                                     capture=None if holdings is None else final.append)
            cash = d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost
            if (len(d) != 97 or not d.index.equals(b.dates[253:]) or d.index[-1] != END
                    or not pd.DatetimeIndex(t.signal_date).equals(SIGNALS)
                    or (t.completion > END).any() or (t.signal_date >= t.date).any()
                    or (t.completion <= t.date).any() or (t.risk_excess > 1.e-10).any()
                    or (d[["gold", "bond", "entitlement", "interest"]].abs() > 1.e-12).any().any()
                    or d.cash.min() < -1.e-10 or t.max_participation.max() > (.025 if severe else .05)+1.e-10):
                raise ArithmeticError("Invalid stock-only account")
            np.testing.assert_allclose(d.cash, cash, atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(d.nav, d.cash+d.stock, atol=1.e-10, rtol=0.)
            key = dict(rule=name, capital=capital, cost_bps=fee, severe=severe)
            if holdings is not None:
                units, = final
                if units.shape != (len(b.codes)+2,) or units[-2:].any() or units.min() < -1.e-12:
                    raise ArithmeticError("Invalid terminal stock positions")
                ids = np.flatnonzero(units[:-2] > 0)
                values = units[ids]*b.marks[-1, ids]
                np.testing.assert_allclose(values.sum(), d.stock.iloc[-1], atol=1.e-10, rtol=0.)
                holdings.append(pd.DataFrame(dict(**key, as_of=END, ticker=b.codes[ids],
                                                   nav=d.nav.iloc[-1], cash=d.cash.iloc[-1], amount=values)))
            result = study.ledger.describe(d, capital)
            accounts.append(dict(**key, start=d.index[0], end=d.index[-1], days=len(d),
                                 total_return=d.nav.iloc[-1]-1., max_drawdown=result["max_drawdown"],
                                 worst_5pct_loss=result["worst_5pct_loss"], mean_turnover=result["mean_turnover"],
                                 equity_weight=result["equity_weight"], trading_cost_rmb=result["trading_cost_rmb"],
                                 small_fraction=d.small.sum()/max(d.stock.sum(), 1.e-12),
                                 breaches=int(t.drift_above_one_bp.sum())))
            daily.append(d.reset_index().assign(**key))
            fields = ["signal_date", "date", "completion", "selected", "stock_target", "gold", "bond",
                      "risk_excess", "post_trade_excess", "max_participation"]
            scheduled.append(t[fields].assign(**key))
    return dict(accounts=pd.DataFrame(accounts), daily=pd.concat(daily, ignore_index=True),
                scheduled=pd.concat(scheduled, ignore_index=True), coverage=tape.coverage)


def run(data, output):
    original, filtered = histories(data)
    with np.load(data/FILE, allow_pickle=False) as src:
        book = prepare(data, panels(data), src)
    tables = evaluate(book, original, filtered)
    study.base.save(tables, output)
    print(tables["accounts"].to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_stock_forward")
    parser.add_argument("--pack", type=Path, nargs=2, metavar=("BARS", "FINANCIAL"))
    args = parser.parse_args()
    if args.pack:
        pack(args.data, *args.pack, args.data/FILE)
    else:
        run(args.data, args.output)
