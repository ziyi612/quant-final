"""固定行情和财务历史的后续复验。运行 python code/snapshot_forward.py。

复用 stock_forward 的 6 个月末信号和两日撮合，6 月 2 日后分开两项检验。
hold 沿用各账户结算后的实际份额，现金零息，不再交易。
monthly 延续原 Guarded 股票账户，在后续三个完整月末重新选股。另列 valuations
从年初即换用同一套新估值、intramonth 另加月中观察的复验。后两者仓位可不同。
上述对照不包含 ETF 和逆回购。含基金和逆回购的账户见 mixed_forward.py。
输入从固定版本重建可运行 python code/snapshot_forward.py --pack CACHE --fetch。
新数据与 6 月 2 日以前的日线来自同一上游，
统计使用此前未参加研究的日期。检验不回写原模型，不年化，不用来确定参数。

市值取 Tushare 当日总市值。市净率用最近已披露每股净资产和期末股数估算。
市盈率以最近连续四季单季每股收益与各季末股数估算。仅用信号日之前的公告，
每期股数为当季末最后交易日总市值除以未复权收盘，停牌造成缺失时不倒填。
最新报告须在过去 190 天内披露，报告期末距今不超过 252 个自然日。
非正利润和缺少利润的股票给中性盈利分。与原数据商直接发布的比率可能不同。
eligible_overlap 按交并比，score_rank 按共同合格股的 Spearman 相关。
两项仅用截至原复验截止日的六个信号计算。后续退市仅从当日计损，无事前剔除。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import balanced_study as study
import funds
import resilience_inputs as ri
import market_snapshot as ms
import net_portfolio as net
import ownership
import pressure
import research
import stock_forward as old
import unified


FILE = "new_sessions.npz"
START = old.END
END = pd.Timestamp("2026-09-24")
KEYS = ["rule", "capital", "cost_bps", "severe"]


def calendar(days):
    months = pd.date_range("2026-01-01", "2026-09-01", freq="MS")
    regular = days[days.searchsorted(months)-1]
    mid = days[days.searchsorted(months+pd.Timedelta(days=14), side="right")-1]
    if (days.hasnans or not days.is_unique or not days.is_monotonic_increasing
            or days[-1] != END or days[252] != old.SIGNALS[0] or days[349] != START
            or len(days) != 431 or not regular[:6].equals(old.SIGNALS)
            or not mid.to_period("M").equals(months.to_period("M"))
            or not regular.to_period("M").equals(months.to_period("M")-1)
            or not (days.get_indexer(mid) >= days.get_indexer(regular)+2).all()):
        raise ValueError("Unexpected extension dates")
    return regular, mid


def financial(cache, fetch, codes):
    with ZipFile(ms.CAPITAL.local(cache, fetch)) as src:
        sessions = ms.calendar(src)
        first = sessions.searchsorted("2024-01-01")
        names = pd.read_csv(io.BytesIO(src.read("cn_data/stock_basic.csv")), dtype=str)
        keys = ["total_mv", "close"]
        fields = [ms.lookup(src, k) for k in ("bps", "q_eps")]
        values = np.empty((len(keys), len(sessions)-first, len(codes)), dtype=np.float32)
        reports = []
        for j, code in enumerate(codes):
            for k, key in enumerate(keys):
                values[k, :, j] = ms.column(src, code, key, len(sessions))[first:]
            r = ms.read_reports(src.read(f"cn_data/financial/{code}/pit.data"))
            keep = (r["period"] >= 202401) & np.isin(r["field"], fields)
            a = r[keep]
            if len(a):
                reports.append(pd.DataFrame(dict(ticker=code, date=a["date"], period=a["period"],
                                                 field=a["field"], value=a["value"])))
        return sessions[first:], values, pd.concat(reports, ignore_index=True), names, fields


def valuations(calendar, codes, mv, close, reports, fields, signals):
    """先按公开时点选版本，再算当时的账面和盈利收益。股本仅用已结束报告期末数据。"""
    if (not calendar.is_unique or not calendar.is_monotonic_increasing or not signals.isin(calendar).all()
            or mv.shape != close.shape or mv.shape != (len(calendar), len(codes)) or len(set(codes)) != len(codes)
            or len(set(fields)) != 2 or not reports.field.isin(fields).all()
            or not reports.ticker.isin(codes).all() or reports.duplicated(["ticker", "field", "period", "date"]).any()
            or not (reports.period % 100).between(1, 4).all() or np.isinf(reports.value).any()):
        raise ValueError("Mismatched point-in-time observations")
    x = reports.copy()
    x["day"] = pd.to_datetime(x.date.astype(str), format="%Y%m%d")
    x["q"] = x.period//100*4+x.period%100-1
    quarters = np.sort(x.q.unique())
    ends = pd.DatetimeIndex([pd.Timestamp(int(q//4), int((q % 4+1)*3), 1)+pd.offsets.MonthEnd() for q in quarters])
    # 仅使用已披露且到期的报告。公告当日不交易。
    report_ends = x.q.map(dict(zip(quarters, ends, strict=True)))
    if not x.day.gt(report_ends).all():
        raise ValueError("Invalid publication dates")
    x = x.sort_values("day")
    dates = calendar.searchsorted(ends, side="right")-1
    if dates.min() < 0 or (ends > calendar[-1]+pd.Timedelta(days=6)).any():
        raise ValueError("Missing period-end capital")
    shares = np.divide(mv[dates], close[dates], where=(mv[dates] > 0) & (close[dates] > 0),
                       out=np.full((len(dates), len(codes)), np.nan))
    complete = np.full(close.shape, np.nan)
    eps = complete.copy()
    rows = []
    for day in signals:
        i = calendar.get_loc(day)
        known = x.loc[x.day < day].drop_duplicates(["ticker", "field", "q"], keep="last")
        if known.empty:
            raise ValueError("No settled reports")
        most = known.groupby("ticker").q.max().reindex(codes)
        fresh = known[known.q.eq(known.ticker.map(most))].groupby("ticker").day.max().reindex(codes)
        top = most.where(fresh.ge(day-pd.Timedelta(days=190))).fillna(-1).to_numpy()
        capital = mv[i]
        for field, target, k in zip(fields, (complete, eps), (1, 4), strict=True):
            values = (known[known.field == field].pivot(index="q", columns="ticker", values="value")
                      .reindex(index=quarters, columns=codes).to_numpy())
            total = np.zeros(len(codes))
            for shift in range(k):
                ix = pd.Index(quarters).get_indexer(top-shift)
                # 缺失季报或公告过久均不补值。
                good = (ix >= 0) & (ends[ix] >= day-pd.Timedelta(days=252+shift*93))
                total[~good] = np.nan
                total[good] += values[ix[good], good]*shares[ix[good], good]
            np.divide(capital, total, where=(capital > 0) & (total > 0), out=target[i])
        rows.append(dict(signal_date=day, last_known=known.day.max(), book=int(np.isfinite(complete[i]).sum()),
                         earnings=int(np.isfinite(eps[i]).sum()), positive_capital=int((capital > 0.).sum())))
    return complete, eps, pd.DataFrame(rows)


def delistings(codes, old_out, names):
    meta = names.set_index("ts_code")
    if not meta.index.is_unique:
        raise ValueError("Duplicate listing history")
    missing = (meta.list_date < str((END-pd.Timedelta(days=365)).date())) & (
        meta.delist_date.isna() | (meta.delist_date > str(old.SIGNALS[0].date())))
    if not meta[missing].index.isin(codes).all() or not pd.Index(codes).isin(meta.index).all():
        raise ValueError("Missing seasoning history")
    recorded = pd.to_datetime(meta.loc[codes, "delist_date"]).to_numpy(dtype="datetime64[D]")
    if ((recorded <= np.datetime64(START.date())) & np.isnat(old_out)).any():
        raise ValueError("Conflicting terminal events")
    return np.where(np.isnat(old_out), recorded, old_out)


def changes(status, pct):
    valid = status == 1.
    if (status.shape != pct.shape or not np.isin(status[np.isfinite(status)], [0., 1.]).all()
            or not np.isfinite(pct[valid]).all() or (pct[valid] <= -100.).any() or np.isinf(status).any()):
        raise ValueError("Invalid traded returns")
    return np.where(valid, pct*.01, 0.)


def hold(positions, codes, days, returns, out):
    """保留起点现金，日收益包含权益调整。中途退市当日损失剩余持仓。"""
    if (len(days) == 0 or not days.is_unique or not days.is_monotonic_increasing or days[0] <= START
            or not positions.as_of.eq(START).all() or positions.duplicated([*KEYS, "ticker"]).any()
            or not pd.Index(codes).is_unique or out.shape != (len(codes),)
            or returns.shape != (len(days), len(codes)) or (returns <= -1.).any()
            or not np.isfinite(returns).all() or not np.isfinite(positions[["cash", "nav", "amount"]]).all().all()
            or (positions.cash < 0).any() or (positions.amount <= 0).any()):
        raise ValueError("Invalid carry account")
    growth = (1.+returns).cumprod(axis=0)
    growth[days.to_numpy()[:, None] >= out] = 0.
    daily = []
    for key, part in positions.groupby(KEYS):
        ids = pd.Index(codes).get_indexer(part.ticker)
        balance, nav = part.cash.iat[0], part.nav.iat[0]
        if ((ids < 0).any() or not part.cash.eq(balance).all() or not part.nav.eq(nav).all()
                or abs(part.amount.sum()+balance-nav) > 1.e-10 or nav <= 0):
            raise ArithmeticError("Unreconciled starting holdings")
        stock = growth[:, ids]@part.amount.to_numpy()
        daily.append(pd.DataFrame(dict(date=days, nav=(stock+balance)/nav, cash=balance/nav, stock=stock/nav,
                                        **dict(zip(KEYS, key, strict=True)), method="hold")))
    return pd.concat(daily, ignore_index=True)


def stats(daily):
    rows = []
    for key, part in daily.groupby(["method", *KEYS]):
        p = part.nav.to_numpy()
        if (not np.isfinite(p).all() or (p <= 0).any() or not part.date.is_unique
                or not part.date.is_monotonic_increasing or not np.allclose(p, part.cash+part.stock, atol=1e-10, rtol=0.)):
            raise ArithmeticError("Invalid daily account")
        w = np.r_[1., p]
        ret = w[1:]/w[:-1]-1.
        k = int(np.ceil(.05*len(ret)))
        rows.append(dict(**dict(zip(["method", *KEYS], key, strict=True)),
                         start=part.date.iloc[0], end=part.date.iloc[-1], days=len(part), total_return=p[-1]-1.,
                         max_drawdown=(w/np.maximum.accumulate(w)-1.).min(),
                         worst_5pct_loss=-np.sort(ret)[:k].mean(), equity_weight=(part.stock/p).mean()))
    return pd.DataFrame(rows)


def compress(panel, group, days, raw, mv, pb, pe, out, coverage, dest):
    """只保留成交控制、相对价格、当时的市场特征和估值输入，不保存选股结果或账户。"""
    base = panel[0]
    regular, mid = calendar(days)
    ix = days.get_indexer(regular.union(mid))
    pct, status, st, close, prev, opening, high, low, amount, volume, turn = raw
    if (not days[:len(base.dates)].equals(base.dates) or base.dates[-1] != START
            or raw.shape != (11, len(days), len(base.codes)) or any(v.shape != close.shape for v in (pb, pe, mv))):
        raise ValueError("Misaligned extension")
    live = (days.to_numpy()[:, None] >= base.ipo) & ~(days.to_numpy()[:, None] >= out)
    if (np.isnan(status[live & (days > START)[:, None]]).any()
            or not np.isin(st[status == 1.], [0., 1.]).all()):
        raise ValueError("Missing quote or warning status")
    traded = (status == 1.) & (volume > 0.) & live
    if not ((close[traded] > 0.) & (prev[traded] > 0.) & (amount[traded] > 0.)).all():
        raise ValueError("Missing trade values")
    returns = changes(status, pct)[253:]
    scaled = np.rint(returns*1.e8)
    if np.abs(scaled).max() > np.iinfo(np.int32).max or np.max(abs(returns*1.e8-scaled)) > 1.e-6:
        raise ValueError("Return precision loss")
    amounts = np.where(traded, amount/1000., np.nan)
    adv = pd.DataFrame(amounts).rolling(20, min_periods=20).mean().to_numpy()[ix]
    daily, cap = ri.trading(raw[[6, 7, 3, 8, 10, 9, 2]])
    daily[~traded] = 0
    cap[~traded] = 0
    denominator = np.where(traded, prev, np.nan)
    sell = pressure.screens((opening-close)/denominator, (high-low)/denominator, ix)
    open_ratio = np.divide(opening[ix+2], prev[ix+2], where=traded[ix+2] & (prev[ix+2] > 0.),
                           out=np.full((len(ix), len(base.codes)), np.nan))
    batches = []
    for g in range(3):
        ids = np.flatnonzero(group == g)
        if not len(ids) or not (np.diff(ids) == 1).all():
            raise ValueError("Missing market")
        section = slice(ids[0], ids[-1]+1)
        estimates = update(base, section, days, out, returns, close > 0., daily, open_ratio, sell,
                           mv[ix], pb[ix], pe[ix], adv, regular, mid, estimates=turn)
        batches.append(estimates)
    np.savez_compressed(dest, codes=base.codes.astype("U9"), days=days.to_numpy("datetime64[D]"), out=out,
                        status=daily, capacity=cap, quoted=close > 0., missing=np.isnan(status[253:]),
                        returns_e8=scaled.astype(np.int32), open_ratio=open_ratio, pressure=sell, adv=adv,
                        total_mv=mv[ix], pb=pb[ix], pe=pe[ix], profiles=np.asarray(batches),
                        last_known=coverage.last_known.to_numpy("datetime64[D]"))


def update(base, section, days, out, returns, available, status, opening, sell, mv, pb, pe, adv, regular, mid,
           *, estimates=None, profiles=None):
    """连续复权单位既作估值也作成交标记。停牌仍冻结，历史不足的股票不补回报。"""
    dates = regular.union(mid)
    ix = days.get_indexer(dates)
    codes = base.codes[section]
    shape = len(days), len(codes)
    if (estimates is None) == (profiles is None):
        raise ValueError("Provide one source of market characteristics")
    extra = returns[len(base.dates)-253:, section]
    marks = np.vstack([base.marks[:, section], base.marks[-1, section]*(1.+extra).cumprod(axis=0)])
    state = status[:, section]

    def frame(v):
        return pd.DataFrame(v, index=days, columns=codes)

    def sparse(a):
        wide = np.full(shape, np.nan)
        wide[ix] = a[:, section]
        return frame(wide)

    frames = dict(close=frame(np.where(available[:, section], marks, np.nan)), vol=frame(state > 0),
                  adj_factor=frame(np.ones(shape)), is_st=frame(state == 3),
                  pb=sparse(pb), pe_ttm=sparse(pe), total_mv=sparse(mv))
    b = replace(base, dates=days, frames=frames, marks=marks, codes=codes, adjusted=frame(marks),
                out=out[section], ipo=base.ipo[section], benchmark=base.benchmark.reindex(days))
    ss = research.build_signals(b, dict(research.DEFAULT_CONFIG, backtest_start="2026-01-01"),
                                signal_indices=ix, adv20=sparse(adv))
    if estimates is not None:
        batch = []
        for s in ss:
            span = slice(s.index-252, s.index+1)
            ids = np.flatnonzero(s.eligible)
            batch.append(ownership.estimate(marks[span, ids], estimates[span, section][:, ids], state[span, ids] > 0))
        return batch
    quotes = {days[i+2]: (opening[j, section], state[i+2]) for j, i in enumerate(ix)}
    (_, _, _, forecasts, _), info = old.market_panel(b, ss, quotes, sell[:, :, section], profiles)
    main = [s for s in ss if s.date in regular]
    inner = [s for s in ss if s.date in mid]
    return (b, main, inner, forecasts, quotes), info


def rebuild(original, src):
    panel, groups = original[:2]
    days = pd.DatetimeIndex(src["days"], name="date")
    regular, mid = calendar(days)
    dates = regular.union(mid)
    n = len(panel[0].codes)
    shape = (len(days), n)
    dated = (len(dates), n)
    raw_returns = src["returns_e8"]
    returns = raw_returns.astype(float)*1.e-8
    mv, pb, pe, adv = (src[k] for k in ("total_mv", "pb", "pe", "adv"))
    status, capacity, quoted, missing = (src[k] for k in ("status", "capacity", "quoted", "missing"))
    out, opening, sell, profiles = (src[k] for k in ("out", "open_ratio", "pressure", "profiles"))
    known = pd.DatetimeIndex(src["last_known"])
    if (not np.array_equal(src["codes"], panel[0].codes) or not days[:350].equals(panel[0].dates)
            or out.shape != (n,) or not np.array_equal(np.isnat(out) | (out > np.datetime64(START.date())),
                                                       np.isnat(panel[0].out))
            or (out[~np.isnat(panel[0].out)] != panel[0].out[~np.isnat(panel[0].out)]).any()
            or any(x.shape != dated or np.isinf(x).any() or (x <= 0.).any() for x in (mv, pb, pe, adv, opening))
            or not status.shape == capacity.shape == quoted.shape == shape or quoted.dtype != bool
            or capacity.dtype != np.uint16 or status.dtype != np.uint8 or not np.isin(status, [0, 1, 3]).all()
            or ((status > 0) & ~quoted).any() or (capacity[status == 0] > 0).any()
            or raw_returns.dtype != np.int32 or returns.shape != (len(days)-253, n)
            or missing.shape != returns.shape or missing.dtype != bool or (returns <= -1.).any()
            or profiles.shape != (3, len(dates), 3) or not ((profiles >= 0.) & (profiles <= 1.)).all()
            or sell.shape != (len(dates), 2, n) or np.isinf(sell).any() or len(known) != len(dates)
            or not (known < dates).all()):
        raise ValueError("Damaged extension")
    live = (days[350:].to_numpy()[:, None] >= panel[0].ipo) & ~(days[350:].to_numpy()[:, None] >= out)
    if (missing[97:] & live).any() or (status[350:][~live] > 0).any():
        raise ValueError("Missing live security or post-delisting trade")
    coverage = pd.DataFrame(dict(signal_date=dates, last_known=known, book=(pb > 0.).sum(1),
                                 earnings=(pe > 0.).sum(1), positive_capital=(mv > 0.).sum(1)))
    rows = []
    for g in range(3):
        ids = np.flatnonzero(groups == g)
        if not len(ids) or not (np.diff(ids) == 1).all():
            raise ValueError("Missing market")
        section = slice(ids[0], ids[-1]+1)
        rows.append(update(panel[0], section, days, out, returns, quoted, status, opening, sell, mv, pb, pe,
                           adv, regular, mid, profiles=profiles[g]))
    updated, group = unified.merge([r[0] for r in rows])
    if not np.array_equal(group, groups):
        raise ValueError("Exchange order changed")
    updated = unified.global_scores(updated)
    audit = []
    for s, t in zip(panel[1], updated[1][:len(panel[1])], strict=True):
        if s.index != t.index or s.date != t.date:
            raise ValueError("Different signal dates")
        common = s.eligible & t.eligible
        x = pd.Series(panel[3][s.index].scores["pressure"][common])
        y = pd.Series(updated[3][t.index].scores["pressure"][common])
        audit.append(dict(signal_date=s.date, original=int(s.eligible.sum()), rebuilt=int(t.eligible.sum()),
                          shared=int(common.sum()), eligible_overlap=common.sum()/(s.eligible | t.eligible).sum(),
                          score_rank=x.corr(y, method="spearman")))
    inputs = ri.Inputs(status, capacity, {}, coverage)
    return updated, [r[1] for r in rows], pd.DataFrame(audit), inputs, returns, missing


def continuation(original, updated, profiles):
    panel, _, initial, _ = original
    b, main, _, fs, px = updated
    after = [s for s in main if s.date > START]
    active = old.SIGNALS.append(pd.DatetimeIndex([s.date for s in after]))
    if not b.dates[:len(panel[0].dates)].equals(panel[0].dates) or len(after) != 3:
        raise ValueError("Wrong follow-up seam")
    frames = {name: pd.concat([frame.astype(float), b.frames[name].loc[b.dates > START].astype(float)]) for name, frame in panel[0].frames.items()}
    joint = replace(b, frames=frames), panel[1]+after, [], {**fs, **panel[3]}, {**px, **panel[4]}
    context = []
    for a, c in zip(initial, profiles, strict=True):
        context.append(tuple(pd.concat([past, new.loc[new.index > START]]).loc[active]
                             for past, new in zip(a, c, strict=True)))
    return joint, context


def account(panel, profiles, groups, history, method, first, paired):
    b = panel[0]
    start, end = "2026-01-01", str(END.date())
    ready, table = net.prepare(panel, history)
    pool = funds.append(ready, old.stock_only(b.dates))
    state = study.consensus(panel, profiles, start)
    daily, trades = [], []
    for capital, fee, severe in study.base.cases("frozen"):
        d, t, _ = study.original(pool, table, groups, state, start, end, capital, fee, severe,
                                 None, (False, False))
        if (d.cash.min() < -1.e-10 or not d.index.equals(b.dates[253:])
                or not t.signal_date.lt(t.date).all() or not t.date.lt(t.completion).all()
                or t.risk_excess.max() > 1.e-10 or t.max_participation.max() > (.025 if severe else .05)+1.e-10):
            raise ArithmeticError("Invalid account balances or settlement")
        np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost,
                                   atol=1.e-10, rtol=0.)
        if method == "monthly":
            # 12 月底到 5 月底的指令不变，前 97 日持仓和净值应逐日一致。
            other = first.loc[first.rule.eq("guarded") & first.capital.eq(capital) & first.cost_bps.eq(fee)]
            fields = ["nav", "stock", "cash", "trading_cost", "bought", "sold"]
            np.testing.assert_allclose(d.loc[:START, fields], other[fields], atol=1.e-10, rtol=0.)
        key = dict(rule="guarded", method=method, capital=capital, cost_bps=fee, severe=severe)
        base = d.nav.at[START]
        before = d.loc[:START, ["nav", "cash", "stock"]]
        paired.append(before.reset_index().assign(**key))
        later = d.loc[d.index > START, ["nav", "cash", "stock", "bought", "sold", "trading_cost"]]/base
        daily.append(later.reset_index().assign(**key))
        trades.append(t.assign(**key))
    return daily, trades


def evaluate(book, history, filtered, extended_data):
    panel, profiles, overlap, inputs, returns, missing = extended_data
    days, out = panel[0].dates, panel[0].out
    b = book[0][0]
    holdings = []
    result = old.evaluate(book, history, filtered, holdings=holdings)
    positions = pd.concat(holdings, ignore_index=True)
    idx = pd.Index(b.codes).get_indexer(positions.ticker.unique())
    if (idx < 0).any() or not days[:350].equals(b.dates):
        raise ValueError("Unmatched terminal stocks")
    samples = b.marks[252:, idx]
    discrepancy = np.abs(samples[1:]/samples[:-1]-1.-returns[:97, idx])
    if discrepancy.max() > 1.e-7 or missing[:, idx].any():
        raise ValueError("Different price sources or missing observation on held security")
    seam = pd.DataFrame([dict(stocks=len(idx), sessions=len(discrepancy),
                              max_return_error=discrepancy.max(), next_sessions=len(days)-350)])
    carry = hold(positions, b.codes, days[350:], returns[97:], out)
    extended, context = continuation(book, panel, profiles)
    main = [tuple(x.loc[[s.date for s in panel[1]]] for x in row) for row in profiles]
    paths, orders, before = [carry], [], []
    month = panel[0], panel[1], [], panel[3], panel[4]
    for method, candidate, configs in (("monthly", extended, context), ("valuations", month, main),
                                      ("intramonth", panel, profiles)):
        d, t = account(candidate, configs, book[1], history, method, result["daily"], before)
        paths.extend(d)
        orders.extend(t)
    daily = pd.concat(paths, ignore_index=True)
    daily[["bought", "sold", "trading_cost"]] = daily[["bought", "sold", "trading_cost"]].fillna(0.)
    return dict(accounts=stats(daily), daily=daily, orders=pd.concat(orders, ignore_index=True),
                overlap=overlap, before=stats(pd.concat(before, ignore_index=True)),
                seam=seam, disclosures=inputs.coverage)


def pack(data, book, cache, fetch):
    b = book[0][0]
    days, raw = ms.price_history(cache, fetch, b.dates[0], b.codes)
    quotes, values, reports, names, fields = financial(cache, fetch, b.codes)
    ix = quotes.get_indexer(days)
    if (ix < 0).any() or not (np.diff(ix) == 1).all():
        raise ValueError("Incompatible trading sessions")
    out = delistings(b.codes, b.out, names)
    regular, mid = calendar(days)
    mv, close = values[:2].astype(float)
    pb, pe, coverage = valuations(quotes, b.codes, mv, close, reports, fields, regular.union(mid))
    compress(book[0], book[1], days, raw, mv[ix], pb[ix], pe[ix], out, coverage, data/FILE)


def load(data):
    with np.load(data/old.FILE, allow_pickle=False) as src:
        book = old.prepare(data, old.panels(data), src)
    with np.load(data/FILE, allow_pickle=False) as src:
        return book, rebuild(book, src)


def run(data, output):
    history, filtered = old.histories(data)
    book, extended = load(data)
    tables = evaluate(book, history, filtered, extended)
    study.base.save(tables, output)
    print(tables["accounts"].to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, metavar="CACHE")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_snapshot_forward")
    args = parser.parse_args()
    if args.pack:
        with np.load(args.data/old.FILE, allow_pickle=False) as src:
            initial = old.prepare(args.data, old.panels(args.data), src)
        pack(args.data, initial, args.pack, args.fetch)
    else:
        run(args.data, args.output)
