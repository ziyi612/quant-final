"""分层换股、共用损失限额和调仓后控险的追加复验。运行 python code/selection_forward.py。

加 --check-timing 可扰动分界日之后的输入。与 mixed_forward 使用相同的 178 个交易日，整段连续运行。分界收盘之后的 81 天市场
表现已经看过。这里只复核既定方法，不重新估计规则或选择参数，不是新的盲测。
先前的历史训练输入不读取这个文件。缺失利润给中性秩，公告当日不可用。

python code/selection_forward.py --pack CACHE --fetch 可按 market_snapshot 的固定版本重建。
两套扣非净利润字段参考 https://dict.thinktrader.net/dictionary/stock.html 及
https://tushare.pro/document/2?doc_id=79 。历史年度、季报和总资产沿用 stock_forward，
2026 半年报采用第二个来源的 profit_dedt，按首次公告，分母使用上一年同期总资产。
先用两套来源的 2025 年报和 2026 一季报校验单位及报告期。历史报表可能存在修订。
五项量价排名单独从原始日线按时点重建。未保存选股、持仓或成交结果。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import balanced_study as study
import cost_basis
import disclosures
import forward_assets as assets
import funds
import losses
import market_snapshot as ms
import matched
import mixed_forward as mixed
import net_portfolio as net
import resilience_inputs as ri
import risk_response as response
import snapshot_forward as snap
import stock_forward as old


FILE = "selection_inputs.npz"
PERIOD = pd.Timestamp("2026-06-30")


def statements(data, codes):
    with np.load(data/old.FILE, allow_pickle=False) as src:
        return old.history_reports(data, codes, src)


def incremental(frame, history, cutoff):
    """以首份公告对齐，不把第二个来源的历史修改覆盖到旧公告中。"""
    if (frame.duplicated(["ticker", "known", "period"]).any() or not (frame.known > frame.period).all()
            or not frame.period.dt.is_quarter_end.all() or np.isinf(frame.profit).any()):
        raise ValueError("Conflicting or premature profits")
    first = frame.loc[frame.known < cutoff].sort_values("known").drop_duplicates(["ticker", "period"])
    for end in ("2025-12-31", "2026-03-31"):
        old_rows = history.loc[history.period.eq(end)]
        x = old_rows.merge(first, on=["ticker", "period"], validate="1:1")
        if (not len(x) or len(x) < .99*len(old_rows) or x.known_x.eq(x.known_y).mean() < .99
                or np.isclose(x.profit_x, x.profit_y, rtol=1.e-5, atol=1.).mean() < .99):
            raise ValueError("Financial data sources disagree")
    return first.loc[first.period.eq(PERIOD), ["ticker", "known", "profit"]].reset_index(drop=True)


def profits(cache, fetch, codes):
    rows = []
    with ZipFile(ms.CAPITAL.local(cache, fetch)) as z:
        field = ms.lookup(z, "profit_dedt")
        for code in codes:
            x = ms.read_reports(z.read(f"cn_data/financial/{code}/pit.data"))
            x = x[(x["field"] == field) & np.isin(x["period"], [202504, 202601, 202602])]
            rows.extend((code, r["period"], r["date"], r["value"]) for r in x)
    frame = pd.DataFrame(rows, columns=["ticker", "end", "day", "profit"])
    frame["known"] = pd.to_datetime(frame.day.astype(str), format="%Y%m%d")
    frame["period"] = pd.to_datetime(dict(year=frame.end//100, month=frame.end%100*3, day=1))+pd.offsets.MonthEnd(0)
    return frame


def order(panel):
    b, regular, mid = panel[:3]
    signals = sorted(regular+mid, key=lambda s: s.index)
    dates = pd.DatetimeIndex([s.date for s in signals])
    a, z = snap.calendar(b.dates)
    if not dates.equals(a.union(z)) or not dates.equals(b.dates[[s.index for s in signals]]):
        raise ValueError("Mismatched selection calendar")
    return signals, dates


def flow_inputs(panel, raw):
    b = panel[0]
    signals, _ = order(panel)
    if raw.shape != (11, len(b.dates), len(b.codes)):
        raise ValueError("Incomplete flow price history")
    tape = np.zeros((len(signals), 5, len(b.codes)), dtype=np.uint16)
    quotes = raw[[6, 7, 3, 8, 10, 9, 4]]
    for j, s in enumerate(signals):
        ids = np.flatnonzero(s.eligible)
        i = s.index
        signals_now = ri.indicators(b.marks[i-63:i+1, ids], quotes[:, i-62:i+1, :][:, :, ids], s.raw[ids, 1])
        span = slice(i-251, i+1)
        costs = cost_basis.estimates(b.marks[span, ids], *(quotes[k, span, :][:, ids] for k in (2, 3, 4, 5)))
        tape[j][:, ids] = ri.encode(np.vstack([signals_now[[0, 2, 3]], costs]))
    return tape


def pack(data, panel, cache, fetch):
    b = panel[0]
    signals, dates = order(panel)
    first = incremental(profits(cache, fetch, b.codes), statements(data, b.codes), dates[-1])
    ix = pd.Index(b.codes).get_indexer(first.ticker)
    days, raw = ms.price_history(cache, fetch, b.dates[0], b.codes)
    if (not days.equals(b.dates) or (ix < 0).any() or len(ix) == 0 or len(b.codes) > 65535
            or first.known.min() <= snap.START or first.known.max() >= signals[-1].date):
        raise ValueError("Missing or mismatched additional inputs")
    tape = flow_inputs(panel, raw)
    np.savez_compressed(data/FILE, days=dates.to_numpy("datetime64[D]"), codes=b.codes.astype("U9"), tape=tape,
                        ticker=ix.astype(np.uint16), known=first.known.to_numpy("datetime64[D]"),
                        profit=first.profit.to_numpy(float))


def read(data, panel):
    b = panel[0]
    signals, dates = order(panel)
    with np.load(data/FILE, allow_pickle=False) as src:
        tape, ix, profit = src["tape"], src["ticker"], src["profit"]
        known = pd.DatetimeIndex(src["known"])
        if (not np.array_equal(b.codes, src["codes"]) or not dates.equals(pd.DatetimeIndex(src["days"]))
                or tape.shape != (len(dates), 5, len(b.codes)) or tape.dtype != np.uint16
                or ix.dtype != np.uint16 or ix.shape != profit.shape or profit.shape != (len(known),)
                or not len(ix) or (ix >= len(b.codes)).any() or len(np.unique(ix)) != len(ix)
                or not known.is_monotonic_increasing or known.hasnans or not (known > PERIOD).all()
                or not (known < dates[-1]).all() or np.isinf(profit).any()):
            raise ValueError("Invalid forward selection inputs")
    first = pd.DataFrame(dict(ticker=b.codes[ix], period=PERIOD, known=known, profit=profit))
    history = statements(data, b.codes)
    reports = pd.concat([history, first], ignore_index=True)
    change, last = disclosures.snapshots(reports, dates, b.codes)
    features, more, costs, audit = {}, {}, {}, []
    for j, s in enumerate(signals):
        valid = s.eligible
        if (tape[j][:, ~valid] != 0).any() or tape[j].max() > 2*valid.sum():
            raise ValueError("Rank outside the current universe")
        x = tape[j][:, valid].astype(float)
        x[x == 0.] = np.nan
        features[s.index] = np.column_stack([x[0], np.full(valid.sum(), np.nan), change[j, valid]])
        more[s.index] = x[1:3].T
        costs[s.index] = x[3:].T
        stamp = last[j, valid]
        seen = stamp[~np.isnat(stamp)]
        if not len(seen) or not (seen < np.datetime64(s.date.date())).all():
            raise ValueError("Missing or premature disclosures")
        audit.append(dict(signal_date=s.date, eligible=valid.sum(), profit=len(seen), last_known=seen.max(),
                          current_reports=int((seen > np.datetime64(PERIOD.date())).sum())))
    inputs = ri.Inputs(None, None, features, pd.DataFrame(), more)
    return matched.observations(panel, inputs, costs), pd.DataFrame(audit)


DAILY = ("nav", "stock", "small", "gold", "bond", "cash", "interest", "bought", "sold", "trading_cost",
         "entitlement", "receivable", "uninvested_income")
PLANS = ("guarded", "selection", "matched", "losses")


def overlap(book, picks):
    """对照原先六个可比的月末截面。只用于发现重建输入时的错位。"""
    rows = []
    for s in book[0][1]:
        a, b = book[3].base[s.index], picks[s.index]
        if not a.date == b.date == s.date:
            raise ValueError("Mismatched selection snapshots")
        shared = np.isfinite(a.evidence) & np.isfinite(b.evidence)
        stats = {k: pd.Series(getattr(a, k)[shared]).corr(pd.Series(getattr(b, k)[shared]), method="spearman")
                 for k in ("volatility", "evidence", "without_cost")}
        rows.append(dict(signal_date=s.date, shared=shared.sum(), **stats))
    return pd.DataFrame(rows)


def evaluate(data, book, extension, original, filtered):
    panel, profiles, _, inputs = extension[:4]
    b, group = panel[0], book[1]
    if (original.maturity.ge(net.FREEZE).any() or filtered.maturity.ge(net.FREEZE).any()
            or ((filtered.date.dt.year <= 2015) & (filtered.maturity.dt.year >= 2015)).any()):
        raise ValueError("Invalid calibration history")
    start, end = "2026-01-01", str(snap.END.date())
    picks, disclosures_seen = read(data, panel)
    ref, initial = net.prepare(panel, original)
    new, other = net.prepare(panel, filtered)
    series, rates = assets.read(data, b.dates, overnight=False)
    _, short = assets.read(data, b.dates, overnight=True)
    holdings = [funds.append(p, series) for p in (ref, new)]
    state = study.consensus(panel, profiles, start)
    accounts, paths, scheduled, limits, orders, checks = [], [], [], [], [], []

    def collect(d, name, capital, fee, severe):
        if not d.index.equals(b.dates[253:]):
            raise ValueError("Invalid calendar for the combined account")
        keys = dict(rule=name, funds="both", capital=capital, cost_bps=fee, severe=severe)
        ledger = d[list(DAILY)]
        accounts.extend(dict(**keys, **row) for row in mixed.periods(ledger))
        paths.append(ledger.reset_index().assign(**keys))

    for capital, fee, severe in study.base.cases("frozen"):
        shared = losses.Benchmark()
        job = "extension", start, end, capital, fee, severe
        common = dict(capital=capital, cost_bps=fee, severe=severe)
        for name in PLANS:
            active = name != "guarded"
            picker = matched.Selector(picks, fee, b.codes) if active else None
            budget = shared if name in ("guarded", "losses") else None
            d, t, _ = study.original(holdings[int(active)], other if active else initial, group, state,
                                     start, end, capital, fee, severe, rates, True, substitute=picker,
                                     limit_drawdown=name == "matched", benchmark=budget, recording=not active)
            if (not t.signal_date.lt(t.date).all() or not t.date.lt(t.completion).all()
                    or (t.completion > snap.END).any() or (t.risk_excess > 1.e-10).any()
                    or t.max_participation.max() > (.025 if severe else .05)+1.e-10):
                raise ArithmeticError("Invalid forward order")
            collect(d, name, capital, fee, severe)
            cols = ["signal_date", "date", "completion", "stock_target", "gold", "bond", "risk_excess",
                    "post_trade_excess", "max_participation"]
            scheduled.append(t[cols].assign(**common, rule=name))
            if name == "losses":
                shared.complete()
                limits.append(t[["signal_date", "common_scale", "excess_before", "excess_after",
                                 "locked_above_reference", "binding_rank"]].assign(**common))
            if name not in ("guarded", "selection"):
                continue
            for arm in response.ARMS[1:]:
                selector = matched.Selector(picks, fee, b.codes) if active else None
                _, daily, extra, signals = response.analyze(holdings[int(active)], other if active else initial,
                                                            group, inputs, state, job, short, arm, selector)
                sub = daily.set_index("date").rename(columns={"small_value": "small"})
                if arm == "overnight":
                    for c in DAILY:
                        if c != "interest":
                            np.testing.assert_allclose(sub[c], d[c], rtol=0., atol=1.e-10)
                collect(sub, response.SELECTION[arm] if active else arm, capital, fee, severe)
                if len(extra):
                    orders.append(extra)
                checks.append(signals)
    summary = pd.DataFrame(accounts)
    if len(summary) != 3*len(list(study.base.cases("frozen")))*(len(PLANS)+2*(len(response.ARMS)-1)) or summary.duplicated(
            [*mixed.KEYS, "period"]).any():
        raise ArithmeticError("Missing paired validation portfolios")
    return dict(accounts=summary, daily=pd.concat(paths, ignore_index=True),
                scheduled=pd.concat(scheduled, ignore_index=True), limits=pd.concat(limits, ignore_index=True),
                extra=pd.concat(orders, ignore_index=True), checks=pd.concat(checks, ignore_index=True),
                disclosures=disclosures_seen, overlap=overlap(book, picks))


def timing_check(data, book, original, filtered, reference):
    from shutil import copyfile
    with mixed.perturb(data, book) as (path, altered, _, n):
        for name in (disclosures.FILE, old.FILE):
            copyfile(data/name, path/name)
        with np.load(data/FILE, allow_pickle=False) as src:
            a = {key: src[key] for key in src.files}
        late = pd.DatetimeIndex(a["days"]) > snap.START
        # 行情扰动会改变后面的合格池。将该段量价信号设成中性，并改变新公告中的利润。
        a["tape"][late] = 0
        release = pd.DatetimeIndex(a["known"]) > snap.START
        a["profit"][release] *= -5.
        np.savez_compressed(path/FILE, **a)
        changed = evaluate(path, book, altered, original, filtered)
    fields = (("daily", "date"), ("scheduled", "completion"), ("limits", "signal_date"), ("extra", "date"),
              ("checks", "date"), ("disclosures", "signal_date"), ("overlap", "signal_date"))
    audit = mixed.check_prefix(reference, changed, snap.START, fields=fields)
    return audit.assign(perturbed_reports=int(release.sum()), perturbed_signals=n)


def run(data, output, *, check_timing=False):
    original, filtered = old.histories(data)
    book, extension = snap.load(data)
    tables = evaluate(data, book, extension, original, filtered)
    if check_timing:
        tables["timing"] = timing_check(data, book, original, filtered, tables)
        print(tables["timing"].to_string(index=False))
    study.base.save(tables, output)
    a = tables["accounts"]
    print(a.loc[a.period.eq("additional") & ~a.severe].to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_selection_forward")
    parser.add_argument("--pack", type=Path, metavar="CACHE")
    parser.add_argument("--check-timing", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.pack:
        if args.check_timing:
            parser.error("Choose either --pack or --check-timing")
        _, extension = snap.load(args.data)
        pack(args.data, extension[0], args.pack, args.fetch)
    else:
        run(args.data, args.output, check_timing=args.check_timing)
