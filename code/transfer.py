"""跨股票池的固定规则检验。课程沪市样本以外，使用深市 000、001、002、003 代码段。

默认只读取压缩后的日涨跌幅、撮合标志、月末估值和过去 20 日平均成交额。已在沪市
比较过的模型保持原权重、交易和风险规则。两地共用市场周期，不能视为独立时间样本。
同一证券更换代码时衔接上市记录，按每个交易日实际生效的代码取数。
用本地行情库与财务库重建所需输入
    python code/transfer.py pack bars.sqlite financial.sqlite data/market.npz data/transfer.npz
"""
from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

import research as r
from continuation import known_capital, readonly
from market_data import Bundle, PERMANENT, dated_rows, describe, listed_as, month_ends, source_codes
from replication import portfolio_models, predict, simulate, summarize

LOCK = "4a205eb6c1c189c17faf3c398fc656cf3652995a"
START = "2016-02-01"
PREFIXES = ("000", "001", "002", "003")


def period_indices(dates, start=START, *, signal_indices=None):
    if signal_indices is not None:
        ix = np.asarray(signal_indices)
        if (ix.ndim != 1 or not np.issubdtype(ix.dtype, np.signedinteger) or not len(ix)
                or ix[0] < 0 or ix[-1] >= len(dates)-2 or (np.diff(ix) < 3).any()
                or dates[ix[0]+1] < pd.Timestamp(start)):
            raise ValueError("Invalid signal or two-session execution schedule")
        return ix, ix+1
    ends = month_ends(dates)
    signals = ends[:-1][dates[ends[:-1]+1] >= pd.Timestamp(start)]
    return signals, signals+1


def pack(bars: Path, financial: Path, market: Path, destination: Path):
    """以全期间出现过的代码并集建表，验证每只股票的首末记录之间没有中断。"""
    with np.load(market, allow_pickle=False) as src:
        dates = pd.DatetimeIndex(src["dates"])
    arrays = extract_arrays(bars, financial, dates)
    np.savez_compressed(destination, **arrays)


def extract_arrays(bars, financial, dates, symbols=None, *, market="sz", start=START, signal_indices=None):
    lower, upper = (dates[k].strftime("%Y-%m-%d") for k in (0, -1))
    signal, execution = period_indices(dates, start, signal_indices=signal_indices)
    calendar = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}
    with closing(readonly(bars)) as db, closing(readonly(financial)) as fin:
        if market not in ("sh", "sz"):
            raise ValueError("Unknown historical market")
        if symbols is None:
            lo, hi = ("sz.000000", "sz.004000") if market == "sz" else ("sh.600000", "sh.606000")
            symbols = [row[0] for row in db.execute(
                "SELECT DISTINCT code FROM daily_bars WHERE code>=? AND code<? "
                "AND adjustflag='3' AND date BETWEEN ? AND ? ORDER BY code", (lo, hi, lower, upper))]
        symbols = sorted({PERMANENT.get(code, code) for code in symbols})
        n, m = len(dates), len(symbols)
        if not m:
            raise ValueError("Empty stock panel")
        change = np.zeros((m, n), np.int32)
        status = np.zeros((m, len(signal), 2), np.uint8)
        shape = (m, len(signal))
        adv, pb, pe, mv, opening = (np.full(shape, np.nan) for _ in range(5))
        known = np.full(shape, np.datetime64("NaT"), dtype="datetime64[D]")
        first = np.empty(m, np.int32)
        last = np.empty(m, np.int32)
        query = ("SELECT date,pctChg,amount,volume,tradestatus,isST,open,preclose,close,pbMRQ,peTTM "
                 "FROM daily_bars WHERE code=? AND adjustflag='3' AND date BETWEEN ? AND ? ORDER BY date")
        for j, code in enumerate(symbols):
            rows = dated_rows(db, query, code, lower, upper)
            if not rows:
                raise ValueError(f"No observations for {code}")
            idx = np.fromiter((calendar[row[0]] for row in rows), int)
            first[j], last[j] = idx[0], idx[-1]
            if (np.diff(idx) != 1).any():
                raise ValueError(f"Gap in listing history of {code}")
            raw = np.asarray([row[1:] for row in rows], dtype=float)
            ret, amt, volume, traded, st, op, prev, close, book, earnings = raw.T
            # 仅纠正经公告和当日成交记录核实的错误停牌标志，涨跌和金额仍取原始日线。
            # https://static.cninfo.com.cn/finalpage/2024-06-13/1220338221.PDF
            # https://www.stcn.com/article/detail/1229927.html
            if code == "sz.002087":
                for i, row in enumerate(rows):
                    if row[0] == "2024-06-13" and traded[i] == 0:
                        if not (volume[i] > 0 and amt[i] > 0 and prev[i] > 0 and close[i] > 0
                                and abs((close[i]/prev[i]-1)*100-ret[i]) <= .0001):
                            raise ValueError("Conflicting quote for 002087 on 2024-06-13")
                        traded[i] = 1
            if (not np.isin(traded, (0, 1)).all() or not np.isin(st, (0, 1)).all()
                    or not np.isfinite(ret[traded == 1]).all()):
                raise ValueError(f"Missing return or trading status for {code}")
            ret = np.where(traded == 1, ret, 0.)
            # 源数据的百分数最多六位小数，使用整数无损保存。
            scaled = np.rint(ret*1e6)
            if np.max(np.abs(scaled*1e-6-ret)) > 1e-10 or np.max(np.abs(scaled)) > np.iinfo(np.int32).max:
                raise ValueError(f"Return precision or range changed for {code}")
            change[j, idx] = scaled.astype(np.int32)
            valid = (traded == 1) & (volume > 0)
            flags = np.zeros(n, np.uint8)
            flags[idx] = valid.astype(np.uint8) + 2*st.astype(np.uint8)
            status[j, :, 0] = flags[signal]
            status[j, :, 1] = flags[execution]
            amounts = np.full(n, np.nan)
            amounts[idx] = np.where(valid & (amt > 0), amt/1000, np.nan)
            adv[j] = pd.Series(amounts).rolling(20, min_periods=20).mean().to_numpy()[signal]
            capital = {}
            for source in source_codes(code):
                records = fin.execute(
                    "SELECT report_date, announce_date, data_json FROM qmt_financial_data "
                    "WHERE code=? AND table_name='Capital' AND report_date<=? AND announce_date<?",
                    (source, upper, upper))
                capital[source] = [(q, a, json.loads(v).get("total_capital") or 0.)
                                   for q, a, v in records if q and a]
            for k, t in enumerate(signal):
                i = t - first[j]
                if 0 <= i+1 < len(rows) and valid[i+1] and op[i+1] > 0 and prev[i+1] > 0:
                    opening[j, k] = op[i+1]/prev[i+1]
                if not 0 <= i < len(rows) or not valid[i] or not close[i] > 0:
                    continue
                pb[j, k] = book[i] if book[i] > 0 else np.nan
                pe[j, k] = earnings[i] if earnings[i] > 0 else np.nan
                day = rows[i][0]
                cap = known_capital(capital[listed_as(code, day)], day)
                if cap:
                    mv[j, k] = cap[2]*close[i]/10000
                    known[j, k] = max(np.datetime64(cap[0]), np.datetime64(cap[1])+np.timedelta64(1, "D"))
    return dict(codes=np.array([code[3:]+"."+market.upper() for code in symbols]),
                dates=dates.to_numpy("datetime64[D]"), first=first, last=last, status=status,
                returns_e8=change, adv20=adv, pb=pb, pe_ttm=pe, total_mv=mv,
                capital_available=known, opening=opening)


def load_panel(path: Path, market: Path):
    with np.load(market, allow_pickle=False) as src:
        calendar, index = src["dates"], src["benchmark"]
    with np.load(path, allow_pickle=False) as data:
        x = dict(data)
    return from_arrays(x, calendar, index, path)


def from_arrays(x, calendar, index, path, *, market="sz", start=START, chinext=False, signal_indices=None):
    codes = x["codes"]
    dates = pd.DatetimeIndex(calendar, name="date")
    signals, executions = period_indices(dates, start, signal_indices=signal_indices)
    prefixes = {"sz": PREFIXES, "sh": ("600", "601", "603", "605")}[market]
    if chinext:
        if market != "sz":
            raise ValueError("ChiNext listings must trade on SZSE")
        prefixes = ("300", "301", "302")
    n, m = len(dates), len(codes)
    if (not np.array_equal(calendar, x["dates"]) or dates.has_duplicates or not dates.is_monotonic_increasing
            or len(np.unique(codes)) != m or not all(code.endswith("."+market.upper()) and code.startswith(prefixes)
                                                     for code in codes)):
        raise ValueError("Unexpected transfer calendar or universe")
    if any(market+"."+code[:6] in PERMANENT for code in codes):
        raise ValueError("Historical ticker aliases must be consolidated before loading")
    first, last = x["first"], x["last"]
    if (first.shape != (m,) or last.shape != (m,) or (first < 0).any() or (last >= n).any()
            or (first > last).any() or x["returns_e8"].shape != (m, n)
            or x["status"].shape != (m, len(signals), 2) or (x["status"] > 3).any()):
        raise ValueError("Invalid listing intervals or flags")
    for key in ("total_mv", "pe_ttm", "pb", "adv20", "opening"):
        a = x[key]
        if a.shape != (m, len(signals)) or np.isinf(a).any() or (a <= 0).any():
            raise ValueError(f"Invalid transfer panel field {key}")
    known = x["capital_available"]
    if (not np.array_equal(np.isfinite(x["total_mv"]), ~np.isnat(known))
            or (known > calendar[signals]).any()):
        raise ValueError("Future capital data in transfer panel")
    active = (np.arange(n)[:, None] >= first) & (np.arange(n)[:, None] <= last)
    ret = x["returns_e8"].T.astype(float)/1e8
    if (ret[~active] != 0).any() or (ret <= -1).any() or not np.isfinite(ret).all():
        raise ValueError("Invalid returns or quotation outside listing interval")
    # 连续价格指数只用于市值变化、收益和交易过滤，因子市值在打包时用当日实际股价计算。
    marks = np.cumprod(1+ret, axis=0)
    marks[np.arange(n)[:, None] < first] = 0.
    terminal = np.full(m, np.datetime64("NaT"), dtype="datetime64[D]")
    # 首次缺失日起强制退出。数据尾部不假设全部退市。
    missing = last < n-1
    terminal[missing] = calendar[last[missing]+1]

    def frame(v):
        return pd.DataFrame(v, index=dates, columns=codes)

    def monthly(v):
        return pd.DataFrame(v.T, index=dates[signals], columns=codes).reindex(dates)

    flag = np.zeros((n, m), np.uint8)
    flag[signals], flag[executions] = x["status"][:, :, 0].T, x["status"][:, :, 1].T
    tradable = (flag & 1) == 1
    if (tradable & ~active).any() or (np.isfinite(x["opening"].T) & ~tradable[executions]).any():
        raise ValueError("Inconsistent trade availability")
    fields = {key: monthly(x[key]) for key in ("pb", "pe_ttm", "total_mv")}
    fields.update(close=frame(np.where(active, marks, np.nan)), vol=frame(tradable),
                  is_st=frame(flag >> 1), adj_factor=frame(np.broadcast_to(1., marks.shape)))
    b = Bundle(fields, dates, codes, frame(np.where(marks > 0, marks, np.nan)), marks,
               calendar[first], terminal, {}, pd.Series(index, index=dates), [describe(path)])
    openings = dict(zip(dates[executions], x["opening"].T))
    return b, monthly(x["adv20"]), openings


def study(root: Path, path: Path, market: Path):
    """选股、费用、流动性、风险预算和交易顺序同沪市双阶段对照。"""
    b, adv, openings = load_panel(path, market)
    base = dict(r.DEFAULT_CONFIG, backtest_start=START)
    all_signals = [s for s in r.build_signals(b, base, adv20=adv) if s.execute_index is not None]
    if not all_signals or any(s.eligible.sum() < base["main_holdings"] for s in all_signals):
        raise ValueError("Insufficient transfer universe")
    forecasts = {s.index: predict(b, s) for s in all_signals}
    rows, paths, events = [], [], []
    for sample, start, end in (("earlier", START, "2017-12-31"), ("course", "2018-01-01", "2025-12-31")):
        cfg = dict(base, backtest_start=start, backtest_end=end)
        signals = [s for s in all_signals if pd.Timestamp(start) <= b.dates[s.execute_index] <= pd.Timestamp(end)]
        for name, model in portfolio_models(cfg).items():
            for cost, terminal in ((15, "zero"), (50, "zero"), (15, "last_mark_cash")):
                spec = dict(model, cost_bps=cost, terminal=terminal)
                daily, trades, _ = simulate(b, signals, forecasts, spec, cfg, openings, "staged")
                keys = {"sample": sample, "strategy": name, "cost_bps": cost, "terminal": terminal}
                rows.append({**keys, **summarize(daily, trades, b, cfg, True, False),
                             "sessions_with_lost_quotes": int((daily.ended_value > 0).sum()),
                             "writeoff_nav": float((daily.ended_value-daily.recovery).sum())})
                paths.append(daily.assign(**keys))
                events.append(trades.assign(**keys))
    result = pd.DataFrame(rows)
    r.save_csv(result, root / "transfer_comparison.csv")
    r.save_csv(pd.concat(paths, ignore_index=True), root / "transfer_daily.csv")
    r.save_csv(pd.concat(events, ignore_index=True), root / "transfer_rebalances.csv")
    r.write_json(root / "transfer.json", {
        "rules_version": LOCK, "source": describe(path), "securities": len(b.codes),
        "early_ends": int(np.isfinite(b.out).sum()), "scenarios": len(result),
        "symbol_history": "One security per code lineage. Use the active symbol at the observation date. "
                          "000022 became 001872 on 2018-12-26 and 000043 became 001914 on 2019-12-16.",
        "signals": len(all_signals), "minimum_universe": min(s.eligible.sum() for s in all_signals),
        "maximum_universe": max(s.eligible.sum() for s in all_signals),
        "sample": "Shenzhen codes 000/001/002/003, 2015-2025. Same market cycles as Shanghai. "
                  "First observed quote proxies for listing, and the first missing session after the final "
                  "quote proxies for exit. Revisions or incomplete vendor coverage may still affect results.",
        "source_fields": "Baostock daily bars and QMT as-of capital, 20 complete trading amounts in thousands "
                         "of RMB. Same CSI 300 price index and risk-budget rules as in the course panel."})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    for key in ("bars", "financial", "market", "destination"):
        build.add_argument(key, type=Path)
    check = commands.add_parser("check")
    for key in ("root", "path", "market"):
        check.add_argument(key, type=Path)
    a = parser.parse_args()
    if a.command == "pack":
        pack(a.bars, a.financial, a.market, a.destination)
        print(describe(a.destination))
    else:
        print("Checking the fixed rules on a disjoint Shenzhen stock universe...", flush=True)
        frame = study(a.root, a.path, a.market)
        print(f"Completed {len(frame)} cross-universe scenarios.", flush=True)
