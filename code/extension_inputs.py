"""9 月 24 日收盘后的独立数据增量。python code/extension_inputs.py CACHE --fetch。

固定快照和来源说明
https://huggingface.co/datasets/qinglengfengbao/ashare-market-base/tree/9000debd4042a5438a97e1b3a323156407213b55
股票日线仅扩展原 5412 个代码，不依据现行股票名单重建历史。历史成交状态
差异集中在终止上市的旧代码。核查边界日仍在册股票的成交、ST 和复权收益。
当日无有效成交时价格估值冻结，恢复交易时才反映除权。登记终止后不再交易。

原市值档案截至 9 月 30 日。该月末仍用实测总市值，以后用其隐含总股本乘以当期价格，
不以流通市值替代。延续前次已知的账面和盈利总额。三季报披露后才按前一交易日
市净率、市盈率及当日收盘价更新。财报修订、股本变动和不同时点口径仍可能影响结果。
ETF、逆回购使用 forward_assets 的公开报价接口。增量文件只保留复算所需的衍生输入。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import forward_assets as assets
import funds
import market_snapshot as source
import pressure
import repo_inputs
import resilience_inputs as ri
import snapshot_forward as snap


END = pd.Timestamp("2026-12-10")
SHARES_DATE = pd.Timestamp("2026-09-30")
FILE = "continuation.npz"
REVISION = "9000debd4042a5438a97e1b3a323156407213b55"
BASE = "https://huggingface.co/datasets/qinglengfengbao/ashare-market-base/resolve/"+REVISION+"/base/"
ARCHIVES = {
    "adj_factor": (737338, "021a6c8ae9f044881f8ff0f70bad4a3f6464f23d04fc3df7aadae55963ef08b8"),
    "daily": (288733817, "2cb5bdafc18f7c690e1fdb1bcfcf4d342a6dbc73d5c42df64dd21e2ad5f4a363"),
    "fundamentals": (28701900, "261a3b748c8389afa280300fb77cae6b336c96cace57a7fb5e32b0516c18ca64"),
    "stock_basic": (88722, "01c7faf3660dd5cf696d428919e3ddcfaab597e3890fd40a7aeefcae2cee4036"),
    "trade_calendar": (21347, "8d1a2869c3ae41ee6b690794c267dd7e7e55bdf688052530a6b4a72290d05a06"),
    "valuation": (315908654, "e94d2590d8d408d99b20cac2add32422325bd459cf553e192a9ba12bbc7c9e63"),
}
HASHES = {
    "em0_518880": "a83c0a5ab547ac8099a27943e1f52656a979f1e3dc996c0984e5955fae87d21f",
    "em2_518880": "a83c0a5ab547ac8099a27943e1f52656a979f1e3dc996c0984e5955fae87d21f",
    "em0_511010": "306f8178f99b14b27fe69db86fce321b0e91f2931aeb28fa07c0855c8170aa80",
    "em2_511010": "6f2e0b45466e992d0e40bdd40db05d542f0fa897e5a4897d05f5a3be6e1e54d3",
    "qq_518880": "920b24c874dddf0ba68bc74dbbb57c085c34a26410b9313f65133abcef86049a",
    "qq_204001": "2107c39608c277c325119c93c4334474cfdc2364bb50e20035cbf2894c4cb5e2",
    "qq_204002": "c1ee8046e7c41d5f65aceee2322b936756b2775575947350094df9a078d39957",
    "qq_204003": "b3b9d5bff45f7f0f791c338594fb59b90eb839872cfd04de4a93ad843f392519",
    "qq_511010": "062b8c2423ff28208aaf4c4a837eff176a0d14301eae1a14fd82e4058be3ee9a",
    "qq_204004": "9a0e89a8a1f8c5f195dbe88989dad555b3f42a7a557ecb8e9dcb95a13195dfa1",
    "qq_204007": "76042bd463012c4eba076c3aceb7c55db13f914f42d0f08577fed4e82812b829"
}


def schedule(days):
    regular, mid = snap.calendar(days[days <= snap.END])
    months = pd.date_range("2026-10-01", END, freq="MS")
    first = days[days.searchsorted(months)-1]
    extra = days[days.searchsorted(months[:-1]+pd.Timedelta(days=14), side="right")-1]
    if (not days.is_unique or not days.is_monotonic_increasing or days.hasnans or days[-1] != END
            or len(days) != 480 or days[431] <= snap.END or first[0] != SHARES_DATE
            or not first.to_period("M").equals(months.to_period("M")-1)
            or not extra.to_period("M").equals(months[:-1].to_period("M"))
            or not (np.diff(days.get_indexer(first.union(extra))) >= 2).all()
            or days.get_loc(first[-1])+2 >= len(days)):
        raise ValueError("Missing follow-up rebalance")
    return regular.append(first), mid.append(extra)


def read_sources(cache, name, fetch, where=None, columns=None):
    import pyarrow.parquet as pq
    path = source.Archive(BASE+name+".parquet", *ARCHIVES[name]).local(cache, fetch)
    return pq.read_table(path, filters=where, columns=columns, use_threads=False).to_pandas()


def observe(prices, factors, traded):
    if (prices.ndim != 2 or not prices.shape == factors.shape == traded.shape or traded.dtype != bool
            or not (factors > 0.).all() or not np.isfinite(factors).all()
            or not (prices[traded] > 0.).all() or not np.isfinite(prices[traded]).all()):
        raise ValueError("Invalid ex-rights history")
    mark = pd.DataFrame(np.where(traded, prices*factors, np.nan)).ffill().to_numpy()
    previous = np.full_like(mark, np.nan)
    # 除权参考价先按报价单位还原到分，再算涨跌幅与开盘比价。
    previous[1:] = np.round(mark[:-1]/factors[1:], 2)
    growth = np.divide(prices, previous, out=np.ones_like(mark), where=traded & (previous > 0.))
    return previous, growth-1.


def reported_dates(reports, codes):
    selected = reports[pd.to_datetime(reports.stat_date).eq(SHARES_DATE)].set_index("stock_code")
    if not selected.index.is_unique or selected.empty or selected.pub_date.isna().any():
        raise ValueError("Missing or duplicate quarterly filings")
    pub = pd.to_datetime(selected.pub_date, errors="raise").reindex(codes)
    if pub.notna().sum() == 0 or (pub <= SHARES_DATE).any() or (pub > END).any():
        raise ValueError("No eligible issuers or an invalid disclosure date")
    return pub.to_numpy("datetime64[D]")


def delayed_ratios(dates, releases, prior_mv, prior_ratio, current_mv, close, old_close, old_ratio):
    """尚未披露新报表时沿用旧报表总额。披露后只用前一收盘已知的估值。"""
    if (not current_mv.shape == close.shape == old_close.shape == old_ratio.shape == (len(dates), len(releases))
            or not prior_mv.shape == prior_ratio.shape == releases.shape or releases.dtype.kind != "M"
            or ((~np.isnat(releases)) & (releases <= SHARES_DATE.to_datetime64())).any()
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError("Invalid release dates or valuation fields")
    disclosed = dates.to_numpy()[:, None] > releases
    kept = np.divide(prior_ratio, prior_mv, out=np.full_like(prior_mv, np.nan, dtype=float),
                     where=(prior_mv > 0.) & (prior_ratio > 0.))
    change = np.divide(close, old_close, out=np.full_like(close, np.nan, dtype=float), where=old_close > 0.)
    value = np.where(disclosed, old_ratio*change, current_mv*kept)
    return np.where((value > 0.) & (current_mv > 0.) & np.isfinite(value), value, np.nan)


def securities(codes, previous, meta):
    if (not meta.index.is_unique or not codes.is_unique or not codes.isin(meta.index).all()
            or previous.shape != (len(codes),) or meta.ipo_date.isna().any()):
        raise ValueError("Incomplete security master")
    ipo = pd.to_datetime(meta.ipo_date)
    out = pd.to_datetime(meta.out_date)
    required = (ipo <= END-pd.Timedelta(days=365)) & (out.isna() | (out > snap.END))
    if not meta.index[required].isin(codes).all():
        raise ValueError("Missing seasoned stock")
    dates = out.loc[codes].to_numpy("datetime64[D]")
    if ((dates <= np.datetime64(snap.END.date())) & np.isnat(previous)).any():
        raise ValueError("Inconsistent pre-existing delisting")
    new = np.where(np.isnat(previous) & (dates <= np.datetime64(END.date())), dates, np.datetime64("NaT"))
    return new, np.where(np.isnat(new), previous, new)


def capitalization(cache, tickers, close, indices, fetch):
    with ZipFile(source.CAPITAL.local(cache, fetch)) as z:
        date = source.calendar(z)
        cutoff = date.get_loc(SHARES_DATE)
        mv = np.array([source.column(z, t, "total_mv", len(date))[cutoff] for t in tickers])
        price = np.array([source.column(z, t, "close", len(date))[cutoff] for t in tickers])
    valid = (mv > 0.) & (price > 0.)
    known = valid & (close[indices[0]] > 0.)
    if known.sum() < 5000 or (np.abs(price[known]-close[indices[0], known]) > .011).any():
        raise ValueError("Inconsistent share count reference price")
    shares = np.divide(mv, price, out=np.full_like(mv, np.nan), where=valid)
    estimate = shares*close[indices]
    estimate[0] = np.where(valid, mv, np.nan)
    return estimate


def instruments(data, cache, days, fetch):
    def prices(kind, code):
        return assets.prices(cache, kind, code, fetch, stamp="20261210", count=470, digests=HASHES, last=END)

    new = days[days > snap.END]
    old = days[(days >= "2026") & (days <= snap.END)]
    with np.load(data/assets.FILE, allow_pickle=False) as src:
        prior = {k: src[k] for k in ("change", "opening", "capacity", "rates")}
    extra = []
    for j, code in enumerate(funds.CODES):
        x, y, other = (prices(kind, code) for kind in ("em0", "em2", "qq"))
        if (not x.index.equals(y.index) or not x.index.equals(other.index)
                or not x[["open", "close", "volume"]].equals(other[["open", "close", "volume"]])
                or not x.index[x.index > snap.END].equals(new)
                or (y.close/x.close).pct_change().abs().loc[new].gt(.0001).any()):
            raise ValueError("Fund quote or distribution mismatch")
        values = pd.DataFrame(dict(change=x.close/x.close.shift()-1., opening=x.open/x.close.shift(),
                                   capacity=np.floor(x.amount.rolling(20).mean()/1.e6)))
        for key in values:
            np.testing.assert_array_equal(values.loc[old, key], prior[key][:, j])
        extra.append(values.loc[new])
    rates = []
    for j, code in enumerate(repo_inputs.CODES):
        x = prices("qq", code)
        if not x.index[x.index > snap.END].equals(new):
            raise ValueError("Missing cash session")
        np.testing.assert_array_equal(x.loc[old, "open"], prior["rates"][:, j])
        rates.append(x.loc[new, "open"])
    fields = {"fund_"+key: np.column_stack([f[key] for f in extra]) for key in extra[0]}
    return dict(**fields, rates=np.column_stack(rates))


def build(data, cache, fetch):
    panel, group, *_ = snap.load(data)[0]
    b = panel[0]
    folder = cache/"extension-20261210"
    with np.load(data/snap.FILE, allow_pickle=False) as src:
        old = {k: src[k] for k in src.files}
    past = pd.DatetimeIndex(old["days"])
    tickers = old["codes"]
    codes = pd.Index([s[:6] for s in tickers])
    if not np.array_equal(tickers, b.codes):
        raise ValueError("Unexpected prior stock list")
    cal = read_sources(folder, "trade_calendar", fetch)
    days = pd.DatetimeIndex(cal.loc[cal.is_trading_day & cal.date.between(past[0], END), "date"])
    regular, mid = schedule(days)
    signals = regular.union(mid)
    dates = signals[signals > snap.END]
    ix = days.get_indexer(dates)
    start = len(past)
    if not days[:start].equals(past):
        raise ValueError("Overlapping calendars disagree")
    meta = read_sources(folder, "stock_basic", fetch).set_index("stock_code")
    new_out, out = securities(codes, old["out"], meta)
    if not np.array_equal(meta.loc[codes, "exchange"].to_numpy(), np.char.lower(np.char.partition(tickers, ".")[:, 2])):
        raise ValueError("Conflicting venue membership")
    where = [("date", ">=", days[0].to_pydatetime()), ("date", "<=", END.to_pydatetime())]
    quotes = read_sources(folder, "daily", fetch, where)
    prices = read_sources(folder, "valuation", fetch, where,
                          ["stock_code", "date", "turn", "pe_ttm", "pb_mrq", "is_st"])
    if (not quotes[["stock_code", "date"]].equals(prices[["stock_code", "date"]])
            or quotes.duplicated(["date", "stock_code"]).any() or prices.is_st.isna().any()):
        raise ValueError("Repeated or mismatched prices")

    def matrix(frame, key):
        return frame.pivot(index="date", columns="stock_code", values=key).reindex(index=days, columns=codes)

    op, high, low, close, amount, volume = (matrix(quotes, k).to_numpy() for k in
                                           ("open", "high", "low", "close", "amount", "volume"))
    st = matrix(prices, "is_st").eq(True).to_numpy(dtype=float)
    turnover = matrix(prices, "turn").to_numpy()
    live = (days.to_numpy()[:, None] >= b.ipo) & ~(days.to_numpy()[:, None] >= out)
    if (not np.array_equal(np.isfinite(close[start:]), live[start:])
            or ((volume[start:] > 0.) != (amount[start:] > 0.)).any()):
        raise ValueError("Missing stock record or ambiguous suspension")
    trades = (volume > 0.) & (amount > 0.) & live
    if (not (low[trades] > 0.).all() or not (high[trades] >= np.maximum(op, close)[trades]).all()
            or not (low[trades] <= np.minimum(op, close)[trades]).all() or not (turnover[trades] >= 0.).all()):
        raise ValueError("Incomplete OHLC or turnover inputs")
    adj = read_sources(folder, "adj_factor", fetch)
    if adj.duplicated(["stock_code", "ex_date"]).any():
        raise ValueError("Duplicate adjustment event")
    # 只从生效日向后填充，保留样本初始日之前的最后一个因子。
    rows = adj[adj.ex_date < days[0]].sort_values("ex_date").drop_duplicates("stock_code", keep="last")
    adj = pd.concat([rows.assign(ex_date=days[0]-pd.Timedelta(days=1)), adj[adj.ex_date >= days[0]]])
    factors = adj.pivot(index="ex_date", columns="stock_code", values="back_factor").reindex(columns=codes)
    factors = factors.reindex(days.union(factors.index)).ffill().reindex(days).fillna(1.).to_numpy()
    previous, returns = observe(close, factors, trades)
    active = np.isnat(old["out"])
    status, capacity = ri.trading([op, high, low, amount, turnover, volume, st])
    status[~trades], capacity[~trades] = 0, 0
    np.testing.assert_array_equal(status[:start, active], old["status"][:, active])
    np.testing.assert_allclose(returns[253:start, active], old["returns_e8"][:, active]*1.e-8,
                               rtol=0., atol=5.01e-7)
    if ((previous[start:] <= 0.) | ~np.isfinite(previous[start:]))[trades[start:]].any():
        raise ValueError("Missing prior tradable mark")
    status[:start], capacity[:start] = old["status"], old["capacity"]
    scaled = np.rint(returns[start:]*1.e6)*100.
    if (not np.isfinite(scaled).all() or (scaled <= -1.e8).any()
            or scaled.max() > np.iinfo(np.int32).max):
        raise ValueError("Invalid follow-up returns")
    change = np.vstack([old["returns_e8"], scaled])*1.e-8
    quoted = np.vstack([old["quoted"], close[start:] > 0.])
    denominator = np.where(trades, previous, np.nan)
    sell = pressure.screens((op-close)/denominator, (high-low)/denominator, ix)
    opening = np.divide(op[ix+2], denominator[ix+2], out=np.full_like(op[ix+2], np.nan),
                        where=denominator[ix+2] > 0.)
    amt = pd.DataFrame(np.where(trades, amount/1000., np.nan))
    adv = amt.rolling(20, min_periods=20).mean().to_numpy()[ix]
    mv = capitalization(cache, tickers, close, ix, fetch)
    reports = read_sources(folder, "fundamentals", fetch, columns=["stock_code", "stat_date", "pub_date"])
    releases = reported_dates(reports, codes)
    ratios = []
    for k, field in (("pb", "pb_mrq"), ("pe", "pe_ttm")):
        ratio = matrix(prices, field).to_numpy()[ix-1]
        ratios.append(delayed_ratios(dates, releases, old["total_mv"][-1], old[k][-1],
                                     mv, close[ix], close[ix-1], ratio))
    pb, pe = ratios
    profiles = []
    for g in range(3):
        ids = np.flatnonzero(group == g)
        section = slice(ids[0], ids[-1]+1)
        part = snap.update(b, section, days, out, change, quoted, status, opening, sell, mv, pb, pe,
                           adv, regular[regular > snap.END], mid[mid > snap.END], estimates=turnover)
        profiles.append(part)
    print("Market data validated", len(days)-start, int(active.sum()), int(np.sum(~np.isnat(new_out))),
          int((live[start:] & ~trades[start:]).sum()), flush=True)
    return dict(days=days[start:].to_numpy("datetime64[D]"), out=new_out, status=status[start:],
                capacity=capacity[start:], quoted=quoted[start:], returns_e8=scaled.astype(np.int32),
                open_ratio=opening, pressure=sell, adv=adv, total_mv=mv, pb=pb, pe=pe,
                profiles=np.array(profiles), announced=releases, **instruments(data, folder, days, fetch))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    args = cli.parse_args()
    values = build(args.data, args.cache, args.fetch)
    np.savez_compressed(args.data/FILE, **values)
