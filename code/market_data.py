"""课程宽表与精简的离线输入。运行回测无需原始目录或联网。

用原始数据重建快照
    python code/market_data.py source_csv_dir data/market.npz
原始金额单位为千元，总市值单位为万元。日行情保留原精度，估值只在月末读取。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DAILY = ("close", "adj_factor", "amount", "is_st", "vol")
MONTHLY = ("pb", "total_mv", "pe_ttm")


# 永久标识只用于对齐。交易和股本查询使用当日实际生效的代码，不把回填的历史当作第二只证券。
# https://static.cninfo.com.cn/finalpage/2018-12-24/1205685040.PDF#page=35
# https://static.cninfo.com.cn/finalpage/2019-12-16/1207164397.PDF#page=1
# https://static.sse.com.cn/cs/zhs/scfw/gg/ssgs/2011-03-09/601607_2010_n.pdf#page=197
# https://static.cninfo.com.cn/finalpage/2025-02-07/1222485220.PDF#page=2
CODE_CHANGES = {
    "sz.302132": ("sz.300114", "2025-02-17"),
    "sz.001872": ("sz.000022", "2018-12-26"),
    "sz.001914": ("sz.000043", "2019-12-16"),
    "sh.601607": ("sh.600849", "2010-03-05"),
}
PERMANENT = {old: new for new, (old, day) in CODE_CHANGES.items()}


# https://www.szse.cn/aboutus/trends/conference/t20200821_580925.html
# https://www.szse.cn/disclosure/notice/general/t20200710_579459.html
REFORM = pd.Timestamp("2020-08-24")
OLD_EXIT = ("300216.SZ", "300156.SZ", "300090.SZ")


def wide_bands(codes):
    """返回改革前后的 20% 板块标志。改革前已进入退市整理期的三只股票沿用 10%。"""
    star = np.char.startswith(codes, "688") | np.char.startswith(codes, "689")
    growth = np.char.startswith(codes, "30") & np.char.endswith(codes, ".SZ")
    old_exit = np.isin(codes, OLD_EXIT)
    return star, star | (growth & ~old_exit), old_exit


def auction_bands(codes):
    """兼容原有三列沪深接口。新撮合另取一列北交所标志。"""
    return (*wide_bands(codes), np.char.endswith(codes, ".BJ"))


def price_limits(bands, day, st, cfg):
    """沿用日线涨跌停代理。改革后创业板风险警示股也用宽限幅，过渡期例外仍按 10%。"""
    after = int(day >= REFORM)
    narrow = st & ~bands[2] if after else st
    common = np.where(bands[after], cfg["star_limit_proxy"],
                      np.where(narrow, cfg["st_limit_proxy"], cfg["mainboard_limit_proxy"]))
    # 北交所 3.3.11。和沪深一样，限价判断预留 0.2 个百分点，不能模拟排队。
    # https://www.bse.cn/jygl_list/200010919.html
    return np.where(bands[3], .298, common) if len(bands) == 4 else common


def listed_as(symbol, day):
    """旧代码用到生效日前一日。日期采用数据库中的 YYYY-MM-DD 格式。"""
    if symbol not in CODE_CHANGES:
        return symbol
    old, effective = CODE_CHANGES[symbol]
    return old if day < effective else symbol


def source_codes(symbol):
    return (CODE_CHANGES[symbol][0], symbol) if symbol in CODE_CHANGES else (symbol,)


def dated_rows(db, query, symbol, *params):
    """首列为日期。限用当时的证券代码，决不以另一代码的重复行情填补缺口。"""
    if symbol not in CODE_CHANGES:
        return db.execute(query, (symbol, *params)).fetchall()
    return [row for source in source_codes(symbol) for row in db.execute(query, (source, *params))
            if source == listed_as(symbol, row[0])]


@dataclass
class Bundle:
    frames: dict[str, pd.DataFrame]
    dates: pd.DatetimeIndex
    codes: np.ndarray
    adjusted: pd.DataFrame
    marks: np.ndarray
    ipo: np.ndarray
    out: np.ndarray
    names: dict[str, str]
    benchmark: pd.Series
    manifest: list[dict]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path) -> dict:
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def month_ends(dates: pd.DatetimeIndex) -> np.ndarray:
    return np.flatnonzero(~dates.to_period("M").duplicated(keep="last"))


def read_benchmark(path: Path, dates: pd.DatetimeIndex) -> np.ndarray:
    b = pd.read_csv(path, dtype={"code": str})
    if "code" in b and not b.code.isin(["sh.000300", "000300.SH", "000300"]).all():
        raise ValueError("Expected the CSI 300 price index")
    s = pd.Series(b.close.to_numpy(dtype=float), index=pd.to_datetime(b.date))
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered benchmark dates")
    window = s.loc[dates[0]:dates[-1]]
    if not window.index.equals(dates):
        raise ValueError("Stock and benchmark trading calendars differ")
    return window.to_numpy()


def read_csv_inputs(root: Path, benchmark: Path | None = None,
                    pe: Path | None = None) -> tuple[dict, list]:
    fields, manifest = {}, []
    for name in DAILY + MONTHLY:
        path = pe if name == "pe_ttm" and pe is not None else root / f"{name}_sh.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream))
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate CSV column in {path.name}")
        x = pd.read_csv(path, index_col=0, parse_dates=True)
        if name == "close":
            dates, codes = x.index, x.columns
            if not isinstance(dates, pd.DatetimeIndex) or dates.has_duplicates or not dates.is_monotonic_increasing:
                raise ValueError("Invalid daily calendar")
            ends = month_ends(dates)
        elif not x.index.equals(dates) or not x.columns.equals(codes):
            raise ValueError(f"Misaligned dates or codes in {path.name}")
        v = x.to_numpy(dtype=float)
        if np.isinf(v).any():
            raise ValueError(f"Nonfinite data in {path.name}")
        if name == "vol":
            # The only volume test is strictly positive volume.
            v = v > 0
        elif name == "is_st":
            if not np.isin(v[np.isfinite(v)], [0, 1]).all():
                raise ValueError("Invalid ST indicators")
            v = np.where(np.isnan(v), -1, v).astype(np.int8)
        elif name in MONTHLY:
            v = v[ends]
        fields[name] = v.T.copy()
        manifest.append(describe(path))
    meta_path = root / "sse_stock_basic.csv"
    meta = pd.read_csv(meta_path, dtype={"code": str})
    meta.index = meta.code.str.removeprefix("sh.") + ".SH"
    if meta.index.has_duplicates or not codes.isin(meta.index).all():
        raise ValueError("Missing or duplicate security metadata")
    meta = meta.loc[codes]
    end = pd.to_datetime(meta.outDate, errors="raise")
    benchmark = benchmark or root / "csi300_daily.csv"
    fields.update(dates=dates.to_numpy(dtype="datetime64[D]"), codes=codes.to_numpy(dtype=str),
                  names=meta.code_name.fillna("").to_numpy(dtype=str),
                  ipo=pd.to_datetime(meta.ipoDate).to_numpy(dtype="datetime64[D]"),
                  out=end.where(end <= dates[-1]).to_numpy(dtype="datetime64[D]"),
                  benchmark=read_benchmark(benchmark, dates))
    return fields, manifest + [describe(meta_path), describe(benchmark)]


def adjusted_prices(frames, *, legacy=False):
    """无成交时沿用最近成交日的复权价格。复牌才将新价格和新复权因子一起计价。

    停牌时行情可能重复前收盘价，而送转等事件已更新复权因子。两者直接相乘
    可能先制造虚增再在复牌日冲销。没有任何成交记录前保留缺失，不向前回填。
    """
    close, factor = frames["close"], frames["adj_factor"]
    valid = close.gt(0) & factor.gt(0)
    if not legacy:
        valid &= frames["vol"].gt(0)
    return (close*factor).where(valid).ffill()


def load_bundle(cfg: dict) -> Bundle:
    root = Path(cfg["data_dir"])
    path = root / "market.npz"
    benchmark = cfg.get("benchmark_path")
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        manifest = [describe(path)]
    else:
        arrays, manifest = read_csv_inputs(root, benchmark)
    calendar = pd.DatetimeIndex(arrays["dates"], name="date")
    codes = arrays["codes"]
    if (calendar.empty or calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing
            or len(np.unique(codes)) != len(codes)):
        raise ValueError("Invalid trading dates or duplicate securities")
    if any(arrays[k].shape != codes.shape for k in ("ipo", "out", "names")) or np.isnat(arrays["ipo"]).any():
        raise ValueError("Invalid metadata")
    selection = calendar.slice_indexer(cfg["warmup_start"], cfg["backtest_end"])
    dates = calendar[selection]
    if len(dates) == 0 or dates[-1].to_period("M") != pd.Period(cfg["backtest_end"], "M"):
        raise ValueError("Requested backtest is outside the stock sample")
    ends = month_ends(calendar)
    if dates[-1] not in calendar[ends]:
        raise ValueError("End the sample on a complete calendar month")
    frames = {}
    for name in DAILY + MONTHLY:
        index = calendar[ends] if name in MONTHLY else calendar
        values = arrays.pop(name).T
        if values.shape != (len(index), len(codes)) or np.isinf(values).any():
            raise ValueError(f"Invalid dimensions or values for {name}")
        f = pd.DataFrame(values, index=index, columns=codes)
        if name == "is_st":
            f = f.mask(f < 0)
        frames[name] = f.reindex(dates) if name in MONTHLY else f.iloc[selection]
    adjusted = adjusted_prices(frames, legacy=cfg.get("legacy_limits", False))
    marks = adjusted.fillna(0.0).to_numpy()
    if benchmark is not None and path.is_file():
        values = read_benchmark(benchmark, dates)
        manifest.append(describe(benchmark))
    else:
        values = arrays["benchmark"][selection]
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid benchmark close")
    bm = pd.Series(values, index=dates, name="benchmark_close")
    return Bundle(frames, dates, codes, adjusted, marks, arrays["ipo"], arrays["out"],
                  dict(zip(codes, arrays["names"])), bm, manifest)


def quote_audit(root: Path, data_dir: Path, params: dict):
    """按成交日独立检查连续估值，用重合部分对比两套日收益。仅作事后检查。"""
    b = load_bundle(dict(params, data_dir=data_dir))
    quotes = b.frames["close"].to_numpy()
    factor = b.frames["adj_factor"].to_numpy()
    active = (b.frames["vol"].to_numpy() > 0) & (quotes > 0) & (factor > 0)
    product = quotes*factor
    # 有成交即按对应的复权价格计价。没有成交则复制上期值，首日未知记为无持仓价值。
    np.testing.assert_allclose(b.marks[active], product[active], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(b.marks[0, ~active[0]], 0.)
    np.testing.assert_array_equal(b.marks[1:][~active[1:]], b.marks[:-1][~active[1:]])
    old = adjusted_prices(b.frames, legacy=True).to_numpy()
    change = (~active[1:] & np.isfinite(old[1:]) & (old[:-1] > 0) & (old[1:] != old[:-1]))
    days, cols = np.nonzero(change)
    events = []
    for prev, j in zip(days, cols):
        i = prev+1
        future = np.flatnonzero(active[i:, j])
        resume = i+future[0] if len(future) else None
        reference = b.marks[prev, j]
        events.append({"date": b.dates[i], "code": b.codes[j], "close": quotes[i, j],
                       "previous_factor": factor[prev, j], "new_factor": factor[i, j],
                       "legacy_return": old[i, j]/old[prev, j]-1,
                       "traded_return": b.marks[i, j]/reference-1 if reference else np.nan,
                       "resume_date": b.dates[resume] if resume is not None else pd.NaT,
                       "resume_return": b.marks[resume, j]/reference-1 if resume is not None and reference else np.nan})
    pd.DataFrame(events).to_csv(root/"suspension_marks.csv", index=False, float_format="%.12g")
    with np.load(data_dir/"history.npz", allow_pickle=False) as archive:
        days, a, c = np.intersect1d(archive["dates"], b.dates.to_numpy("datetime64[D]"), return_indices=True)
        names, x, y = np.intersect1d(archive["sh_codes"], b.codes, return_indices=True)
        if not len(names) or len(days) < 2 or (np.diff(a) != 1).any() or (np.diff(c) != 1).any():
            raise ValueError("Nonconsecutive quote comparison")
        old_window = old[np.ix_(c, y)]
        new_window = b.marks[np.ix_(c, y)]
        raw = archive["sh_returns_e8"][np.ix_(x, a[1:])].T/1e8
        same = ((a[1:, None] > archive["sh_first"][x]) & (a[1:, None] <= archive["sh_last"][x])
                & (new_window[:-1] > 0) & (old_window[:-1] > 0))
    before = old_window[1:][same]/old_window[:-1][same]-1
    after = new_window[1:][same]/new_window[:-1][same]-1
    if not len(before) or not np.isfinite([before, after]).all():
        raise ValueError("Missing overlapping prices")
    # 采用共同可比记录。两库对股份变动的处理不同，不拿已知的价差倒推交易规则。
    # 例如 600610 停牌期间每十股追送一股，复牌价格收益和持有人总收益存在差别。
    # https://static.cninfo.com.cn/finalpage/2015-11-10/1201760407.PDF#page=30
    errors = np.column_stack([abs(v-raw[same]) for v in (before, after)])
    report = {"passed": True, "untraded_changes": len(events), "matched_observations": len(before),
              "legacy_over_100bp": int((errors[:, 0] > .01).sum()),
              "current_over_100bp": int((errors[:, 1] > .01).sum())}
    i, j = np.where(same)
    review = pd.DataFrame({"date": days[i+1], "code": names[j], "archive": raw[same],
                           "legacy": before, "traded": after})
    review.loc[errors.max(axis=1) > .01].to_csv(root/"quote_discrepancies.csv", index=False, float_format="%.12g")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--pe", type=Path)
    args = parser.parse_args()
    inputs, _ = read_csv_inputs(args.source, pe=args.pe)
    np.savez_compressed(args.destination, **inputs)
    print(describe(args.destination))
