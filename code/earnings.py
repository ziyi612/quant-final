"""公告后的经营改善，供 --earnings 使用。

从存档中提取单季扣非净资产收益率、营业利润占营业总收入比例、营业收入同比。
前两项与上年同期相减。按股票和报告期只认首次披露版本，不把后来修订回填。
三个横截面秩的均值再排名。去掉可由旧模型预期收益、板块、对数市值、对数成交额、
对数波动率线性解释的部分。残差标准化后，以原预测截面标准差的一半计入预期收益。
这是合格池上的正交约束，选股和金额优化后仍可能有行业和市值偏离。

开发期比较过量价、行业调整和多种财务指标，最后选择的条件信号存在筛选偏差。
原模型的标签依旧按年份截断，新校准排除穿越 2015 年的标签。价格、财务数据可能
事后修订。独立复验脚本可传入同一快照的后续报告，主数据截止 2025 年底。

重新生成本地输入可运行 python code/earnings.py CACHE --fetch。数据版本见 market_snapshot。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import market_snapshot as ms


FILE = "earnings.npz"
FIELDS = ("q_dt_roe", "q_op_to_gr", "q_sales_yoy")
FACTORS = ("roe_change", "margin_change", "sales_growth")
END = pd.Timestamp("2025-12-31")


def first_reports(raw):
    """忽略公告更晚的版本。迟到的上年数字不会倒填到此前的信号。"""
    x = raw[["code", "q", "day", *FIELDS]].sort_values("day")
    if (x.duplicated(["code", "q", "day"]).any() or x.day.isna().any()
            or np.isinf(x[list(FIELDS)].to_numpy()).any() or x.code.isna().any()):
        raise ValueError("Inconsistent quarterly history")
    x = x.drop_duplicates(["code", "q"], keep="first").reset_index(drop=True)
    quarters = {q: pd.Timestamp(int(q//4), int(3*(q % 4+1)), 1)+pd.offsets.MonthEnd() for q in x.q.unique()}
    x["end"] = x.q.map(quarters)
    if not x.end.lt(x.day).all():
        raise ValueError("Premature financial statement")
    ids = pd.MultiIndex.from_arrays([x.code, x.q-4])
    old = x.set_index(["code", "q"]).reindex(ids).reset_index(drop=True)
    df = x[["code", "end", "day"]].copy()
    for name, target in zip(FIELDS[:2], FACTORS[:2], strict=True):
        df[target] = (x[name]-old[name]).where(old.day < x.day)
    df[FACTORS[2]] = x[FIELDS[2]]
    return df.sort_values(["day", "end", "code"], ignore_index=True)


def extract(cache, fetch=False, end=END):
    with ZipFile(ms.CAPITAL.local(cache, fetch)) as src:
        fields = [ms.lookup(src, name) for name in FIELDS]
        rows = []
        for name in src.namelist():
            if not name.endswith("/pit.data"):
                continue
            a = ms.read_reports(src.read(name))
            r = a[(a["date"] <= int(end.strftime("%Y%m%d"))) & np.isin(a["field"], fields)]
            if not len(r):
                continue
            if not np.isin(r["period"] % 100, [1, 2, 3, 4]).all():
                raise ValueError("Unexpected quarter")
            keys, row = np.unique(r["date"].astype(np.int64)*1_000_000+r["period"], return_inverse=True)
            values = np.full((len(keys), 3), np.nan)
            column = pd.Index(fields).get_indexer(r["field"])
            if len(np.unique(row*3+column)) != len(r):
                raise ValueError("Conflicting same-day records")
            values[row, column] = r["value"]
            period = keys % 1_000_000
            rows.append(pd.DataFrame(values, columns=FIELDS).assign(code=name.split("/")[2],
                        announced=keys//1_000_000, q=period//100*4+period % 100-1))
    data = pd.concat(rows, ignore_index=True)
    data["day"] = pd.to_datetime(data.announced.astype(str), format="%Y%m%d")
    return first_reports(data)


def pack(frame, path, *, cutoff=END):
    names, codes = np.unique(frame.code.to_numpy(dtype="U9"), return_inverse=True)
    if len(names) >= 65536 or frame.day.max() > cutoff:
        raise ValueError("Invalid stock or history count")
    np.savez_compressed(path, names=names, codes=codes.astype(np.uint16), end=frame.end.to_numpy("datetime64[D]"),
                        day=frame.day.to_numpy("datetime64[D]"), values=frame[list(FACTORS)].to_numpy(float))


def read(data, *, file=FILE, cutoff=END):
    with np.load(data/file, allow_pickle=False) as src:
        names, codes, end, day, values = (src[k] for k in ("names", "codes", "end", "day", "values"))
    if (len(set(names)) != len(names) or codes.dtype != np.uint16 or (codes >= len(names)).any()
            or end.shape != day.shape or codes.shape != day.shape or values.shape != (len(day), len(FACTORS))
            or np.isinf(values).any() or not (end < day).all() or not (day <= np.datetime64(cutoff.date())).all()
            or not pd.DatetimeIndex(end).is_quarter_end.all() or not pd.DatetimeIndex(day).is_monotonic_increasing):
        raise ValueError("Damaged earnings file")
    x = pd.DataFrame(values, columns=FACTORS).assign(code=names[codes], day=day, end=end)
    if x.duplicated(["code", "end"]).any():
        raise ValueError("Repeated quarterly disclosure")
    return x


def snapshots(frame, days, codes):
    """只允许之前披露且未过期的最近报告。避免把四月仍有效的三季报过早排除。"""
    days, codes = pd.DatetimeIndex(days), pd.Index(codes)
    if (not len(days) or days.hasnans or not days.is_monotonic_increasing or not days.is_unique
            or not codes.is_unique or not frame.end.lt(frame.day).all()):
        raise ValueError("Misaligned decision calendar")
    x = frame[frame.code.isin(codes) & (frame.day < days[-1])].sort_values(["day", "end"])
    x = x[x.end == x.groupby("code").end.cummax()].copy()
    x["slot"] = days.searchsorted(x.day, side="right")
    x = x.drop_duplicates(["slot", "code"], keep="last")
    ids = np.zeros((len(days), len(codes)), dtype=np.int32)
    ids[x.slot, codes.get_indexer(x.code)] = np.arange(1, len(x)+1)
    np.maximum.accumulate(ids, axis=0, out=ids)
    now = days.to_numpy("datetime64[D]")[:, None]
    empty = np.datetime64("NaT", "D")
    known = np.r_[empty, x.day.to_numpy("datetime64[D]")][ids]
    end = np.r_[empty, x.end.to_numpy("datetime64[D]")][ids]
    valid = ((known < now) & (now-known <= np.timedelta64(190, "D")) & (now-end <= np.timedelta64(252, "D")))
    values = np.vstack([np.full((1, 3), np.nan), x[list(FACTORS)].to_numpy(float)])[ids]
    return np.where(valid[:, :, None], values, np.nan), np.where(valid, known, empty)


def rank(a):
    n = np.maximum(np.isfinite(a).sum(axis=0), 1.)
    z = rankdata(a, axis=0, nan_policy="omit")
    return np.nan_to_num((z-(n+1.)*.5)*np.sqrt(12.)/n)


def residual(raw, score, size, adv, vol, groups, *, project=True):
    """缺失因子按中性对待。无可用基本面数据时退回原评分。"""
    if (raw.shape != (len(score), 3) or not score.shape == size.shape == adv.shape == vol.shape == groups.shape
            or not np.isfinite([score, size, adv, vol]).all() or not (adv > 0.).all() or not (vol >= 0.).all()
            or np.isinf(raw).any() or not np.isin(groups, [0, 1, 2]).all()):
        raise ValueError("Invalid eligible cross-section")
    z = rank(rank(raw).mean(1))
    if project:
        cols = np.column_stack([score, size, np.log(adv), np.log(np.maximum(.0001, vol))])
        cols = (cols-cols.mean(0))/np.maximum(1.e-9, cols.std(0))
        cov = np.column_stack([cols, groups == 0, groups == 1, groups == 2])
        z = z-cov@np.linalg.lstsq(cov, z, rcond=None)[0]
        if np.max(np.abs(cov.T@z))/len(z) > 1.e-8:
            raise ArithmeticError("Unexplained residual exposure")
    return (z-z.mean())/z.std() if z.std() > 1.e-9 else np.zeros_like(score)


def augment(panel, group, reports, *, project=True, strength=.5):
    b, main, mid, fs, prices = panel
    items = sorted(main+mid, key=lambda s: s.index)
    values, known = snapshots(reports, [s.date for s in items], b.codes)
    scores, coverage = {}, []
    for s, v, dates in zip(items, values, known, strict=True):
        if b.dates[s.index] != s.date or (dates >= np.datetime64(s.date.date())).any():
            raise ValueError("Signal precedes disclosure")
        f, mask = fs[s.index], s.eligible
        alpha = f.scores["net"].copy()
        base = alpha[mask]
        r = residual(v[mask], base, s.raw[mask, 1], s.adv[mask], s.volatility[mask], group[mask], project=project)
        alpha[mask] += strength*base.std()*r
        scores[s.index] = replace(f, scores={"net": alpha})
        count = np.isfinite(v[mask]).sum(1)
        coverage.append(dict(signal_date=s.date, eligible=int(mask.sum()), observed=int((count > 0).sum()),
                             all_three=int((count == 3).sum()), added_dispersion=strength*base.std()*r.std()))
    return (b, main, mid, scores, prices), pd.DataFrame(coverage)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    arg.add_argument("--fetch", action="store_true")
    opts = arg.parse_args()
    pack(extract(opts.cache, opts.fetch), opts.data/FILE)
    print(len(read(opts.data)), "quarterly observations")
