"""股票之外的两只场内基金。单位净值、开盘相对价格、历史成交额下界和分红权益。

重建时从 etf_inputs 读取本地源文件。缓存不含绝对报价、逐日成交额或供应商响应。
现金分红与成交价格分开，除息前持有的份额才取得权益。
已下载源文件时在项目根目录执行 python code/funds.py CACHE data
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

CODES = ("518880", "511010")
STARTS = ("2013-07-29", "2013-03-25")


def calendar(data):
    with np.load(data/"history.npz", allow_pickle=False) as a, np.load(data/"market.npz", allow_pickle=False) as b:
        date = pd.DatetimeIndex(a["dates"]).union(pd.DatetimeIndex(b["dates"]))
    if (date.has_duplicates or not date.is_monotonic_increasing or date[-1] != pd.Timestamp("2025-12-31")):
        raise ValueError("Invalid reference calendar")
    return date


def pack(data, raw, dest):
    date = calendar(data)
    out = {"dates": date.to_numpy("datetime64[D]"), "codes": np.array(CODES)}
    frames = []
    for name, start in zip(CODES, STARTS, strict=True):
        x = raw[name].copy()
        if (not date[date >= start].equals(x.index) or not x.traded.all()
                or not (x[["open", "close", "amount"]] > 0).all().all() or not x.dividend.ge(0).all()):
            raise ValueError("Missing ETF observations")
        prior = x.close.shift(1)
        z = pd.DataFrame(index=x.index)
        z["price_return"] = x.close/prior-1
        z["opening"] = x.open/prior
        z["income"] = x.dividend/prior
        z["adv_millions"] = np.floor(x.amount.rolling(20).mean()/1_000_000)
        z["wait"] = 0
        paid = x.dividend.gt(0)
        if not x.payment.notna().equals(paid):
            raise ValueError("Missing payment dates")
        if paid.any():
            z.loc[paid, "wait"] = date.get_indexer(x.payment[paid])-date.get_indexer(x.index[paid])
        frames.append(z.reindex(date).fillna(0.))
    for key in frames[0]:
        out[key] = np.column_stack([f[key] for f in frames])
    np.savez_compressed(dest, **out)


@dataclass
class Series:
    dates: pd.DatetimeIndex
    price: np.ndarray
    opening: np.ndarray
    income: np.ndarray
    wait: np.ndarray
    adv: np.ndarray
    returns: np.ndarray
    traded: np.ndarray

    def align(self, dates):
        ix = self.dates.get_indexer(dates)
        if np.any(ix < 0) or not np.all(np.diff(ix) == 1):
            raise ValueError("Non-contiguous equity calendar")
        return Series(dates, *(x[ix] for x in (self.price, self.opening, self.income, self.wait,
                                               self.adv, self.returns, self.traded)))


def read(data, path=None):
    date = calendar(data)
    with np.load(data/"funds.npz" if path is None else path, allow_pickle=False) as f:
        keys = ("price_return", "opening", "income", "wait", "adv_millions")
        if (set(f.files) != set(keys+("dates", "codes")) or not pd.DatetimeIndex(f["dates"]).equals(date)
                or not np.array_equal(f["codes"], CODES)):
            raise ValueError("Inconsistent fund cache")
        x = [f[k] for k in keys]
    growth, op, inc, wait, adv = x
    active = np.column_stack([date >= t for t in STARTS])
    later = np.vstack([np.zeros(2, bool), active[:-1]])
    if (any(a.shape != (len(date), 2) or not np.isfinite(a).all() for a in x)
            or (growth <= -1).any() or (growth[~later] != 0).any()
            or (op[later] <= 0).any() or (op[~later] != 0).any()
            or (inc[:, 0] != 0).any() or (inc < 0).any() or (inc[~later] != 0).any()
            or (wait < 0).any() or not np.array_equal(inc > 0, wait > 0)
            or (wait != np.floor(wait)).any() or (wait+np.arange(len(date))[:, None] >= len(date)).any()
            or (adv < 0).any() or (adv != np.floor(adv)).any() or (adv[active.cumsum(0) < 20] != 0).any()):
        raise ValueError("Invalid fund quotes, capacity or distributions")
    price = np.cumprod(1+growth, axis=0)
    return Series(date, price, op, inc*np.vstack([np.ones(2), price[:-1]]), wait.astype(int),
                  adv*1000., growth+inc, active)


def tail_multiplier(equity, funds, fee):
    """用全体合格股等权收益最低的 5% 交易日考察同时损失，三个期限覆盖往返费用才投票。"""
    if (funds.shape != (252, 2) or equity.shape != (252,) or not np.isfinite(funds).all()
            or not np.isfinite(equity).all() or (funds <= -1).any() or not 0 <= fee < 1):
        raise ValueError("Invalid history for risk comparison")
    worst = np.argsort(equity, kind="stable")[:int(np.ceil(len(equity)*.05))]
    stress = -equity[worst].mean()
    reduction = np.clip(-funds[worst].mean(0)/stress, 0., 1.) if stress > 0 else np.ones(2)
    votes = [np.prod(1+funds[-n:], axis=0)*(1-fee) > 1+fee for n in (63, 126, 252)]
    return np.mean(votes, axis=0)*(1-reduction)


def append(panel, series):
    """股票内的排名、仓位和留仓规则保持不变。基金不进入股票候选池。"""
    b, ss, mid, fs, px = panel
    f = series.align(b.dates)
    codes = np.asarray(getattr(series, "symbols", [name+".SH" for name in CODES]))
    if np.intersect1d(codes, b.codes).size:
        raise ValueError("Duplicate instrument")
    frames = dict(b.frames)
    for name, v in dict(close=f.price, vol=f.traded.astype(np.int8), adj_factor=np.ones_like(f.price),
                        is_st=np.zeros_like(f.traded)).items():
        frames[name] = pd.DataFrame(np.column_stack([b.frames[name].to_numpy(), v]), index=f.dates,
                                    columns=np.r_[b.codes, codes])
    nat = np.full(2, np.datetime64("NaT", "D"))
    wide = replace(b, codes=np.r_[b.codes, codes], marks=np.column_stack([b.marks, f.price]),
                   frames=frames, out=np.r_[b.out, nat], ipo=np.r_[b.ipo, nat])
    aug, prices = {}, {}
    def extend(s):
        i = s.index
        if i+2 >= len(b.dates) or i < 252 or b.dates[i] != s.date:
            raise ValueError("Bad fund schedule")
        if i in fs:
            src = fs[i]
            aug[i] = replace(src, scores={name: np.r_[v, 0., 0.] for name, v in src.scores.items()})
        dt = b.dates[i+2]
        op, flags = px[dt]
        prices[dt] = np.r_[op, f.opening[i+2]], (None if flags is None else np.r_[flags, f.traded[i+2]])
        return replace(s, eligible=np.r_[s.eligible, False, False], adv=np.r_[s.adv, f.adv[i]],
                       volatility=np.r_[s.volatility, f.returns[i-62:i+1].std(0, ddof=1)],
                       z=np.pad(s.z, ((0, 2), (0, 0))), raw=np.pad(s.raw, ((0, 2), (0, 0))))
    return (wide, list(map(extend, ss)), list(map(extend, mid)), aug, prices), f


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import etf_inputs

    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("data", type=Path)
    args = arg.parse_args()
    with TemporaryDirectory(dir=args.data) as folder:
        path = Path(folder)/"funds.npz"
        pack(args.data, etf_inputs.load(args.cache), path)
        read(args.data, path)
        path.replace(args.data/"funds.npz")
