"""三市共用交易账户。所有分数和现金目标在观察日收盘后确定。"""
from dataclasses import replace

import numpy as np
import pandas as pd

import ownership
from adaptive import centered_rank
from market_data import Bundle

MARKETS = ("sh", "sz", "chinext")


def quota(score, eligible, held, n, buffer_multiple, *, group):
    """先留仓再补位，任一市场的目标只数不超过总目标的一半。"""
    if (n < 2 or group.shape != eligible.shape or not np.isin(group, np.arange(len(MARKETS))).all()
            or not np.isfinite(score[eligible]).all()):
        raise ValueError("Invalid score, group or size")
    ids = np.flatnonzero(eligible)
    order = ids[np.argsort(-score[ids], kind="stable")]
    keep = order[:int(np.ceil(n*buffer_multiple))]
    keep = keep[held[keep]]
    candidates = np.r_[keep, order[~np.isin(order, keep)]]
    accepted = np.zeros(len(candidates), bool)
    for k in range(len(MARKETS)):
        accepted[np.flatnonzero(group[candidates] == k)[:n//2]] = True
    return candidates[accepted][:n]


def auction(b, date, row):
    relative, flags = row
    if flags is None:
        # 与 settlement.replay 对没有单独状态位的沪市报价处理相同。
        st = b.frames["is_st"].loc[date].to_numpy() == 1
        traded = b.frames["vol"].loc[date].to_numpy() > 0
        flags = np.where(traded, 1+2*st, 0)
    if relative.shape != (len(b.codes),) or flags.shape != relative.shape:
        raise ValueError("Unaligned quotes")
    return relative, flags


def merge(panels, *, markets=MARKETS):
    if markets not in (MARKETS, MARKETS[:2]):
        raise ValueError("Invalid stock exchanges")
    books, regular, mid, forecasts, prices = zip(*panels, strict=True)
    dates = books[0].dates
    codes = np.concatenate([b.codes for b in books])
    if (len(books) != len(markets) or len(np.unique(codes)) != len(codes)
            or not all(b.dates.equals(dates) for b in books)):
        raise ValueError("Expected disjoint and aligned markets")
    group = np.repeat(np.arange(len(markets)), [len(b.codes) for b in books])
    for b in books:
        if (b.marks.shape != (len(dates), len(b.codes)) or hasattr(b, "restrict_auction")
                or any(not b.frames[k].index.equals(dates) or not np.array_equal(b.frames[k].columns, b.codes)
                       for k in ("close", "vol", "adj_factor", "is_st"))):
            raise ValueError("Unexpected daily alignment or unsupported auction restriction")
    frames = {name: pd.concat([b.frames[name] for b in books], axis=1)
              for name in ("close", "vol", "adj_factor", "is_st")}
    marks = np.column_stack([b.marks for b in books])
    b = Bundle(frames, dates, codes, pd.DataFrame(marks, index=dates, columns=codes), marks,
               np.concatenate([a.ipo for a in books]), np.concatenate([a.out for a in books]),
               {}, pd.Series(index=dates, dtype=float), [])
    px, fs = {}, {}

    def combine(batch):
        out = []
        for signals in zip(*batch, strict=True):
            first = signals[0]
            i = first.index
            if (i in fs or first.date != dates[i] or
                    any(s.index != i or s.date != first.date or s.execute_index != i+1 for s in signals)):
                raise ValueError("Misaligned signal dates")
            for a, s, f in zip(books, signals, forecasts, strict=True):
                n = len(a.codes)
                if (any(x.shape != (n,) for x in (s.eligible, s.adv, s.volatility, f[i].scores["tilt"],
                                                  f[i].scores["pressure"]))
                        or s.raw.shape != (n, 4) or s.z.shape != s.raw.shape):
                    raise ValueError("Misaligned stock fields")
            fields = {k: np.concatenate([getattr(s, k) for s in signals])
                      for k in ("eligible", "z", "adv", "raw", "volatility")}
            out.append(replace(first, **fields))
            day = dates[i+2]
            rows = [auction(a, day, p[day]) for a, p in zip(books, prices, strict=True)]
            px[day] = tuple(np.concatenate(x) for x in zip(*rows, strict=True))
            scores = {k: np.concatenate([f[i].scores[k] for f in forecasts]) for k in ("tilt", "pressure")}
            fs[i] = replace(forecasts[0][i], scores=scores)
        return out
    return (b, combine(regular), combine(mid), fs, px), group


def state(entry, start):
    (b, main, *_), q, raw = entry
    first = next(s.date for s in main if b.dates[s.execute_index] >= pd.Timestamp(start))
    budget = ownership.budgets(q, raw, first)
    return q.loc[first:].assign(ordered=budget.ownership)


def count(capital):
    """每百万元本金一个名额，保留原账户的下限与三份分账合计的上限。"""
    if not 0 < capital < np.inf:
        raise ValueError("Expected positive capital")
    return int(np.clip(np.ceil(capital/1_000_000), 100, 300))


def global_scores(panel):
    """在所有合格股中直接比较原始负对数市值，附加一个因子的权重。"""
    b, main, mid, fs, px = panel
    scores = {}
    for s in [*main, *mid]:
        add = np.zeros(len(s.eligible))
        small = s.raw[s.eligible, 1]
        if not len(small) or not np.isfinite(small).all():
            raise ValueError("Missing capitalization")
        add[s.eligible] = centered_rank(small)/4
        f = fs[s.index]
        scores[s.index] = replace(f, scores={k: a+add for k, a in f.scores.items()})
    return b, main, mid, scores, px


def consensus(panel, states, *, cautious, markets=MARKETS):
    """用同一时点三个仓位建议的最小值作为账户上限。均值仅作机制对照。"""
    _, main, mid, *_ = panel
    if (markets not in (MARKETS, MARKETS[:2]) or len(states) != len(markets)
            or len({s.index[0] for s in states}) != 1):
        raise ValueError("Mismatched account starts")
    days = sorted(s.date for s in [*main, *mid] if s.date >= states[0].index[0])
    budgets = np.array([q.loc[days, "ordered"] for q in states]).T
    if not ((budgets >= .25) & (budgets <= 1.)).all():
        raise ValueError("Invalid proposed exposure")
    ordered = budgets.min(1) if cautious else budgets.mean(1)
    return pd.DataFrame(dict(ordered=ordered, confirmed=ordered), index=days)


def align(panel, dates):
    """将较长的沪深档案切到创业板日历，重编号时保留日期和原观察日的评分。"""
    b, main, mid, fs, px = panel
    ix = b.dates.get_indexer(dates)
    if (ix < 0).any() or not (np.diff(ix) == 1).all():
        raise ValueError("Calendar gap")
    window = slice(ix[0], ix[-1]+1)
    short = replace(b, dates=dates, frames={k: v.iloc[window] for k, v in b.frames.items()},
                    marks=b.marks[window], adjusted=b.adjusted.iloc[window], benchmark=b.benchmark.reindex(dates))

    def reindex(items):
        return [replace(s, index=s.index-ix[0], execute_index=s.execute_index-ix[0]) for s in items
                if pd.Timestamp("2011-01-01") <= b.dates[s.execute_index] <= dates[-1]]
    return short, reindex(main), reindex(mid), {i-ix[0]: x for i, x in fs.items()}, px
