"""每日收盘后假设退出全部股票。运行 python code/clearance.py。

仅用于事后验证。先结清三个按原日线模型交易的账户，随后对各日收盘库存单独作试验。
保留原股数，取消未成交委托，不再换仓。从次一收盘起每天尽可能卖出，最多五个交易日。
剩余份额以起点收盘价相对可交易净值计量，停牌、跌停、缺报价或退市不会被算成已变现。
只看卖出能力，不把未出售部分算成亏损，不拟合交易或价格冲击。基金和现金不参与清仓。

proxy 采用当时已知的 20 日均额，并在下一天复核状态与价格变化。quoted 再要求
另一个公开日线库当日成交有效且收盘高于跌停价。five 和 one 还要求整手及分别
不超过实际全天股数的 5% 或 1%，沿用 auction_capacity 的近似。全天股数不能代表
收盘集合竞价可得深度。压力结果依赖假定容量，不能推断真实订单在队列中的位置。

输出逐日起点和按账户的均值、分位数、最差值。最后五个交易日不作为起点。
同一天和相邻日期的清仓路径重叠，统计不能当成独立试验。shock 取回放账户
其后五天收益最差的 5% 起点，仅用于归因。所有事后诊断都不回传策略。

默认读取离线成交表及其增量。使用原始行情时运行 python code/clearance.py CACHE --fetch。
重建增量时先运行 python code/execution_study.py CACHE --pack，再在本命令加 --pack。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import auction_capacity as ac
import elastic
import exit_budget as budget
import funds
import risk_watch as watch


FILE = "clearance_capacity.npz"
LEVELS = ("proxy", "quoted", "five", "one")


def locate(tape, days, codes):
    i, j = np.divmod(tape.index.astype(np.int64), len(tape.codes))
    rows = days.get_indexer(tape.days)
    cols = pd.Index(codes).get_indexer(tape.codes)
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError("Missing dates or stock codes")
    return rows[i], cols[j]


def supplement(full, existing, dest):
    """增量只保存日常成交表中没有的证券日，重叠记录必须具有相同的内容。"""
    if full.used is None:
        raise ValueError("Need a recorded source table")
    i, j = locate(existing, full.days, full.codes)
    k, l = np.divmod(existing.index.astype(np.int64), len(existing.codes))
    values = ac.convert(full.values[:, i, j])
    for a, b in zip(existing.lookup(k, l), values, strict=True):
        np.testing.assert_array_equal(a, b)
    full.used[i, j] = False
    ac.pack(full, dest)


def combine(first, second):
    days = first.days.union(second.days).sort_values()
    codes = np.union1d(first.codes, second.codes)
    if len(days)*len(codes) >= 2**32:
        raise ValueError("Liquidity table too large")
    indices = []
    for tape in (first, second):
        i, j = locate(tape, days, codes)
        indices.append(i*len(codes)+j)
    keys = np.concatenate(indices)
    order = np.argsort(keys)
    fields = [np.concatenate([getattr(t, attr) for t in (first, second)])[order]
              for attr in ("lot", "limit", "flags")]
    return ac.Sparse(days, codes, keys[order].astype(np.uint32), *fields)


def step(remaining, allowed, price, close, volume, sellable, star, capital):
    """所有库存以复权单位计，只有在处理整手或成交量时才换算为当日股数。"""
    if (remaining.shape != (len(LEVELS), len(allowed)) or allowed.ndim != 1
            or not allowed.shape == price.shape == close.shape == volume.shape == sellable.shape == star.shape
            or not np.isfinite([allowed, price, close, volume]).all() or not np.isfinite(remaining).all()
            or (remaining < 0.).any() or (allowed < 0.).any() or (volume < 0.).any()
            or (price < 0.).any() or (close <= 0.).any() or sellable.dtype != bool
            or not 0. < capital < np.inf or ((price <= 0.) & (allowed > 0.)).any()):
        raise ValueError("Invalid clearance lot or valuation")
    quoted = np.where(sellable & (volume > 0.), allowed, 0.)
    sold = np.zeros_like(remaining)
    sold[0] = np.minimum(allowed, remaining[0])
    sold[1] = np.minimum(quoted, remaining[1])
    ratio = np.where(price > 0., capital*price/close, 1.)
    for k, fraction in ((2, .05), (3, .01)):
        request = np.minimum(remaining[k], quoted)
        shares = ac.round_lots(request*ratio, fraction*volume, remaining[k]*ratio, star, sell=True)
        sold[k] = np.minimum(request, shares/ratio)
        if (sold[k]*ratio > volume*fraction+1.e-6).any():
            raise ArithmeticError("Actual volume exceeded")
    left = remaining-sold
    if (left < 0.).any() or (np.diff(left, axis=0) < -1.e-10).any():
        raise ArithmeticError("Inconsistent residual stock")
    return left


def simulate(b, inputs, ledger, d, obs, capital, severe, tape):
    dates = b.dates.get_indexer(d.index)
    n = len(d)-5
    if (n < 1 or not (np.diff(dates) == 1).all() or dates[0] < 0 or not d.index.equals(obs.index)
            or len(ledger.shares) != len(d)+1 or d.index[-1].year > 2025):
        raise ValueError("Mismatched clearance account")
    t, c = tape.days.get_indexer(d.index), pd.Index(tape.codes).get_indexer(b.codes[:-2])
    positions = np.asarray(ledger.shares[1:n+1])[:, :-2]
    if positions.shape != (n, len(c)) or (positions < 0.).any() or not np.isfinite(positions).all():
        raise ValueError("Incorrect settled holdings")
    row, name = np.nonzero(positions)
    units = positions[row, name]
    del positions
    start = b.marks[dates[row], name]
    nav = (d.cash+d.stock+d.gold+d.bond).to_numpy()[:n]
    if (start <= 0.).any() or (nav <= 0.).any() or not np.isfinite(nav).all():
        raise ValueError("Invalid starting prices or capital")

    def value(amount):
        return np.bincount(row, weights=amount*start, minlength=n)/nav

    equity = value(units)
    np.testing.assert_allclose(equity, d.stock.to_numpy()[:n]/nav, rtol=0., atol=1.e-10)
    wealth = (d.nav+d.interest).to_numpy()
    change = wealth[5:]/wealth[:-5]-1.
    shock = np.zeros(n, dtype=bool)
    shock[np.argsort(change, kind="stable")[:int(np.ceil(n*.05))]] = True
    result = pd.DataFrame(dict(date=d.index[:n], age=obs.age.to_numpy()[:n], equity=equity,
                               initial1=obs.left1.to_numpy()[:n], initial5=obs.left5.to_numpy()[:n],
                               next_five=change, shock=shock))
    remaining = np.broadcast_to(units, (len(LEVELS), len(units))).copy()
    bands = tuple(band[name] for band in budget.auction_bands(b.codes[:-2]))
    deadline = b.out[name]
    for k in range(1, 6):
        index = dates[row+k]
        price = b.marks[index, name]
        trade = budget.sellable(b.marks[index-1, name], price, inputs.status[index, name],
                                inputs.capacity[index-1, name], bands,
                                d.index.to_numpy()[row+k] >= budget.REFORM.to_datetime64(),
                                .025 if severe else .05)/capital
        trade[deadline <= d.index.to_numpy()[row+k]] = 0.
        # 只有已知的原模型允许卖出的份额才需要查成交行情。
        asked = (trade > 0.) & (remaining[-1] > 0.)
        i, j = t[row[asked]+k], c[name[asked]]
        if (i < 0).any() or (j < 0).any():
            raise ValueError("Uncovered clearance order. Check archive or rerun with complete data.")
        price_raw = np.ones_like(units)
        quantity = np.zeros_like(units)
        can_sell = np.zeros(len(units), dtype=bool)
        if asked.any():
            price_raw[asked], quantity[asked], _, can_sell[asked] = tape.lookup(i, j)
        remaining = step(remaining, trade, price, price_raw, quantity, can_sell, bands[0], capital)
        if k in (1, 5):
            for level, left in zip(LEVELS, remaining, strict=True):
                result[level+str(k)] = value(left)
    return result


def summarize(daily):
    if daily.empty or daily.date.duplicated().any() or not daily.date.is_monotonic_increasing or not daily.shock.any():
        raise ValueError("Incomplete clearance history")
    rows = []
    for group, use in (("all", daily), ("settled", daily[daily.age.eq(2)]), ("shock", daily[daily.shock])):
        if use.empty:
            raise ArithmeticError("Missing clearance subset")
        for k in (1, 5):
            amounts = use[[s+str(k) for s in LEVELS]].to_numpy()
            if (not np.isfinite(amounts).all() or (amounts < 0.).any()
                    or (amounts[:, 3] > use.equity+1.e-10).any() or (np.diff(amounts, axis=1) < -1.e-10).any()):
                raise ArithmeticError("Unreconciled liquidation report")
            for name, x in zip(LEVELS, amounts.T, strict=True):
                rows.append(dict(group=group, horizon=k, level=name, trials=len(x), equity=use.equity.mean(),
                                 initial=use["initial"+str(k)].mean(), remaining=x.mean(),
                                 share_stock=x.sum()/max(1.e-12, use.equity.sum()),
                                 p95=np.quantile(x, .95), peak=x.max(), peak_date=use.date.iloc[x.argmax()]))
    return pd.DataFrame(rows)


def compare(book, series, plans, job, tape):
    panel, table, group, inputs, profiles = book
    label, start, _, capital, fee, severe = job
    state = budget.study.consensus(panel, profiles, start)
    pool = funds.append(panel, series)
    b = pool[0][0]
    rows, summary = [], []
    for method in elastic.RULES:
        tag = dict(sample=label, capital=capital, cost_bps=fee, severe=severe, rule=method)
        d, _, ledger, obs = elastic.account(pool, table, group, state, job, inputs, plans[0] if plans else None, method)
        x = simulate(b, inputs, ledger, d, obs, capital, severe, tape)
        control = budget.ex_post(b, inputs, ledger, d, capital, severe)
        check = x[x.age.eq(2)].reset_index(drop=True)
        pd.testing.assert_series_equal(control.date, check.date)
        np.testing.assert_allclose(check.proxy5, control.remaining, rtol=0., atol=1.e-10)
        rows.append(x.assign(**tag))
        summary.append(summarize(x).assign(**tag))
    return dict(daily=pd.concat(rows), summary=pd.concat(summary))


def finish(parts, output):
    tables = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in ("daily", "summary")}
    keys = ["sample", "capital", "cost_bps", "severe", "rule"]
    cases = [(j[0], *j[3:], r) for sample in ("archive", "regular", "jitter")
             for j in watch.cases(sample) for r in elastic.RULES]
    daily, summary = tables["daily"], tables["summary"]
    if (daily.duplicated(keys+["date"]).any() or summary.duplicated(keys+["group", "horizon", "level"]).any()
            or len(summary) != len(cases)*3*2*len(LEVELS)
            or any(sorted(frame[keys].drop_duplicates().itertuples(index=False, name=None)) != sorted(cases)
                   for frame in (daily, summary))
            or any((daily[s+"5"] > daily[s+"1"]+1.e-10).any() for s in LEVELS)):
        raise ArithmeticError("Missing or inconsistent clearance results")
    budget.study.base.save(tables, output)
    return tables


def run(data, cache, output, fetch=False, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply a source directory with --fetch or --pack")
    if cache is None:
        tape = combine(ac.read(data), ac.read(data, FILE))
    else:
        tape = ac.load(cache, fetch=fetch, record=pack)
    parts = []
    for book, series, plans, job, _ in watch.books(data):
        if job[0] == "crisis":
            continue
        parts.append(compare(book, series, plans, job, tape))
        print(*job, flush=True)
    result = finish(parts, output)
    if pack:
        supplement(tape, ac.read(data), data/FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_clearance")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack)
