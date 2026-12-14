"""逐年在其他股票池估计趋势和仓位权重。项目根目录运行 python code/transfer_weights.py。

仅研究已公布的两种趋势与两种广度组合，定义见 persistence.py。四个参照账户自 2016 年
2 月独立建仓，2017 年起才有完整年度。以各自交易费后的年度对数收益比较方法，每个
年份、每个股票池内分别计算替换趋势和替换广度的平均增量。年末只读取已经结算的年份。

cross 只用另外两个股票池投票。对同一项改动，两边都好记 1，都差记负 1，分歧记 0，
持平的一票按 0 计。own 只用本市场，half 固定各半。对每个可能的训练起始年，增加
一票支持和一票反对再求支持比例，最后对各段比例等权平均。近年出现在更多段里，
不挑选回测最好的年份或窗口。每年的首次调仓开始使用新权重，年内按月更新股票分数。
先合成分数和目标仓位，再交易同一个连续持仓的模拟账户，不能事后混合几条收益曲线。

各市场的交易日与系统性冲击相同，此前研究已经观察过这些日期。该检验用于衡量迁移及
模型选择风险，不能作独立样本外承诺。收益已扣交易费，未扣产品费及额外冲击。

weights_advisors.csv 记录四个持续账户每个完整年度的对数收益。weights_decisions.csv 的
trend、breadth 是每年采用逐段剔除新信号的比例，其余权重仍给原信号。weights_winners.csv
查看 2017 年至上年末累计领先者下一年在四个持续账户中的名次，未实际换仓，不可拼成净值。
weights_comparison.csv 中 course 账户从 2018 年现金起步，年底不清仓，延续到 2026 年。
cash 账户从 2026 年重开。sample 为 recent 时只报前 97 个共同交易日的累计收益。
weights_daily.csv、weights_orders.csv 为日账和两次成交。weights_effects.csv 比较 cross
和三组对照，等波动率差与交易归因见 turnover.py。weights_intervals.csv 用共同月份分块
抽样，按每种块长同时覆盖三组股票与三个对照下的年化对数收益差。沿用历史权重，
不重新训练，不覆盖此前研究尝试过的其他模型。
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import persistence as p
import persistence_forward as pf
import research as r
from adaptive import Forecast, market_breadth
from cohorts import replay_period
from continuity import metrics
from followup import END
from history import check_funding
from market_data import describe
from turnover import PARTS, effects, market_returns

FIXED = (p.CANDIDATE, "trend_only", "breadth_only", "both")
BLENDS = ("half", "own", "cross")
ARMS = (*FIXED, *BLENDS)
BASES = (p.CANDIDATE, "half", "own")
TRAIN = tuple(range(2017, 2026))
TRADE = tuple(range(2018, 2027))
ANNUAL = r.DEFAULT_CONFIG["annual_trading_days"]
KEYS = ["market", "cost_bps", "origin", "arm"]


def contrasts(gains):
    """最后一维依次为原规则、只换趋势、只换广度、两者都换的年度对数收益。"""
    if not gains.ndim or gains.shape[-1] != 4 or not np.isfinite(gains).all():
        raise ValueError("Four finite advisor returns required")
    a, b, c, d = np.moveaxis(gains, -1, 0)
    out = np.stack([((b-a)+(d-c))/2, ((c-a)+(d-b))/2], axis=-1)
    np.testing.assert_allclose(out.sum(axis=-1), d-a, atol=1e-12, rtol=0)
    return out


def support(votes):
    """各段终点都是上一年。分子分母等价于在每段内加入一正一负两票。"""
    if (votes.ndim != 2 or votes.shape[1] != 2 or not len(votes)
            or not np.isfinite(votes).all() or (np.abs(votes) > 1.).any()):
        raise ValueError("Invalid annual evidence")
    length = np.arange(1, len(votes)+1)[:, None]
    return .5+.5*np.mean(np.cumsum(votes[::-1], axis=0)/(length+2), axis=0)


def training(data, market):
    """参照策略独立交易。每个统计年度包含当年首个交易日至最后一个交易日。"""
    b, ss, prices = pf.prepare(data, market)
    ss = [s for s in ss if b.dates[s.execute_index] < pd.Timestamp(pf.START)]
    forecasts, budgets, _ = p.signals_for(b, ss)
    inputs = ((b, ss, forecasts, prices),)
    rows = []
    for fee, arm in product(COSTS, FIXED):
        spec, order = p.choice(arm, fee, budgets)
        d, _ = replay_period(inputs, spec, order, p.START, "2025-12-31")
        for year in TRAIN:
            part = d[d.date.dt.year == year]
            first = part.date.iat[0]
            last = part.date.iat[-1]
            if (part.date.dt.month.nunique() != 12 or first.month != 1 or last.month != 12
                    or not pd.DatetimeIndex(part.date).equals(b.dates[b.dates.year == year])):
                raise ValueError("Incomplete advisor year")
            gain = float(np.log1p(part.return_net).sum())
            np.testing.assert_allclose(np.exp(gain), part.nav.iat[-1]/part.prior.iat[0], rtol=1e-10, atol=0)
            rows.append(dict(market=market, cost_bps=fee, year=year, arm=arm, start=first, end=last,
                             sessions=len(part), log_return=gain))
    return pd.DataFrame(rows)


def decide(records, target, fee, year, rule):
    """先筛股票池、费用和已结束的年份，之后才访问收益列。"""
    if target not in p.MARKETS or rule not in BLENDS or year not in TRADE or fee not in COSTS:
        raise ValueError("Invalid target or rule")
    if rule == "half":
        return np.full(2, .5)
    sources = [target] if rule == "own" else [m for m in p.MARKETS if m != target]
    years = [y for y in TRAIN if y < year]
    mask = records.market.isin(sources) & (records.cost_bps == fee) & records.year.isin(years)
    past = records[mask]
    order = pd.MultiIndex.from_product([years, sources], names=["year", "market"])
    table = past.pivot(index=["year", "market"], columns="arm", values="log_return")
    if (set(table.columns) != set(FIXED) or len(past) != len(order)*len(FIXED)
            or not np.array_equal(past.end.dt.year, past.year) or not past.end.dt.month.eq(12).all()
            or (past.end >= pd.Timestamp(year, 1, 1)).any()):
        raise ValueError("Wrong sources, labels or year-end dates")
    pairs = contrasts(table.reindex(index=order, columns=list(FIXED)).to_numpy())
    votes = np.sign(np.where(np.abs(pairs) < 1e-12, 0., pairs)).reshape(len(years), len(sources), 2)
    return support(votes.mean(axis=1))


def decisions(records):
    values = []
    for market, fee, year, rule in product(p.MARKETS, COSTS, TRADE, BLENDS):
        a, b = decide(records, market, fee, year, rule)
        values.append(dict(market=market, cost_bps=fee, year=year, arm=rule, trend=a, breadth=b))
    return pd.DataFrame(values)


def mix(b, ss, forecasts, budgets, annual):
    """用信号日价格和已确定的年度权重合并两个打分、两个仓位，不接触成交日收益。"""
    scores, gross = {}, {}
    for s in ss:
        year = b.dates[s.execute_index].year
        if year not in annual or s.date.to_period("M")+1 != b.dates[s.execute_index].to_period("M"):
            raise ValueError("Wrong allocation year")
        a, z = annual[year]
        if not 0 <= a <= 1 or not 0 <= z <= 1:
            raise ValueError("Invalid factor weight")
        raw = forecasts[s.index].scores
        blended = (1-a)*raw["peer5"]+a*raw["confirmed"]
        before = market_breadth(b, s)[1]
        gross[s.index] = before+z*(budgets[s.index]-before)
        scores[s.index] = Forecast({"mixed": blended}, {}, np.nan)
    return scores, gross


def replay_market(data, market, weights):
    b, signals, prices = pf.prepare(data, market)
    ss = [s for s in signals if b.dates[s.execute_index] >= pd.Timestamp(p.PERIODS["course"][0])]
    forecasts, budgets, _ = p.signals_for(b, ss)
    index = market_returns(((b, ss, forecasts, prices),))
    summary, daily, orders, paired = [], [], [], []
    for fee, origin in product(COSTS, ("course", "cash")):
        key = dict(market=market, cost_bps=fee, origin=origin)
        start = p.PERIODS["course"][0] if origin == "course" else pf.START
        samples = [("recent", pf.START, END)]
        if origin == "course":
            samples.insert(0, ("course", *p.PERIODS["course"]))
        paths = {}
        for arm in ARMS:
            scores = forecasts
            if arm in FIXED:
                spec, policy = p.choice(arm, fee, budgets)
            else:
                table = weights[(weights.market == market) & (weights.cost_bps == fee) & (weights.arm == arm)]
                annual = {q.year: (q.trend, q.breadth) for q in table.itertuples()}
                scores, gross = mix(b, ss, forecasts, budgets, annual)
                spec, policy = p.choice("both", fee, gross)
                spec["model"] = "mixed"
            d, t = replay_period(((b, ss, scores, prices),), spec, policy, start, END)
            paths[arm] = d
            daily.append(d.assign(**key, arm=arm))
            cols = ["signal_date", "date", "completion", "first_buys", "first_sales", "second_buys",
                    "selected", "turnover", "max_participation", "desired", "realized", "fills"]
            orders.append(t[cols].assign(**key, arm=arm))
            for sample, a, z in samples:
                block, trades = d[d.date.between(a, z)], t[t.date.between(a, z)]
                stats = metrics(block, trades, r.DEFAULT_CONFIG, sample == "recent")
                summary.append(dict(key, sample=sample, arm=arm, **stats))
        for sample, a, z in samples:
            keep = paths["cross"].date.between(a, z)
            for arm in BASES:
                stats = effects(paths[arm][keep], paths["cross"][keep], index, ANNUAL, sample == "recent")
                paired.append(dict(key, sample=sample, baseline=arm, **stats))
    return pd.DataFrame(summary), pd.concat(daily), pd.concat(orders), pd.DataFrame(paired)

def intervals(daily):
    """同一组月份用于全部股票池和三个对照。按交易日数年化对数收益差。"""
    keep = (daily.origin == "course") & daily.date.between(*p.PERIODS["course"])
    panel = daily[keep].pivot(index="date", columns=["market", "cost_bps", "arm"], values="return_net")
    days = panel.index
    months = days.to_period("M")
    if (len(days) != 1942 or set(panel.columns) != set(product(p.MARKETS, COSTS, ARMS))
            or not np.isfinite(panel).all().all() or (panel <= -1).any().any()
            or not months.unique().equals(pd.period_range(*p.PERIODS["course"], freq="M"))):
        raise ValueError("Mixed or incomplete comparison samples")
    log = np.log1p(panel).groupby(months).sum()
    counts = panel.groupby(months).size().to_numpy()
    keys = list(product(p.MARKETS, COSTS, BASES))
    gaps = np.column_stack([log[m, fee, "cross"]-log[m, fee, base] for m, fee, base in keys])
    tables = []
    for block in (3, 6, 12):
        z = p.synchronized_intervals(gaps, counts, block)
        z["market"], z["cost_bps"], z["baseline"] = zip(*keys)
        tables.append(z)
    return pd.concat(tables, ignore_index=True)


def winners(records):
    """上年末累计领先者在下一年的名次。原参照账户持续运行，不拼接成可交易策略。"""
    rows = []
    for (market, fee), block in records.groupby(["market", "cost_bps"]):
        log = block.pivot(index="year", columns="arm", values="log_return").reindex(index=TRAIN, columns=FIXED)
        if not np.isfinite(log).all().all():
            raise ValueError("Incomplete advisor ledger")
        for y in TRADE[:-1]:
            past = log.loc[log.index < y].sum(axis=0)
            leader = past.idxmax()
            realized = log.loc[y]
            rows.append(dict(market=market, cost_bps=fee, year=y, past_leader=leader,
                             next_rank=realized.rank(ascending=False)[leader], next_leader=realized.idxmax(),
                             next_return=np.expm1(realized[leader]), best_next_return=np.expm1(realized.max()),
                             next_vs_median=np.expm1(realized[leader])-np.expm1(realized).median()))
    return pd.DataFrame(rows)


def check(records, weights, result, daily, orders, pairs):
    """按日期核对可用年度、资金、调仓时点、手续费、归因和区间收益。"""
    paths = set(product(p.MARKETS, COSTS, ("course", "cash"), ARMS))
    by_day, by_order = dict(tuple(daily.groupby(KEYS))), dict(tuple(orders.groupby(KEYS)))
    stats = result.set_index(KEYS+["sample"])
    valid = {(*key, sample) for key in paths for sample in (("course", "recent") if key[2] == "course"
                                                            else ("recent",))}
    expected = {(*key[:3], key[-1], base) for key in valid if key[3] == "cross" for base in BASES}
    audit = pairs.set_index([*KEYS[:3], "sample", "baseline"])
    if (set(by_day) != paths or set(by_order) != paths or set(stats.index) != valid
            or set(audit.index) != expected or not stats.index.is_unique or not audit.index.is_unique):
        raise ValueError("Missing or repeated transfer account")
    for frame, years, names in ((records, TRAIN, FIXED), (weights, TRADE, BLENDS)):
        idx = frame.set_index(["market", "cost_bps", "year", "arm"]).index
        if not idx.is_unique or set(idx) != set(product(p.MARKETS, COSTS, years, names)):
            raise ValueError("Incomplete advisor or allocation table")
    if (records.groupby("year")[["start", "end", "sessions"]].nunique() != 1).any().any():
        raise ValueError("Advisor calendars differ")
    # 分年截断，交叉学习时再物理删除目标市场的全部行。
    for row in weights.itertuples():
        pool = records[records.year < row.year]
        if row.arm == "cross":
            pool = pool[pool.market != row.market]
        actual = decide(pool, row.market, row.cost_bps, row.year, row.arm)
        np.testing.assert_allclose(actual, [row.trend, row.breadth], atol=1e-12, rtol=0)
    annual = ["annualized_return", "annualized_volatility", "sharpe_rf0"]
    if not result[annual].isna().eq(result["sample"].eq("recent"), axis=0).all().all():
        raise ValueError("Annualization of a short sample")
    for frame in (result.drop(columns=annual), result[result["sample"] == "course"],
                  records, weights, daily, orders, pairs):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Nonfinite transfer output")
    dates = {}
    for key, d in by_day.items():
        market, fee, origin, arm = key
        t = by_order[key]
        days = pd.DatetimeIndex(d.date)
        first = np.flatnonzero(~days.to_period("M").duplicated())
        if (not days.is_unique or not days.is_monotonic_increasing or not days.equals(dates.setdefault(origin, days))
                or len(days) != (2039 if origin == "course" else 97)
                or not np.array_equal(t.date, days[first]) or not np.array_equal(t.completion, days[first+1])
                or not np.array_equal(t.signal_date.iloc[1:], days[first[1:]-1])
                or (t.max_participation > r.DEFAULT_CONFIG["capacity_participation"]+1e-10).any()):
            raise ValueError("Mismatched order or calendar")
        check_funding(d, t, first, fee, 1., 1.)
        for sample in (("course", "recent") if origin == "course" else ("recent",)):
            row = stats.loc[(*key, sample)]
            part = d[d.date.between(row.start, row.end)]
            nav = np.r_[part.prior.iat[0], part.nav]
            np.testing.assert_allclose([row.observations, row.total_return, row.max_drawdown],
                                       [len(part), nav[-1]/nav[0]-1, (nav/np.maximum.accumulate(nav)-1).min()],
                                       rtol=0, atol=1e-10)
            if arm in BASES:
                cmp = audit.loc[(market, fee, origin, sample, arm)]
                changed = stats.loc[(market, fee, origin, "cross", sample)]
                np.testing.assert_allclose([cmp.difference, cmp[list(PARTS)].sum()],
                                           changed[cmp.measure]-row[cmp.measure], atol=1e-10, rtol=0)
    if not dates["course"][-97:].equals(dates["cash"]):
        raise ValueError("Different dates in follow-up")
    return len(paths)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"weights_check.json"
    r.write_json(manifest, {"passed": False})
    records = pd.concat([training(data, m) for m in p.MARKETS], ignore_index=True)
    weights = decisions(records)
    groups = []
    for market in p.MARKETS:
        groups.append(replay_market(data, market, weights))
        print(f"Replayed all fixed and blended portfolios on {market}.", flush=True)
    result, daily, orders, pairs = (pd.concat(group, ignore_index=True) for group in zip(*groups))
    count = check(records, weights, result, daily, orders, pairs)
    bands, ranking = intervals(daily), winners(records)
    for name, frame in (("advisors", records), ("decisions", weights), ("comparison", result),
                        ("daily", daily), ("orders", orders), ("effects", pairs), ("intervals", bands),
                        ("winners", ranking)):
        r.save_csv(frame, output/f"weights_{name}.csv")
    r.write_json(manifest, {
        "passed": True, "accounts": count, "segments": len(result), "advisor_years": len(records),
        "daily_rows": len(daily), "rebalances": len(orders), "allocation_pairs": len(weights),
        "models": ARMS, "comparison": "cross vs each of peer_breadth, half and own. Same costs and calendar.",
        "scope": "All periods previously seen. Shared market shocks. No independent forward performance claim.",
        "intervals": f"Calendar block bootstrap. Joint 95% bands across "
                     f"{len(p.MARKETS)*len(COSTS)*len(BASES)} contrasts per block size, no refit.",
        "inputs": [describe(data/name) for name in pf.INPUTS],
        "sources": [describe(path) for path in sorted(Path(__file__).parent.glob("*.py"))]})
    focus = result[(result.cost_bps == BPS) & result["sample"].eq("course")]
    cols = ["market", "arm", "annualized_return", "annualized_volatility", "max_drawdown", "mean_turnover"]
    print(focus[cols].round(4).to_string(index=False))
    print(f"See {(output/'weights_comparison.csv').resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output-dir", type=Path, default=root/"results_transfer_weights")
    study(root/"data", parser.parse_args().output_dir)
