"""创业板迁移检验与逐段剔除趋势。项目根目录运行 python code/persistence.py。

原策略见项目版本 0b8d1a6。创业板此前未用于本项目选模，与沪深主板共享市场周期。
主比较为 2018 至 2025 年创业板、1 亿元空仓起步、每笔成交 5 基点的 both 对 peer_breadth。
另列 2016 年 2 月至 2017 年末的独立账户。估值和股本可能有事后修订。
不使用 2026 年数据。全部比较沿用原两日成交和参与率约束，按复权单位交易，不模拟排队。

每段取 21 个交易日的对数收益。跳过最近一段，用此前 11 段各自减去同期合格股票中位数，
轮流删掉一段，剩余总和若方向相同则采用最靠近零的值，否则记零。只替换原趋势因子。
仓位信号另用截至当月末的 3、6、12 段原始收益。删段后方向不定的股票计半票。
trend_only、breadth_only 分别改变一处，both 同时改变两处。reserve、guarded 只改原策略委托。

persistence_comparison.csv 列示每个账户，年化收益扣交易费，产品费另列。
persistence_months.csv 为月度账，persistence_signals.csv 为月末信号统计。
persistence_diagnostics.csv 比较等波动率、每次剔除一年和滚动三年收益差。只用于事后解释，
重叠窗口共享行情，不能把计数当作独立胜率。persistence_coverage.csv 另排除首次报价集中在
2024 年首个交易日的深市主板 19 只和创业板 6 只股票。完整重建合格名单、标准分及组合。
persistence_intervals.csv 针对课程期的年化对数收益差，三个市场共同抽取连续月份，
每种块长同时覆盖三个市场和三种改动。区间不覆盖历次研究过程中的模型选择。
使用历史收盘与次日开盘近似成交，不提供未来表现保证。

离线复现只需仓库随附的数据。需要由源库重建创业板输入时运行
python code/persistence.py --pack bars.sqlite financial.sqlite
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import research as r
from adaptive import Forecast, market_breadth, peer_score
from capacity import CANDIDATE, CONTROL, summarize
from cohorts import replay_period
from continuation import readonly
from market_data import describe, load_bundle
from settlement import get_openings, second_prices
from transfer import START, extract_arrays, from_arrays, load_panel, period_indices
from turnover import check_plan


def calendar_hash(dates):
    values = np.asarray(dates, dtype="<M8[D]")
    return hashlib.sha256(values.tobytes()).hexdigest()


def pack(bars, financial, data):
    """全期代码并集建表。仅保留用到的月末截面、逐日涨跌、月初成交标志及第二日开盘。"""
    with np.load(data/"market.npz", allow_pickle=False) as market:
        dates = pd.DatetimeIndex(market["dates"])
    with closing(readonly(bars)) as db:
        symbols = [row[0] for row in db.execute(
            "SELECT DISTINCT code FROM daily_bars WHERE code>='sz.300000' AND code<'sz.303000' "
            "AND adjustflag='3' AND date BETWEEN ? AND ? ORDER BY code",
            tuple(str(dates[i].date()) for i in (0, -1)))]
        x = extract_arrays(bars, financial, dates, symbols=symbols)
        _, first = period_indices(dates)
        x["second_open"], x["second_status"] = get_openings(db, "sz", x["codes"], dates[first+1])
    # 首日只做收盘成交。日历由同一份课程行情提供。
    x.pop("opening")
    x["calendar_sha256"] = calendar_hash(x.pop("dates"))
    # 临时文件留在目标目录中。先执行同样的完整性检查，避免残缺数据覆盖已有快照。
    with NamedTemporaryFile(dir=data, suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary, **x)
        growth_panel(data, temporary)
        temporary.replace(data/"chinext.npz")
    finally:
        temporary.unlink(missing_ok=True)


def growth_panel(data, path=None):
    with np.load(data/"market.npz", allow_pickle=False) as src:
        calendar, levels = src["dates"], src["benchmark"]
    path = data/"chinext.npz" if path is None else path
    with np.load(path, allow_pickle=False) as src:
        x = dict(src)
    if x.pop("calendar_sha256").item() != calendar_hash(calendar):
        raise ValueError("Calendar differs from the ChiNext extract")
    x.update(dates=calendar, opening=np.full_like(x["adv20"], np.nan))
    b, adv, _ = from_arrays(x, calendar, levels, path, chinext=True)
    return b, adv, growth_auctions(x, pd.DatetimeIndex(calendar))


def growth_auctions(x, days, *, start=START, signal_indices=None):
    """原样本与后续检验共用同一批历史开盘记录。"""
    _, first = period_indices(days, start, signal_indices=signal_indices)
    values, status = x["second_open"], x["second_status"]
    if (len(first) == 0 or first[-1]+1 >= len(days) or not np.array_equal(
            days[first].to_period("M"), days[first+1].to_period("M"))
            or values.shape != (len(first), len(x["codes"])) or status.shape != values.shape
            or not np.isin(status, (0, 1, 3)).all() or (values <= 0).any() or np.isinf(values).any()
            or not np.array_equal(status > 0, np.isfinite(values))
            or ((status > 0) & ((first[:, None]+1 < x["first"]) | (first[:, None]+1 > x["last"]))).any()):
        raise ValueError("Invalid ChiNext second-day auctions")
    return dict(zip(days[first+1], zip(values, status)))


MARKETS = ("sh", "sz", "chinext")
PERIODS = {"earlier": (START, "2017-12-31"), "course": ("2018-01-01", "2025-12-31")}
ALTERNATIVES = ("trend_only", "breadth_only", "both")
ARMS = (CONTROL, CANDIDATE, *ALTERNATIVES, "reserve", "guarded")
INPUTS = ("market.npz", "transfer.npz", "auctions.npz", "chinext.npz")
BASE_VERSION = "0b8d1a630fbaa05f3e7c8d95f30d7a1ab93272f8"


def confirmed_sum(blocks):
    """逐列计算删去一段之后离零最近的保守界。若正负号不确定则返回零。"""
    x = np.asarray(blocks, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite time blocks")
    total = x.sum(axis=0)
    lower, upper = total-x.max(axis=0), total-x.min(axis=0)
    # 抑制连乘、对数和减法误差，避免零收益资产被极小的舍入差排出先后。
    eps = 64*np.finfo(float).eps*np.maximum(1., np.abs(x).sum(axis=0))
    return np.where(lower > eps, lower, np.where(upper < -eps, upper, 0.))


def evidence(history, eligible):
    """只接收截至当月信号日的价格。趋势跳过最后一段，仓位使用最近一段。"""
    if (history.ndim != 2 or history.shape[0] < 253 or eligible.shape != (history.shape[1],)
            or eligible.dtype != bool or not eligible.any()):
        raise ValueError("Incomplete signal history or stock pool")
    marks = history[-253::21, eligible]
    if not np.isfinite(marks).all() or (marks <= 0).any():
        raise ValueError("Missing price in the 252-session signal")
    blocks = np.log(marks[1:]/marks[:-1])
    relative = blocks[:-1] - np.median(blocks[:-1], axis=1, keepdims=True)
    trend = confirmed_sum(relative)
    directions = np.stack([np.sign(confirmed_sum(blocks[-k:])) for k in (3, 6, 12)])
    breadth = np.median(((directions+1)/2).mean(axis=1))
    return trend, float(breadth), float(np.mean(directions == 0))


def signals_for(panel, signals):
    scores, budgets, rows = {}, {}, []
    for s in signals:
        trend, confirmed, ambiguous = evidence(panel.marks[:s.index+1], s.eligible)
        before, gross = market_breadth(panel, s)
        budgets[s.index] = float(np.clip(2*confirmed, .5, 1.))
        ranking = {"peer5": peer_score(panel, s), "confirmed": peer_score(panel, s, trend=trend)}
        scores[s.index] = Forecast(ranking, {}, np.nan)
        rows.append(dict(signal_date=s.date, date=panel.dates[s.execute_index], eligible=int(s.eligible.sum()),
                         positive_trend=int((trend > 0).sum()), ambiguous_trend=int((trend == 0).sum()),
                         negative_trend=int((trend < 0).sum()), breadth=before, confirmed_breadth=confirmed,
                         ambiguous_fraction=ambiguous, target=gross, confirmed_target=budgets[s.index]))
    return scores, budgets, pd.DataFrame(rows)


def setup(data, market, exclude=0):
    cfg = dict(r.DEFAULT_CONFIG, data_dir=data, backtest_start=START)
    if market == "chinext":
        panel, adv, prices = growth_panel(data)
    else:
        if market == "sh":
            panel, adv = load_bundle(cfg), None
        elif market == "sz":
            panel, adv, _ = load_panel(data/"transfer.npz", data/"market.npz")
        else:
            raise ValueError("Unknown stock pool")
        prices = second_prices(data/"auctions.npz", market, panel)
    sigs = [s for s in r.build_signals(panel, cfg, adv20=adv) if s.execute_index is not None]
    if exclude:
        cluster = panel.ipo == np.datetime64("2024-01-02")
        if cluster.sum() != exclude:
            raise ValueError("Unexpected number of short histories")
        for ix, s in enumerate(sigs):
            eligible = s.eligible & ~cluster
            sigs[ix] = replace(s, eligible=eligible, z=r.preprocess(s.raw, eligible, cfg))
    forecasts, budgets, signals = signals_for(panel, sigs)
    return (panel, sigs, forecasts, prices), budgets, signals


def choice(arm, fee, budgets):
    if arm not in ARMS:
        raise ValueError("Unregistered comparison")
    if fee != BPS:
        raise ValueError(f"Trading cost is fixed at {BPS} bps per fill")
    key = CONTROL if arm == CONTROL else CANDIDATE
    spec = next(x for x in r.make_specs(r.DEFAULT_CONFIG) if x["strategy"] == key)
    if arm in ("trend_only", "both"):
        spec["model"] = "confirmed"
    if arm in ("breadth_only", "both"):
        spec.update(risk_budget="confirmed", confirmed_exposure=budgets)
    return spec, arm if arm in ("reserve", "guarded") else "original"


def panel_study(data, market, exclude=0):
    """按调仓月份切分，各账户从空仓独立启动。次日开盘补买仍使用原始成交限制。"""
    inputs, budgets, diagnostics = setup(data, market, exclude)
    panel, _, _, _ = inputs
    annual = r.DEFAULT_CONFIG["annual_trading_days"]
    results, months, pairs, ledger = [], [], [], {}
    for sample, fee, arm in product(PERIODS, COSTS, ARMS):
        spec, policy = choice(arm, fee, budgets)
        d, t = replay_period((inputs,), spec, policy, *PERIODS[sample])
        check_plan(t, policy)
        z = summarize(d, t, r.DEFAULT_CONFIG, sample)
        keys = dict(market=market, sample=sample, cost_bps=fee, arm=arm)
        dates = pd.DatetimeIndex(d.date)
        if sample == "course" and not exclude:
            ledger[arm] = d.set_index("date").return_net
            if len(ledger) == len(ARMS):
                pairs.append(paired_risk(pd.DataFrame(ledger), annual).assign(market=market, cost_bps=fee))
                ledger = {}
        loc = panel.dates.get_indexer(dates)
        if loc[0] < 1 or not np.all(np.diff(loc) == 1):
            raise ValueError("Market and portfolio calendars differ")
        index = panel.benchmark.to_numpy()
        csi = index[loc[-1]] / index[loc[0]-1]
        # 只作事后净值对照，不参与选股和仓位信号。
        product_fee = r.DEFAULT_CONFIG["management_fee_annual"]+r.DEFAULT_CONFIG["custody_fee_annual"]
        product_net = (1+z["annualized_return"])*(1-product_fee/annual)**annual-1
        results.append(dict(**keys, **z, csi300_price=csi**(annual/len(d))-1,
                            annualized_after_product_fees=product_net))
        grouped = d.groupby(dates.to_period("M"), sort=True)
        by_month = pd.DataFrame(dict(days=grouped.size(), log_return=grouped.return_net.agg(
            lambda a: np.log1p(a).sum()), start_nav=grouped.prior.first(), end_nav=grouped.nav.last()))
        np.testing.assert_allclose(np.exp(by_month.log_return), by_month.end_nav/by_month.start_nav, atol=1e-11, rtol=0)
        if not np.array_equal(by_month.index, t.date.dt.to_period("M")):
            raise ValueError("Misaligned monthly orders")
        for name in ("signal_date", "date", "completion", "desired", "realized", "turnover", "max_participation"):
            by_month[name] = t[name].to_numpy()
        months.append(by_month.reset_index(drop=True).assign(**keys))
    comparison = pd.concat(pairs, ignore_index=True) if pairs else None
    return pd.DataFrame(results), pd.concat(months, ignore_index=True), diagnostics.assign(market=market), comparison


def paired_risk(daily, annual):
    """以同一日历逐日配对。事后只混合零收益现金，不加杠杆，不另计再平衡费。"""
    if (not daily.columns.is_unique or set(daily.columns) != set(ARMS)
            or not isinstance(daily.index, pd.DatetimeIndex) or not np.isfinite(annual) or annual <= 0):
        raise ValueError("Missing comparison portfolio or calendar")
    if (daily.index.has_duplicates or not daily.index.is_monotonic_increasing or len(daily) < 2
            or not np.isfinite(daily).all().all() or (daily <= -1).any().any()):
        raise ValueError("Invalid daily comparison paths")
    dates = daily.index
    months = dates.to_period("M")
    first = np.flatnonzero(~months.duplicated())
    if not months[first].equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Missing comparison month")
    bounds = np.r_[first, len(dates)]
    std = daily.std(ddof=1)
    if (std <= 0).any():
        raise ValueError("A constant path cannot be risk matched")
    rows = []
    for arm in ALTERNATIVES:
        pair = [CANDIDATE, arm]
        series = daily[pair].to_numpy()
        scale = std[pair].min()/std[pair].to_numpy()
        log = np.log1p(series)

        def gap(values):
            gains = np.expm1(values.sum(axis=0)*annual/len(values))
            return gains[1]-gains[0]

        row = dict(arm=arm, baseline=CANDIDATE, annualized_gap=gap(log),
                   baseline_scale=scale[0], alternative_scale=scale[1],
                   matched_annualized_gap=gap(np.log1p(series*scale)))
        # 保留已经成交的仓位路径，只删除相应的收益。不把重叠窗口看成独立样本。
        omitted = [gap(log[dates.year != year]) for year in dates.year.unique()] if dates.year.nunique() > 1 else []
        rolling = [gap(log[a:b]) for a, b in zip(bounds, bounds[36:])]
        for label, z in (("omit_year", omitted), ("rolling_36m", rolling)):
            row[label+"_count"] = len(z)
            if z:
                row[label+"_positive"] = int(np.sum(np.array(z) > 1e-9))
                row[label+"_min"], row[label+"_median"], row[label+"_max"] = min(z), np.median(z), max(z)
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(data, baseline):
    """数据覆盖敏感性。保留有报价的主结果，另排除首条记录集中在同一天的历史短缺股票。"""
    records = []
    for market, count in (("sz", 19), ("chinext", 6)):
        original = baseline[baseline.market.eq(market)]
        revised, _, _, _ = panel_study(data, market, exclude=count)
        key = ["market", "sample", "cost_bps", "arm"]
        a, b = (z.set_index(key).sort_index() for z in (original, revised))
        if not a.index.equals(b.index) or not a[["start", "end", "observations"]].equals(
                b[["start", "end", "observations"]]):
            raise ValueError("Coverage study dates differ")
        report = pd.DataFrame(index=a.index)
        report["excluded"] = count
        report["original_annualized"] = a.annualized_return
        report["excluded_annualized"] = b.annualized_return
        for col in ("annualized_return", "sharpe_rf0", "max_drawdown", "mean_turnover"):
            report[col+"_change"] = b[col]-a[col]
        early = report.xs("earlier", level="sample")
        np.testing.assert_allclose(early.filter(like="_change"), 0., rtol=0, atol=1e-12)
        records.append(report.reset_index())
    return pd.concat(records, ignore_index=True)


def synchronized_intervals(values, days, block, draws=4000):
    """对所有列使用相同的连续月块。按每次抽取的交易日总数换算年化对数收益差。"""
    if (values.ndim != 2 or not values.shape[1] or days.shape != (len(values),)
            or not np.isfinite(values).all() or not np.isfinite(days).all() or (days <= 0).any()
            or (days % 1 != 0).any() or not 1 <= block < len(days) or draws < 2):
        raise ValueError("Invalid paths or sampling periods")
    n = len(values)
    rng = np.random.default_rng(20261210)
    starts = rng.integers(0, n, size=(draws, (n+block-1)//block))
    idx = (starts[:, :, None]+np.arange(block)).reshape(draws, -1)[:, :n] % n
    annual = r.DEFAULT_CONFIG["annual_trading_days"]
    center = annual*values.sum(axis=0)/days.sum()
    sample = annual*values[idx].sum(axis=1)/days[idx].sum(axis=1, keepdims=True)
    error = np.abs(sample-center)
    scale = sample.std(axis=0, ddof=1)
    bound = np.quantile(error, .95, axis=0)
    standardized = np.divide(error, scale, out=np.zeros_like(error), where=scale > 0)
    joint = np.maximum(bound, np.quantile(standardized.max(axis=1), .95)*scale)
    return pd.DataFrame(dict(annual_log_gap=center, point_low=center-bound, point_high=center+bound,
                             joint_low=center-joint, joint_high=center+joint, draws=draws, block=block))


def intervals(months):
    rows = []
    for cost in COSTS:
        frame = months[(months["sample"] == "course") & (months.cost_bps == cost)]
        tables = {key: frame.pivot(index="date", columns=["market", "arm"], values=key)
                  for key in ("log_return", "days", "signal_date", "completion")}
        expected = set(product(MARKETS, ARMS))
        dates = tables["days"].index
        if (any(set(x.columns) != expected or x.isna().any().any() for x in tables.values())
                or not dates.to_period("M").equals(pd.period_range(*PERIODS["course"], freq="M"))
                or any((tables[key].nunique(axis=1) != 1).any() for key in ("days", "signal_date", "completion"))):
            raise ValueError("Mismatched strategy or market calendar")
        keys = list(product(MARKETS, ALTERNATIVES))
        log = tables["log_return"]
        gaps = np.column_stack([log[m, k]-log[m, CANDIDATE] for m, k in keys])
        for block in (3, 6, 12):
            record = synchronized_intervals(gaps, tables["days"].iloc[:, 0].to_numpy(), block)
            record["market"], record["arm"] = zip(*keys)
            rows.append(record.assign(cost_bps=cost, baseline=CANDIDATE))
    return pd.concat(rows, ignore_index=True)


def study(data, output):
    output.mkdir(parents=True, exist_ok=True)
    r.write_json(output/"persistence.json", {"passed": False})
    groups = []
    for market in MARKETS:
        groups.append(panel_study(data, market))
        print(f"Replayed all seven rules on {market}.", flush=True)
    summary, months, signals, diagnostics = (pd.concat(group, ignore_index=True) for group in zip(*groups))
    join = ["market", "sample", "cost_bps", "arm"]
    checks = summary.set_index(join).sort_index()
    observed = months.groupby(join).agg(observations=("days", "sum"), rebalances=("days", "size"),
                                         total_log=("log_return", "sum"), turnover=("turnover", "mean"))
    counts = ["observations", "rebalances"]
    if (set(checks.index) != set(product(MARKETS, PERIODS, COSTS, ARMS))
            or not checks.index.is_unique or not observed[counts].equals(checks[counts])
            or not checks.starting_assets_rmb.eq(r.DEFAULT_CONFIG["initial_capital_rmb"]).all()
            or signals.duplicated(["market", "date"]).any() or len(signals) != len(MARKETS)*119):
        raise ValueError("Incomplete or duplicate account")
    np.testing.assert_allclose(np.expm1(observed.total_log), checks.total_return, rtol=0, atol=1e-10)
    np.testing.assert_allclose(observed.turnover, checks.mean_turnover, rtol=0, atol=1e-10)
    bands = intervals(months)
    sensitivity = coverage(data, summary)
    if (len(diagnostics) != len(MARKETS)*len(COSTS)*len(ALTERNATIVES)
            or len(sensitivity) != 2*len(PERIODS)*len(COSTS)*len(ARMS)):
        raise ValueError("Missing risk or coverage comparison")
    for name, frame in (("comparison", summary), ("months", months), ("signals", signals), ("intervals", bands),
                        ("diagnostics", diagnostics), ("coverage", sensitivity)):
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError(f"Incomplete {name}")
        r.save_csv(frame, output/f"persistence_{name}.csv")
    r.write_json(output/"persistence.json", {
        "passed": True, "starting_rules": BASE_VERSION, "markets": MARKETS, "models": ARMS,
        "accounts": len(summary), "coverage_accounts": len(sensitivity), "monthly_rows": len(months), "periods": PERIODS,
        "primary": "ChiNext 2018-2025, 5 bp per side, both versus peer_breadth, each from cash.",
        "scope": "New universe in this study, shared dates with previous work. No year after 2025.",
        "draws": "Circular calendar blocks. Joint 95% max-standardized errors across 9 contrasts per block size.",
        "limitations": "Historical exploration, revised data possible. No guarantee of generalization.",
        "inputs": [describe(data/f) for f in INPUTS],
        "sources": [describe(p) for p in sorted(Path(__file__).parent.glob("*.py"))]})
    use = summary[(summary["sample"] == "course") & (summary.cost_bps == BPS)]
    columns = ["market", "arm", "annualized_return", "annualized_after_product_fees", "max_drawdown", "sharpe_rf0"]
    print("2018-2025. Returns after 5 bp per side. Percentages except Sharpe.")
    print(use[columns].to_string(index=False, formatters={k: "{:.2%}".format for k in columns[2:-1]},
                                 float_format="{:.3f}".format))
    print("These markets share calendar risk. Check all periods and simultaneous intervals.")
    print(f"See {(output/'persistence_comparison.csv').resolve()}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=root/"results_persistence")
    parser.add_argument("--pack", nargs=2, type=Path, metavar=("BARS", "FINANCIAL"))
    args = parser.parse_args()
    if args.pack:
        pack(*args.pack, root/"data")
    else:
        study(root/"data", args.output_dir)
