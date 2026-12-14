"""股票、黄金、国债 ETF 和逆回购的 2026 年连续账户。运行 python code/mixed_forward.py。

先用此前能看到的 97 天建仓，6 月 2 日收盘后沿用持有份额、待成交目标、
现金、已取得的分红和逆回购状态。新 81 日收益用原账户财富的比值，
最大回撤从分界收盘重新设峰值，不年化。全段表另保留此前的损益。
新日期为后续检查，既有行情、估值和披露条件参见 snapshot_forward。
风险情景和费率沿用主研究。不是实时下单，不应视为新的长期独立样本。

guarded 为原模型，exit 只延续卖单，completion 也允许限时补买，earnings 加经营指标
与跨日卖单，invariant 使用冻结的四种环境稳健预测。另设禁用黄金、两只基金全部禁用的账户。新增的成交量限制见
execution_study，本脚本复用主研究的两笔委托价格和事前的日均额上限。
财务增量单独存放，主研究无法从 earnings.npz 读到这些公告。
加 --check-timing 后将扰动分界日之后的输入并核对更早的所有账户。
重新提取可运行 python code/mixed_forward.py --pack CACHE --fetch。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import balanced_study as study
from completion import Completion
import earnings
import forward_assets as assets
import funds
import invariant
import net_portfolio as net
import snapshot_forward as snap
import stock_forward as old
from working_orders import Sales


FILE = "forward_earnings.npz"
FUNDS = {"both": (True, True), "no_gold": (False, True), "no_funds": (False, False)}
ARMS = {"guarded": None, "exit": Sales, "completion": Completion, "earnings": Sales, "invariant": None}
KEYS = ["rule", "funds", "capital", "cost_bps", "severe"]


def save_increment(data, frame):
    past = earnings.read(data)
    known = frame.loc[frame.day.le(earnings.END), past.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(known, past, check_exact=True, check_dtype=False)
    later = frame[frame.day.gt(earnings.END)]
    if later.empty or later.day.max() > snap.END:
        raise ValueError("Missing or excessive extension")
    earnings.pack(later, data/FILE, cutoff=snap.END)


def reports(data):
    old_reports = earnings.read(data)
    extra = earnings.read(data, file=FILE, cutoff=snap.END)
    combined = pd.concat([old_reports, extra], ignore_index=True)
    if (extra.empty or not extra.day.gt(earnings.END).all()
            or combined.duplicated(["code", "end"]).any()):
        raise ValueError("Overlapping earnings inputs")
    return combined


def periods(d):
    """按持有期拆分，分界日的收盘财富为后半段的期初财富。"""
    if (not d.index.is_monotonic_increasing or not d.index.is_unique or d.index.hasnans
            or len(d) != 178 or d.index[-1] != snap.END or d.index[96] != snap.START
            or not np.isfinite(d.to_numpy()).all() or (d.cash < -1.e-10).any() or (d.trading_cost < 0.).any()):
        raise ValueError("Invalid daily path")
    np.testing.assert_allclose(d.cash, d.cash.shift(fill_value=1.)+d.sold-d.bought-d.trading_cost,
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(d.nav, d.stock+d.gold+d.bond+d.cash+d.entitlement.cumsum(),
                               atol=1.e-10, rtol=0.)
    wealth = d.nav+d.interest
    if (wealth <= 0.).any():
        raise ArithmeticError("Invalid wealth")
    out = []
    for label, lo, hi in (("seen", 0, 97), ("additional", 97, len(d)), ("all", 0, len(d))):
        piece = d.iloc[lo:hi]
        base = wealth.iloc[lo-1] if lo else 1.
        w = np.r_[base, wealth.iloc[lo:hi].to_numpy()]
        ret = w[1:]/w[:-1]-1.
        k = int(np.ceil(len(ret)*.05))
        out.append(dict(period=label, start=piece.index[0], end=piece.index[-1], days=len(piece),
                        total_return=w[-1]/base-1., max_drawdown=(w/np.maximum.accumulate(w)-1.).min(),
                        worst_5pct_loss=-np.sort(ret)[:k].mean(), starting_wealth=base, ending_wealth=w[-1],
                        equity_weight=(piece.stock/w[1:]).mean(), gold_weight=(piece.gold/w[1:]).mean(),
                        bond_weight=(piece.bond/w[1:]).mean(), small_fraction=piece.small.sum()/max(
                            1.e-12, piece.stock.sum()), turnover=((piece.bought+piece.sold)/w[:-1]).sum()/2.,
                        cost=piece.trading_cost.sum()/base, repo=(piece.interest.iloc[-1]-(
                            d.interest.iloc[lo-1] if lo else 0.))/base))
    if abs((1+out[0]["total_return"])*(1+out[1]["total_return"])-1.-out[2]["total_return"]) > 1.e-12:
        raise ArithmeticError("Broken wealth link")
    return out


def evaluate(data, book, extended, calibration, filtered, moments):
    panel, profiles, overlap, inputs, _, _ = extended
    b, group = panel[0], book[1]
    if (not calibration.maturity.lt(net.FREEZE).all() or not filtered.maturity.lt(net.FREEZE).all()
            or not calibration.date.lt(calibration.maturity).all() or not filtered.date.lt(filtered.maturity).all()
            or ((filtered.date.dt.year <= 2015) & (filtered.maturity.dt.year >= 2015)).any()):
        raise ValueError("Invalid calibration period")
    start, end = "2026-01-01", str(snap.END.date())
    ref, old_table = net.prepare(panel, calibration)
    new, table = net.prepare(panel, filtered)
    all_reports = reports(data)
    alt, coverage = earnings.augment(new, group, all_reports)
    robust, coefficients = invariant.augment(new, group, moments, all_reports)
    state = study.consensus(panel, profiles, start)
    series, plan = assets.read(data, b.dates, overnight=False)
    _, short = assets.read(data, b.dates, overnight=True)
    pools = {key: funds.append(p, series) for key, p in (("guarded", ref), ("earnings", alt), ("invariant", robust))}
    accounts, daily, scheduled, orders = [], [], [], []
    for capital, fee, severe in study.base.cases("frozen"):
        for name, policy in ARMS.items():
            for fund_type, enabled in FUNDS.items():
                keys = dict(rule=name, funds=fund_type, capital=capital, cost_bps=fee, severe=severe)
                key = name if name in pools else "guarded"
                queue = None if policy is None else policy(inputs)
                d, t, e = study.original(pools[key], old_table if key == "guarded" else table, group, state,
                                         start, end, capital, fee, severe, plan if queue is None else short,
                                         enabled, sales=queue)
                if (not d.index.equals(b.dates[253:]) or not t.signal_date.lt(t.date).all()
                        or not t.date.lt(t.completion).all() or (t.completion > snap.END).any()
                        or t.risk_excess.max() > 1.e-10 or t.max_participation.max() > (.025 if severe else .05)+1.e-10
                        or (not enabled[0] and d.gold.abs().max() > 1.e-10)
                        or (not enabled[1] and d.bond.abs().max() > 1.e-10)):
                    raise ArithmeticError("Invalid order schedule or risk assessment")
                accounts.extend(dict(**keys, **part) for part in periods(d))
                daily.append(d.reset_index().assign(**keys))
                scheduled.append(t.assign(**keys))
                if len(e):
                    slots = b.dates.get_indexer(pd.DatetimeIndex(t.signal_date))
                    signal = slots[np.searchsorted(slots, e["index"], side="right")-1]
                    age = e["index"].to_numpy()+1-signal
                    if (age < 3).any() or (e.bought.gt(0.) & (age > 5)).any():
                        raise ValueError("Retry outside original order window")
                    orders.append(e.assign(signal=signal, age=age, **keys))
    result = pd.DataFrame(accounts)
    if len(result) != len(list(study.base.cases("frozen")))*len(ARMS)*len(FUNDS)*3 or result.duplicated([*KEYS, "period"]).any():
        raise ValueError("Incomplete mixed portfolios")
    return dict(accounts=result, daily=pd.concat(daily, ignore_index=True),
                scheduled=pd.concat(scheduled, ignore_index=True),
                extra=pd.concat(orders, ignore_index=True) if orders else pd.DataFrame(columns=KEYS),
                disclosures=coverage, coefficients=coefficients, overlap=overlap)


TIMING = (("daily", "date"), ("extra", "date"), ("scheduled", "completion"),
          ("coefficients", "signal_date"), ("disclosures", "signal_date"))


def check_prefix(reference, perturbed, boundary, *, fields=TIMING):
    """逐列比较输入变动之前的账户、委托和拟合结果，并确认试验实际改变了后续路径。"""
    rows = []
    for key, field in fields:
        a, b = reference[key], perturbed[key]
        x, y = (frame.loc[frame[field] <= boundary].reset_index(drop=True) for frame in (a, b))
        pd.testing.assert_frame_equal(x, y, check_exact=True)
        row = dict(table=key, through=boundary, identical_rows=len(x), later_rows=len(a)-len(x),
                   checked_nav=key == "daily", changed_later_nav=0)
        if key == "daily":
            pd.testing.assert_frame_equal(a[[*KEYS, field]], b[[*KEYS, field]], check_exact=True)
            later = a[field].gt(boundary)
            changed = (a.nav-b.nav).abs().gt(1.e-12)
            if not changed[later].any() or not len(x):
                raise AssertionError("Perturbation must affect future portfolios")
            row["changed_later_nav"] = int(changed[later].sum())
        rows.append(row)
    return pd.DataFrame(rows)


@contextmanager
def perturb(data, book):
    """只改写分界日之后的独立副本。重放原账户时不用对照组的持仓或订单。"""
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    def copy_arrays(name):
        with np.load(data/name, allow_pickle=False) as src:
            return {key: src[key] for key in src.files}

    boundary = snap.START
    stock = copy_arrays(snap.FILE)
    days = pd.DatetimeIndex(stock["days"])
    regular, mid = snap.calendar(days)
    later = regular.union(mid) > boundary
    stock["returns_e8"][days[253:] > boundary] *= -1
    for key in ("pb", "pe", "total_mv", "adv"):
        stock[key][later] *= 1.8
    stock["open_ratio"][later] *= .99
    stock["pressure"][later] *= -1.
    stock["capacity"][days > boundary] //= 2
    stock["profiles"][:, later, :] = 1.-stock["profiles"][:, later, :]
    other = copy_arrays(assets.FILE)
    after = pd.DatetimeIndex(other["days"]) > boundary
    for k, factor in (("change", -1.), ("opening", .99), ("capacity", .7), ("rates", 2.5)):
        other[k][after] *= factor
    company = copy_arrays(FILE)
    released = pd.DatetimeIndex(company["day"]) > boundary
    company["values"][released] *= -5.
    with TemporaryDirectory() as temp:
        path = Path(temp)
        for name in ("funds.npz", "repo_rates.npz", earnings.FILE, "market.npz", "history.npz"):
            copyfile(data/name, path/name)
        np.savez_compressed(path/assets.FILE, **other)
        np.savez_compressed(path/FILE, **company)
        yield path, snap.rebuild(book, stock), int(released.sum()), int(later.sum())


def timing_check(data, book, calibration, filtered, moments, reference):
    with perturb(data, book) as (path, other, n_reports, n_signals):
        changed = evaluate(path, book, other, calibration, filtered, moments)
    audit = check_prefix(reference, changed, snap.START)
    return audit.assign(perturbed_reports=n_reports, perturbed_signals=n_signals)


def run(data, output, *, check_timing=False):
    moments = []
    calibration, filtered = old.histories(data, moments=moments)
    book, extended = snap.load(data)
    tables = evaluate(data, book, extended, calibration, filtered, moments)
    if check_timing:
        tables["timing"] = timing_check(data, book, calibration, filtered, moments, tables)
        print(tables["timing"].to_string(index=False))
    study.base.save(tables, output)
    x = tables["accounts"]
    print(x[x.period.eq("additional") & x.funds.eq("both")].to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_mixed_forward")
    parser.add_argument("--pack", type=Path, metavar="CACHE")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--check-timing", action="store_true", help="扰动后段行情和财报，检查分界前结果")
    opts = parser.parse_args()
    if opts.pack and opts.check_timing:
        parser.error("Choose either --pack or --check-timing")
    if opts.pack:
        save_increment(opts.data, earnings.extract(opts.pack, opts.fetch, end=snap.END))
    else:
        run(opts.data, opts.output, check_timing=opts.check_timing)
