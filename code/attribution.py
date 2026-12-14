"""用月末信号、实有持仓和逐日截面回归解释两日执行组合。

归因只在组合回放结束后读取每日开盘前份额。用最近月末合格股票的当日收益估计因子
回报，保留停牌股票的零收益，退出日归零，下一天才从截面剔除。按四个原始风格与截距
对同规模评分做投影，只把不能被它们解释的部分记作 peer_increment。回归用于事后
解释，系数和当日剩余收益均不进入选股。回归截距是截面基准收益。
"""
from __future__ import annotations

from trading_cost import BPS

import numpy as np
import pandas as pd

from adaptive import FEATURES
from robustness import CANDIDATE, CONTROL

FACTORS = ("intercept", *FEATURES[:4], "peer_increment")
PARTS = (*FACTORS, "stock_residual", "outside_universe", "second_open_pnl", "transaction_cost")
KEYS = ["market", "sample", "strategy"]
STYLES = (CANDIDATE, CONTROL)


def factor_fit(styles, score, realized, weights):
    """等权截面回归。权重只用于组合归因，不参与股票收益的拟合。"""
    base = np.column_stack((np.ones(len(styles)), styles))
    innovation = score-base @ np.linalg.lstsq(base, score, rcond=None)[0]
    x = np.column_stack((base, innovation))
    premium, _, rank, _ = np.linalg.lstsq(x, realized, rcond=None)
    if rank != len(FACTORS) or not np.isfinite(premium).all():
        raise ValueError("Factor attribution requires a full-rank cross section")
    residual = realized-x @ premium
    exposure = weights @ x
    return {**dict(zip(FACTORS, exposure*premium)),
            **dict(zip(["exposure_"+k for k in FACTORS], exposure)),
            **dict(zip(["premium_"+k for k in FACTORS], premium)),
            "stock_residual": float(weights @ residual)}


def outside_rows(panel, s, day, index, held, weight, delta, starting_nav):
    """进入新月份时已不在合格截面中的旧仓。标明首个成交日及此后仍持有的部分。"""
    out = np.flatnonzero((held > 0) & ~s.eligible)
    rows = []
    for j in out:
        rows.append({"date": day, "signal_date": s.date, "code": panel.codes[j],
                     "first_session": index == s.execute_index,
                     "no_adv_capacity": not (np.isfinite(s.adv[j]) and s.adv[j] > 0),
                     "prior_weight": weight[j],
                     "pnl_on_initial_nav": held[j]*delta[j]/starting_nav})
    return rows


def attribute(panel, signals, forecasts, positions, daily):
    """按上日实有持仓计入收盘到收盘的收益，今日开盘补买带来的盈亏单列。"""
    signals_by_day = {s.execute_index: s for s in signals}
    rows, outside = [], []
    dates = panel.dates.get_indexer(daily.date)
    if (not len(dates) or len(positions) != len(dates) or dates[0] <= 0 or dates[0] not in signals_by_day
            or (np.diff(dates) != 1).any()):
        raise ValueError("Misaligned beginning-of-day holdings")
    for i, held, d in zip(dates, positions, daily.itertuples(), strict=True):
        if i in signals_by_day:
            s = signals_by_day[i]
            if s.index != i-1 or s.date != panel.dates[i-1]:
                raise ValueError("Misaligned month-end characteristics")
            score = forecasts[s.index].scores["peer5"]
        before = panel.marks[i-1]
        alive = ~(panel.out <= np.datetime64(panel.dates[i-1].date()))
        sample = s.eligible & alive
        if (held < -1e-11).any() or (held[~alive] > 1e-11).any() or (before[sample] <= 0).any():
            raise ValueError("Invalid attribution position or mark")
        after = np.where(panel.out <= np.datetime64(d.date.date()), 0., panel.marks[i])
        weight = held*before/d.prior
        realized = after[sample]/before[sample]-1
        factors = factor_fit(s.z[sample], score[sample], realized, weight[sample])
        other = held[~sample] @ (after[~sample]-before[~sample])/d.prior
        row = {"date": d.date, "signal_date": s.date, "stocks_in_fit": int(sample.sum()),
               "outside_weight": weight[~sample].sum(), "cash_weight": d.cash_before/d.prior,
               **factors, "outside_universe": other, "second_open_pnl": d.intraday/d.prior,
               "transaction_cost": -d.trading_cost/d.prior, "net_return": d.return_net}
        if (abs(sum(row[k] for k in PARTS)-d.return_net) > 1e-10
                or abs(weight.sum()+row["cash_weight"]-1.) > 1e-10):
            raise ArithmeticError(f"Attribution mismatch on {d.date}")
        outside.extend(outside_rows(panel, s, d.date, i, held, weight, after-before, daily.prior.iat[0]))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(outside)


def link(parts, returns):
    """用每日收益发生之前的净值连接收益贡献，各项之和等于整段复合回报。"""
    wealth = np.cumprod(1+returns)
    linked = np.r_[1., wealth[:-1]] @ parts
    if not np.isfinite(linked).all() or abs(linked.sum()-(wealth[-1]-1)) > 1e-9:
        raise ArithmeticError("Compounded contributions do not match portfolio net return")
    return linked


def intervals(days, returns):
    """最大回撤从前高之后的交易日算到谷底，前高可能就是期初现金。"""
    yield "sample", np.arange(len(days))
    wealth = np.r_[1., np.cumprod(1+returns)]
    trough = int((wealth/np.maximum.accumulate(wealth)-1).argmin())
    if trough:
        peak = int(wealth[:trough].argmax())
        yield "maximum_drawdown", np.arange(peak, trough)
    for year in days.year.unique():
        yield str(year), np.flatnonzero(days.year == year)


def audit_outside(root, stems, ledger, ref):
    """核对失去入选资格的存量股，收益以各区间起始净值为分母，按股票合并。"""
    items = pd.concat([pd.read_csv(root/f"{stem}_outside.csv", parse_dates=["date", "signal_date"])
                       for stem in stems], ignore_index=True)
    index = KEYS+["date"]
    if (items.duplicated(index+["code"]).any() or items.isna().any().any()
            or (items.prior_weight <= 0).any() or (items.prior_weight > 1+1e-10).any()
            or any(items[k].dtype != bool for k in ("first_session", "no_adv_capacity"))):
        raise ValueError("Invalid outside position")
    matches = items.merge(ledger.reset_index()[index+["signal_date"]], on=index+["signal_date"],
                          how="left", validate="many_to_one", indicator=True)
    if (matches._merge != "both").any():
        raise ValueError("Unknown observation in outside positions")
    dates = ledger.reset_index()
    dates["first"] = ~dates.duplicated(KEYS+["signal_date"])
    first = dates.set_index(index)["first"].reindex(pd.MultiIndex.from_frame(items[index]))
    if not np.array_equal(first, items.first_session):
        raise ValueError("Incorrect first session")
    by_day = items.groupby(index)[["prior_weight", "pnl_on_initial_nav"]].sum().reindex(ledger.index, fill_value=0.)
    normalized = ref.prior/ref.prior.groupby(level=KEYS).transform("first")
    np.testing.assert_allclose(by_day.prior_weight, ledger.outside_weight, atol=1e-10, rtol=0)
    np.testing.assert_allclose(by_day.pnl_on_initial_nav, ledger.outside_universe*normalized, atol=1e-10, rtol=0)
    items["first_pnl"] = items.pnl_on_initial_nav.where(items.first_session, 0.)
    items["later_pnl"] = items.pnl_on_initial_nav.where(~items.first_session, 0.)
    items["no_capacity_pnl"] = items.pnl_on_initial_nav.where(items.no_adv_capacity, 0.)
    table = items.groupby(KEYS+["code"], as_index=False).agg(
        first_date=("date", "min"), last_date=("date", "max"), sessions=("date", "size"),
        no_capacity_sessions=("no_adv_capacity", "sum"), peak_weight=("prior_weight", "max"),
        first_close_pnl=("first_pnl", "sum"), after_first_close_pnl=("later_pnl", "sum"),
        no_capacity_pnl=("no_capacity_pnl", "sum"), contribution=("pnl_on_initial_nav", "sum"))
    table.sort_values(KEYS+["contribution"], ascending=[True, True, True, False]).to_csv(
        root/"outside_contributions.csv", index=False, float_format="%.12g")
    return len(items)


def audit(root, followup):
    """从导出的两日流水核对分项，校验两策略共用同一回归并生成区间归因。"""
    detail, reference = [], []
    stems = ["settlement", "followup"] if followup else ["settlement"]
    for stem in stems:
        d = pd.read_csv(root/f"{stem}_daily.csv", parse_dates=["date"])
        t = pd.read_csv(root/f"{stem}_rebalances.csv", parse_dates=["signal_date", "date"])
        if stem == "followup":
            d = d[d.coverage.eq("as_observed")].assign(market="sz")
            t = t[t.coverage.eq("as_observed")].assign(market="sz")
        def core(rows):
            return rows[rows.strategy.isin(STYLES) & rows.cost_bps.eq(BPS) & rows.execution.eq("next_open")]
        index = KEYS+["date"]
        path = core(d).merge(core(t)[index+["signal_date"]], on=index, how="left", validate="one_to_one")
        path = path.sort_values(index)
        path["signal_date"] = path.groupby(KEYS).signal_date.ffill()
        reference.append(path)
        detail.append(pd.read_csv(root/f"{stem}_attribution.csv", parse_dates=["date", "signal_date"]))
    ledger = pd.concat(detail, ignore_index=True).set_index(index).sort_index()
    ref = pd.concat(reference, ignore_index=True).set_index(index).sort_index()
    if (not ledger.index.equals(ref.index) or not ledger.index.is_unique or ledger.isna().any().any()
            or not ledger.signal_date.equals(ref.signal_date) or (ledger.stocks_in_fit < len(FACTORS)).any()
            or not np.isfinite(ledger.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete daily attribution or inconsistent signal dates")
    for k in FACTORS:
        np.testing.assert_allclose(ledger[k], ledger["exposure_"+k]*ledger["premium_"+k], atol=1e-10, rtol=0)
    fit = ["stocks_in_fit", *("premium_"+k for k in FACTORS)]
    np.testing.assert_allclose(ledger.xs(CANDIDATE, level="strategy")[fit],
                               ledger.xs(CONTROL, level="strategy")[fit], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ledger.exposure_intercept+ledger.outside_weight+ledger.cash_weight,
                               1., atol=1e-10, rtol=0)
    np.testing.assert_allclose(ledger.cash_weight, ref.cash_before/ref.prior, atol=1e-10, rtol=0)
    np.testing.assert_allclose(ledger.second_open_pnl, ref.intraday/ref.prior, atol=1e-10, rtol=0)
    np.testing.assert_allclose(ledger.transaction_cost, -ref.trading_cost/ref.prior, atol=1e-10, rtol=0)
    np.testing.assert_allclose(ledger.net_return, ref.return_net, atol=1e-10, rtol=0)
    errors = (ledger[list(PARTS)].sum(axis=1)-ref.return_net).abs()
    if errors.max() > 1e-10:
        raise ArithmeticError("Unreconciled daily attribution")
    outside = audit_outside(root, stems, ledger, ref)
    summaries = []
    for key, frame in ledger.groupby(level=KEYS):
        days = frame.index.get_level_values("date")
        actual = ref.loc[frame.index]
        returns = actual.return_net.to_numpy()
        for label, idx in intervals(days, returns):
            value = actual.nav.iloc[idx[-1]]/actual.prior.iloc[idx[0]]-1
            linked = link(frame[list(PARTS)].to_numpy()[idx], returns[idx])
            if abs(value-linked.sum()) > 1e-9:
                raise ArithmeticError("Linked contributions differ from the NAV endpoints")
            summaries.append({**dict(zip(KEYS, key)), "period": label,
                              "first_return_date": days[idx[0]], "last_return_date": days[idx[-1]],
                              "sessions": len(idx), **dict(zip(PARTS, linked)), "total_return": value})
    pd.DataFrame(summaries).to_csv(root/"attribution_summary.csv", index=False, float_format="%.12g")
    return {"passed": True, "daily_rows": len(ledger), "outside_rows": outside, "periods": len(summaries),
            "max_daily_error": float(errors.max())}
