"""按信号日的成交能力修正目标，比较原组合、原名单内调整、启用原排名缓冲区三种做法。

每个证券的可动金额取自同一 20 日平均成交额和两日共享参与率，以委托上限价折算为份额。
先为卖不出的旧仓留位置，再在持仓上下界内按原逆波动率比例分配。仅当主名单全部用到上界
仍缺仓时，reserve 才允许缓冲区其他股票参与。备选股不得挤掉主名单可实现的权重。
该检验由连续账户的缺仓现象触发，未得到新样本验证。未成交、涨跌停、费用会使实仓偏离计划。
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import research as r
from continuity import handoff, metrics, scores
from history import COSTS, FIRST, LAST, MARKETS, check_funding, load as load_history
from liquidation import market_inputs
from market_data import describe
from robustness import CANDIDATE, CONTROL
from settlement import replay

POLICIES = ("original", "bounded", "reserve")
STRATEGIES = (CONTROL, CANDIDATE)
BASE = ["market", "strategy", "cost_bps", "policy", "origin"]
SEGMENTS = {"history": ("archive", "bridge", "earlier", "course", "recent"),
            "course": ("course", "recent")}


def distribute(w, lower, upper, total):
    """求最接近原比例的有界权重。最小化 sum((x-w)^2/w)，总额限制在可行区间。"""
    if (not (w.shape == lower.shape == upper.shape and w.ndim == 1)
            or not all(np.isfinite(a).all() for a in (w, lower, upper))
            or not np.isfinite(total) or (w <= 0).any() or (lower < 0).any() or (lower > upper).any()):
        raise ValueError("Invalid allocation interval or weights")
    if total <= lower.sum():
        return lower.copy()
    if total >= upper.sum():
        return upper.copy()
    # 截断后的总仓位是非降分段线性函数，在相邻断点之间按斜率精确反解。
    knots = np.r_[lower/w, upper/w]
    order = np.argsort(knots, kind="stable")
    knots = knots[order]
    slope = np.cumsum(np.r_[w, -w][order])
    levels = lower.sum()+np.cumsum(slope[:-1]*np.diff(knots))
    hit = np.flatnonzero(levels >= total)
    if not hit.size:
        if abs(total-upper.sum()) > 1e-10:
            raise ArithmeticError("Infeasible allocation")
        return upper.copy()
    j = hit[0]
    base = levels[j-1] if j else lower.sum()
    scale = knots[j]+(total-base)/slope[j]
    result = np.clip(scale*w, lower, upper)
    if abs(result.sum()-total) > 1e-10:
        raise ArithmeticError("Unbalanced allocation after clipping")
    return result


def project(target, held, capacity, cap, reserve):
    """reserve 为备选股的非负相对权重。零表示这个阶段不可买入该股。"""
    if (not all(x.shape == target.shape and np.isfinite(x).all() and (x >= 0).all()
                for x in (target, held, capacity, reserve)) or not 0 < cap <= 1
            or held.sum() > 1+1e-10 or target.sum() > 1+1e-10 or ((reserve > 0) & (target > 0)).any()):
        raise ValueError("Invalid inventory or overlapping reserve list")
    floor = np.maximum(held-capacity, 0.)
    ceiling = np.maximum(floor, np.minimum(cap, held+capacity))
    plan = floor.copy()
    budget = target.sum()
    primary_ceiling = np.where(target > 0, ceiling, floor).sum()
    # 极小正数也会触发下个月的留仓缓冲。只按真实可用上界判断是否启动备选名单。
    for weights in (target, reserve):
        if weights is reserve and budget <= primary_ceiling+1e-12:
            break
        use = weights > 0
        if not use.any() or budget <= plan.sum()+1e-12:
            break
        plan[use] = distribute(weights[use], floor[use], ceiling[use], budget-plan[~use].sum())
    allowed = (target > 0) | (reserve > 0)
    maximum = np.where(allowed, ceiling, floor).sum()
    if (abs(plan.sum()-np.clip(budget, floor.sum(), maximum)) > 1e-10
            or (np.abs(plan-held) > capacity+1e-10).any()
            or ((plan > cap+1e-10) & (plan > floor+1e-10)).any()):
        raise ArithmeticError("Order not achievable at signal prices")
    return plan, floor, ceiling


def minimum_turnover(plan, held, floor, ceiling, primary, backup):
    """保留两组预算，先最小化换手，再尽量贴近原逆波动率比例。金额按期初净值归一化。

    clip(held, floor, ceiling) 是满足强制交易后的仓位。每组达到指定总额至少还需要
    交易该总额和组内现仓的差值。达到下界时，除强制卖出外该组只能净买或只能净卖。
    每个证券的新委托都不得越过原计划或把买单改成卖单。
    """
    arrays = (plan, held, floor, ceiling, primary, backup)
    if (plan.ndim != 1 or not all(x.shape == plan.shape and np.isfinite(x).all()
                                  and (x >= 0).all() for x in arrays)
            or (floor > held).any() or (plan < floor).any() or (plan > ceiling).any()
            or ((primary > 0) & (backup > 0)).any()):
        raise ValueError("Invalid trade bounds or overlapping lists")
    outside = (primary == 0) & (backup == 0)
    if (plan[outside] != floor[outside]).any():
        raise ValueError("Holdings outside both lists must exit up to the sell limit")
    result = plan.copy()
    lower_bound = np.abs(held[outside]-plan[outside]).sum()
    for weights in (primary, backup):
        use = weights > 0
        if not use.any():
            continue
        proposed = plan[use]
        anchor = np.minimum(held[use], ceiling[use])
        gap = proposed.sum()-anchor.sum()
        lower_bound += (held[use]-anchor).sum()+abs(gap)
        if abs(gap) <= 1e-12:
            result[use] = anchor
        else:
            lower = anchor if gap > 0 else np.minimum(anchor, proposed)
            upper = anchor if gap < 0 else np.maximum(anchor, proposed)
            result[use] = distribute(weights[use], lower, upper, proposed.sum())
        if abs(result[use].sum()-proposed.sum()) > 1e-10:
            raise ArithmeticError("Budget changed within a priority group")
    before = np.abs(plan-held).sum()
    after = np.abs(result-held).sum()
    if (abs(after-lower_bound) > 1e-10 or after > before+1e-10
            or (result < np.minimum(plan, held)-1e-12).any()
            or (result > np.maximum(plan, held)+1e-12).any()
            or (result < floor-1e-12).any() or (result > ceiling+1e-12).any()):
        raise ArithmeticError("Trade plan failed the turnover bound")
    return result, {"reserve_plan_turnover": before/2, "minimum_plan_turnover": lower_bound/2}


def guarded_turnover(plan, held, ceiling, primary, backup, score, vol, codes):
    """在同一组内等额缩小一笔买单和一笔卖单。仅保留评分不低、历史波动不高的旧股。

    买单按波动率从低到高处理。为每笔买单选评分达到要求的最低分卖单。假设某个更优
    配对给当前买单分配了更高分卖单，而将这里选出的卖单留给下一笔。交换两笔后，
    更高分卖单也满足后者更宽的波动率限制。对分拆金额重复交换即可达到最大抵消金额。
    证券代码为最后的平局规则，不依赖输入列序。超上限的强制减仓无法参与配对。
    """
    fields = (plan, held, ceiling, primary, backup)
    if (plan.ndim != 1 or not all(x.shape == plan.shape for x in (*fields, score, vol, codes))
            or not all(np.isfinite(x).all() and (x >= 0).all() for x in fields)
            or ((primary > 0) & (backup > 0)).any() or (plan > ceiling).any()):
        raise ValueError("Invalid matched cancellation inputs")
    anchor = np.minimum(held, ceiling)
    delta = anchor-plan
    room = np.abs(delta)
    result = plan.copy()
    pairs = 0
    for weight in (primary, backup):
        use = weight > 0
        if (not np.isfinite(score[use]).all() or not np.isfinite(vol[use]).all()
                or (vol[use] < 0).any() or len(np.unique(codes[use])) != use.sum()):
            raise ValueError("Missing signal data or duplicate identifiers in a priority group")
        buy = np.flatnonzero(use & (delta < -1e-12))
        sell = np.flatnonzero(use & (delta > 1e-12))
        if not len(buy) or not len(sell):
            continue
        buy = buy[np.lexsort((codes[buy], -score[buy], vol[buy]))]
        sell = sell[np.lexsort((codes[sell], -vol[sell], score[sell]))]
        for i in buy:
            allowed = (room[sell] > 1e-13) & (vol[sell] <= vol[i]) & (score[sell] >= score[i])
            for j in sell[allowed]:
                qty = min(room[i], room[j])
                room[i] -= qty
                room[j] -= qty
                pairs += 1
                if room[i] <= 1e-13:
                    break
        # 完全撤减后恢复精确的原持仓，避免舍入余数影响下月的留仓资格。
        changed = use & (room < np.abs(delta))
        residual = np.where(room[changed] <= 1e-13, 0., room[changed])
        result[changed] = anchor[changed]-np.sign(delta[changed])*residual
        change = (result-plan)[use]
        if (abs(change.sum()) > 1e-10 or change @ score[use] < -1e-10 or change @ vol[use] > 1e-10
                or (result < np.minimum(held, plan)-1e-12).any()
                or (result > np.maximum(held, plan)+1e-12).any()
                or (result > ceiling+1e-12).any()):
            raise ArithmeticError("Matched orders violated direction, budget or risk constraints")
    return result, pairs


class Adjust:
    def __init__(self, spec, cfg, forecasts, policy, codes=None):
        if policy not in (*POLICIES, "low_turnover", "guarded"):
            raise ValueError("Unknown capacity treatment")
        self.spec, self.cfg, self.forecasts, self.policy = spec, cfg, forecasts, policy
        if policy == "guarded" and codes is None:
            raise ValueError("Guarded cancellation needs stable security identifiers")
        self.codes = codes
        self.log = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        if len(history) != signal.index+1:
            raise ValueError("Prices must end on the signal date")
        value = units*history[-1]
        nav = value.sum()+cash
        held, capacity = value/nav, limits/(upper*nav)
        cap = self.cfg["inverse_volatility_weight_cap"]
        reserve = np.zeros_like(target)
        primary = target > 0
        if self.policy in ("reserve", "low_turnover", "guarded"):
            model = self.spec["model"]
            score = (self.forecasts[signal.index].scores[model] if model else
                     np.nan_to_num(signal.z, nan=0) @ self.spec["weights"])
            depth = int(np.ceil(self.spec["holdings"]*self.spec["buffer"]))
            ids = np.flatnonzero(signal.eligible)
            ranked = ids[np.argsort(-score[ids], kind="stable")[:depth]]
            extra = ranked[~primary[ranked]]
            sd = signal.volatility[extra]
            reserve[extra] = np.divide(1., sd, out=np.zeros_like(sd), where=np.isfinite(sd) & (sd > 0))
        planned, floor, ceiling = project(target, held, capacity, cap, reserve)
        extra_fields = {}
        if self.policy in ("low_turnover", "guarded"):
            original = planned
            planned, extra_fields = minimum_turnover(original, held, floor, ceiling, target, reserve)
            extra_fields["matched_pairs"] = 0
            if self.policy == "guarded":
                planned, extra_fields["matched_pairs"] = guarded_turnover(
                    original, held, ceiling, target, reserve, score, signal.volatility, self.codes)
            actual = np.abs(planned-held).sum()/2
            affected = primary | (reserve > 0)
            delta = (planned-original)[affected]
            extra_fields.update(plan_turnover=actual,
                                saved_plan_turnover=extra_fields["reserve_plan_turnover"]-actual,
                                score_change=delta @ score[affected],
                                weighted_vol_change=delta @ signal.volatility[affected])
        basic = np.clip(target, floor, ceiling)
        projected = basic if self.policy == "original" else planned
        original_room = np.where(primary, ceiling, floor).sum()
        extra = reserve > 0
        self.log.append({**extra_fields, "signal_date": signal.date, "desired": target.sum(), "held": held.sum(),
                         "floor_weight": floor.sum(), "primary_ceiling": original_room,
                         "reserve_ceiling": (ceiling[extra]-floor[extra]).sum(),
                         "original_projected": basic.sum(), "projected": projected.sum(),
                         "reserve_added": (projected[extra]-floor[extra]).sum(),
                         "reserve_names": int((projected[extra] > floor[extra]+1e-12).sum()),
                         "target_names": int((projected > 0).sum()),
                         "unavoidable_excess": np.maximum(floor-cap, 0.).sum(),
                         "excess_above_cap": np.maximum(projected-cap, 0.).sum()})
        return target if self.policy == "original" else planned

    @staticmethod
    def after_close(units, mark, cash, order, fee):
        return order


def run_window(panel, signals, forecasts, prices, spec, cfg, policy, state=None, trace=None, *,
               mode="next_open"):
    rule = Adjust(spec, cfg, forecasts, policy, panel.codes)
    d, t, end = replay(panel, signals, forecasts, spec, cfg, prices, mode, state,
                       target_rule=rule, opening_positions=trace)
    audit = pd.DataFrame(rule.log)
    if not audit.signal_date.equals(t.signal_date):
        raise ValueError("Misaligned capacity signal")
    t = pd.concat([t, audit.drop(columns="signal_date")], axis=1)
    close = d.set_index("date").loc[t.completion]
    t["realized"] = (1-close.cash/close.nav).to_numpy()
    return d, t, end



def paired_months(panel, signals, forecasts, prices, spec, cfg, trace, daily, orders):
    """每月从原策略真实日初仓位独立重放一次，月末丢弃影子账户。不得串联为净值。"""
    starts = [s.execute_index for s in signals]+[panel.dates.get_loc(daily.date.iat[-1])+1]
    rows = []
    for ix, s in enumerate(signals):
        a, b = starts[ix:ix+2]
        offset = a-starts[0]
        state = trace[offset], daily.cash_before.iat[offset]
        one = dict(cfg, backtest_start=str(panel.dates[a].date()), backtest_end=str(panel.dates[b-1].date()))
        for policy in POLICIES:
            if policy == "original":
                d = daily.iloc[offset:offset+b-a]
                t = orders.iloc[ix]
            else:
                rule = Adjust(spec, cfg, forecasts, policy)
                d, trades, _ = replay(panel, [s], forecasts, spec, one, prices, "next_open",
                                      state, target_rule=rule)
                t = trades.iloc[0]
                np.testing.assert_allclose(rule.log[0]["desired"], orders.desired.iat[ix], rtol=0, atol=1e-12)
            rows.append({"policy": policy, "signal_date": s.date, "date": t.date, "completion": t.completion,
                         "end": d.date.iat[-1], "opening_nav": d.prior.iat[0],
                         "opening_cash": d.cash_before.iat[0], "opening_holdings": int((state[0] > 0).sum()),
                         "desired": orders.desired.iat[ix], "first_buys": t.first_buys,
                         "second_buys": t.second_buys, "first_sales": t.first_sales,
                         "max_participation": t.max_participation, "turnover": t.turnover,
                         "completion_nav": d.nav.iat[1], "completion_cash": d.cash.iat[1],
                         "closing_nav": d.nav.iat[-1], "realized": 1-d.cash.iat[1]/d.nav.iat[1],
                         "net_return": d.nav.iat[-1]/d.prior.iat[0]-1})
    return pd.DataFrame(rows)


def study_market(data, market):
    hist = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    old, adv, auctions = load_history(data/"history.npz", market)
    past = [s for s in r.build_signals(old, hist, adv20=adv) if s.execute_index is not None]
    panel, signals, prices = market_inputs(data, market)
    past_scores, forecasts = scores(old, past), scores(panel, signals)
    fixed = {s["strategy"]: s for s in r.make_specs(hist)}
    end_date = str(panel.dates[-1].date())
    course = [s for s in signals if panel.dates[s.execute_index] >= pd.Timestamp("2018-01-01")]
    paths, events, monthly = [], [], []
    for name, fee, policy in product(STRATEGIES, COSTS, POLICIES):
        spec = dict(fixed[name], cost_bps=fee)
        keys = dict(market=market, strategy=name, cost_bps=fee, policy=policy)
        trace = [] if policy == "original" else None
        d, t, (units, cash) = run_window(old, past, past_scores, auctions, spec, hist, policy, trace=trace)
        if trace is not None:
            pair = paired_months(old, past, past_scores, auctions, spec, hist, trace, d, t)
            monthly.append(pair.assign(market=market, strategy=name, cost_bps=fee))
        paths.append(d.assign(**keys, origin="history"))
        events.append(t.assign(**keys, origin="history"))
        mapped, _ = handoff(old, panel, signals[0].index, units)
        for origin, cohort, state in (("history", signals, (mapped, cash)), ("course", course, None)):
            start = str(panel.dates[cohort[0].execute_index].date())
            cfg = dict(r.DEFAULT_CONFIG, backtest_start=start, backtest_end=end_date)
            trace = [] if policy == "original" and origin == "history" else None
            d, t, _ = run_window(panel, cohort, forecasts, prices, spec, cfg, policy, state, trace)
            if trace is not None:
                pair = paired_months(panel, cohort, forecasts, prices, spec, cfg, trace, d, t)
                monthly.append(pair.assign(market=market, strategy=name, cost_bps=fee))
            paths.append(d.assign(**keys, origin=origin))
            events.append(t.assign(**keys, origin=origin))
    return tuple(pd.concat(tables, ignore_index=True) for tables in (paths, events, monthly))


def study(root, data):
    root.mkdir(parents=True, exist_ok=True)
    batches = []
    for market in MARKETS:
        batches.append(study_market(data, market))
        print(f"{market} liquidity-aware targets completed.", flush=True)
    for kind, tables in zip(("daily", "rebalances", "paired_months"), zip(*batches)):
        r.save_csv(pd.concat(tables, ignore_index=True), root/f"capacity_{kind}.csv")
    r.write_json(root/"capacity.json", {
        "source": describe(Path(__file__)), "execution": "next_open", "policies": list(POLICIES),
        "start": FIRST, "origins": SEGMENTS, "unit_rmb": r.DEFAULT_CONFIG["initial_capital_rmb"],
        "objective": "Reduce the absolute gap between intended and funded equity exposure.",
        "matched": "Reset to original positions and cash each month. Never compound these standalone returns.",
        "limits": "Exploratory after inspecting continuous returns. No added impact beyond turnover fees.",
        "reserve": "Only unused names in the existing rank buffer, after primary upper bounds bind."})


def reference(root, kind):
    """按时间顺序取已经独立复核的旧路径。起点和持仓必须匹配。"""
    dates = ["date"] if kind == "daily" else ["signal_date", "date", "completion"]

    def read(name):
        frame = pd.read_csv(root/f"{name}_{kind}.csv", parse_dates=dates)
        return frame[frame.strategy.isin(STRATEGIES)]

    history, extended = read("history"), read("continuity")
    regular, later = read("settlement"), read("followup")
    recent = later[later.coverage.eq("as_observed") & later["sample"].eq("carry")].assign(market="sz")
    start = pd.concat([regular, recent], ignore_index=True)
    start = start[start.execution.eq("next_open") & start["sample"].isin(["course", "carry"])]
    long = pd.concat([history, extended[extended.scenario.eq("continuous")]], ignore_index=True)
    keys = BASE[:3]
    return {(m, s, c, origin): frame.sort_values("date")
            for origin, table in (("history", long), ("course", start))
            for (m, s, c), frame in table.groupby(keys)}


def check_bounds(t, policy, cfg):
    if ((t.max_participation > cfg["capacity_participation"]+1e-10).any()
            or (t[["desired", "target", "realized", "held", "floor_weight"]] > 1+1e-9).any().any()
            or (t.floor_weight > t.held+1e-9).any() or (t.primary_ceiling < t.floor_weight-1e-9).any()
            or (t.reserve_names > np.ceil(t.selected*cfg["buffer_multiple"])-t.selected).any()
            or (t.effective_target_count > (t.selected if policy == "original" else t.target_names)+1e-8).any()
            or (t[["first_buys", "second_buys", "first_sales", "max_participation", "turnover", "fills",
                   "desired", "floor_weight", "realized", "projected", "reserve_names", "reserve_added",
                   "reserve_ceiling", "unavoidable_excess", "excess_above_cap"]] < -1e-9).any().any()):
        raise ValueError("Invalid liquidity-aware order")
    np.testing.assert_allclose(t.excess_above_cap, t.unavoidable_excess, rtol=0, atol=1e-9)
    if policy not in ("reserve", "low_turnover", "guarded"):
        np.testing.assert_allclose(t[["reserve_added", "reserve_ceiling", "reserve_names"]], 0., atol=1e-10)
    expected = np.clip(t.desired, t.floor_weight, t.primary_ceiling+t.reserve_ceiling)
    if policy == "original":
        np.testing.assert_allclose(t.target, t.desired, atol=1e-10, rtol=0)
        expected = t.original_projected
    else:
        np.testing.assert_allclose(t.target, t.projected, atol=1e-10, rtol=0)
        if (abs(t.projected-t.desired) > abs(t.original_projected-t.desired)+1e-9).any():
            raise ArithmeticError("Projection made the signal-date shortfall worse")
    np.testing.assert_allclose(t.projected, expected, atol=1e-9, rtol=0)
    extra = np.minimum(np.maximum(t.desired-t.primary_ceiling, 0.), t.reserve_ceiling)
    np.testing.assert_allclose(t.reserve_added, extra, atol=1e-9, rtol=0)


def check_inactive(d, t, other, orders):
    """首次启用备选股前，两种实现的订单和每日账本必须完全相同。"""
    active = np.flatnonzero(t.reserve_added > 0)
    n = active[0] if len(active) else len(t)
    end = (d.date < t.date.iat[n]).sum() if n < len(t) else len(d)
    for left, right, count in ((d, other, end), (t, orders, n)):
        cols = left.select_dtypes("number").columns.difference(["reserve_ceiling"])
        np.testing.assert_array_equal(left[cols].iloc[:count], right[cols].iloc[:count])


def summarize(d, t, cfg, sample):
    gap = t.realized-t.desired
    return {**metrics(d, t, cfg, sample in ("recent", "bridge")),
            "mean_desired": t.desired.mean(), "mean_realized": t.realized.mean(),
            "mean_abs_gap": gap.abs().mean(), "mean_shortfall": (-gap).clip(lower=0.).mean(),
            "mean_overshoot": gap.clip(lower=0.).mean(),
            "max_abs_gap": gap.abs().max(), "planned_abs_gap": (t.projected-t.desired).abs().mean(),
            "reserve_months": int((t.reserve_added > 1e-10).sum()), "mean_reserve": t.reserve_added.mean(),
            "mean_reserve_names": t.reserve_names.mean(), "forced_excess_months": int((t.floor_weight > t.desired+1e-10).sum())}



def segment_dates(dates):
    return np.select([dates < "2015-01-01", dates <= LAST, dates < "2018-01-01", dates < "2026-01-01"],
                     ["archive", "bridge", "earlier", "course"], default="recent")



def paired_uncertainty(df):
    """同步抽取整段月份，保留两地共振。区间逐项报告，不覆盖研究过程中尝试过的所有设计。"""
    rows = []
    for sample in ("archive", "course"):
        subset = df[segment_dates(df.date) == sample]
        calendar = pd.DatetimeIndex(sorted(subset.date.unique()))
        if len(calendar) < 36 or (np.diff(calendar.to_period("M").asi8) != 1).any():
            raise ValueError("Monthly comparison requires contiguous months")
        groups = dict(iter(subset.groupby(BASE[:-1])))
        stats, names = [], []
        for k, group in groups.items():
            if not np.array_equal(group.date, calendar):
                raise ValueError("Cannot resample different monthly paths")
            if k[-1] == "original":
                continue
            old = groups[*k[:-1], "original"]
            for metric, diff in (
                    ("gap_reduction", abs(old.realized-old.desired).to_numpy()-abs(group.realized-group.desired).to_numpy()),
                    ("net_return_change", group.net_return.to_numpy()-old.net_return.to_numpy()),
                    ("turnover_change", group.turnover.to_numpy()-old.turnover.to_numpy())):
                names.append(dict(zip(BASE[:-1], k), metric=metric))
                stats.append(diff)
        values = np.stack(stats, axis=1)
        n = len(calendar)
        leave_out = np.stack([values[calendar.year != year].mean(axis=0) for year in calendar.year.unique()])
        seed = 20261210
        for block in (3, 6, 12):
            rng = np.random.default_rng(seed)
            start = rng.integers(0, n, size=(2000, (n+block-1)//block))
            index = (start[..., None]+np.arange(block)).reshape(len(start), -1)[:, :n] % n
            # 每轮的月度次数作为权重。各列共用同一批月份，避免把沪深当成两倍样本。
            count = np.zeros((len(index), n))
            np.add.at(count, (np.arange(len(index))[:, None], index), 1.)
            low, high = np.quantile((count @ values)/n, [.025, .975], axis=0)
            for j, key in enumerate(names):
                rows.append(dict(key, sample=sample, months=n, block_months=block, seed=seed,
                                 replicates=len(index), mean=values[:, j].mean(), low_95=low[j], high_95=high[j],
                                 omit_year_min=leave_out[:, j].min(), omit_year_max=leave_out[:, j].max()))
    return pd.DataFrame(rows)


def paired_audit(root, paths, trades, cfg):
    df = pd.read_csv(root/"capacity_paired_months.csv", parse_dates=["signal_date", "date", "completion", "end"])
    matched = dict(iter(df.groupby(BASE[:-1])))
    if (set(matched) != set(product(MARKETS, STRATEGIES, COSTS, POLICIES))
            or df.isna().any().any() or not np.isfinite(df.select_dtypes("number")).all().all()
            or (df[["opening_cash", "completion_cash", "first_buys", "first_sales", "second_buys",
                    "max_participation", "turnover"]] < -1e-10).any().any()
            or (df[["opening_nav", "completion_nav", "closing_nav"]] <= 0).any().any()
            or (df.completion_cash > df.completion_nav+1e-9).any()
            or (df.max_participation > cfg["capacity_participation"]+1e-10).any()):
        raise ValueError("Incomplete or invalid monthly comparisons")
    rows = []
    for key, p in matched.items():
        market, strategy, fee, policy = key
        original = market, strategy, fee, "original", "history"
        d, t = paths[original], trades[original]
        starts = pd.DatetimeIndex(d.date).get_indexer(t.date)
        ends = np.r_[starts[1:]-1, len(d)-1]
        held = np.r_[0, d.holdings.to_numpy()[starts[1:]-1]]
        if ((starts < 0).any() or not np.array_equal(p.end, d.date.iloc[ends])
                or any(not np.array_equal(p[col], t[col]) for col in ("signal_date", "date", "completion"))):
            raise ValueError("Wrong dates for matched rebalances")
        np.testing.assert_allclose(p[["opening_nav", "opening_cash", "opening_holdings", "desired"]],
                                   np.column_stack([d.prior.iloc[starts], d.cash_before.iloc[starts], held,
                                                    t.desired]), atol=1e-9, rtol=0)
        gross = p.first_buys+p.second_buys+p.first_sales
        cash = p.opening_cash+p.first_sales-p.first_buys-p.second_buys-gross*fee/10000
        np.testing.assert_allclose(p[["completion_cash", "turnover", "realized", "net_return"]],
                                   np.column_stack([cash, gross/(2*p.opening_nav), 1-cash/p.completion_nav,
                                                    p.closing_nav/p.opening_nav-1]), atol=1e-9, rtol=0)
        if policy == "original":
            np.testing.assert_allclose(p[["completion_nav", "closing_nav", "turnover", "realized"]],
                                       np.column_stack([d.nav.iloc[starts+1], d.nav.iloc[ends], t.turnover,
                                                        t.realized]), atol=1e-9, rtol=0)
        base = matched[original[:-1]]
        gap = abs(p.realized-p.desired).to_numpy()
        gain = abs(base.realized-base.desired).to_numpy()-gap
        delta = p.net_return.to_numpy()-base.net_return.to_numpy()
        for sample in SEGMENTS["history"]:
            take = segment_dates(p.date) == sample
            rows.append(dict(zip(BASE[:-1], key), sample=sample, months=int(take.sum()),
                             mean_abs_gap=gap[take].mean(), gap_reduction=gain[take].mean(),
                             gap_improved=int((gain[take] > 1e-9).sum()),
                             gap_worse=int((gain[take] < -1e-9).sum()),
                             mean_monthly_return_change=delta[take].mean(),
                             median_monthly_return_change=np.median(delta[take]),
                             mean_turnover_change=(p.turnover.to_numpy()-base.turnover.to_numpy())[take].mean()))
    r.save_csv(pd.DataFrame(rows), root/"capacity_paired.csv")
    r.save_csv(paired_uncertainty(df), root/"capacity_uncertainty.csv")
    return len(df)


def audit(root, cfg, source):
    info = json.loads((root/"capacity.json").read_text(encoding="utf-8"))
    if (info["source"]["sha256"] != source or info["policies"] != list(POLICIES)
            or info["unit_rmb"] != cfg["initial_capital_rmb"] or info["start"] != FIRST
            or info["execution"] != "next_open"):
        raise ValueError("Unexpected settings in capacity test")
    daily = pd.read_csv(root/"capacity_daily.csv", parse_dates=["date"])
    logs = pd.read_csv(root/"capacity_rebalances.csv", parse_dates=["signal_date", "date", "completion"])
    paths, trades = (dict(iter(f.groupby(BASE))) for f in (daily, logs))
    reference_days, reference_orders = reference(root, "daily"), reference(root, "rebalances")
    required = set(product(MARKETS, STRATEGIES, COSTS, POLICIES, SEGMENTS))
    if (set(paths) != required or set(trades) != required
            or any(f.isna().any().any() or not np.isfinite(f.select_dtypes("number")).all().all()
                   for f in (daily, logs))):
        raise ValueError("Incomplete liquidity-aware paths")
    rows, error = [], 0.
    for k in sorted(required):
        market, name, fee, policy, origin = k
        match = market, name, fee, origin
        d, t = paths[k], trades[k]
        ref, orders = reference_days[match], reference_orders[match]
        dates = pd.DatetimeIndex(d.date)
        first = np.flatnonzero(~dates.to_period("M").duplicated())
        if (dates.has_duplicates or not dates.is_monotonic_increasing or not np.array_equal(dates, ref.date)
                or not np.array_equal(dates[first], t.date) or not np.array_equal(dates[first+1], t.completion)
                or not np.array_equal(dates[first[1:]-1], t.signal_date.iloc[1:])):
            raise ValueError("Wrong liquidity-aware calendar")
        for field in ("selected", "signal_date", "date", "completion"):
            np.testing.assert_array_equal(t[field], orders[field])
        if policy == "original":
            for new, old in ((d, ref), (t, orders)):
                cols = old.select_dtypes("number").columns
                np.testing.assert_allclose(new[cols], old[cols], atol=1e-9, rtol=1e-10)
        if policy == "reserve":
            check_inactive(d, t, paths[market, name, fee, "bounded", origin],
                            trades[market, name, fee, "bounded", origin])
        check_bounds(t, policy, cfg)
        error = max(error, check_funding(d, t, first, fee, 1., 1.))
        np.testing.assert_allclose(t.held, 1.-(d.cash_before/d.prior).to_numpy()[first], atol=1e-9, rtol=0)
        np.testing.assert_allclose(t.realized, 1.-(d.cash/d.nav).to_numpy()[first+1], atol=1e-9, rtol=0)
        periods = segment_dates(d.date)
        months = segment_dates(t.date)
        for sample in SEGMENTS[origin]:
            stats = summarize(d[periods == sample], t[months == sample], cfg, sample)
            rows.append(dict(zip(BASE, k), sample=sample, **stats))
        if origin == "history":
            stats = summarize(d[periods != "recent"], t[months != "recent"], cfg, "through_2025")
            rows.append(dict(zip(BASE, k), sample="through_2025", **stats))
    matched_rows = paired_audit(root, paths, trades, cfg)
    r.save_csv(pd.DataFrame(rows), root/"capacity_comparison.csv")
    return {"passed": True, "paths": len(paths), "reference_paths": len(reference_days),
            "daily_rows": len(daily), "rebalances": len(logs), "max_cash_error": error,
            "segments": len(rows), "paired_rows": matched_rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    study(args.output, args.data)
