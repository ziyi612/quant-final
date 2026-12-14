"""按规模分散股票，按日更新市场风险上限，黄金只占有限的闲置资金。

运行 python run.py --balanced 或 --cushion。时间、成交及指标对照见 balanced_study。
这里的上限约束调仓意图，无法强制卖出停牌、跌停和超出成交额度的旧股。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import daily_order
import guarded
import joint
import net_portfolio as net
import rotation
import unified


def buckets(s):
    """按合格股票总市值从小到大分五组。非候选、停牌及退出的旧股单列。"""
    ids = np.flatnonzero(s.eligible)
    if len(ids) < 5 or not np.isfinite(s.raw[ids, 1]).all():
        raise ValueError("Missing size information")
    order = ids[np.argsort(-s.raw[ids, 1], kind="stable")]
    groups = np.full(len(s.eligible), -1, dtype=np.int8)
    for k, group in enumerate(np.array_split(order, 5)):
        groups[group] = k
    return groups


def select(scores, eligible, held, n, market, groups, fee, *, cushion=False, pair_fraction=None):
    """先扣换股成本。单市场最多一半名额，单组按方案限制，宁可空缺。"""
    if (not scores.shape == eligible.shape == held.shape == market.shape == groups.shape
            or n < 2 or fee < 0 or not np.isfinite(scores[eligible]).all()
            or not np.isin(groups[eligible], range(5)).all() or not np.isin(market, range(3)).all()):
        raise ValueError("Invalid cross-section")
    ids = np.flatnonzero(eligible)
    priority = scores[ids]+2*fee*held[ids]
    exchange = np.zeros(3, dtype=int)
    size = np.zeros(5, dtype=int)
    names = []
    cap = 3*n//5 if cushion else n//2
    for j in ids[np.argsort(-priority, kind="stable")]:
        a, b = market[j], groups[j]
        if pair_fraction is not None and b <= 1 and size[0]+size[1] >= int(n*pair_fraction):
            continue
        if exchange[a] >= n//2 or size[b] >= cap:
            continue
        names.append(j)
        exchange[a] += 1
        size[b] += 1
        if len(names) == n:
            break
    return np.asarray(names, dtype=int)


class Diversified(net.Policy):
    fraction = .5
    pair_fraction = None

    def group_limits(self, sizes):
        for k in range(5):
            yield sizes == k, self.fraction
        if self.pair_fraction is not None:
            yield (sizes >= 0) & (sizes <= 1), self.pair_fraction

    def upper_bounds(self, signal, idx, target, stranded, lo, hi):
        """按股票预算的指定比例封顶。先扣不能卖的部分，余量按逆波动比例给各股。"""
        limits = hi.copy()
        for members, fraction in self.group_limits(self.size):
            mask = members[idx]
            if not mask.any():
                continue
            room = fraction*target.sum()-stranded[members].sum()
            if room < limits[mask].sum():
                limits[mask] = net.bounded(target[idx][mask], lo[mask], limits[mask], max(room, lo[mask].sum()))
        return limits


def calibration(panel):
    """2015 年全年留给压力复验，不让跨入或跨出该年的收益决定新模型斜率。"""
    b, main, *rest = panel
    clean = [s for s in main if s.index+22 < len(b.dates)
             and not s.date.year <= 2015 <= b.dates[s.index+22].year]
    return net.historical((b, clean, *rest))


def market_inputs(panel):
    b, main = panel[:2]
    return market_path(b.marks, [(s.index, np.flatnonzero(s.eligible), np.flatnonzero(buckets(s) == 0))
                                for s in main])


def score(panel, inputs):
    """原量价价值信号外增加三组信息。规模重复奖励由后续名单和金额上限截断。"""
    b, main, mid, forecasts, prices = panel
    new = {}
    rank, z = rotation.ranks, rotation.standard
    for s in main+mid:
        i = s.index
        f = forecasts[i]
        ids = np.flatnonzero(s.eligible)
        attention, _, profit = inputs.features[i].T
        impulse, location, _, working, operating = inputs.secondary[i].T
        if len(ids) != len(profit) or b.dates[i] != s.date:
            raise ValueError("Misaligned signal inputs")
        flow = z(rank(attention)+rank(impulse)+rank(location))
        quality = z(rank(profit)+rank(working)+rank(operating))
        turnover = s.adv[ids]*np.exp(s.raw[ids, 1])
        quiet = z(rank(-s.adv[ids])+rank(-turnover))
        combined = np.zeros(len(s.eligible))
        combined[ids] = z(f.scores["pressure"][ids])+.25*(flow+quality+quiet)
        new[i] = replace(f, scores={"pressure": combined})
    return b, main, mid, new, prices


def basket(marks, ids, first, stop):
    """同一批股票截至当日的周、月上涨占比、指数回撤和日涨跌。"""
    p = marks[first-21:stop, ids]
    if not np.all(np.isfinite(p) & (p > 0)):
        raise ValueError("Invalid basket prices")
    level = np.log(p).mean(1)
    high = np.lib.stride_tricks.sliding_window_view(level, 22).max(1)
    return np.column_stack(((p[21:] > p[16:-5]).mean(1), (p[21:] > p[:-21]).mean(1),
                            level[21:]-high, level[21:]-level[20:-1]))


def market_path(marks, observations):
    starts = [i for i, _, _ in observations]+[len(marks)]
    if not observations or starts[0] < 21 or min(np.diff(starts)) <= 0:
        raise ValueError("Invalid monthly observation schedule")
    tape = []
    for (i, all_ids, small), end in zip(observations, starts[1:], strict=True):
        if not len(small) or not np.isin(small, all_ids).all():
            raise ValueError("Missing small company sample")
        tape.append(np.column_stack([basket(marks, ids, i, end) for ids in (all_ids, small)]))
    x = np.concatenate(tape, axis=0)
    index = np.arange(starts[0], starts[-1])
    return policy(x, index)


def policy(x, index):
    """两类股票同时周、月偏弱才收紧，重新过半上涨后解除。回补信号最多延续一周。"""
    if x.shape != (len(index), 8) or not np.isfinite(x).all():
        raise ValueError("Missing market history")
    week, month, draw, daily = (x[:, k::4] for k in range(4))
    sell = ((week < .5) & (month < .5)).all(1)
    strong = (week > .5).all(1)
    depth = -draw.min(1)
    relief = (daily > 0).all(1) & (depth > .10)
    weak = pd.Series(np.select([sell, strong], [1., 0.], np.nan)).ffill().fillna(0).to_numpy(bool)
    rebound = pd.Series(relief).rolling(5, min_periods=1).max().to_numpy(bool)
    # 初次普跌先减至半仓，若近月跌幅达到 5% 则减至四分之一。
    # 反弹后仍处于弱市时仅恢复至半仓，周广度确认后才允许恢复至四分之三。
    cap = np.where(weak, np.where((depth >= .05) & ~rebound, .25, .50), 1.)
    floor = np.where(rebound, np.where(weak, .50, .75), 0.)
    return pd.DataFrame(dict(limit=cap, floor=floor, weak=weak, rebound=rebound,
                             depth=depth, broad_week=week[:, 0], small_week=week[:, 1],
                             broad_month=month[:, 0], small_month=month[:, 1]), index=index)


class Cushion:
    """以最近一季的交易净值高点设定风险预算。分红和逆回购利息不参与再投资。"""

    def __init__(self):
        self.path = []

    def observe(self, wealth, row):
        if not np.isfinite(wealth) or wealth <= 0:
            raise ValueError("Invalid closing wealth")
        self.path.append(wealth)
        high = max(self.path[-64:])
        # 设定允许损失 15%，并用股票再跌 15% 做压力试算。
        # 普跌时限制风险，周广度恢复时解除；保留少量底仓，故不保证净值下限。
        cushion = max(0., 1.-.85*high/wealth)
        weak = min(row.broad_week, row.small_week) < .5
        cap = min(1., max(.10, cushion/.15)) if weak else 1.
        return cap, min(cap, .75) if row.rebound else 0.


class Controller(guarded.Guard):
    def __init__(self, prepared, table, inputs, tape, capital, fee, severe, enabled, cushion):
        (b, _, _, fs, _), series = prepared
        super().__init__(series, fs, table, capital, fee, enabled, severe)
        self.equity = Diversified(fs, table, unified.count(capital), fee/10000)
        self.dealer = daily_order.Dealer(inputs, getattr(b, "restrict_auction", None))
        self.log = self.dealer.log
        self.tape = tape.copy()
        self.cushion = Cushion() if cushion else None
        if cushion:
            self.equity.fraction = .6
        self.adjusting = False
        self.marks = b.marks
        self.positions = []
        self.active = None
        self.groups = None

    def observe(self, i, wealth):
        if self.cushion is not None and "static" not in self.tape:
            cap, floor = self.cushion.observe(wealth, self.tape.loc[i])
            self.tape.at[i, "limit"] = cap
            self.tape.at[i, "floor"] = floor

    def start(self, schedule):
        self.schedule = schedule

    def select(self, score, eligible, held, n, group):
        signal = self.schedule[len(self.rows)]
        if not np.array_equal(eligible, signal.eligible[:-2]):
            raise ArithmeticError("Misaligned eligibility")
        size = buckets(signal)
        if self.groups is not None:
            size = np.where(size < 0, self.groups, size)
        self.equity.size = size
        return select(score, eligible, held, n, group, self.equity.size[:-2], self.equity.fee,
                      cushion=self.cushion is not None, pair_fraction=self.equity.pair_fraction)

    def defensive_limits(self, room):
        return np.array([min(.10, room/(3 if self.cushion else 4)), min(.25, room/2)])

    def __call__(self, s, history, units, cash, target, limits, upper):
        if s is not self.schedule[len(self.rows)]:
            raise ValueError("Mismatched order")
        self.groups = self.equity.size
        base = target.sum()
        target = target*min(max(base, self.tape.at[s.index, "floor"])/base, .02/target.max())
        self.normal = target.sum()
        if self.cushion:
            # 先缩股票目标，再计算可卖仓、基金、两日标价与卖单落空的完整约束。
            self.adjusting = self.normal > self.tape.at[s.index, "limit"]
            target *= min(1., self.tape.at[s.index, "limit"]/self.normal)
        total = target.sum()
        result = super().__call__(s, history, units, cash, target, limits, upper)
        self.active = result.copy()
        self.base = result[:-2].sum()
        limit = self.tape.at[s.index, "limit"]
        result[:-2] *= min(1., limit/max(self.base, 1.e-12))
        i, idx, bound = self.tickets[len(self.units)+1]
        held = units*history[-1]
        locked = np.maximum(held-limits/upper, 0.)/(held.sum()+cash)
        x = joint.trailing(history, self.series, idx)
        risk = joint.risk(x@np.maximum(locked[idx], result[idx]))
        excess = float((risk-bound).max())
        if excess > 1.e-10:
            # ETF 可能对冲股票，单独缩减股票后重新对整体收缩，防止超过原风险上限。
            factor, _ = joint.scale(x@locked[idx], x@np.maximum(locked[idx], result[idx]),
                                    x@np.maximum(self.equity.reference[idx], locked[idx]))
            result[idx] = np.minimum(result[idx], locked[idx]+factor*np.maximum(0., result[idx]-locked[idx]))
            excess = float((joint.risk(x@np.maximum(locked[idx], result[idx]))-bound).max())
        if excess > 1e-10 or result[self.groups == 0].sum() > self.equity.fraction*total+1e-9:
            raise ArithmeticError("Invalid scheduled target")
        self.rows[-1].update(base=self.base, limit=limit, budget=total,
                             small_names=int(((self.groups == 0) & (target > 0)).sum()),
                             small_target=result[self.groups == 0].sum(), stock_target=result[:-2].sum(),
                             gold=result[-2], bond=result[-1], risk_excess=excess)
        return result

    def record(self, units, i):
        # 此时当日交易已经结束。滞留股票沿用最后一次可识别的市值组。
        amounts = self.marks[i, :-2]*units[:-2]
        grouped = np.bincount(self.groups[:-2]+1, weights=amounts, minlength=6)
        self.positions.append(grouped)

    def append(self, units):
        if self.groups is not None:
            self.record(units, self.schedule[0].index+len(self.units))
        super().append(units)

    def after_trading(self, daily, orders, final):
        super().after_trading(daily, orders, final)
        self.record(final[0], self.schedule[0].index+len(daily))

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        mark = history[-1]
        held = units*mark/(units@mark+cash)
        now = held[:-2].sum()
        cap, floor = self.tape.at[i, "limit"], self.tape.at[i, "floor"]
        base = self.normal if self.adjusting else self.base
        desired = min(max(base, floor), cap)
        if self.cushion:
            # 偏离原定仓位本身不触发追单，只在风险收紧、解除或反弹时交易。
            if desired < now and now <= cap:
                return None
            if desired > now and not (self.adjusting or floor > 0):
                return None
        if abs(desired-now) < .10:
            return None
        target = held.copy()
        if now > desired:
            target[:-2] *= desired/now
        else:
            weights = np.minimum(.02, self.active[:-2]*(desired/max(self.base, 1e-12)))
            demand = np.maximum(0., weights-held[:-2])
            demand[self.dealer.inputs.status[i] != 1] = 0.
            for names, fraction in self.equity.group_limits(self.groups[:-2]):
                room = max(0., fraction*desired-held[:-2][names].sum())
                demand[names] *= min(1., room/max(1.e-12, demand[names].sum()))
            demand *= min(1., min(desired-now, max(0., 1-held.sum()))/max(1.e-12, demand.sum()))
            if demand.sum() < .05:
                return None
            idx = np.flatnonzero((held > 0) | (np.r_[demand, 1., 1.] > 0))
            x = joint.trailing(history, self.series, idx)
            buy = np.r_[demand, 0., 0.][idx]
            # 回补前重算含 ETF 的最新两档历史波动和尾部损失。
            # 沿资金变动的线段保守缩放。旧仓已越界时不再增加对应风险。
            prior = x@held[idx]
            old = joint.risk(prior)
            bound = np.maximum(old, [.015, .035, .015, .035])
            full = joint.risk(prior+x@buy)
            scale = np.divide(bound-old, full-old, out=np.ones(4), where=full > bound).min()
            if demand.sum()*scale < .05:
                return None
            target[:-2] += demand*scale
        if self.cushion:
            self.adjusting = desired < now or cap < self.normal
        return self.dealer.prepare(i, units, cash, history, spec, cfg, upper, target)

    def execute(self, ticket, *args):
        result = self.dealer.execute(ticket, *args)
        self.log[-1].update(base=self.base, limit=self.tape.at[ticket.index, "limit"])
        return result


def account(prepared, table, inputs, tape, groups, state, start, end, capital, fee, severe, rates, *,
            enabled=True, cushion=False):
    controller = Controller(prepared, table, inputs, tape, capital, fee, severe, enabled, cushion)
    return replay(controller, prepared, groups, state, start, end, capital, fee, severe, rates)


def replay(controller, prepared, groups, state, start, end, capital, fee, severe, rates):
    path, orders = rotation.account(prepared, groups, state, start, end, capital, fee, severe, rates,
                                    model="net", joint=controller, buy_policy=controller.reserve, between=controller)
    b = prepared[0][0]
    controller.measure(b.marks, path, orders)
    values = np.asarray(controller.positions)
    np.testing.assert_allclose(values.sum(axis=1), path.stock, atol=1e-10, rtol=0)
    path["small"] = values[:, 1]
    path["small_two"] = values[:, 1:3].sum(axis=1)
    path["unknown"] = values[:, 0]
    path["limit"] = controller.tape.loc[b.dates.get_indexer(path.index)-1, "limit"].to_numpy()
    extra = pd.DataFrame(controller.log)
    if len(extra):
        extra["signal_date"] = b.dates[extra["index"]]
        if (not np.array_equal(extra.date, b.dates[extra["index"]+1]) or
                extra.date.isin(set(orders.date) | set(orders.completion)).any() or
                (extra.max_participation > (.025 if severe else .05)+1e-10).any()):
            raise ArithmeticError("Invalid daily schedule or participation")
    return path, orders, extra
