"""把选股与市场风险分开。运行 python run.py --diversified。

市场截面使用当月已知的合格池。每日观察信息只到信号日收盘。例行换仓重新选股，
月内只能按已有名单增减股票，不能用当日卖款同时补买。目标并非成交后持仓保证。
与原 guarded 相同，入选前计换股费用，买入前检查可用资金和两次撮合的联合风险。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import balanced as bd
import net_portfolio as net
import portfolio_attribution as attribution
import rotation


def evidence(s, inputs, costs, *, include_cost=True):
    """全市场当期信息。换手推算的成本信号可以单独关闭，便于检验增量贡献。"""
    i = s.index
    attention, _, profit = inputs.features[i].T
    reaction, location = inputs.secondary[i][:, :2].T
    sources = (reaction, location, attention, profit)
    if include_cost:
        dispersion, winners = costs[i].T
        sources += (dispersion, winners)
    ids = np.flatnonzero(s.eligible)
    if any(v.shape != ids.shape for v in sources):
        raise ValueError("Misaligned stock characteristics")
    return rotation.standard(sum(rotation.ranks(x) for x in sources))


def score(panel, inputs, costs):
    """原评分与独立构造的成交及披露信号各标准化一次。缺失值贡献中性秩。"""
    b, main, mid, forecasts, prices = panel
    new = {}
    for s in main+mid:
        i = s.index
        ids = np.flatnonzero(s.eligible)
        if b.dates[i] != s.date:
            raise ValueError("Misaligned signal date")
        f = forecasts[i]
        signal = np.zeros(len(s.eligible))
        signal[ids] = rotation.standard(f.scores["pressure"][ids])+evidence(s, inputs, costs)
        new[i] = replace(f, scores={"pressure": signal})
    return b, main, mid, new, prices


def snapshot(marks, first, stop, all_ids, small, large):
    """固定当月成份。小盘为总市值最小五分之一，大盘为最大五分之二。"""
    if (first < 252 or not first < stop <= len(marks) or min(len(small), len(large)) == 0
            or any(len(np.unique(ids)) != len(ids) for ids in (all_ids, small, large))
            or len(np.intersect1d(small, large)) or not np.isin(np.r_[small, large], all_ids).all()
            or min(all_ids) < 0 or max(all_ids) >= marks.shape[1]):
        raise ValueError("Invalid as-of market sample")
    count = stop-first
    fields = {}
    for key, ids in (("broad", all_ids), ("small", small), ("large", large)):
        p = marks[first-252:stop, ids]
        if not (np.isfinite(p) & (p > 0)).all():
            raise ValueError("Invalid basket history")
        level = np.log(p).mean(1)
        if key != "large":
            r = p[1:]/p[:-1]-1.
            # 等权指数均方涨跌，与成份股均方涨跌之比。用对数指数抑制个别大涨的影响。
            def recent(v):
                return pd.Series(v).rolling(21).mean().to_numpy()[-count:]

            fields[key+"_rms"] = np.sqrt(recent(r.mean(1)**2))
            fields[key+"_common"] = recent(np.diff(level)**2)/np.maximum(recent((r*r).mean(1)), 1.e-12)
        if key != "broad":
            fields[key+"_month"] = level[252:]-level[231:-21]
            for k in (126, 252):
                fields[key+str(k)] = (p[252:] > p[252-k:-k]).mean(1)
    return pd.DataFrame(fields, index=pd.RangeIndex(first, stop))


def relative(x):
    window = x.rolling(126, min_periods=4)
    return ((x-window.mean())/window.std(ddof=0).clip(lower=1e-10)).fillna(0.).clip(-3., 3.)


def market_path(marks, observations):
    starts = [o[0] for o in observations]+[len(marks)]
    if not observations or min(np.diff(starts)) <= 0:
        raise ValueError("Invalid sequence of market samples")
    x = pd.concat([snapshot(marks, i, stop, ids, small, large)
                   for (i, ids, small, large), stop in zip(observations, starts[1:], strict=True)])
    strength = (x.small126+x.small252-x.large126-x.large252)/2
    gap = x.small_month-x.large_month
    style = .5*((strength/.20).clip(-1, 1)-(gap/.05).clip(-1, 1))
    common = (relative(x.broad_common)+relative(x.small_common))/2
    volatility = (relative(x.broad_rms)+relative(x.small_rms))/2
    # 共同波动相对升高时保留反弹参与度。剧烈波动下，第二道绝对风险限制优先。
    x["tilt"] = ((common+volatility)/4+style/2).clip(-2., 2.)
    risk = np.maximum(x.small_rms, x.broad_rms)
    x["ceiling"] = (.025/risk.clip(lower=.001)).clip(.15, 1.)
    return x


def market_inputs(panel):
    b, main = panel[:2]
    observations = []
    for s in main:
        size = bd.buckets(s)
        observations.append((s.index, np.flatnonzero(s.eligible),
                             np.flatnonzero(size == 0), np.flatnonzero(size >= 3)))
    return market_path(b.marks, observations)


def targets(tape, anchors, *, risk=True):
    """只从第一个有效预算向后填充。例行换仓以外，目标变化满 20 个百分点才调整。"""
    if (anchors.empty or not anchors.index.is_unique or not anchors.index.is_monotonic_increasing
            or not tape.index.is_monotonic_increasing or not tape.index.is_unique
            or not anchors.index.isin(tape.index).all() or not anchors.between(.25, 1).all()
            or not tape.ceiling.between(.15, 1.).all() or not np.isfinite(tape.tilt).all()):
        raise ValueError("Invalid scheduled equity budgets")
    base = anchors.reindex(tape.index)
    normal = ((.98*base.ffill()).clip(lower=.25)+.20*tape.tilt).clip(.15, .98)
    wanted = np.minimum(normal, tape.ceiling) if risk else normal
    result = np.full(len(tape), np.nan)
    active = np.nan
    for j, (value, scheduled) in enumerate(zip(wanted, base.notna(), strict=True)):
        if scheduled or abs(active-value) >= .20:
            active = value
        result[j] = active
    return tape.assign(normal=normal, limit=result, floor=result, braking=normal > wanted)


class Adjustment:
    """一轮目标变化最多连续尝试三次。普通漂移不触发追单。"""

    def __init__(self):
        self.last = None
        self.tries = 0

    def allow(self, desired, monthly):
        if not np.isfinite(desired) or not 0 <= desired <= 1:
            raise ValueError("Invalid desired exposure")
        if monthly:
            self.last, self.tries = desired, 0
            return True
        if self.last is None:
            raise ValueError("Missing initial rebalance")
        if abs(desired-self.last) >= .01:
            self.last, self.tries = desired, 3
        if not self.tries:
            return False
        self.tries -= 1
        return True


class Equity(bd.Diversified):
    """沿用原选股约束，不再强制补齐某个市值组。"""

    fraction = 1.

    def group_limits(self, sizes):
        return ()


class Controller(attribution.Trace, bd.Controller):
    def __init__(self, prepared, table, inputs, tape, capital, fee, severe, enabled, state, *, risk=True,
                 equal_funds=False, capped=False):
        super().__init__(prepared, table, inputs, tape, capital, fee, severe, enabled, cushion=True)
        if capped:
            self.equity.pair_fraction = .80
        else:
            self.equity = Equity(prepared[0][3], table, self.equity.n, self.equity.fee)
        self.budgets = state.ordered
        self.risk = risk
        self.capped = capped
        self.equal_funds = equal_funds
        self.adjustment = Adjustment()

    def start(self, schedule):
        super().start(schedule)
        if "static" not in self.tape:
            anchors = pd.Series([self.budgets.at[s.date] for s in schedule], index=[s.index for s in schedule])
            self.tape = targets(self.tape, anchors, risk=self.risk)

    def observe(self, i, wealth):
        # 仓位只依赖交易日当时可见的市场信息，不使用账户高点或回测年份。
        pass

    def select(self, score, eligible, held, n, group):
        if self.capped:
            return super().select(score, eligible, held, n, group)
        s = self.schedule[len(self.rows)]
        if not np.array_equal(eligible, s.eligible[:-2]):
            raise ArithmeticError("Misaligned stock universe")
        size = bd.buckets(s)
        self.equity.size = size if self.groups is None else np.where(size < 0, self.groups, size)
        return net.select(score, eligible, held, n, group, self.equity.fee)

    def defensive_limits(self, room):
        if self.equal_funds:
            return min(.25, room/2)
        i = self.schedule[len(self.rows)].index
        vol = self.series.returns[i-251:i+1].std(axis=0)
        inverse = 1./np.maximum(vol, .001)
        return np.minimum(.25, room*inverse/inverse.sum())

    def __call__(self, s, history, units, cash, target, limits, upper):
        if "static" not in self.tape:
            desired = self.tape.at[s.index, "limit"]
            self.adjustment.allow(desired, monthly=True)
            target = target*min(desired/target.sum(), .02/target.max())
        result = super().__call__(s, history, units, cash, target, limits, upper)
        pair = (self.groups >= 0) & (self.groups <= 1)
        self.rows[-1].update(pair_names=int((pair & (target > 0)).sum()), pair_target=result[pair].sum())
        return result

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        if "static" in self.tape or not self.adjustment.allow(self.tape.at[i, "limit"], monthly=False):
            return None
        self.adjusting = True
        return super().prepare(i, units, cash, history, spec, cfg, upper)


def account(prepared, table, inputs, tape, groups, state, start, end, capital, fee, severe, rates, *,
            enabled=True, risk=True, equal_funds=False, capped=False, explain=False):
    c = Controller(prepared, table, inputs, tape, capital, fee, severe, enabled, state,
                   risk=risk, equal_funds=equal_funds, capped=capped)
    if explain:
        c.record_opening(prepared[0])
    path, orders, extra = bd.replay(c, prepared, groups, state, start, end, capital, fee, severe, rates)
    if "static" not in tape:
        idx = prepared[0][0].dates.get_indexer(path.index)-1
        path["braking"] = c.tape.loc[idx, "braking"].to_numpy()
        path["normal"] = c.tape.loc[idx, "normal"].to_numpy()
    if explain:
        path.attrs["attribution"] = c.attribute(path)
    return path, orders, extra
