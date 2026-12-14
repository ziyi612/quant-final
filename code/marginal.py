"""用当期真实持仓比较每个入选名额的边际价值。运行 python run.py --marginal。

只修改选股。固定沿用 Guarded 的信号、费率、斜率估计和板块名额。原规则给任何已
持有的股票同样的往返费加分，无法区分未卖掉的尾数和几乎满额的持仓。
这里在名单确定前，以当期股票计划金额除以名额数作为一个标准仓位 T。
对旧仓 h、预估一次可调金额 L，分别估算入选和退出的调仓金额
a = clip(T-h, -L, L)，b = -min(h, L)。比较两者对持仓和交易成本的增量，
即 mu*(a-b) - cost(a) + cost(b)。卖不掉的旧仓两边都保留。两种意图若等价，
该名额的边际价值为零。用相同的 T 归一化，便于跨股比较。
当无冲击、容量充足且原仓位为零或至少一份时，与原加分排序等价。

L 从信号日已知的 20 日均额和估单价格上界计算。冲击按原平方根公式估计一次交易，
实际下单仍用名单内的逆波动权重、原股票优化、股基联合风控、资金预留和两次独立结算。
按标准仓位估算的增益不等于真实收益。fractional_only 假设容量充足且无冲击，
binary_only 把正持仓近似为一份，保留容量和冲击。未调权重，未用分时表或未来报价选股。
"""
from __future__ import annotations

import numpy as np

from adaptive import trade_limits
import net_portfolio as net
import unified


MODES = ("marginal", "fractional_only", "binary_only")


def difference(alpha, value, slot, volume, upper, fee, volatility, impact):
    if (value.ndim != 1 or not value.shape == alpha.shape == volume.shape == upper.shape == volatility.shape
            or not np.isfinite([alpha, value, volume, upper, volatility]).all()
            or not np.isfinite([slot, fee, impact]).all() or slot <= 0. or fee < 0. or impact < 0.
            or (value < 0.).any() or (volume < 0.).any() or (upper < 1.).any() or (volatility < 0.).any()):
        raise ValueError("Invalid pretrade comparison")
    room = volume/upper
    buy_or_keep = np.clip(slot-value, -room, room)
    remove = -np.minimum(value, room)
    exposure = buy_or_keep-remove

    def cost(change):
        amount = np.abs(change)
        use = np.divide(amount, volume, out=np.zeros_like(amount), where=volume > 0.)
        return amount*(fee+impact*volatility*np.sqrt(use))

    saved = cost(remove)-cost(buy_or_keep)
    score = (alpha*exposure+saved)/slot
    if (not np.isfinite(score).all() or (exposure < -1.e-12).any() or (exposure > slot+1.e-12).any()):
        raise ArithmeticError("Invalid incremental inventory or utility")
    return score, exposure/slot, saved/slot


class Ranking:
    def __init__(self, mode="marginal"):
        if mode not in MODES:
            raise ValueError("Unknown selection policy")
        self.mode = mode
        self.pending = None
        self.records = []

    def prepare(self, signal, units, cash, mark, spec, cfg, upper):
        if (self.pending is not None or not units.shape == mark.shape == upper.shape == signal.eligible.shape
                or signal.eligible[-2:].any() or (units < 0).any() or not np.isfinite([units, mark]).all()
                or not np.isfinite(cash) or cash < -1.e-12 or spec["risk_budget"] != "regime"
                or spec.get("square_breadth", False) or spec.get("capacity_blend", False)
                or (self.records and signal.date <= self.records[-1]["signal_date"])):
            raise ValueError("Misaligned order state for marginal selection")
        nav = cash+units@mark
        exposure = spec["confirmed_exposure"][signal.index]
        participation = cfg["capacity_participation"]
        limits = trade_limits(signal.adv, spec["initial_capital"], participation)
        impact = spec.get("impact_coefficient", 0.)*np.sqrt(participation)
        idx = np.flatnonzero(signal.eligible)
        slot = nav*exposure/spec["holdings"]
        if nav <= 0. or not .25 <= exposure <= 1. or not len(idx):
            raise ValueError("Invalid stock budget")
        self.pending = (signal.date, idx, slot, units[idx]*mark[idx], limits[idx], upper[idx].copy(),
                        spec["cost_bps"]/10000., signal.volatility[idx].copy(), impact)

    def select(self, scores, eligible, held, count, group):
        if self.pending is None:
            raise ValueError("Need prior closing balances")
        date, idx, slot, value, limits, upper, fee, vol, impact = self.pending
        self.pending = None
        if not np.array_equal(idx, np.flatnonzero(eligible)) or not np.array_equal(held[idx], value > 0.):
            raise ValueError("Unmatched stock pool or positions")
        baseline = net.select(scores, eligible, held, count, group, fee)
        if self.mode == "fractional_only":
            limits, impact = upper*np.maximum(value, slot), 0.
        if self.mode == "binary_only":
            value = slot*held[idx]
        rank, possible, saved = difference(scores[idx], value, slot, limits, upper, fee, vol, impact)
        values = np.zeros_like(scores)
        values[idx] = rank
        chosen = unified.quota(values, eligible, held, count, 0., group=group)
        before = np.searchsorted(idx, baseline)
        after = np.searchsorted(idx, chosen)
        gain = (rank[after].sum()-rank[before].sum())*slot
        if len(baseline) != len(chosen) or gain < -1.e-10:
            raise ArithmeticError("Inferior feasible selection or wrong count")
        self.records.append(dict(signal_date=date, changed_names=int((~np.isin(chosen, baseline)).sum()),
                                 slot=slot, incumbent_partial=int(((value > 0.) & (value < slot)).sum()),
                                 achievable_before=possible[before].sum(), achievable_after=possible[after].sum(),
                                 expected_gain=gain, avoided_cost_change=(saved[after].sum()-saved[before].sum())*slot))
        return chosen
