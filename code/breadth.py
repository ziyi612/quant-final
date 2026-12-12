"""按市场广度的变化、下跌范围和波动加速调整股票仓位。

所有信号只取截至信号收盘的固定入池股票，月内不换名单。无交易期间仅逐日估值。
新增上限先于原有交易容量和费用预留，卖不出的旧仓仍按市值计价。上限只针对目标，
不承诺最终仓位。测试了多种择时、选股、学习和容量规则后选定本组参数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import pressure_study as ps
import sh_recent


def describe_market(prices):
    """以当天合格名单回看，不在后面的交易日重新筛选。"""
    if (prices.ndim != 2 or len(prices) != 64 or prices.shape[1] == 0
            or not np.isfinite(prices).all() or (prices <= 0).any()):
        raise ValueError("Need 64 positive marks per eligible name")
    week, month, quarter = (prices[-1] > prices[[-6, -22, -64]]).mean(1)
    path = np.log(prices[1:]/prices[:-1]).mean(1)
    return dict(week=week, month=month, quarter=quarter, v21=path[-21:].std(), v63=path.std())


def budgets(base, week, month, quarter, v21, v63):
    """季度强而单月转弱时收缩，持续弱市和波动突然放大时也要收缩。

    月内上涨股票不足三分之一且最近一周上涨范围大于近月时，允许回补至四分之三。
    combined 始终先执行上限。ordered 只在月度弱于季度时使用上限，其他情形沿用回补规则，
    波动加速时也可能超过 combined 的上限。两种规则都保留 25% 至 100% 的调整范围。
    """
    if (not all(0 <= x <= 1 for x in (week, month, quarter)) or not .25 <= base <= 1
            or not np.isfinite([v21, v63]).all() or min(v21, v63) < 0):
        raise ValueError("Invalid market state")
    # 只有季度上涨过半才对趋势衰减计分。持续普跌要求两个尺度同时为弱。
    fading = 2*max(0., quarter-max(.5, month))
    decline = max(0., 1-2*month)*max(0., 1-2*quarter)
    change = max(0., min(1., v21/v63-1)) if v63 > 0 else 0.
    shock = 2*(1-month)*change
    stress = min(1., (decline+shock)/2)
    ceiling = 1-.75*max(fading, stress)
    rebound = max(base, .75) if month < 1/3 and week > month else base
    # 第二轮在第一轮错日失效后加入。只有周、月、季度的上涨占比逐级回升才回补。
    # 当月度落后于季度时沿用收缩上限，同期不参与逆势回补。其他时候仍受原广度规则限制。
    ordered = min(base, ceiling) if quarter > month else rebound
    return dict(ordered=ordered, fading=fading, decline=decline, shock=shock, ceiling=ceiling,
                defense=min(ceiling, base), rebound=rebound, combined=min(ceiling, rebound))


def augment(b, ss, stats):
    rows = []
    for s, row in zip(ss, stats.itertuples(), strict=True):
        if (s.index < 63 or b.dates[s.index] != s.date or row.signal_date != s.date
                or s.date > ps.CUTOFF or s.execute_index != s.index+1):
            raise ValueError("Misaligned market state")
        x = describe_market(b.marks[s.index-63:s.index+1, s.eligible])
        rows.append(dict(**x, **budgets(row.confirmed, **x)))
    return pd.concat([stats.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def setup(data, market, kind):
    panels, records = [], []
    if kind == "before_end":
        import before_end
        raw = [(market, before_end.inputs(data, market))]
    elif market == "bj":
        from beijing import beijing_inputs
        b, ss, px, x = beijing_inputs(data)
        raw = [("bj", (b, ss, px))]
    else:
        raw = ps.schedule(data, market, kind)
    for name, (b, ss, px) in raw:
        if market == "sh" and name in ("sh", "sh_first"):
            b, ss, px = sh_recent.correct(data, b, ss, px)
        if max(px) > ps.CUTOFF or any(b.dates[s.execute_index+1] not in px for s in ss):
            raise ValueError("Incomplete or out-of-scope execution data")
        if kind == "before_end":
            x = before_end.read(data, market, b, ss)
        elif market != "bj":
            x = ps.pressure.read(data, name, b, ss)
        fs, q = ps.signals(b, ss, x)
        panels.append((b, ss, fs, px))
        records.append(augment(b, ss, q))
    stats = pd.concat(records, ignore_index=True).set_index("signal_date", verify_integrity=True)
    return tuple(panels), stats


def settings(rule, fee, stats):
    if rule in ("confirmed", "retention"):
        return ps.settings(rule, fee, stats)
    if rule not in ("defense", "rebound", "timing", "buffer", "combined", "ordered"):
        raise ValueError("Unknown signal")
    spec, policy, _ = ps.settings("retention", fee, stats)
    if rule in ("combined", "buffer", "ordered"):
        spec["buffer"] = 1.75
    field = {"timing": "combined", "buffer": "confirmed"}.get(rule, rule)
    return spec, policy, stats[field].to_dict()
