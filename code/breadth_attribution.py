"""课程期按实仓逐日归因。回归只在账户结算后计算，不进入交易信号。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import attribution as at
from adaptive import Forecast
from research import DEFAULT_CONFIG


def decompose(panel, days, trace, rule):
    """四个基础风格加盘中因子相对于四风格的正交增量。同日采用相同信号时共用同一回归截面。
    月中触发时间可能不同，每个账户沿用自己最近一次下单的合格池，分项差异还受样本变化影响。

    此项只识别对该信号的线性暴露。不能把因子贡献等同于改变交易规则导致的收益差。
    未在当月合格池内的旧仓、补单损益与交易成本单列。以此前实际净值连接每日回报。
    """
    b, ss, forecasts, _ = panel
    active = [s for s in ss if days.date.iat[0] <= b.dates[s.execute_index] <= days.date.iat[-1]]
    if not 96 <= len(active) <= 192 or len(days) != 1942 or days.date.iat[-1] != pd.Timestamp("2025-12-31"):
        raise ValueError("Expected the complete course-period ledger")
    # 复用归因模块的第六列。传入新增压力分，不把原有规模倾斜和留仓决策记作新因子。
    proxy = {}
    for s in active:
        f = forecasts[s.index].scores
        proxy[s.index] = Forecast({"peer5": f["pressure"]-f["tilt"]}, {}, np.nan)
    details, _ = at.attribute(b, active, proxy, trace, days)
    calendar = pd.DatetimeIndex(days.date)
    levels = b.benchmark.reindex(b.dates).pct_change(fill_method=None).reindex(calendar).to_numpy()
    if not np.array_equal(details.date, calendar) or not np.isfinite(levels).all():
        raise ValueError("Unmatched index or attribution days")
    parts = details[list(at.PARTS)].to_numpy()
    net = days.return_net.to_numpy()
    np.testing.assert_allclose(parts.sum(1), net, atol=1e-10, rtol=0)
    columns = [name.replace("peer_increment", "pressure_increment") for name in at.PARTS]
    records = []
    for period, ids in at.intervals(calendar, net):
        linked = at.link(parts[ids], net[ids])
        benchmark = float(np.prod(1+levels[ids])-1)
        active_daily = net[ids]-levels[ids]
        scale = DEFAULT_CONFIG["annual_trading_days"]/len(ids)
        records.append(dict(rule=rule, period=period, start=calendar[ids[0]], end=calendar[ids[-1]],
                            observations=len(ids), cumulative_net=linked.sum(), csi300_price=benchmark,
                            cumulative_excess=linked.sum()-benchmark, **dict(zip(columns, linked, strict=True))))
        if period == "sample":
            if len(ids) < 2 or np.std(active_daily) == 0:
                raise ValueError("Undefined excess return")
            metrics = dict(csi300_annual=(1+benchmark)**scale-1,
                           excess_annual=(1+linked.sum())**scale-(1+benchmark)**scale,
                           tracking_error=active_daily.std(ddof=1)*np.sqrt(DEFAULT_CONFIG["annual_trading_days"]),
                           information_ratio=active_daily.mean()/active_daily.std(ddof=1)
                           * np.sqrt(DEFAULT_CONFIG["annual_trading_days"]))
    summary = dict(rule=rule, **metrics)
    return pd.DataFrame(records), summary
