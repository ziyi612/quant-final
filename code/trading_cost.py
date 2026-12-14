"""作业统一交易费。买、卖各按实际成交金额的万分之五扣取，不按换手率再折半。

未成交不收费。压力测试可以改变可成交数量、报价或市场冲击，费率保持不变。
"""
from typing import Final

import numpy as np

BPS: Final = 5
RATE: Final = BPS / 10_000
COSTS: Final = (BPS,)


def check_costs(daily, severe=None, *, atol=1.e-10):
    """逐行检查买卖双方成交费。压力组另计冲击，不得借冲击少扣或重复扣交易费。

    同时有买卖冲击列时核对全额。仅有总成本时，普通账户须精确相等，压力组
    须覆盖固定交易费。未成交的交易日始终不得收费。
    """
    fields = ["bought", "sold", "trading_cost"]
    if (daily.empty or not daily.columns.is_unique or not set(fields).issubset(daily)
            or not np.isfinite(atol) or atol < 0.
            or (severe is not None and not isinstance(severe, (bool, np.bool_)))
            or ("cost_bps" in daily and (daily.cost_bps.isna().any() or not daily.cost_bps.eq(BPS).all()))):
        raise ValueError("Invalid trade ledger or unexpected fee")
    if "severe" in daily:
        if (daily.severe.dtype.kind != "b" or daily.severe.isna().any()
                or (severe is not None and not daily.severe.eq(severe).all())):
            raise ValueError("Invalid stress flags")
        stress = daily.severe.to_numpy(bool)
    else:
        stress = np.full(len(daily), bool(severe))
    traded = daily[fields].to_numpy(float)
    if not np.isfinite(traded).all() or (traded < 0.).any():
        raise ValueError("Invalid executed amount or cost")
    bought, sold, total = traded.T
    expected = (bought+sold)*RATE
    exact = ~stress | ((bought+sold) == 0.)
    impacts = ["buy_impact", "sell_impact"]
    if any(k in daily for k in impacts):
        if not set(impacts).issubset(daily):
            raise ValueError("Incomplete impact breakdown")
        impact = daily[impacts].to_numpy(float)
        if (not np.isfinite(impact).all() or (impact < 0.).any() or (impact[~stress] > atol).any()
                or (impact[traded[:, :2] == 0.] > atol).any()):
            raise ValueError("Invalid market impact")
        expected += impact.sum(axis=1)
        exact[:] = True
    if ((total < expected-atol) | (exact & (total > expected+atol))).any():
        raise ArithmeticError("Trading fees do not reconcile to executed amounts")
