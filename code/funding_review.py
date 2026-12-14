"""把额外利息、保险、日历影响分别核算。先运行 python run.py --funded。

python code/funding_review.py 接受 --source 指定相同列名的分段成交实验。对每一笔
新增交易将扣费放在下单日，利息放在实际可用日。另剔除计息超过一天的全部交易，
以及按事后净收入排序去掉最大的一笔，检查收益集中度。两项只用于诊断。
把保险相对保留现金的差额逐项列出，正负均保留。观测重叠，不解释为独立胜率。

bounds.csv 只针对相同股票、基金和现金调度，且只用新增净利息买入并持有当前规则
选中的次月看跌期权至到期。以原账户最大回撤的峰、谷作两个固定检查日。在谷日之前
允许预知结算结果，只选赚钱的机会，允许碎手、同月混买两类指数、提前使用谷日前的
全部新增收入，不限制名义敞口或触发时机。保留每月保费上限、逐日单品种容量、前日限价
和合约交割。逐月放宽资金总额、另对全期放宽月度预算，两者取小仍是乐观上界。
即使峰日把已到账收入全部花光，额外损失至多为当日一笔未收回的回购费用。
据此估计该类保护在原峰谷之间至少剩多少回撤。其他执行、标的、再投资或提前卖出
不受此界约束。结果不输入交易模型。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import RATE

import numpy as np
import pandas as pd

from breadth_study import save
import cash_dates
import income_cover as cover
import option_cover as option
import option_extension


KEY = cover.KEY+["stress"]
TOL = .01


def cash_path(path, orders):
    if (not path.index.is_monotonic_increasing or path.index.has_duplicates or path.index.hasnans
            or orders.date.duplicated().any() or not orders.date.isin(path.index).all()
            or not orders.available.isin(path.index).all() or (orders.available <= orders.date).any()
            or not np.isfinite(orders[["gain", "fee", "principal", "days"]]).all().all()
            or (orders.gain < orders.fee-TOL).any() or (orders.principal < 0).any() or (orders.days <= 0).any()):
        raise ValueError("Inconsistent cash-flow schedule")
    def flows(day, column):
        return orders.groupby(day)[column].sum().reindex(path.index, fill_value=0.).to_numpy()
    return np.cumsum(flows("available", "gain")-flows("date", "fee"))


def attribution(path, orders, capital):
    net = orders.gain-orders.fee
    total = net.sum()
    best = float(net.max()) if len(net) else 0.
    big = orders.days.gt(1)
    delta = cash_path(path, orders)
    np.testing.assert_allclose(delta, path.surplus, rtol=0., atol=TOL)
    np.testing.assert_allclose((path.cash-path.base)*capital, delta, rtol=0., atol=TOL)
    rows = []
    original = cover.describe(path.base)
    keep = {"all": orders, "one_day": orders[~big], "without_largest": orders.drop(net.idxmax()) if len(net) else orders}
    for name, selection in keep.items():
        change = cash_path(path, selection)
        result = cover.describe(path.base+change/capital)
        joint = (result["total_return"] > original["total_return"] and result["sharpe_rf0"] > original["sharpe_rf0"]
                 and result["max_drawdown"] >= original["max_drawdown"]
                 and result["worst_5pct_loss"] <= original["worst_5pct_loss"])
        rows.append(dict(case=name, trades=int((selection.principal > 0).sum()), income=change[-1],
                         joint=joint, **result))
    detail = dict(requests=len(net), filled=int((orders.principal > 0.).sum()), income=total,
                  fees=orders.fee.sum(), peak=best, multi=int((big & (orders.principal > 0.)).sum()),
                  multi_income=net[big].sum(), peak_share=best/total if total else 0.,
                  multi_share=net[big].sum()/total if total else 0.)
    return detail, rows


def opportunities(stream, trough):
    """忽略此前的预警与持仓限制。两次报价须属于同一合约，交割日只记旧合约赔付。"""
    if not 0 <= trough < len(stream) or not stream.index.is_unique or not stream.index.is_monotonic_increasing:
        raise ValueError("Invalid reference horizon")
    q = stream.iloc[:trough+1]
    rows = []
    starts = np.flatnonzero(q.roll.to_numpy())
    for j, first in enumerate(starts):
        last = starts[j+1] if j+1 < len(starts) else len(q)
        payout = q.redemption.iat[last] if last < len(q) else q.valuation.iat[-1]
        if not np.isfinite(payout) or payout < 0.:
            raise ValueError("Invalid exercise value")
        if payout == 0.:
            continue
        for i in range(first+1, last):
            cap = min(q.cap.iat[i-1], q.cap.iat[i])
            ticks = q.normal.iat[i]
            if cap == 0 or not 0 < ticks <= q.limit.iat[i-1]:
                continue
            cost = ticks*option.MULTIPLIER/5.*(1.+RATE)
            if payout > cost:
                rows.append((first, i, q.name.iat[i], float(cost), int(cap), float(payout-cost)))
    return rows


def fractional(rows, budget):
    """连续放松后按每元权利金能增加的价值从高到低填充。"""
    if budget < 0. or not np.isfinite(budget):
        raise ValueError("Invalid premium cap")
    spent = gain = 0.
    for _, _, _, cost, units, margin in sorted(rows, key=lambda r: r[-1]/r[3], reverse=True):
        if not np.isfinite([cost, units, margin]).all() or cost <= 0 or units < 0 or margin < 0.:
            raise ValueError("Invalid insurance opportunity")
        purchase = min(cost*units, max(0., budget-spent))
        gain += purchase*margin/cost
        spent += purchase
    return gain


def upper(path, streams, capital):
    nav = np.r_[1., path.base.to_numpy()]
    if (not np.isfinite(nav).all() or nav.min() <= 0. or capital <= 0. or not np.isfinite(capital)
            or not streams or any(not x.index.equals(path.index) for x in streams)):
        raise ValueError("Invalid wealth or chain dates")
    dd = 1.-nav/np.maximum.accumulate(nav)
    bottom = int(np.argmax(dd))
    if bottom == 0:
        raise ValueError("No drawdown")
    peak = int(np.argmax(nav[:bottom]))
    trough = bottom-1
    rows = set().union(*(opportunities(stream, trough) for stream in streams))
    budget = max(0., float(path.surplus.iloc[:bottom].max()))
    periods = {}
    for row in sorted(rows):
        periods.setdefault(row[0], []).append(row)
    by_month = sum(fractional(part, capital*.01/12.) for part in periods.values())
    by_cash = fractional(sorted(rows), budget)
    upside = min(by_month, by_cash)
    fee = cash_dates.repo.CEILING*cash_dates.FEE
    low = nav[peak]-(fee/capital if peak else 0.)
    high = nav[bottom]+(path.surplus.iat[trough]+upside)/capital
    if low <= 0. or (path.surplus < -fee-TOL).any():
        raise ArithmeticError("Invalid lower wealth bound")
    remaining = max(0., 1.-high/low)
    target = dd[bottom]*.75
    return dict(peak=path.index[peak-1] if peak else pd.NaT, trough=path.index[trough],
                original_loss=dd[bottom], premium_ceiling=budget, gain_ceiling=upside,
                lower_peak=low, upper_trough=high, loss_floor=remaining, target_loss=target,
                shortfall=max(0., ((1.-target)*low-high)*capital), excluded=remaining > target+1.e-9)


def compare_accounts(accounts):
    """total_return、夏普和有符号回撤越大越好，尾部损失越小越好。"""
    x = accounts.set_index(KEY+["rule"])
    if not x.index.is_unique:
        raise ValueError("Duplicate comparison")
    base = x.xs("cash", level="rule")
    difference = []
    for label, records in x.groupby(level="rule"):
        if label == "cash":
            continue
        part = records.droplevel("rule")
        if not part.index.equals(base.index):
            raise ValueError("Inconsistent account pairs")
        fields = ["total_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss"]
        delta = part[fields]-base[fields]
        profit = part.net_effect-base.net_effect
        np.testing.assert_allclose(profit, part.insurance_effect, atol=TOL, rtol=0.)
        improved = ((delta.total_return > 0.) & (delta.sharpe_rf0 > 0.) & (delta.max_drawdown >= 0.)
                    & (delta.worst_5pct_loss <= 0.))
        difference.append(delta.assign(rule=label, insurance_effect=profit, joint=improved).reset_index())
    if not difference:
        raise ValueError("Missing insurance results")
    return pd.concat(difference, ignore_index=True)


def run(data, source, output):
    daily = pd.read_csv(source/"daily.csv", parse_dates=["date"])
    orders = pd.read_csv(source/"orders.csv", parse_dates=["date", "available"]).groupby(KEY)
    pairs = pd.read_csv(source/"accounts.csv")
    later = pd.read_csv(source/"latest.csv")
    if (pairs.duplicated(KEY+["rule"]).any() or len(pairs) != 9*daily.groupby(KEY).ngroups
            or daily.groupby(KEY).ngroups != orders.ngroups or daily.duplicated(KEY+["date"]).any()):
        raise ValueError("Unmatched account files")
    markets = {False: option.load(data), True: option_extension.load(data)}
    cases, attribution_rows, ceilings, streams = [], [], [], {}
    for key, part in daily.groupby(KEY):
        tag = dict(zip(KEY, key, strict=True))
        sample, capital = tag["sample"], tag["capital"]
        path = part.set_index("date")
        records = orders.get_group(key)
        detail, rows = attribution(path, records, capital)
        cases.extend(dict(**tag, **row) for row in rows)
        for year, y in records.groupby(records.date.dt.year):
            x = y.gain-y.fee
            attribution_rows.append(dict(**tag, period=str(year), requests=len(y), filled=int(y.principal.gt(0).sum()),
                                         income=x.sum(), fees=y.fee.sum(), peak=x.max(),
                                         multi=int((y.days.gt(1) & y.principal.gt(0)).sum()), multi_income=x[y.days.gt(1)].sum(),
                                         peak_share=x.max()/x.sum() if x.sum() else 0.,
                                         multi_share=x[y.days.gt(1)].sum()/x.sum() if x.sum() else 0.))
        attribution_rows.append(dict(**tag, period="all", **detail))
        if sample not in streams:
            streams[sample] = [cover.chain(markets[sample == "extension"], path.index, name) for name in cover.INDICES]
        bound = upper(path, streams[sample], capital)
        realized = pairs.loc[(pairs[KEY] == pd.Series(tag)).all(axis=1)]
        if len(realized) != 9 or (-realized.max_drawdown < bound["loss_floor"]-1.e-8).any():
            raise ArithmeticError("Relaxed drawdown bound contradicted by simulation")
        ceilings.append(dict(**tag, **bound))
    tables = dict(concentration=pd.DataFrame(attribution_rows), exclusions=pd.DataFrame(cases),
                  bounds=pd.DataFrame(ceilings), insurance=compare_accounts(pairs), latest=compare_accounts(later))
    save(tables, output)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--source", type=Path, default=root/"results_funded")
    parser.add_argument("--output", type=Path, default=root/"results_funding_review")
    args = parser.parse_args()
    run(args.data, args.source, args.output)
