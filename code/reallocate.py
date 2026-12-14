"""保持股票总预算的尾部风险再分配。运行 python run.py --reallocate。

在 matched 的同层换股中加入单季营业利润和扣非净利润同比变化。参考股票权重
仍按原模型的净收益和历史日风险优化。再在买卖方向不变的范围内寻找尾部损失
较小的权重。只有总额不变、模型预估毛收益不降、计划换手不升、两种期限的
波动率、最差 5% 日均损失和最大回撤均不升时才接受。风险计算包括卖不掉的旧仓。

随后股基联合风控以调整后的股票风险为参照，继续计卖单落空及隔日价格冲击。
这些条件比较同一名单的两组下单前权重。预测误差、选股变化、价格跳变和拒单
均可使实际收益或风险恶化。模拟不使用 2026 年回报。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import matched
import net_portfolio as net
import rotation


def quarters(reports):
    """还原单季增量，按去年同季度的期末资产归一化。缺少任何所需报表则不补值。"""
    x = reports[["ticker", "known", "period", "assets", "profit", "operating"]].reset_index(drop=True)
    if (x.duplicated(["ticker", "period"]).any() or not x.period.dt.is_quarter_end.all()
            or not x.known.gt(x.period).all() or not x.assets.gt(0).all()):
        raise ValueError("Invalid report chronology")
    q = x.period.dt.quarter
    quarter = x.period.dt.year*4+q
    register = x.set_index(["ticker", quarter])

    def lag(k):
        index = pd.MultiIndex.from_arrays([x.ticker, quarter-k])
        past = register.reindex(index).reset_index(drop=True)
        return past.where(past.known <= x.known, axis=0)

    prior, old, previous = lag(1), lag(4), lag(5)
    result = x[["ticker", "period", "known"]].copy()
    for name in ("operating", "profit"):
        change = (x[name]-old[name])-(prior[name]-previous[name]).where(q != 1, 0.)
        result[name] = (change/old.assets).where(np.isfinite(change))
    result = result.sort_values(["known", "period", "ticker"], kind="stable")
    return result[result.period == result.groupby("ticker").period.cummax()]


def snapshot(reports, dates, codes):
    """信号日当天公告不能使用。晚到的老报告不覆盖新报告。过期信息中性处理。"""
    days, symbols = pd.DatetimeIndex(dates), pd.Index(codes)
    if (not len(days) or not days.is_unique or not days.is_monotonic_increasing or days.hasnans
            or not symbols.is_unique):
        raise ValueError("Invalid signal times or stock identifiers")
    frame = reports[reports.known < days[-1]]
    x = quarters(frame[frame.ticker.isin(symbols)]).copy()
    x["slot"] = days.searchsorted(x.known, side="right")
    x = x.drop_duplicates(["slot", "ticker"], keep="last")
    row = np.zeros((len(days), len(symbols)), dtype=np.int32)
    row[x.slot.to_numpy(), symbols.get_indexer(x.ticker)] = np.arange(1, len(x)+1)
    np.maximum.accumulate(row, axis=0, out=row)
    empty = np.datetime64("NaT", "D")
    known = np.r_[empty, x.known.to_numpy("datetime64[D]")][row]
    period = np.r_[empty, x.period.to_numpy("datetime64[D]")][row]
    signal = days.to_numpy("datetime64[D]")[:, None]
    active = (signal-period) <= np.timedelta64(190, "D")
    if (known >= signal).any():
        raise ArithmeticError("Quarterly disclosure is not public")
    values = [np.where(active, np.r_[np.nan, x[k].to_numpy(float)][row], np.nan)
              for k in ("operating", "profit")]
    return (*values, np.where(active, known, empty))


@dataclass(frozen=True)
class Observations:
    base: dict
    updated: dict
    coverage: pd.DataFrame


def observations(panel, inputs, costs, reports):
    b, main, mid = panel[:3]
    items = sorted(main+mid, key=lambda s: s.index)
    operating, profit, dates = snapshot(reports, [s.date for s in items], b.codes)
    base = matched.observations(panel, inputs, costs)
    new, coverage = {}, []
    for j, s in enumerate(items):
        mask = s.eligible
        op, net_profit = operating[j, mask], profit[j, mask]
        update = rotation.standard(rotation.ranks(op)+rotation.ranks(net_profit))
        x = base[s.index]

        def combine(evidence):
            v = evidence.copy()
            v[mask] = rotation.standard(evidence[mask]+update)
            return v

        new[s.index] = replace(x, evidence=combine(x.evidence), without_cost=combine(x.without_cost))
        used = dates[j, mask & (np.isfinite(operating[j]) | np.isfinite(profit[j]))]
        coverage.append(dict(signal_date=s.date, eligible=int(mask.sum()), operating=int(np.isfinite(op).sum()),
                             profit=int(np.isfinite(net_profit).sum()), used=len(used),
                             lag=int((np.datetime64(s.date.date())-used).astype(int).min()) if len(used) else -1))
    return Observations(base, new, pd.DataFrame(coverage))


def stress(returns, weights, fixed):
    """累计对数净值从高点的最大跌幅。含期初，两个窗口各自重新开始。"""
    path = returns@weights+fixed
    if not np.isfinite(path).all() or (path <= -1.).any():
        raise ValueError("Invalid stress path")
    losses = []
    for length in (63, 252):
        level = np.r_[0., np.log1p(path[-length:]).cumsum()]
        losses.append((np.maximum.accumulate(level)-level).max())
    return np.asarray(losses)


def project(anchor, current, held, mu, lo, hi, gradient):
    """求受限投影的三维对偶。实际持仓两侧分别限制方向，换手变化在该区间为线性。"""
    trade = current-held
    lower = np.minimum(0., np.where(trade > 0., np.maximum(lo, held), lo)-current)
    upper = np.maximum(0., np.where(trade < 0., np.minimum(hi, held), hi)-current)
    lower[np.abs(trade) < 1.e-10] = upper[np.abs(trade) < 1.e-10] = 0.
    constraints = np.array([np.ones(len(held)), -rotation.standard(mu), rotation.standard(np.sign(trade))])

    def dual(y):
        price = gradient+constraints.T@y
        step = np.clip(-anchor*price, lower, upper)
        return -.5*np.sum(step*step/anchor)-price@step, -constraints@step

    fit = minimize(dual, np.zeros(3), jac=True, bounds=[(None, None), (0., None), (0., None)],
                   method="L-BFGS-B", options={"ftol": 1.e-14, "gtol": 1.e-11, "maxiter": 80})
    if not np.isfinite(fit.x).all():
        return np.zeros_like(current)
    step = np.clip(-anchor*(gradient+constraints.T@fit.x), lower, upper)
    # 将总额残差按可移动空间分配。所有约束仍须对实际候选权重重新核算。
    room = upper-step if step.sum() < 0. else step-lower
    if room.sum() > 0.:
        step -= (room/room.sum())*step.sum()
    return step


def transfer(current, anchor, held, mu, lo, hi, returns, fixed):
    """两档尾部损失的次梯度只决定移动方向。沿线段重算排序、尾部和连跌损失。"""
    if (not current.shape == anchor.shape == held.shape == mu.shape == lo.shape == hi.shape
            or (anchor <= 0.).any() or (current < lo-1.e-10).any() or (current > hi+1.e-10).any()
            or not np.isfinite(np.stack([current, anchor, held, mu, lo, hi])).all()):
        raise ValueError("Invalid transfer inputs")
    original, grad = net.risks(returns, current, fixed)
    initial = stress(returns, current, fixed)
    cap = np.minimum(original, net.risks(returns, anchor, fixed)[0])
    gradient = .5*(rotation.standard(grad[1])+rotation.standard(grad[3]))
    step = project(anchor, current, held, mu, lo, hi, gradient)
    if (abs(step.sum()) > 1.e-10 or step@mu < -1.e-9 or np.abs(step).sum() < 1.e-7
            or gradient@step >= 0.):
        return current
    for k in range(11):
        candidate = current+(.5**k)*step
        if ((candidate < lo-1.e-10).any() or (candidate > hi+1.e-10).any()
                or np.abs(candidate-held).sum() > np.abs(current-held).sum()+1.e-9
                or (net.risks(returns, candidate, fixed)[0] > cap+1.e-9).any()
                or (stress(returns, candidate, fixed) > initial+1.e-10).any()):
            continue
        return candidate
    return current


class Policy(net.Policy):
    def __init__(self, forecasts, table, n, fee, *, tighter=True):
        super().__init__(forecasts, table, n, fee)
        self.tighter = tighter
        self.moves = []

    def __call__(self, signal, history, units, cash, target, limits, upper):
        self.last = dict(shift=0., planned_return_change=0., planned_turnover_change=0., sd63_change=0.,
                         es63_change=0., sd252_change=0., es252_change=0., loss63_change=0., loss252_change=0.)
        proposed = super().__call__(signal, history, units, cash, target, limits, upper)
        if self.tighter:
            self.reference = proposed.copy()
        self.moves.append(dict(signal_date=signal.date, **self.last))
        return proposed

    def optimize(self, anchor, held, mu, uncertainty, lo, hi, returns, fixed):
        old, tick = super().optimize(anchor, held, mu, uncertainty, lo, hi, returns, fixed)
        w = transfer(old, anchor, held, mu, lo, hi, returns, fixed)
        daily = net.risks(returns, w, fixed)[0]-net.risks(returns, old, fixed)[0]
        draw = stress(returns, w, fixed)-stress(returns, old, fixed)
        self.last.update(shift=np.abs(w-old).sum()/2., planned_return_change=(w-old)@mu,
                         planned_turnover_change=np.abs(w-held).sum()-np.abs(old-held).sum(),
                         sd63_change=daily[0], es63_change=daily[1], sd252_change=daily[2],
                         es252_change=daily[3], loss63_change=draw[0], loss252_change=draw[1])
        # 沿用原目标的最优性差距上界，另报移动量与收益、风险变化。
        alpha = (mu-mu.mean())/uncertainty
        rate = self.fee/uncertainty
        change = (net.benefit(w, anchor, held, alpha, rate)-net.benefit(old, anchor, held, alpha, rate))*uncertainty
        tick["daily_risk_excess"] = float((net.risks(returns, w, fixed)[0]-net.risks(returns, anchor, fixed)[0]).max())
        tick["optimum_gap"] = max(tick["optimum_gap"]-change, 0.)
        tick["expected_net_gain"] += change
        return w, tick

def validate(tables, columns):
    """每个应启用模块的信号恰有一条记录，另外核对移动方向和财报滞后。"""
    keys = columns+["signal_date"]
    scheduled = tables["scheduled"]
    for name, disabled in (("substitutions", ["calibration_only", "no_substitution"]),
                           ("transfers", ["calibration_only", "no_reallocation"]),
                           ("report_coverage", ["calibration_only", "no_substitution", "no_quarter"])):
        block = tables[name]
        target = scheduled[~scheduled["sample"].isin(disabled)]
        if not target[keys].reset_index(drop=True).equals(block[keys].reset_index(drop=True)):
            raise ArithmeticError("Missing or duplicate reallocation diagnostics")
    moves = tables["transfers"]
    risk = moves[["sd63_change", "es63_change", "sd252_change", "es252_change",
                  "loss63_change", "loss252_change"]]
    coverage = tables["report_coverage"]
    if ((moves.planned_return_change < -1.1e-9).any() or (moves.planned_turnover_change > 1.1e-9).any()
            or (risk > 1.1e-9).any().any() or not moves["shift"].between(0., 1.).all()
            or not (moves["shift"] > 0).any() or (coverage.used > coverage.eligible).any()
            or ((coverage.used > 0) & (coverage.lag <= 0)).any()
            or ((coverage.used == 0) & (coverage.lag != -1)).any()):
        raise ArithmeticError("Invalid transfer or quarterly report coverage")
