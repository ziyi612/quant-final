"""分时委托的期限与成交风险。计价与交易量的设定见 bar_execution 和 bar_average。

python run.py --order-window 或 python code/order_window.py 用精简的股票行情复算。
此旧五分钟对照只使用原百分比缓冲，另见 --minute 对低价股限价取整的修正。
保留原 Guarded 的选股、风险、两轮目标、基金与隔夜回购。股票交易采用同一种盘中
逐段方式，开市和午休后先观察五分钟。分开比较两种价格、两档成交量参与率和三种期限。
guarded 在首日买卖，次日只补买。close_out 在次日还尝试补卖，见 paced.py。
week 在后者基础上，保留原目标剩余股数到第五个交易日。下一轮委托开始前旧指令失效。
proceeds 还要求第三至五天的补买只能使用第二天起截至前一日收盘实际到账的补卖净款。
净款要扣除佣金和冲击，买入也须预留费用，新信号不继承上轮结余。

首两日仍按原风险预算及现金预留。第三至五日新增撮合须同时满足原始剩余额度和最新
20 日成交额限额。目标按原信号日净值换算为份额，后续不因价格变化扩大股数。
只在原目标低于持仓的股票上补卖，高于持仓的股票上补买。每天先预留资金和费用，
买单不得依赖当日卖出，信号日与当前的两组风险都要通过任意部分成交的上界检查。
冲击压力组第三至五天按每日预留的最大费率收取股票冲击。限额和实际成交分别核对。
pending2、pending5、buy2、buy5 均以第二日估值折算剩余目标，见 execution_study。
fixed2、fixed5 将第二、五日实际持仓按当日收盘标价，再用信号时的历史涨跌复算风险。
recent2、recent5 同时更新涨跌历史。均减去批准时的四项上限后取最大差，_over 统计
差值大于一基点的次数，仅计有完整两次观察的调仓。风险复算结果不用于选股或下单。
本试验在观察两日执行结果后提出。同一市场上的情景不是独立样本，不用它们估计实盘胜率。

原档重建顺序见 paced.py，之后用 bar_average.py 和本脚本依次指定 CACHE --pack。
原档来源及下载开关与 bar_average.py 相同。不保存模拟交易输出作为输入。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bar_average as average
import bar_execution
import bar_inputs
import execution_study as execution
import joint
import resilience_study as base
import window_study as study


SUPPLEMENT = ("week_prices.npz", "week_capacity.npz")
RULES = ("guarded", "close_out", "week", "proceeds")
QUOTES = ("adverse", "average")
SCENARIOS = tuple((cost, level) for cost in QUOTES for level in ("one", "five"))


class Remainder(execution.Completing):
    """把原目标延续至第五个交易日，卖出和买入均不能增加原金额上限。"""

    def record_progress(self, i, units, history):
        super().record_progress(i, units, history)
        if i-self.signal not in (2, 5):
            return
        if (len(history) != i+1 or not np.isin(np.flatnonzero(units), self.idx).all()
                or self.reference is None or self.wealth <= 0.):
            raise ArithmeticError("Unaligned realized inventory")
        held = units[self.idx]*history[-1, self.idx]/self.wealth
        recent = joint.trailing(history, self.series, self.idx)
        self.vintages[-1].update(fixed=float((joint.risk(self.reference@held)-self.bound).max()),
                                 recent=float((joint.risk(recent@held)-self.bound).max()))

    def paired(self, days):
        out = super().paired(days)
        raw = pd.DataFrame(self.vintages)
        for measure in ("fixed", "recent"):
            by_day = raw.pivot(index="index", columns="age", values=measure)
            for age in (2, 5):
                rows = by_day[age].reindex(days.get_indexer(out.signal_date))
                if rows.isna().any():
                    raise ArithmeticError("Incomplete realized risk comparison")
                out[measure+str(age)] = rows.to_numpy()
        return out

    def sale_budget(self, daily):
        return np.minimum(daily, self.remaining[:-2])

    def prepare(self, i, units, cash, history, spec, cfg, upper):
        if i-self.signal >= 5 or i+1 < getattr(self.dealer.auction, "active_from", 0):
            self.record_progress(i, units, history)
            return None
        order = super().prepare(i, units, cash, history, spec, cfg, upper)
        if order is not None:
            spend = (order.sell+order.funded.units)*order.order.ceiling
            if ((spend > self.remaining+1.e-10).any()
                    or (order.sell > np.maximum(0., units-self.goal)+1.e-10).any()):
                raise ArithmeticError("Excess requested amount or sale quantity")
        return order

    def settle_session(self, ticket, i, date, fee, session):
        if (ticket is None or ticket is not self.dealer.pending or i != ticket.index+1 or not 3 <= i-self.signal <= 5
                or self.dealer.fee != fee or len(session) != 4
                or any(a.shape != (len(self.remaining)-2,) for a in session)):
            raise ValueError("Missing or unaligned follow-up order")
        buy, sell, cost, proceeds = (np.r_[v, 0., 0.] for v in session)
        debit = cost+proceeds
        if (debit > self.remaining+1.e-10).any():
            raise ArithmeticError("Excess settlement amount")
        fill = self.dealer.finish(ticket, date, buy, sell, cost, proceeds, full_rate=True)
        self.remaining = np.maximum(self.remaining-debit, 0.)
        self.log[-1].update(signal=self.signal, age=i-self.signal)
        return fill


class Proceeds(Remainder):
    """只对首两日之后的新买单，将原本的现金预算再限制在已净收补卖款内。"""

    def set_goal(self, *args):
        super().set_goal(*args)
        self.credit = None

    def credit_sale(self, i, receipt):
        if (self.credit is not None or self.remaining is None or i != self.signal+2
                or not np.isfinite(receipt) or receipt < -1.e-11):
            raise ValueError("Missing or duplicate sale credit")
        self.credit = max(0., receipt)

    def funded_cash(self, cash):
        if self.credit is None:
            raise ValueError("Unsettled second day")
        return min(cash, self.credit)

    def prepare(self, *args):
        ticket = super().prepare(*args)
        if ticket is not None and ticket.funded.reserve > self.credit+1.e-10:
            raise ArithmeticError("Order exceeds confirmed proceeds")
        return ticket

    def settle_session(self, ticket, i, date, fee, session):
        fill = super().settle_session(ticket, i, date, fee, session)
        spent = fill.bought*(1.+fee)+fill.buy_impact
        if self.credit is None or spent > self.credit+1.e-10:
            raise ArithmeticError("Purchase used same-session sales")
        receipt = fill.sold*(1.-fee)-fill.sell_impact
        self.log[-1].update(credit=self.credit, spent=spent, receipt=receipt)
        self.credit = max(0., self.credit-spent+receipt)
        return fill


def trial(book, plan, job, tape, level, arm, prices, *, inventory=None, on_openings=None, cents=True,
          explain=False, enabled=True, funds=None, capture=None):
    if arm not in RULES:
        raise ValueError("Unknown execution schedule")
    venue = bar_execution.Session(tape, execution.LEVELS[level], last=False, retry_sales=arm != "guarded",
                                  pricing=prices, cents=cents)
    if funds is not None:
        venue.match_funds = funds.match
    if prices is not None:
        prices.reset()
    cls = Proceeds if arm == "proceeds" else Remainder
    tracker = cls(book[-1], venue, arm in ("week", "proceeds"))
    d, stats, events, pending = execution.trial(*book, None, plan, job, level, arm, venue=venue, tracker=tracker,
                                                inventory=inventory, on_openings=on_openings,
                                                explain=explain, enabled=enabled, capture=capture)
    if prices is not None:
        if prices.count != events.filled_bars.sum():
            raise ArithmeticError("Inconsistent settlement price counts")
        stats.update(prices.summary())
    else:
        stats.update(fallback_fills=0, filled_intervals=int(events.filled_bars.sum()))
    later = events[events.stage == "between"]
    if (len(later) != stats["extra"] or (events.peak_filled > execution.LEVELS[level]+1.e-9).any()
            or (pending.buy5 > pending.buy2+1.e-9).any() or (not tracker.enabled and not later.empty)):
        raise ArithmeticError("Excess standing orders")
    for key, field in (("cash_paid", "bought"), ("cash_received", "sold")):
        np.testing.assert_allclose(later[key], d.loc[later.date, field], atol=1.e-10, rtol=0.)
    stats.update(extra_sales=later.cash_received.sum(), extra_value=later.notional.sum())
    for column in ("fixed2", "fixed5", "recent2", "recent5"):
        stats[column+"_over"] = int((pending[column] > 1.e-4).sum())
    if stats["fixed2_over"] > stats["breaches"]:
        raise ArithmeticError("Unexpected drift after the second session")
    return d, stats, events, pending


def record(items, job, method, result):
    d, stats, events, pending = result
    tag = {k: stats[k] for k in study.KEY if k != "window"}
    tag["window"] = method
    items["accounts"].append(dict(**stats, window=method))
    items["orders"].append(events.assign(window=method))
    items["daily"].append(d.reset_index().assign(**tag))
    items["pending"].append(pending.assign(window=method))
    if job[0] == "extension":
        if len(d) != 227 or d.index[177] != study.snap.END or d.index[-1] != study.additions.END:
            raise ArithmeticError("Incomplete forward history")
        items["latest"].append(dict(**tag, **study.period(d, 178)))


def trials(market, data, *, cents=True):
    for book, plan, job in study.histories(data):
        for method, level in SCENARIOS:
            prices = market if method == "average" else None
            for arm in RULES:
                result = trial(book, plan, job, market.tape, level, arm, prices, cents=cents)
                yield job, method, result
            print(*job[3:], job[0], method, level, flush=True)


def finish(records, output):
    items = {k: [] for k in ("accounts", "orders", "daily", "pending", "latest")}
    for job, method, result in records:
        record(items, job, method, result)
    merged = {k: pd.DataFrame(parts) if k in ("accounts", "latest") else pd.concat(parts, ignore_index=True)
              for k, parts in items.items()}
    result = study.finish([merged], output, scenarios=SCENARIOS, rules=RULES)
    index = [k for k in study.KEY if k != "rule"]
    a = result["accounts"].set_index(index)
    result["differences"] = differences(a)
    base.save({"differences": result["differences"]}, output)
    return result


def differences(a):
    rows = []
    for rule, choice in (("guarded", "week"), ("close_out", "week"), ("guarded", "proceeds"),
                         ("close_out", "proceeds"), ("week", "proceeds")):
        before, after = [a[a.rule == r].drop(columns="rule") for r in (rule, choice)]
        if not before.index.equals(after.index) or not before.index.is_unique:
            raise ValueError("Unpaired execution results")
        measures = ["total_return", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss",
                    "equity_weight", "pending5", "buy5", "breaches"]
        delta = after[measures]-before[measures]
        improved = ((delta.total_return > 0.) & (delta.sharpe_rf0 > 0.) & (delta.max_drawdown >= 0.)
                    & (delta.worst_5pct_loss <= 0.))
        rows.append(delta.assign(reference=rule, alternative=choice, joint=improved).reset_index())
    return pd.concat(rows, ignore_index=True)


def run(data, cache, output, fetch=False, pack=False):
    if cache is None:
        if fetch or pack:
            raise ValueError("Full archive required")
        market = average.read(data, extra=SUPPLEMENT)
    else:
        tape = bar_inputs.load(data, cache, fetch, pack)
        market = average.Pricing(tape, average.build(tape, cache, fetch))
    result = finish(trials(market, data, cents=False), output)
    if pack:
        average.pack(market, data, extra=SUPPLEMENT)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_order_window")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, args.fetch, args.pack)
