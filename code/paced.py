"""从信号收盘已知的委托出发，比较单日执行节奏和次日能否继续出售剩余数量。

运行 python code/paced.py。先前分时测试已知。这里用既定 Guarded 名单、额度、可用
现金与两天买入流程。股票和基金各自成交，基金规则不变。不开设新交易日，不调整信号。
guarded 在 46 个可用时段依次使用可得容量，首日未卖出则保留库存。
paced 将订单手数均匀分给 46 个区间，累计进度按最近整数手取整，延后可用额度允许
追赶已落后数量。close_out 按原节奏尝试次日补卖。both 同时改变两项。
补卖只包括原计划的股票，且不得超过原未成交股数、剩余持仓与剩余成交额能支持的股数。
以次日涨幅上界估计金额。次日买入仍只使用前一收盘已经到账的现金。按两日合计金额
计算卖出冲击。第二天不再使用卖款下单，不能做空，也不允许用新买入的证券补卖。
首日和补单成交均按 bar_execution 的价格、缺报、整手和成交上限处理。

申请可能重复，share_sell_cut 与 share_buy_cut 按两日各次申请计算。主要看 pending2 和
buy2，两次交易完成后对应的库存偏离占当时净值的比例，计价方式与 window_study 相同。
retry_cash 表示次日实际补卖金额之和相对起始资金，未扣费，不是净收益。
comparisons.csv 给出每种方式相对原分时执行账户的成对差额。汇总包含 2026 年在内均为
事后检验，多个设置共用市场历史。没有以此选股、训练或取代原策略。

原始重建顺序为 bar_study.py、tranches.py、本脚本，每个均可传入同一 CACHE 并加 --pack。
另加 --fetch 可获取尚未缓存的原始数据。离线只需代码及三个分时压缩文件等原有输入。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bar_execution
import bar_inputs
import execution_study as execution
import resilience_study as base
import tranches
import window_study as study


RULES = ("guarded", "paced", "close_out", "both")
SCENARIOS = (("session", "five"), ("session", "one"))
FILE = "timed_capacity.npz"


def existing(data):
    return bar_inputs.combine(bar_inputs.read(data), bar_inputs.read(data, tranches.FILE))


def compare(book, plan, job, tape, *, pricing=None):
    rows, orders, pending, daily, latest, changes = [], [], [], [], [], []
    for name, level in SCENARIOS:
        paths = {}
        for rule in RULES:
            retry = rule in ("close_out", "both")
            venue = bar_execution.Session(tape, execution.LEVELS[level], last=False,
                                          paced=rule in ("paced", "both"), retry_sales=retry, pricing=pricing)
            if pricing is not None:
                pricing.reset()
            d, stats, logs, queued = execution.trial(*book, None, plan, job, level, rule, venue=venue)
            first = logs[logs.stage == "first"]
            second = logs[logs.stage == "next_close"]
            if (len(second) != len(first) or not (second.date.to_numpy() > first.date.to_numpy()).all()
                    or not (second.cash_received >= 0.).all()
                    or (not retry and (second.requested_sell.any() or second.cash_received.any()))):
                raise ArithmeticError("Invalid sale schedule")
            np.testing.assert_allclose(second.cash_received, d.loc[second.date, "sold"], atol=1.e-10, rtol=0.)
            wealth = d.nav+d.interest
            if len(d) != stats["observations"] or abs(wealth.iat[-1]-1.-stats["total_return"]) > 1.e-10:
                raise ArithmeticError("Missing account wealth")
            stats.update(window=name, retry_cash=second.cash_received.sum(), retry_count=int((second.cash_received > 0.).sum()),
                         first_sell_cut=first.sell_cut.sum()/max(first.requested_sell.sum(), 1.e-12),
                         bars=int(logs.filled_bars.sum()))
            tag = {k: stats[k] for k in study.KEY}
            if pricing is not None:
                stats.update(pricing.summary())
            paths[rule] = d
            rows.append(stats)
            orders.append(logs.assign(window=name))
            pending.append(queued.assign(window=name))
            daily.append(d.reset_index().assign(**tag))
            if job[0] == "extension":
                if len(d) != 227 or d.index[177] != study.snap.END or d.index[-1] != study.additions.END:
                    raise ValueError("Incomplete extension")
                latest.append(dict(**tag, **study.period(d, 178)))
            if rule != "guarded":
                delta = base.compare(paths["guarded"], d, job[3])
                changes.append(dict(**tag, **delta))
        print(job[0], *job[3:], level, flush=True)
    return dict(accounts=pd.DataFrame(rows), orders=pd.concat(orders), pending=pd.concat(pending),
                daily=pd.concat(daily), latest=pd.DataFrame(latest), comparisons=pd.DataFrame(changes))


def finish(parts, output):
    comparisons = pd.concat([p["comparisons"] for p in parts], ignore_index=True)
    frames = [{k: v for k, v in p.items() if k != "comparisons"} for p in parts]
    result = study.finish(frames, output, scenarios=SCENARIOS, rules=RULES)
    account = result["accounts"]
    ref = account[account.rule != "guarded"]
    if not ref[study.KEY].reset_index(drop=True).equals(comparisons[study.KEY]):
        raise ArithmeticError("Unpaired time-slicing comparisons")
    base.save({"comparisons": comparisons}, output)
    result["comparisons"] = comparisons
    return result


def run(data, cache, output, fetch=False, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply a source directory with --fetch or --pack")
    if cache is None:
        tape = bar_inputs.combine(existing(data), bar_inputs.read(data, FILE))
    else:
        tape = bar_inputs.load(data, cache, fetch, pack)
    result = finish([compare(book, plan, job, tape) for book, plan, job in study.histories(data)], output)
    if pack:
        bar_inputs.supplement(tape, existing(data), data/FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_paced")
    opts = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opts.data, opts.cache, opts.output, opts.fetch, opts.pack)
