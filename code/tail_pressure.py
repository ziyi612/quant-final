"""用同日进入各自左尾的股票占比监测共同冲击。运行 python code/tail_pressure.py。

参考共同极端收益的度量思路 https://www.nber.org/papers/w7913 。这里用沪深个股，
不沿用文献中的地区、预测模型或系数。每次常规调仓信号确定合格池和其中最小五分位。
先取观察期之前 252 个交易日的涨跌幅，每股以自己最差的 13 天为左尾（同值并列，
只计负收益）。再取同一历史中进入左尾的股票比例，超过第 13 高时发出预警。
成分及两层门槛保留到下一个常规信号。历史不足 252 日不发预警。
本日收盘完成后才有本日的预警。之后五个交易日可根据该信息发出或执行保护指令。
个股收益使用已有复权估值，停牌期间价格冻结。每日股票比例是描述量，不代表实盘概率。

默认输出逐日信号和预警后市场表现，仅在事后统计未来损益。另加 --watch 可读取
python code/risk_watch.py 的 review.csv 评估预警的增量。按 T 日收盘得知、T+1 收盘
成交、T+2 开始至 T+6 的五日持有期复核。相邻信号重叠的日期只计一次。
最早期与错日账户并不独立，已看过收益，不能用命中数说明保护交易一定有效。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import extension_inputs
import extension_study as continuation
import resilience_inputs
import snapshot_forward


CALENDARS = ("crisis", "archive", "regular", "jitter", "sixth", "extension")
GROUPS = ("all", "small")
LENGTH = 252
EXTREME = int(np.ceil(.05*LENGTH))


def classify(returns, small):
    """前 252 行确定共同门槛。输出每个后续交易日的观察，不用后续行调整门槛。"""
    if (returns.ndim != 2 or len(returns) <= LENGTH or returns.shape[1] < 5
            or not np.isfinite(returns).all() or (returns < -1.).any()
            or small.ndim != 1 or small.dtype.kind not in "iu" or len(small) != returns.shape[1]//5
            or len(np.unique(small)) != len(small) or small.min() < 0 or small.max() >= returns.shape[1]):
        raise ValueError("Invalid reference group or return history")
    floor = np.partition(returns[:LENGTH], EXTREME-1, axis=0)[EXTREME-1]
    hit = (returns <= floor) & (returns < 0.)
    rows = {}
    for name, cols in zip(GROUPS, (slice(None), small), strict=True):
        rates = hit[:, cols].mean(1)
        cutoff = np.partition(rates[:LENGTH], -EXTREME)[-EXTREME]
        rows[name+"_rate"] = rates[LENGTH:]
        rows[name+"_critical"] = cutoff
        rows[name+"_shock"] = rates[LENGTH:] > cutoff
        rows[name+"_return"] = returns[LENGTH:, cols].mean(1)
    return pd.DataFrame(rows)


def observations(panel):
    b, main = panel[:2]
    pieces = []
    for i, signal in enumerate(main):
        first = max(LENGTH+1, signal.index)
        stop = main[i+1].index if i+1 < len(main) else len(b.dates)
        if stop <= first:
            continue
        ids = np.flatnonzero(signal.eligible)
        size = signal.raw[ids, 1]
        if len(ids) < 5 or not np.isfinite(size).all() or b.dates[signal.index] != signal.date:
            raise ValueError("Misaligned security universe")
        small = np.argsort(-size, kind="stable")[:len(ids)//5]
        prices = b.marks[first-LENGTH-1:stop, ids]
        if not np.isfinite(prices).all() or (prices < 0.).any():
            raise ValueError("Invalid historical valuation")
        r = np.divide(prices[1:], prices[:-1], out=np.ones_like(prices[1:]), where=prices[:-1] > 0)-1.
        frame = classify(r, small)
        frame.index = b.dates[first:stop]
        pieces.append(frame.assign(universe_date=signal.date, names=len(ids)))
    d = pd.concat(pieces)
    if (d.index.has_duplicates or not d.index.is_monotonic_increasing or not d.universe_date.le(d.index).all()
            or not d.index.equals(b.dates[b.dates >= d.index[0]])):
        raise ValueError("Inconsistent as-of dates")
    return d.rename_axis("date")


def source(data, kind):
    if kind == "extension":
        book, _ = snapshot_forward.load(data)
        past = continuation.load(data, snapshot_forward.FILE)
        extra = continuation.load(data, extension_inputs.FILE)
        panel = continuation.extend(book, past, extra)[0]
    else:
        panel, _ = resilience_inputs.panel(resilience_inputs.load(data, kind), kind)
    return observations(panel)


def active(shock, lag):
    if shock.dtype != bool or shock.empty or shock.isna().any() or lag not in (0, 2):
        raise ValueError("Expected complete closing alerts and an execution lag")
    return shock.rolling(5, min_periods=1).max().shift(lag, fill_value=0.).gt(0.)


def examine(x, calendar):
    rows = []
    for name in GROUPS:
        flag = active(x[name+"_shock"], 2).iloc[6:]
        r = x[name+"_return"].iloc[6:]
        for alarm in (False, True):
            y = r[flag == alarm]
            if not len(y):
                raise ValueError("No market observations")
            rows.append(dict(calendar=calendar, group=name, warned=alarm, days=len(y), mean=y.mean(),
                             std=y.std(), downside=np.sqrt(np.minimum(y, 0.).pow(2).mean()),
                             tail_loss=-y.nsmallest(int(np.ceil(.05*len(y)))).mean()))
    return rows


def watch_table(daily, previous):
    rows = []
    for (sample, capital, fee, severe), part in previous.groupby(["sample", "capital", "cost_bps", "severe"]):
        calendar = {"crisis": "crisis", "archive": "archive", "early": "archive",
                    "jitter_frozen": "jitter"}.get(sample, "regular")
        account = part.set_index("date")
        info = daily[calendar].reindex(account.index)
        if (account.index.has_duplicates or not account.index.is_monotonic_increasing
                or account.isna().any().any() or info.isna().any().any()
                or not np.isfinite(account.net).all() or account.net.le(-1.).any()):
            raise ValueError("Inconsistent risk account")
        eligible = account.could_act
        losses = account["tail"] & eligible
        old = account.prior_alert
        for name in GROUPS:
            act = active(info[name+"_shock"], 2) & eligible
            rows.append(dict(sample=sample, capital=capital, cost_bps=fee, severe=severe, group=name,
                             possible=int(eligible.sum()), possible_tail=int(losses.sum()),
                             prior_days=int(old.sum()), prior_hits=int((old & losses).sum()),
                             days=int(act.sum()), hits=int((act & losses).sum()),
                             incremental=int((act & ~old & losses).sum()), positive=int((act & (account.net > 0.)).sum()),
                             log_return=np.log1p(account.net[act]).sum()))
    return pd.DataFrame(rows)


def run(data, output, watch=None):
    daily, rows = {}, []
    for name in CALENDARS:
        d = daily[name] = source(data, name)
        rows.extend(examine(d, name))
        print(name, len(d), int(d.all_shock.sum()), int(d.small_shock.sum()), flush=True)
    results = dict(daily=pd.concat([v.assign(calendar=k) for k, v in daily.items()]).reset_index(),
                   outcomes=pd.DataFrame(rows))
    if watch is not None:
        results["watch"] = watch_table(daily, pd.read_csv(watch/"review.csv", parse_dates=["date"]))
    save(results, output)
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_tail_pressure")
    parser.add_argument("--watch", nargs="?", type=Path, const=root/"results_risk_watch")
    args = parser.parse_args()
    run(args.data, args.output, args.watch)
