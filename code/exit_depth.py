"""买入前检查五日可卖量，结算后独立检验真实库存。运行入口见 depth_study.py。

用已结束的连续交易观测，按当时整批参与量、当时的日申报上限，换算成复权份额。
每五天汇总再乘起点估值，得到五天可退出的起始金额。在最近 252 日中，沿用
exit_budget 对可买起点的筛选。至少有 20 个可比窗口才使用其第 5 百分位。
股票目标不能超过该金额、原日限额和原五日压力限额三者的最小值。已超限且无法出售
的部分按原样记账。补足额度时可使用原统一账户允许的最多 300 个名额。所有候补仍
使用原始预测和交易约束，原始两轮风险控制以及基金预算上限不变。

冻结可供决策的分时档案至原始市场快照，后续逐笔观测只用于实际成交或退出检验。
日期从档案边界确定，未用于交易择时。每日实际库存评估与买入前的判断分开。
从每个收盘后开始模拟五天整批退出，不改变原账本。未能卖出的数量根据起点价格计算，
不把后来价格变化算成已退出。相邻起点重叠，统计不能看成独立概率。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import depth_inputs
import elastic
from market_data import REFORM, auction_bands
import snapshot_forward
import standing_ticks


LOOKBACK = 252


def quantity(previous, lots, batch, ceiling, mark):
    """参考价为分，日申报金额为元，返回按前收标记折算的最大复权份额。"""
    px, number, size, cash, price = np.broadcast_arrays(previous, lots, batch, ceiling, mark)
    if (not all(np.isfinite(x).all() for x in (px, number, size, cash, price))
            or any((x < 0.).any() for x in (px, number, cash, price)) or (size <= 0).any()
            or (number % 1 != 0.).any()):
        raise ValueError("Invalid offered shares, prices or limits")
    money = px.astype(float)*size/100.
    # 先除以涨幅上限可能让恰好整批的金额差一个浮点间隔。
    lots_limit = np.divide(cash, money, out=np.zeros_like(cash, float), where=money > 0.)
    maximum = np.floor(np.nextafter(lots_limit, np.inf))
    value = np.minimum(number, maximum)*money
    if (value > cash+.01).any():
        raise ArithmeticError("Sale exceeds agenda")
    return np.divide(value, price, out=np.zeros_like(value), where=price > 0.)


def quantile(paths, observed):
    if (paths.ndim != 2 or observed.shape != paths.shape or observed.dtype != bool
            or (paths < 0.).any() or not np.isfinite(paths).all()):
        raise ValueError("Invalid historical capacities")
    count = observed.sum(0)
    result = np.full(paths.shape[1], np.inf)
    use = count >= 20
    if use.any():
        order = np.sort(np.where(observed[:, use], paths[:, use], np.inf), axis=0)
        result[use] = order[count[use]//20, np.arange(use.sum())]
    return result


class Desk:
    def __init__(self, table, market, inputs, level, severe, *, cutoff=snapshot_forward.END):
        if (level not in depth_inputs.LEVELS or not market.dates.is_monotonic_increasing
                or market.dates.has_duplicates or inputs.status.shape != inputs.capacity.shape
                or inputs.capacity.shape != (len(market.dates), len(market.codes)-2)
                or cutoff > snapshot_forward.END):
            raise ValueError("Invalid execution history or unverified forecast period")
        self.table, self.level = table, level
        self.rows = table.days.get_indexer(market.dates)
        self.dates = market.dates
        self.cols = pd.Index(table.names).get_indexer(market.codes[:-2])
        star, wide, _, beijing = auction_bands(market.codes[:-2])
        self.batch = np.where(star, 200., 100.)
        self.reform = self.dates.searchsorted(REFORM)
        self.old = np.where(beijing, 1.3, np.where(star, 1.2, 1.1))
        self.upper = np.where(beijing, 1.3, np.where(wide, 1.2, 1.1))
        self.participation = .025 if severe else .05
        self.inputs = inputs
        self.first = max(1, int(self.dates.searchsorted(table.days[0])))
        self.last = int(self.dates.searchsorted(cutoff, side="right"))-1

    def amounts(self, rows, cols, prices):
        if rows.min() < 1 or rows.max() >= len(self.dates) or cols.min() < 0 or cols.max() >= len(self.cols):
            raise ValueError("Invalid requested exit window")
        prev, lots = self.table.lookup(self.rows[rows], self.cols[cols], self.level)
        upper = np.where(rows >= self.reform, self.upper[cols], self.old[cols])
        quote = self.inputs.capacity[rows-1, cols].astype(float)*100_000.*self.participation/upper
        return quantity(prev, lots, self.batch[cols], quote, prices)

    def estimate(self, i, history, idx):
        if (len(history) != i+1 or i < 0 or i >= len(self.dates) or idx.ndim != 1
                or idx.dtype.kind not in "iu" or not len(idx) or (idx < 0).any() or (idx >= len(self.cols)).any()):
            raise ValueError("History must stop at the signal close")
        end = min(self.last, i)
        first = max(self.first, end-LOOKBACK+1)
        if end-first+1 < 24:
            return np.full(len(idx), np.inf)
        rows = np.arange(first, end+1)[:, None]
        prior = history[rows-1, idx]
        sale = self.amounts(rows, idx, prior)
        paths = np.lib.stride_tricks.sliding_window_view(sale, 5, axis=0).sum(2)*prior[:-4]
        starts = rows[:-4]-1
        observed = ((self.inputs.capacity[starts, idx] > 0) & (self.inputs.status[starts, idx] == 1)
                    & (prior[:-4] > 0.))
        return quantile(paths, observed)

    def exits(self, path, openings, market, capital):
        """仅在账户结算结束后读取从次日到第五日的实际可参与量。"""
        if (not path.index.is_monotonic_increasing or path.index.has_duplicates or len(path) <= 5
                or openings.shape != (len(path), len(self.cols)) or not np.isfinite(openings).all()
                or (openings < -1.e-10).any() or not market.dates.equals(self.dates)
                or not np.isfinite(capital) or capital <= 0.):
            raise ValueError("Invalid portfolio dates or inventory")
        ix = self.dates.get_indexer(path.index)
        if (ix < 0).any() or not (np.diff(ix) == 1).all():
            raise ValueError("Missing portfolio dates")
        n = len(path)-1
        row, col = np.nonzero(openings[1:n+1] > 0.)
        start = ix[row]
        units = openings[row+1, col]
        mark = market.marks[start, col]
        held = np.bincount(row, weights=units*mark, minlength=n)
        np.testing.assert_allclose(held, path.stock.iloc[:n], rtol=0., atol=1.e-9)
        capital_base = path.nav.iloc[:n].to_numpy()-(path.uninvested_income+path.receivable).iloc[:n].to_numpy()
        if (capital_base <= 0.).any():
            raise ArithmeticError("Missing liquidation denominator")
        out = pd.DataFrame(dict(date=path.index[:n], equity=held/capital_base))
        unseen = (path.index > snapshot_forward.END) & ~path.index.isin(standing_ticks.DATES)
        out["new_first"] = unseen[1:n+1]
        out["new_days"] = np.r_[np.lib.stride_tricks.sliding_window_view(unseen[1:], 5).sum(1), [-1]*4]
        left = units.copy()
        for age in range(1, 6):
            complete = row < len(path)-age
            if complete.any():
                t, j = start[complete]+age, col[complete]
                sale = self.amounts(t, j, market.marks[t-1, j])/capital
                left[complete] = np.maximum(0., left[complete]-sale)
            amount = np.bincount(row, weights=left*mark, minlength=n)/capital_base
            amount[len(path)-age:] = np.nan
            out["day"+str(age)] = amount
        if (np.diff(out[["equity", *["day"+str(j) for j in range(1, 6)]]].to_numpy(), axis=1) > 1.e-10).any():
            raise ArithmeticError("Unexpected increase in unsold inventory")
        return out


class Policy(elastic.Equity):
    """候补只动用旧预算中的未分配部分。检验扩大候补与实际成交约束的各自作用。"""

    def __init__(self, *args, desk, limit=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.desk, self.limit_depth = desk, limit

    def slots(self, nav):
        return 300

    def weekly(self, s, history, idx):
        original = super().weekly(s, history, idx)
        if not self.limit_depth:
            return original
        estimate = self.desk.estimate(s.index, history, idx)
        self.accessed += len(estimate)
        self.active += int((estimate < original).sum())
        return np.minimum(original, estimate)

    def __call__(self, s, *args):
        self.accessed = self.active = 0
        result = super().__call__(s, *args)
        self.diagnostics[-1].update(depth_queries=self.accessed, depth_lower=self.active)
        return result
