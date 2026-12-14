"""在相同费用、同一委托与风控规则下重建尾盘执行和分段执行的独立账户。

python code/bar_study.py 直接使用离线报价复算。python code/bar_study.py CACHE --fetch --pack
可从原始行情重建最小数据表，另需 pyarrow 和足够内存。先观察一根五分钟线，再按上段
及当段成交股数各自的 1% 或 5% 上限执行，委托与计价详见 bar_execution.py。
订单以信号收盘、首次收盘的已知信息分别定量，次日才能执行。所有对照均使用
原交易时段的两轮授权，不加跨日补单。基金成交仍以收盘为准，没有分时数据约束。

沿用三种库存规则，另对照按实际持仓和可调额度估计边际收益的 marginal。该规则查看过
早先三种方案的结果，未将分时成交、2026 年数据引入评分。复验期与 window_study 相同。两类撮合都按每根区间的不利价格，触及限制的区间
拒单。与 window_study 只按收盘价、不引入上段成交量约束的结果不可直接相减。
share_buy_cut 与 share_sell_cut 为按各次下单前收盘价计算的削减比例。两次申请可能
包含同一批尚未成交的买单。归因请同时查看第 5 天实际剩余股数的市值和股票仓位。
不同账户每次根据实际成交重算持仓和现金，后续订单可不同。所有结果属于事后验证。
attribution.csv 列出各自全期、最大回撤与最差 5% 日的损益来源。
differences.csv 在同一批日期上将 alternative 减去 window 账户，exposure 为两边
股票比例差的影响，composition 为每单位股票持仓回报差的影响。仅一边持股时全部
归到仓位。execution 是逐段执行相对当日收盘计价的差异。其他项见 portfolio_attribution。
全期与回撤用对数收益，最差日为算术平均。回撤和最差日均选 window 账户的日期，
因此两个方向下的回撤差不一定互为相反数。归因不会用于事前决策。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import bar_execution
import bar_inputs
import elastic
import execution_study
import exit_budget
import portfolio_attribution as attribution
import resilience_study
import window_study as study


SCENARIOS = tuple((window, level) for window in ("last", "session") for level in ("five", "one"))
RULES = (*elastic.RULES, "marginal")


class Attribution:
    """账本全部结算后才读期初持仓归因。变更组合和变更风险敞口按对称方式拆分。"""

    def __init__(self):
        self.books = {}

    def __call__(self, tag, d):
        label = tuple(tag[k] for k in study.KEY)
        x = d.attrs.pop("attribution")
        if label in self.books or not x.index.equals(d.index):
            raise ValueError("Overlapping or misaligned attribution")
        before = (d.nav+d.interest).shift(fill_value=1.)
        x = x.assign(weight=d.stock.shift(fill_value=0.)/before)
        np.testing.assert_allclose(x.net, (d.nav+d.interest)/before-1, rtol=0., atol=1.e-10)
        self.books[label] = x

    @staticmethod
    def ledger(x):
        # 股票包括当月池外旧股。开盘列在这里代表分段成交相对收盘的金额差。
        holding = x[["market", "size", "within", "outside"]].sum(axis=1)
        return x[["gold", "bond", "income", "cost", "repo", "net", "weight"]].assign(
            holding=holding, opening=x.execution)

    def summarize(self, accounts):
        rows, pairs = [], []
        expected = set(accounts[study.KEY].itertuples(index=False, name=None))
        if set(self.books) != expected or len(accounts) != len(expected):
            raise ValueError("Incomplete order attribution")
        for key, x in self.books.items():
            tag = dict(zip(study.KEY, key, strict=True))
            rows.append(attribution.summary(x).assign(**tag))
            alt = {**tag, "window": "session" if tag["window"] == "last" else "last"}
            y = self.books[tuple(alt[k] for k in study.KEY)]
            effect = exit_budget.effects(self.ledger(x), self.ledger(y))
            pairs.append(effect.rename(columns={"opening": "execution"}).assign(**tag, alternative=alt["window"]))
        parts = pd.concat(rows, ignore_index=True)
        differences = pd.concat(pairs, ignore_index=True)
        for x in (parts, differences):
            if len(x) != 3*len(accounts) or x.duplicated(study.KEY+["measure"]).any() or x.isna().any().any():
                raise ArithmeticError("Invalid effects")
        return {"attribution": parts, "differences": differences}


def venue(table, name, level):
    if (name, level) not in SCENARIOS:
        raise ValueError("Unknown execution window")
    return bar_execution.Session(table, execution_study.LEVELS[level], last=name == "last")


def compare(book, plan, job, table, *, capture=None):
    return study.compare(book, plan, job, table, scenarios=SCENARIOS, rules=RULES, builder=venue, capture=capture)


def finish(parts, output):
    return study.finish(parts, output, scenarios=SCENARIOS, rules=RULES)


def run(data, cache, output, fetch=False, pack=False):
    if cache is None and (fetch or pack):
        raise ValueError("Supply source directory with --fetch or --pack")
    tape = bar_inputs.read(data) if cache is None else bar_inputs.load(data, cache, fetch, pack)
    capture = Attribution()
    parts = [compare(book, plan, job, tape, capture=capture) for book, plan, job in study.histories(data)]
    result = finish(parts, output)
    extra = capture.summarize(result["accounts"])
    resilience_study.save(extra, output)
    result.update(extra)
    if pack:
        bar_inputs.pack(tape, data/bar_inputs.FILE)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_bars")
    opts = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(opts.data, opts.cache, opts.output, opts.fetch, opts.pack)
