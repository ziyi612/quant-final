"""成交保护在韩国股票上的历史检验。主回测不需要韩国数据。

安装 pyarrow 后运行 python code/guard_transfer.py CACHE OUTPUT --fetch
若本地已有相应 parquet，去掉 --fetch。原始行情不随本项目发布。取数版本与字段、
交易费、缺报与异常上涨处理见 rotation_transfer.py。固定价格信号和逆波动权重，
用韩国市场各自的历史风险上限。保护前后只改变下单方法，不能验证 A 股财报、
选股预测、股债金配置或中国市场的收益水平。结果不用于选参数。

2006—2007 年预热，2008—2014 年检验。韩国资本市场研究院对 15% 日价格幅度
的历史区间说明见 https://www.kcmi.re.kr/common/downloadm.asp?fgu=002001&fid=19357&fty=004003
本复验沿用 0.2 个百分点的保守余量，不还原集合竞价与历史个股例外。
每个市场以 100 亿韩元起步，预设 98% 股票仓位。以当时的成交限额和原目标推算
旧仓下限和满额成交后的持仓，两者历史风险逐项取大作为上限。比较每次第二笔
撮合后实际组合超过该上限 1 基点以上的次数。两条路径各有自己的持仓与下单上限。
没有用后续收益对上限、信号或资金做调整。年化和夏普沿用 252 个交易日口径。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import guarded
import joint
import rotation_transfer as kr
import unified_study as us

ARCHIVE = {
    2006: ("f0b98d9b5d058213a357e87665d6558d3da835b47e05758f16b2325a38034c24", 449353, 247),
    2007: ("c6f7e19ebbf7dfdaca1c4542c540d9924e36ae9d99ac77bbe03fd58a1e0b56e5", 465261, 246),
    2008: ("b56e7c327bb1a0ea7433d622fab91b22882d0691af780f05b2e3ddf4ee77de84", 486610, 248),
    2009: ("a51254e74576110d306f33e94188d30f210b1205b1788bc97227751a6d9779c3", 495858, 253),
    2010: ("ff6add46f32dbd1bbf8223ba4551a784ab4e9f46b85229b41e661c07b4c10323", 489223, 251),
    2011: ("f0b06750856c0f31583833128517f0457e47cdd1256ad69f6231343881ea0269", 487308, 248),
    2012: ("e9a6e7cfaa8f1adf490ec82fd8aebd9ff5852559b459aa4f744a007bdb09a200", 485169, 248),
    2013: ("6796b4985ed9e3bec36e597a5e06bfc5f2ebd526d7f3d3b87c53f618b649de9b", 478104, 247),
    2014: ("4e8ec59dd7bbc6a58ba4d3e90f271e6eb5fd87b603a4360247c016497eefe351", 484398, 245),
}


class Rebalance:
    """沿用 guarded 的连续两日价格、零卖出和余单检验，不使用其他市场的模型参数。"""

    def __init__(self, fee_bps, protect):
        self.fee = fee_bps/10000
        self.protect = protect
        self.records = []
        self.pending = None

    def target(self, i, changes, amounts, cash, target, limits, upper):
        if self.pending is not None or changes.shape != (252, len(target)) or not np.isfinite(changes).all():
            raise ValueError("Invalid risk window")
        nav = amounts.sum()+cash
        idx = np.flatnonzero((amounts > 0) | (target > 0))
        x = changes[:, idx]
        h = amounts[idx]/nav
        capacity = limits[idx]/upper[idx]/nav
        locked = np.maximum(h-capacity, 0.)
        full = np.clip(target[idx], locked, h+capacity)
        bound = np.maximum(joint.risk(x@locked), joint.risk(x@full))
        self.pending = i, x, idx, bound
        if not self.protect:
            return target
        cost = self.fee*np.minimum(np.maximum(h-locked, full-h)*upper[idx]**2, limits[idx]/nav).sum()
        growth, stress = guarded.two_days(x, h, locked, full, cost)
        scale, _ = guarded.fraction(x, locked, full, growth, stress, bound)
        result = target.copy()
        result[idx] = np.minimum(target[idx], locked+scale*(full-locked))
        if (result > target+1e-12).any() or (result < 0.).any():
            raise ArithmeticError("Unauthorised increase in holdings")
        return result

    def resize(self, order, amounts, cash, *, second):
        if not self.protect:
            return order
        _, x, idx, bound = self.pending
        nav = amounts.sum()+cash
        held = amounts[idx]/nav
        desired = held+order.units[idx]/nav
        cost = self.fee*(order.units@order.ceiling)/nav
        growth = 1.+x if second else np.ones((1, len(idx)))
        wealth = 1.+x@held-cost if second else np.array([1.-cost])
        scale, _ = guarded.fraction(x, held, desired, growth, wealth, bound)
        return guarded.reduce_order(order, scale)

    def measure(self, day, amounts, cash):
        i, x, idx, bound = self.pending
        if day != i+2 or abs(amounts[idx].sum()-amounts.sum()) > 1.e-10:
            raise ArithmeticError("Misaligned positions")
        after = amounts[idx]/(amounts.sum()+cash)
        actual = joint.risk(x@after)
        gap = float((actual-bound).max())
        self.records.append(dict(signal=i, completion=day, post_trade_excess=gap, drift_above_one_bp=gap > .0001))
        self.pending = None


def study(folder, output, fetch=False):
    market = kr.load(folder, fetch, archive=ARCHIVE)
    results, audit, ledger = [], [], []
    for board_id, board in enumerate(kr.VENUES, start=1):
        samples = kr.observations(market, board_id, start="2008-01-01", months=84)
        for fee, condition in ((BPS, "loss"), (BPS, "carry"), (BPS, "upside")):
            for protect in (False, True):
                control = Rebalance(fee, protect)
                d = kr.account(market, samples, "rotation", fee, condition, band=.15, controller=control)
                rows = pd.DataFrame(control.records)
                if (len(rows) != len(samples) or not rows.signal.is_unique or control.pending is not None
                        or d.max_participation.max() > .05+1e-10 or d.index[-1].year != 2014
                        or d.index[0].year != 2008):
                    raise ArithmeticError("Incomplete comparison")
                for col in ("signal", "completion"):
                    rows[col] = market.days[rows[col]]
                tag = dict(board=board, cost_bps=fee, assumption=condition, guarded=protect)
                summary = us.metrics(d, kr.CAPITAL)
                summary["cost_krw"] = summary.pop("stock_cost_rmb")
                del summary["repo_profit_rmb"], summary["stock_only_annualized"]
                results.append(dict(**tag, **summary, orders=len(rows), breaches=int(rows.drift_above_one_bp.sum()),
                                    maximum_excess=rows.post_trade_excess.max(), write_off_days=int(d.write_off.gt(0).sum())))
                audit.append(rows.assign(**tag))
                ledger.append(d.reset_index().assign(**tag))
        print("Historical KRX", board, len(samples), flush=True)
    kr.save(dict(accounts=pd.DataFrame(results), scheduled=pd.concat(audit, ignore_index=True),
                 daily=pd.concat(ledger, ignore_index=True)), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    study(args.folder, args.output, args.fetch)
