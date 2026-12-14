"""只检验同层换股和相对回撤限额在异地的可迁移部分，A 股主回测不依赖此命令。

运行 python code/matched_transfer.py CACHE OUTPUT --fetch。下载与时间分段见
diversified_transfer.py，需 pyarrow，已有缓存时省略 --fetch。每个市场单独建仓。
两边使用 rotation_transfer 的 100 只规模、原量价基准、持仓缓冲和两次收盘撮合，
以及 guard_transfer 的价格冲击和成交保护。交易幅度按交易日切换。

没有中国口径的利润披露、市场广度择时、基金或逆回购。换手使用成交量除以上市股数。
排名比较沿用原本给已有股票加的 0.125 个评分单位，实际交易费另按情景扣除。
单板可交易的股票不足 100 只时只在现有名单中选择，等权市场冲击取同日同板合格池。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS

import cost_basis
import diversified_transfer as transfer
import guard_transfer as guard
import matched
import rotation
import rotation_transfer as kr
import unified_study as us
from resilience_inputs import indicators


def features(market, samples):
    result = {}
    for s in samples:
        i, ids = s.i, s.ids
        marks = market.marks[i-252:i+1, ids]
        raw = market.data[:, i-251:i+1][:, :, ids]
        attention, _, reaction, location, _ = indicators(marks[-64:], raw[:, -63:], s.small)
        dispersion, winners = cost_basis.estimates(marks[1:], *raw[2:6])
        evidence = rotation.standard(sum(rotation.ranks(x) for x in
                                         (attention, reaction, location, dispersion, winners)))
        volatility = (marks[1:]/marks[:-1]-1.).std(axis=0)
        groups = matched.strata(np.ones(len(ids), bool), np.zeros(len(ids), int), s.small, volatility)
        result[i] = groups, evidence
    return result


class Controller(guard.Rebalance):
    def __init__(self, fee, sections, details, rule):
        super().__init__(fee, protect=True)
        self.rule = rule
        self.ids = {s.i: s.ids for s in sections}
        self.details = details
        self.audit = []

    def substitute(self, s, original, held):
        groups, evidence = self.details[s.i]
        new = original
        if self.rule != "reference":
            # 原基准仅提供无量纲评分，此处的双边留仓加分为 0.125 评分单位。
            new = matched.choose(original, groups, s.scores["rotation"], held, .125/2., evidence)
        self.audit.append(dict(signal=s.i, selected=len(new), replaced=int((~np.isin(new, original)).sum())))
        return new

    def target(self, i, changes, amounts, cash, target, limits, upper):
        if self.audit[-1]["signal"] != i or target.sum() <= 0:
            raise ArithmeticError("Mismatched external portfolio")
        risk = matched.relative_loss(changes@(target/target.sum()), changes[:, self.ids[i]].mean(axis=1))
        scale = risk["relative_scale"] if self.rule == "matched" else 1.
        self.audit[-1].update(**risk, applied=scale)
        return super().target(i, changes, amounts, cash, target*scale, limits, upper)


def study(folder, output, *, fetch=False):
    summaries, daily, audit, comparisons = [], [], [], []
    for archive, start, months in ((transfer.EARLY, "2001-01-01", 60), (guard.ARCHIVE, "2008-01-01", 84),
                                   (kr.ARCHIVE, "2018-01-01", 96)):
        market = kr.load(folder, fetch, archive=archive)
        for board, name in enumerate(kr.VENUES, 1):
            samples = kr.observations(market, board, start=start, months=months)
            details = features(market, samples)
            bands = transfer.bands(market.days, name)
            for fee, assumption in ((BPS, "loss"), (BPS, "carry"), (BPS, "upside")):
                key = dict(board=name, start=start, end=str(market.days[-1].date()), cost_bps=fee,
                           assumption=assumption)
                for rule in ("reference", "selection", "matched"):
                    c = Controller(fee, samples, details, rule)
                    d = kr.account(market, samples, "rotation", fee, assumption, band=bands, controller=c,
                                   substitute=c.substitute)
                    rows = pd.DataFrame(c.records).merge(pd.DataFrame(c.audit), on="signal", validate="1:1")
                    if (len(rows) != months or c.pending is not None or d.max_participation.max() > .05+1e-10
                            or not (rows.completion == rows.signal+2).all() or d.cash.min() < -1.e-10
                            or not rows.applied.between(0., 1.).all() or d.index[-1] != market.days[-1]):
                        raise ArithmeticError("Incomplete foreign stock comparison")
                    for column in ("signal", "completion"):
                        rows[column] = market.days[rows[column]]
                    report = us.metrics(d, kr.CAPITAL)
                    if rule == "reference":
                        baseline, wealth = report, d.nav
                    else:
                        comp = us.contrast(baseline, report, wealth, d.nav)
                        del comp["stock_only_annualized_change"]
                        comparisons.append(dict(**key, rule=rule, **comp))
                    metrics = {k: v for k, v in report.items()
                               if k not in ("stock_cost_rmb", "repo_profit_rmb", "stock_only_annualized")}
                    summaries.append(dict(**key, rule=rule, **metrics, cost_krw=report["stock_cost_rmb"],
                                          write_off_days=int(d.write_off.gt(0).sum()),
                                          mean_substitutions=rows.replaced.mean(), mean_scale=rows.applied.mean()))
                    audit.append(rows.assign(**key, rule=rule))
                    daily.append(d.reset_index().assign(**key, rule=rule))
            print("KRX", name, start, months, flush=True)
        del market
    result = pd.DataFrame(comparisons)
    kr.save(dict(accounts=pd.DataFrame(summaries), daily=pd.concat(daily, ignore_index=True),
                 comparisons=result, scheduled=pd.concat(audit, ignore_index=True)), output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    study(args.folder, args.output, fetch=args.fetch)
