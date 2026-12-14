"""把相同的六个建仓与执行方案放到 2022 年以前。运行 python run.py --past。

2016 年 2 月到 2019 年是开发期，原净收益模型每年仅用年初以前已经结算的记录。
2020 至 2021 年固定使用此前的系数。每个区间从现金重开账户，按原日历和错日历，
两档股数占比、两种结算价、固定费率和大额冲击情景复算。错日历不加逆回购。
2016 年开始的账户没有整段回购数据，沿用原研究的无回购设定。
退出量允许使用开户日前已经结束的行情，最早从 2015 年起。仓位和退出约束见
depth_study。六条规则、估计期和参与率均不因这些分时数据上的表现而变化。

过去年份已用于日线研究。新的是具体的分时成交与退出检验。这些年份并非独立样本外收益。
时间分段不能打消重复选策略的偏差。原始报价版本和筛选见 past_inputs。重建精简输入
python code/past_study.py CACHE --pack，缺原档时加 --fetch。用约 28 GB 单股分钟原档
加市场日线原档。coverage 只在重建时产生，缺失记录不按成交换算。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from breadth_study import save
import depth_inputs
import depth_study
import funds
import past_inputs
import risk_watch


PERIODS = (("development", "2016-02-01", "2019-12-31"), ("bridge", "2020-01-01", "2021-12-31"))


def jobs(shifted, period):
    name, start, end = period
    label = "jitter_"+name if shifted else name
    for capital, fee, severe in risk_watch.study.base.cases(label):
        yield label, start, end, capital, fee, severe


def accounts():
    return [job for shifted in (False, True) for period in PERIODS for job in jobs(shifted, period)]


def histories(data):
    required = set()
    for source, series, plans, example, _ in risk_watch.books(data):
        if example[0] not in ("review", "jitter_frozen"):
            continue
        shifted = example[0] == "jitter_frozen"
        panel, table, group, inputs, profiles = source
        pool = funds.append(panel, series)
        for period in PERIODS:
            state = risk_watch.study.consensus(panel, profiles, period[1])
            book = pool, table, group, state, inputs
            plan = plans[1] if plans is not None and period[1] >= "2018" else None
            for job in jobs(shifted, period):
                yield book, plan, job
        required.update(past_inputs.candidates(book))
    names, _ = past_inputs.sources(data)
    if required != set(names):
        raise ValueError("Candidate set no longer covered by historical subscription")


def run(data, cache, output, *, fetch=False, pack=False):
    if cache is None:
        if fetch or pack:
            raise ValueError("Need historical raw quotes")
        market = past_inputs.read(data)
        capacity = depth_inputs.read(data, past_inputs.CAPACITY)
    else:
        market, capacity, raw = past_inputs.build(data, cache, fetch, pack)
        save(dict(coverage=raw), output)
    records = depth_study.trials(market, capacity, data, histories=histories)
    tables = depth_study.finish(records, output, accounts=accounts())
    if pack:
        past_inputs.pack(market, data)
        depth_inputs.pack(capacity, data, past_inputs.CAPACITY)
    return tables


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_past")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, fetch=args.fetch, pack=args.pack)
