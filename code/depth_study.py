"""把建仓时的退出预算与建仓后的实际可卖量放在同一套分时账户中。python run.py --depth。

guarded 保留两日委托。elastic 采用原日线退出预算和随资产净值变化的候补名额。
reserve 只将弹性候补上限放至 300。depth 再用已结束的一年连续交易史限制五日库存。
另将原策略和 depth 的委托延至第五天，采用只允许用补卖净款补买的 proceeds 规则。
下单和计价同 minute_study。参与率为前后两段成交量的 1% 或 5%，另保留原日交易额
和价格范围。候补及卖不动的库存可能使实际股票只数超过初始名单。

exits.csv 从各日实际收盘持仓出发，并行假设此后五日只卖不买，未售金额按起点
估值占起点可投资净值的比例表示。不含 ETF。各期限只计包含完整路径的起点，
样本末端不完整的天数保留空白，不能把它们当成已卖清。
liquidity.csv 的 new 只用后续逐笔档案中此前未用于模拟委托的日期。
一天和五天的起点分别要求第一天未用或连续五天全未用。五日起点相互重叠。
新观测只检验成交量，不是收益样本外。不同账户、成本和涨跌也不独立。
风险假设见 exit_depth。历史可卖量不保证未来能卖出，模拟仍然忽略队列和自身冲击。

时间顺序的独立检查可运行 python code/depth_study.py --check-timing。
删除分界日以后的全部卖出容量，重算 2026 年持仓和各笔委托。再单独撤掉最后一轮末日
盘前报价，检查之前的持仓、净值及最后一次委托的股票只数和申请金额。测试仅用于原有离线数据。
原档重建先运行 minute_study.py CACHE --pack，再运行 python code/depth_study.py CACHE --pack。
显式加 --fetch 下载缺少的原档。逐笔版本和原始分时来源同 depth_inputs。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from breadth_study import save
import depth_inputs
import elastic
import exit_depth
import minute_inputs
import order_window as orders
import research
import window_study as study


FILES = ("depth_bars.npz", "depth_prices.npz")
RULES = ("guarded", "elastic", "reserve", "depth", "proceeds", "depth_proceeds")
PAIRS = (("guarded", "elastic"), ("elastic", "reserve"), ("reserve", "depth"),
         ("guarded", "depth"), ("proceeds", "depth_proceeds"), ("guarded", "depth_proceeds"))
KEY = study.KEY


def inventory(book, job, desk, rule):
    if rule not in RULES:
        raise ValueError("Unknown exit constraint")
    if rule in ("guarded", "proceeds"):
        return None
    pool, table, group, _, inputs = book
    _, _, _, capital, fee, severe = job
    b, _, _, fs, _ = pool[0]
    args = (fs, table, capital, fee, inputs, b.codes, b.dates, severe, group)
    if rule == "elastic":
        return elastic.Equity(*args)
    return exit_depth.Policy(*args, desk=desk, limit=rule != "reserve")


def simulate(book, plan, job, market, capacity, method, level, rule, *, explain=False, enabled=True, funds=None):
    """只下单和记账。保存每个交易日开盘前的持股，事后清仓不会改变账户。"""
    if method not in orders.QUOTES:
        raise ValueError("Unknown execution price")
    b = book[0][0][0]
    desk = exit_depth.Desk(capacity, b, book[-1], level, job[-1])
    policy = inventory(book, job, desk, rule)
    openings = []
    pricing = market if method == "average" else None
    arm = "proceeds" if rule.endswith("proceeds") else "guarded"
    result = orders.trial(book, plan, job, market.tape, level, arm, pricing, inventory=policy,
                          on_openings=lambda _, units: openings.append(units), explain=explain, enabled=enabled,
                          funds=funds)
    d, stats, events, pending = result
    if len(openings) != 1 or stats["rule"] != arm:
        raise ArithmeticError("Unrecorded exposure")
    diagnostics = pd.DataFrame(policy.diagnostics) if policy is not None else pd.DataFrame()
    stats.update(rule=rule, additions=int(diagnostics.extra_names.sum()) if len(diagnostics) else 0,
                 depth_checks=int(diagnostics.get("depth_queries", pd.Series(dtype=float)).sum()),
                 depth_lower=int(diagnostics.get("depth_lower", pd.Series(dtype=float)).sum()))
    result = d, stats, events.assign(rule=rule), pending.assign(rule=rule)
    return (job, method, result), openings[0], desk


def compare(book, plan, job, market, capacity, method, level, rule):
    result, positions, desk = simulate(book, plan, job, market, capacity, method, level, rule)
    d, stats, _, _ = result[2]
    tag = {k: (method if k == "window" else stats[k]) for k in KEY}
    exits = desk.exits(d, positions, book[0][0][0], job[3])
    return result, exits.assign(**tag)


def trials(market, table, data, *, histories=study.histories):
    for book, plan, job in histories(data):
        for method, level in orders.SCENARIOS:
            for rule in RULES:
                yield compare(book, plan, job, market, table, method, level, rule)
            print(job[0], *job[3:], method, level, flush=True)


def liquidity(exits):
    rows = []
    if (exits.duplicated(KEY+["date"]).any() or exits[KEY+["date", "day1", "new_first", "equity"]].isna().any().any()
            or not exits.new_days.between(-1, 5).all() or not exits.new_days.eq(-1).equals(exits.day5.isna()) or not exits.equity.between(-1.e-9, 1.+1.e-9).all()
            or (exits.day5 < -1.e-10).any()):
        raise ValueError("Incomplete liquidation report")
    for key, path in exits.groupby(KEY):
        tag = dict(zip(KEY, key, strict=True))
        for age in (1, 5):
            measure = path["day"+str(age)].dropna()
            sections = [("all", measure)]
            if tag["sample"] == "extension":
                mask = path.new_first if age == 1 else path.new_days.eq(5)
                sections.append(("new", measure[mask.loc[measure.index]]))
            for label, x in sections:
                if not len(x) or (label == "new" and len(x) != {1: 34, 5: 20}[age]):
                    raise ArithmeticError("Unexpected number of exit checks")
                amount = path.loc[x.index, "equity"].sum()
                rows.append(dict(**tag, sessions=age, span=label, starts=len(x),
                                 mean=x.mean(), p95=x.quantile(.95), peak=x.max(),
                                 stock_share=x.sum()/max(1.e-12, amount)))
    return pd.DataFrame(rows)


def differences(accounts, volume):
    key = [k for k in KEY if k != "rule"]
    selected = volume[volume.sessions.eq(5) & volume.span.eq("all")]
    scores = accounts.merge(selected[KEY+["mean", "p95", "peak", "stock_share"]], on=KEY,
                            validate="1:1", how="left").set_index(key)
    if scores.isna().any().any():
        raise ValueError("Missing paired depth measurements")
    measures = ["total_return", "annualized_return", "max_drawdown", "worst_5pct_loss", "sharpe_rf0", "equity_weight",
                "small_fraction", "pending5", "buy5", "mean", "p95", "peak", "stock_share"]
    rows = []
    for prior, rule in PAIRS:
        before, after = [scores.loc[scores.rule.eq(k), measures] for k in (prior, rule)]
        if not before.index.equals(after.index) or not before.index.is_unique:
            raise ValueError("Unpaired liquidity accounts")
        change = after-before
        benefit = ((change.total_return > 0.) & (change.sharpe_rf0 > 0.) & (change.max_drawdown >= 0.)
                   & (change.worst_5pct_loss <= 0.))
        easier = ((change["mean"] < 0.) & (change.p95 <= 0.) & (change.peak <= 0.) & (change.stock_share <= 0.))
        rows.append(change.assign(reference=prior, alternative=rule, financial=benefit, liquidity=easier,
                                  joint=benefit & easier).reset_index())
    return pd.concat(rows, ignore_index=True)


def finish(records, output, *, accounts=None):
    items = {key: [] for key in ("accounts", "orders", "daily", "pending", "latest", "exits")}
    for result, checks in records:
        orders.record(items, *result)
        items["exits"].append(checks)
    if accounts is not None and not any(job[0] == "extension" for job in accounts):
        if items.pop("latest"):
            raise ValueError("Unexpected extension accounts")
    merged = {k: pd.DataFrame(v) if k in ("accounts", "latest") else pd.concat(v, ignore_index=True)
              for k, v in items.items()}
    exits = merged.pop("exits")
    tables = study.finish([merged], output, scenarios=orders.SCENARIOS, rules=RULES, accounts=accounts)
    daily = tables["daily"]
    count = daily.groupby(KEY).size().sort_index()-1
    if not count.equals(exits.groupby(KEY).size().sort_index()):
        raise ValueError("Missing inventory checks")
    remaining = exits.groupby(KEY, sort=False).cumcount(ascending=False)+1
    previous = exits.equity
    for age in range(1, 6):
        amount = exits["day"+str(age)]
        observed = remaining.ge(age)
        if (not amount.notna().equals(observed) or not np.isfinite(amount[observed]).all()
                or (amount < -1.e-10).any() or (amount > previous+1.e-10).any()):
            raise ArithmeticError("Incomplete liquidation history")
        previous = amount
    audit = liquidity(exits)
    addition = dict(liquidity=audit, differences=differences(tables["accounts"], audit))
    save(addition, output)
    research.save_csv(exits, output/"exits.csv")
    return {**tables, "exits": exits, **addition}


def truncate_capacity(table, cutoff):
    """移除分界日之后的所有可卖量。若之前的计算试图引用这些日期，将直接报错。"""
    from dataclasses import replace
    count = int(table.days.searchsorted(cutoff, side="right"))
    if not 0 < count < len(table.days):
        raise ValueError("Expected two nonempty periods")
    end = count*len(table.names)
    stop = end if table.index is None else int(table.index.searchsorted(end))
    index = None if table.index is None else table.index[:stop]
    return replace(table, days=table.days[:count], index=index, previous=table.previous[:stop],
                   lots=table.lots[:stop], used=None)


def missing_reference(market, date):
    """仅把指定一天的盘前报价撤下。原有成交量和订单金额不变。"""
    from dataclasses import replace
    from bar_average import Pricing
    tape = market.tape
    row = tape.dates.get_indexer([date])[0]
    if row < 0:
        raise ValueError("Test date has no quotations")
    start, stop = row*len(tape.codes), (row+1)*len(tape.codes)
    if tape.index is not None:
        start, stop = tape.index.searchsorted([start, stop])
    previous = tape.previous.copy()
    previous[start:stop] = 0
    return Pricing(replace(tape, previous=previous, used=None), market.values)


def check_timing(market, capacity, histories, output):
    from standing_ticks import DATES
    trimmed = truncate_capacity(capacity, study.snap.END)
    rows = []
    for book, plan, job in histories:
        if job[0] != "extension":
            raise ValueError("Expected extension accounts")
        for method, level in orders.SCENARIOS:
            for rule in RULES:
                args = method, level, rule
                result, holdings, _ = simulate(book, plan, job, market, capacity, *args)
                (d, stats, events, pending) = result[2]
                other, shares, _ = simulate(book, plan, job, market, trimmed, *args)
                d2, stats2, events2, pending2 = other[2]
                np.testing.assert_array_equal(holdings, shares)
                for x, y in zip((d, events, pending), (d2, events2, pending2), strict=True):
                    pd.testing.assert_frame_equal(x, y, check_exact=True)
                if stats != stats2:
                    raise ArithmeticError("Orders changed after removing future sale capacity")
                # 最后一轮最后一个允许的交易日，不在更早的记录中删减或挑选成交。
                date = DATES[-1] if rule.endswith("proceeds") else DATES[-4]
                no_quote = missing_reference(market, date)
                altered, shares, _ = simulate(book, plan, job, no_quote, trimmed, *args)
                d3, _, events3, _ = altered[2]
                before = d.index < date
                np.testing.assert_array_equal(holdings[d.index <= date], shares[d.index <= date])
                pd.testing.assert_frame_equal(d[before], d3[before], check_exact=True)
                pd.testing.assert_frame_equal(events[events.date < date], events3[events3.date < date], check_exact=True)
                pd.testing.assert_frame_equal(events[["date", "stage", "requested", "requested_buy", "requested_sell"]],
                                              events3[["date", "stage", "requested", "requested_buy", "requested_sell"]],
                                              check_exact=True)
                if (events.date > date).any() or events3.loc[events3.date == date, "filled_bars"].sum():
                    raise ArithmeticError("Fills without reference price or unexpected later order")
                tag = {k: (method if k == "window" else stats[k]) for k in KEY}
                rows.append(dict(**tag, days=len(d), orders=len(events), altered=date,
                                 prior_days=int(before.sum()), prior_orders=int((events.date < date).sum()),
                                 withheld=int(events.loc[events.date == date, "filled_bars"].sum()),
                                 changed=int((d.nav != d3.nav).sum())))
    report = pd.DataFrame(rows)
    if (len(report) != len(list(study.jobs("extension")))*len(RULES)*len(orders.SCENARIOS) or report.duplicated(KEY).any() or not report.withheld.sum()
            or not report.changed.sum()):
        raise ArithmeticError("Missing or ineffective timing comparisons")
    save(dict(timing=report), output)
    return report


def run(data, cache, output, *, fetch=False, pack=False, timing=False):
    if timing and cache is not None:
        raise ValueError("Timing check uses the offline packs only")
    if cache is None:
        if fetch or pack:
            raise ValueError("Supply an archive for rebuilding")
        market = minute_inputs.read(data, known=minute_inputs.read(data), files=FILES)
        table = depth_inputs.read(data)
    else:
        market = minute_inputs.load(data, cache, fetch, pack)
        table = depth_inputs.build(market, cache, data, fetch=fetch, record=pack)
    if timing:
        return check_timing(market, table, study.forward(data), output)
    results = finish(trials(market, table, data), output)
    if pack:
        minute_inputs.pack(market, data, known=minute_inputs.read(data), files=FILES)
        depth_inputs.pack(table, data)
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_depth")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--check-timing", action="store_true")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, fetch=args.fetch, pack=args.pack, timing=args.check_timing)
