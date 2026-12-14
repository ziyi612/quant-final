"""同一笔本金从 2020 年连续持有到 2025 年末。运行 python run.py --carry。

分时成交规则沿用 minute_study，市场日期切换见 carry_inputs。跨越数据源时保留
同一账户的股数、资金、基金、待收红利和风险历史，股票不会为重置规模而卖出。
guarded 与 depth 分别为原持仓和五日历史可退出量上限。两者都只在两日内撮合。
股票用区间股数及价格，基金的总份数按前日和当日成交量的较小者限制，并按全日
均价或不利价格核算，另见 fund_trades。close_funds、depth_close_funds 只把基金
恢复为原有按收盘价撮合。fund_orders 的这两个对照仅能从持仓确认已成交的份额，
requested 列与成交列相同，peak 只表示占全日股数之比。其他方案另列真实申请量。
proceeds 与 depth_proceeds 允许延续到五日，见 order_window。只在原日历两日
调仓时，另列 funded 与 depth_funded，增加 cash_dates 的空档回购。利息不复投。
资金压力情形另报。no_gold 删除黄金并重算全部持仓，错日历不做逆回购。

python code/carry_study.py --primary 只跑原日历、1 亿元、每笔 5 基点、分段均价和 1% 成交量。
完整试验包括大额冲击情景、错日、去黄金、两种计价和两档参与率。
changes 按相同月份同步重抽连续半年区块两万次，对全部对照的年化对数收益差与
五日后未售比例之差给出联合近似 95% 区间。全程历史只约含十二个半年，误差区间
没有覆盖此前试验及数据修订。primary 只校正本例中的比较。exits 仅列全五日起点。
账户之间不是独立市场。归因分解按 portfolio_attribution。日历与行情来源的
边界不是未来可用的择时特征。使用过的历史、实际竞价排队、模拟卖出时对后续
成交量的影响、不同资金规模的冲击函数都是限制。此处没有拟合新的收益参数。

从原档打包先运行 past_study、minute_study、depth_study、risk_path 及 risk_orders，
再运行 python code/carry_study.py --early EARLY --recent RECENT --pack。
只在指定 --fetch 时获取缺失文件。离线运行不需要原始缓存。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trading_cost import BPS, check_costs

import numpy as np
import pandas as pd

from breadth_study import save
import rotation_study as ledger
import carry_inputs as source
import cash_protection as funding
import depth_study as depth
import exit_depth
import fund_trades
from family_review import simultaneous
import past_inputs
import past_study
import portfolio_attribution as pnl
import response_inputs


START = "2020-01-01"
END = "2025-12-31"
KEY = depth.KEY
BASE = KEY[:-1]
PRIMARY = ("frozen", 100_000_000, BPS, False, "average", "one")
RULES = ("guarded", "depth", "proceeds", "depth_proceeds")
CLOSE = {"close_funds": "guarded", "depth_close_funds": "depth"}
ADDITIONS = {"guarded": "funded", "depth": "depth_funded"}
PAIRS = (("close_funds", "guarded"), ("depth_close_funds", "depth"),
         ("close_funds", "depth_funded"), ("guarded", "depth"), ("guarded", "proceeds"), ("depth", "depth_proceeds"),
         ("proceeds", "depth_proceeds"), ("guarded", "depth_proceeds"), ("guarded", "funded"),
         ("depth", "depth_funded"), ("funded", "depth_funded"), ("guarded", "depth_funded"))


def jobs(early):
    label = early[0]
    if label not in ("bridge", "jitter_bridge"):
        raise ValueError("Need the original account at the beginning of 2020")
    yield label.replace("bridge", "frozen"), START, END, *early[3:]
    if label == "bridge" and early[3:] == PRIMARY[1:4]:
        yield "no_gold", START, END, *early[3:]


def scenarios(job, primary=False):
    for window, level in depth.orders.SCENARIOS:
        if primary and (job[0], *job[3:], window, level) != PRIMARY:
            continue
        for rule in (*CLOSE, *(RULES[:2] if job[0] == "no_gold" else RULES)):
            yield window, level, rule


def supplement(sample, rule):
    return sample != "jitter_frozen" and rule in ADDITIONS


def labels(job, window, level, rule):
    return dict(zip(KEY, (job[0], *job[3:], window, level, rule), strict=True))


def histories(data, primary):
    preload = set()
    calendars = set()
    for book, plan, original in past_study.histories(data):
        if not original[0].endswith("bridge"):
            continue
        if original[0] not in calendars:
            preload.update(past_inputs.candidates(book, lookback=exit_depth.LOOKBACK))
            calendars.add(original[0])
        for job in jobs(original):
            if not primary or (job[0], *job[3:]) == PRIMARY[:4]:
                yield book, plan, job
                if primary:
                    return
    needed = preload-set(past_inputs.sources(data)[0])
    if needed != set(source.sources(data)[0]):
        raise ValueError("Rebuild earlier capacity subscription for cross-period candidates")


def funded(path, orders, plan, capital, expected):
    """仅对原日历两日委托利用盘前可确定的空档。保持其他交易与本金相同。"""
    if (plan is None or len(orders) % 2 or not orders.stage.iloc[::2].eq("first").all()
            or not orders.stage.iloc[1::2].eq("next_close").all()):
        raise ValueError("Not a regular pair of orders")
    blocked = funding.schedule(path, pd.DatetimeIndex(orders.date), expected, capital)
    records, active, paid = [], None, None
    for stress, old, flow, requests in funding.controls(path, capital, plan, blocked, True):
        net = flow.surplus/capital
        original = old.nav+old.interest
        revised = original+net
        change = funding.cover.describe(revised, 0)
        compare = funding.cover.describe(original, 0)
        records.append(dict(stress=stress, orders=len(requests), trades=int(requests.principal.gt(0.).sum()),
                            gain_rmb=flow.surplus.iloc[-1], worst_free=flow.free.min(),
                            worst_closing=flow.closing.min(), **change,
                            **{"base_"+k: v for k, v in compare.items()}))
        if stress == "open":
            np.testing.assert_allclose(old.interest, path.interest, rtol=0., atol=5.e-10)
            active = path.assign(interest=path.interest+net)
            paid = requests
    if active is None or len(records) != len(funding.cash_dates.SCENARIOS):
        raise ArithmeticError("Incomplete funding controls")
    return active, pd.DataFrame(records), paid


def contributions(legs, before, after):
    """按每日真实账户分母调整额外回购，其他项目的人民币损益保持不变。"""
    origin = before.nav+before.interest
    target = after.nav+after.interest
    if (not legs.index.equals(origin.index) or not legs.index.equals(target.index)
            or not np.array_equal(before.nav, after.nav) or (target <= 0.).any()):
        raise ValueError("Underlying account changed")
    values = legs[list(pnl.LEGS)].mul(origin.shift(fill_value=1.), axis=0)
    values["repo"] += (target-origin).diff().fillna(target.iloc[0]-origin.iloc[0])
    base = target.shift(fill_value=1.)
    result = values.div(base, axis=0).assign(net=target/base-1.)
    np.testing.assert_allclose(result[list(pnl.LEGS)].sum(axis=1), result.net, rtol=0., atol=1.e-10)
    return result


def metrics(key, path, extra, attribution, exits):
    check_costs(path, key["severe"])
    wealth = path.nav+path.interest
    stats = ledger.describe(path, key["capital"])
    liquidation = exits.day5.dropna()
    if (len(liquidation) != len(path)-5 or not exits.date.iloc[:len(liquidation)].equals(
            pd.Series(path.index[:-5])) or (liquidation < -1.e-12).any()
            or (liquidation > exits.equity.loc[liquidation.index]+1.e-10).any()):
        raise ArithmeticError("Missing full exit paths")
    draw = wealth/wealth.cummax().clip(lower=1.)-1.
    trough = draw.idxmin()
    peak = wealth.loc[:trough].idxmax() if wealth.loc[:trough].max() > 1. else "initial"
    effects = pnl.summary(attribution)
    np.testing.assert_allclose([np.expm1(effects.total.iloc[0]), np.expm1(effects.total.iloc[1]),
                                -effects.total.iloc[2], draw.min()],
                               [stats["annualized_return"], stats["max_drawdown"], stats["worst_5pct_loss"],
                                stats["max_drawdown"]], rtol=0., atol=1.e-9)
    row = dict(**key, **stats, peak=str(peak)[:10], trough=str(trough.date()),
               small_fraction=path.small.sum()/max(path.stock.sum(), 1.e-12),
               two_fraction=path.small_two.sum()/max(path.stock.sum(), 1.e-12),
               unsold=liquidation.mean(), unsold_p95=liquidation.quantile(.95), unsold_peak=liquidation.max(),
               unsold_share=liquidation.sum()/max(exits.equity.loc[liquidation.index].sum(), 1.e-12),
               **{k: extra[k] for k in ("paired", "pending2", "pending5", "buy2", "buy5", "extra", "breaches",
                                        "depth_checks", "depth_lower", "peak_filled", "fallback_fills")})
    return pd.DataFrame([row]), effects.assign(**key)


def simulate(book, plan, job, market, capacity, quotes, window, level, rule):
    key = labels(job, window, level, rule)
    b = book[0][0][0]
    expected = b.dates[(b.dates >= START) & (b.dates <= END)]
    if (not expected.isin(market.dates).all() or not expected.isin(capacity.days).all()
            or not b.dates.equals(capacity.days[capacity.days <= END])):
        raise ValueError("Discontinuous market history")
    mode = (False, True) if job[0] == "no_gold" else True
    trade = None if rule in CLOSE else fund_trades.Dealer(quotes, b, job[3], level, window, "daily")
    result, inventory, desk = depth.simulate(book, plan, job, market, capacity, window, level, CLOSE.get(rule, rule),
                                             explain=True, enabled=mode, funds=trade)
    path, extra, orders, pending = result[2]
    legs = path.attrs.pop("attribution")
    if (not path.index.equals(expected[expected >= path.index[0]]) or path.index[0].year != 2020
            or (job[0] != "jitter_frozen" and not path.index.equals(expected))
            or (job[0] == "no_gold" and path.gold.abs().max() > 1.e-10)):
        raise ArithmeticError("Unexpected holdings or incomplete carry-over")
    exits = desk.exits(path, inventory, b, job[3])
    accounts, effects = metrics(key, path, extra, legs, exits)
    # 交易、清仓与持股均未因增加回购而改变，逐日只增加一列利息，避免重复保存。
    daily = path.assign(surplus=0.)
    etf = fund_trades.audit(path, orders, quotes, job[3], trade)
    tables = dict(orders=orders.assign(**key), fund_orders=etf.assign(**key), pending=pending.assign(**key),
                  exits=exits[["date", "equity", "day1", "day5"]].dropna().assign(**key))
    if supplement(job[0], rule):
        active, checks, paid = funded(path, orders, plan, job[3], expected)
        daily["surplus"] = active.interest-path.interest
        tag = dict(key, rule=ADDITIONS[rule])
        rows, more = metrics(tag, active, extra, contributions(legs, path, active), exits)
        accounts = pd.concat([accounts, rows], ignore_index=True)
        effects = pd.concat([effects, more], ignore_index=True)
        tables.update(funding=checks.assign(**tag), repo=paid.assign(**tag))
    tables.update(accounts=accounts, attribution=effects,
                  daily=daily.rename_axis("date").reset_index().assign(**key))
    return tables

def curves(daily, exits, accounts):
    wealth, unsold = {}, {}
    data = [frame.set_index(["date", "rule"]).unstack("rule") for frame in (daily, exits)]
    for rule, row in accounts.set_index("rule").iterrows():
        source_rule = {v: k for k, v in ADDITIONS.items()}.get(rule, rule)
        w = data[0]["nav"][source_rule]+data[0]["interest"][source_rule]
        if source_rule != rule:
            w = w+data[0]["surplus"][source_rule]
        x = data[1]["day5"][source_rule]
        if (not w.index.is_monotonic_increasing or not x.index.equals(w.index[:-5])
                or not w.gt(0.).all() or not x.ge(0.).all() or len(w) != row.observations):
            raise ValueError("Missing daily data in paired comparison")
        np.testing.assert_allclose([w.iloc[-1]-1., x.mean()], [row.total_return, row.unsold], rtol=0., atol=1.e-10)
        wealth[rule], unsold[rule] = w, x
    return pd.DataFrame(wealth), pd.DataFrame(unsold)


def comparison(daily, exits, accounts, *, repetitions=20_000):
    """联合比较年化对数增长差和五日后未售金额占净值比例的改善。"""
    results, values, lengths, annual = [], [], [], []
    expected = pd.period_range("2020-01", "2025-12", freq="M")
    days, checks = daily.groupby(BASE), exits.groupby(BASE)
    for tag, part in accounts.groupby(BASE):
        w, x = curves(days.get_group(tag), checks.get_group(tag), part)
        ret = np.log(w/w.shift(fill_value=1.))
        table = part.set_index("rule")
        meta = dict(zip(BASE, tag, strict=True))
        for year, year_log in ret.groupby(ret.index.year):
            for rule in year_log:
                r = np.expm1(year_log[rule].to_numpy())
                v = np.r_[1., np.cumprod(1.+r)]
                annual.append(dict(**meta, rule=rule, year=year, days=len(r), total_return=v[-1]-1.,
                                   drawdown=(v/np.maximum.accumulate(v)-1.).min(), worst_day=r.min()))
        for ref, arm in PAIRS:
            if arm not in w or ref not in w:
                continue
            for series in (ret[arm]-ret[ref], x[ref]-x[arm]):
                g = series.groupby(series.index.to_period("M"))
                if not g.sum().index.equals(expected):
                    raise ArithmeticError("Incomplete account calendar")
                values.append(g.sum().to_numpy())
                lengths.append(g.size().to_numpy())
            changes = {k: table.at[arm, k]-table.at[ref, k] for k in
                       ("annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "mean_turnover",
                        "small_fraction", "two_fraction", "gold_weight", "unsold_peak", "unsold_share")}
            gain = (ret[arm]-ret[ref]).groupby(ret.index.year).sum()
            better = changes["annualized_return"] > 0. and changes["sharpe_rf0"] > 0.
            safer = changes["max_drawdown"] >= 0. and changes["worst_5pct_loss"] <= 0.
            results.append(dict(**meta, reference=ref, alternative=arm, **changes, financial=better and safer,
                                positive_years=int((gain > 0.).sum()), excluding_best=gain.sum()-gain.max()))
    estimate, low, high = simultaneous(np.column_stack(values), np.column_stack(lengths),
                                       repetitions=repetitions, families=1)
    for i, row in enumerate(results):
        for j, (metric, scale) in enumerate((("annual_log", 1.), ("liquidity", 252.))):
            k = 2*i+j
            row.update({metric: estimate[k]/scale, metric+"_lower": low[k]/scale, metric+"_upper": high[k]/scale})
    return pd.DataFrame(results), pd.DataFrame(annual)


def finish(items, output, primary):
    tables = {k: pd.concat(v, ignore_index=True) for k, v in items.items()}
    wanted = set()
    for early in past_study.accounts():
        if early[0].endswith("bridge"):
            for job in jobs(early):
                for window, level, rule in scenarios(job, primary):
                    wanted.add((job[0], *job[3:], window, level, rule))
    more = {(*k[:-1], ADDITIONS[k[-1]]) for k in wanted if supplement(k[0], k[-1])}
    for name, frame in tables.items():
        keys = wanted | more if name in ("accounts", "attribution") else more if name in ("repo", "funding") else wanted
        if set(frame[KEY].itertuples(index=False, name=None)) != keys:
            raise ArithmeticError("Unexpected portfolio coverage in "+name)
        unique = {"accounts": [], "attribution": ["measure"], "pending": ["signal_date"],
                  "fund_orders": ["date", "symbol"],
                  "funding": ["stress"]}.get(name, ["date"])
        if frame.duplicated(KEY+unique).any():
            raise ArithmeticError("Duplicate observation in "+name)
    if (len(tables["funding"]) != len(more)*len(funding.cash_dates.SCENARIOS)
            or len(tables["attribution"]) != 3*len(tables["accounts"])):
        raise ArithmeticError("Incomplete attribution or cash tests")
    diff, years = comparison(tables["daily"], tables["exits"], tables["accounts"])
    tables.update(changes=diff, annual=years)
    save(tables, output)
    return tables


def run(data, output, *, early=None, recent=None, pack=False, fetch=False, primary=False):
    if (early is None) != (recent is None) or (early is None and (fetch or pack)) or (pack and primary):
        raise ValueError("Need both data sources and full replay to rebuild")
    quotes = fund_trades.read(data)
    if early is None:
        market, capacity = source.read(data)
    else:
        prior, quality = source.history(data, early, fetch, pack)
        later = response_inputs.raw(data, recent, fetch, period="recent", record=pack)
        earlier = response_inputs.raw(data, early, fetch, period="early", record=pack)
        market, capacity = source.connect(earlier, prior, later)
        save(dict(prior_coverage=quality), output)
    items = {}
    for book, plan, job in histories(data, primary):
        for spec in scenarios(job, primary):
            tables = simulate(book, plan, job, market, capacity, quotes, *spec)
            for name, frame in tables.items():
                items.setdefault(name, []).append(frame)
            print(job[0], *job[3:], *spec, flush=True)
    results = finish(items, output, primary)
    if pack:
        source.pack(data, earlier, prior, later)
    fields = ["rule", "annualized_return", "sharpe_rf0", "max_drawdown", "worst_5pct_loss", "unsold"]
    report = results["accounts"].set_index(BASE).loc[[PRIMARY], fields]
    print(report.to_string(index=False), flush=True)
    return results


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--early", type=Path)
    parser.add_argument("--recent", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--primary", action="store_true")
    args = parser.parse_args()
    dest = root/("results_carry_primary" if args.primary else "results_carry")
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.output or dest, early=args.early, recent=args.recent,
            primary=args.primary, fetch=args.fetch, pack=args.pack)
