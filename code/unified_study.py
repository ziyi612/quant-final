"""按相同本金比较三个独立账户与一个共用账户。运行 python run.py --unified。

固定规则后复验 2011–2015、2022–2025 和每月第四日。旧研究已见过价格路径。
三份分账各持有总本金的三分之一，从建仓日开始各自结算，不按月拉回等权。
共用账户按初始资金每百万元一个名额，目标 100 至 300 只，每市最多占名额的一半。
在本市场原始多因子评分之上增加三市全体小市值标准秩的四分之一。仓位取三市
ownership 建议最小值。容量、仓位折减、留仓、逆波动率权重和实际成交仍按原程序。
pooled 使用三市原始分数及平均建议，size 使用新分数及平均建议，二者只作拆解。

2018 年及以后的常规回测两边同样计入闲款逆回购，并另给出不计息的净值。
更早的年份及第四日试验统一不计息。第四日每月一次，取消双方月中交易。
每笔成交固定 5 个基点。常规账户一亿元。压力组三亿元，参与率
从 5% 降至 2.5%，补单改为收盘成交并叠加平方根冲击。包含原有日线近似和
允许零股等假设。结果不含产品管理费。重叠的年份和时点均不是独立样本。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS

import fourth
import inventory
import neighbors
import ownership
import paired_months
import repo_cash
import repo_inputs
import research
import unified as u
from breadth_study import save


def load(data, sample):
    def read_one(market):
        if sample == "fourth":
            p, q = fourth.inputs(data, market)
            raw = fourth.profiles(data, market, q)
        else:
            group = "archive" if market == "chinext" and sample == "archive" else market
            p, q = ownership.sources(data, group)
            raw = ownership.read(data, group, q)
            p = p[:1] if sample == "archive" else p[-1:]
        if sample == "archive":
            b, main, mid, fs, px = p[0]
            p = [(b, [s for s in main if 2011 <= b.dates[s.execute_index].year <= 2015],
                  [s for s in mid if 2011 <= s.date.year <= 2015], fs, px)]
        panel = neighbors.enrich(p, q, all_signals=True)[0][0]
        print(sample, market, len(panel[1]), flush=True)
        return panel, q, raw

    with ThreadPoolExecutor(max_workers=2) as pool:
        entries = list(pool.map(read_one, u.MARKETS))
    if sample == "archive":
        dates = entries[-1][0][0].dates
        entries = [(u.align(panel, dates), q, raw) for panel, q, raw in entries]
    return entries


def scenarios(sample):
    if sample == "fourth":
        yield sample, fourth.FIRST, fourth.LAST
    elif sample == "archive":
        yield sample, "2011-01-01", "2015-12-31"
    else:
        yield "review", "2022-01-01", "2025-12-31"
        yield "course", "2018-01-01", "2025-12-31"
        yield "development", "2018-01-01", "2021-12-31"
        yield "early", "2016-02-01", "2017-12-31"
        for year in range(2018, 2024):
            yield "launch", f"{year}-01-01", f"{year+2}-12-31"


def account(panel, state, capital, fee, start, end, severe, cash, group=None, matched=False, *, fixed_count=None):
    by_market = []

    def select(scores, eligible, held, n, buffer):
        chosen = u.quota(scores, eligible, held, n, buffer, group=group)
        by_market.append(np.bincount(group[chosen], minlength=len(u.MARKETS)))
        return chosen

    extra = {}
    if group is not None:
        extra.update(selector=select, holdings=u.count(capital) if fixed_count is None else fixed_count)
        if matched:
            extra.update(holdings=300, weight_cap=research.DEFAULT_CONFIG["inverse_volatility_weight_cap"]/3)
    _, daily, trades = inventory.account([panel], state, "neighbors", fee, start, end, capital=capital,
                                         shifted=not panel[2], severe=severe, **extra)
    d = daily.set_index("date")
    path = d[["nav", "cash", "bought", "sold", "trading_cost"]].copy()
    path["interest"] = 0.
    if cash is not None:
        book, _ = repo_cash.sweep(d, *cash, capital)
        np.testing.assert_array_equal(book.date, path.index)
        path["interest"] = (book.nav-book.base_nav).to_numpy()
    orders = trades[["signal_date", "date", "completion", "proposal", "desired", "realized", "selected",
                     "mid", "max_participation", "turnover"]].copy()
    if group is not None:
        counts = np.asarray(by_market)
        if (not np.array_equal(counts.sum(1), orders.selected) or (counts > extra["holdings"]//2).any()):
            raise ArithmeticError("Misaligned market counts")
        orders[list(u.MARKETS)] = counts
    return path, orders


def combine(sleeves):
    """每份净值按初始出资等权，份额不变，期间不额外调拨资金。"""
    if len(sleeves) != 3 or not all(s.index.equals(sleeves[0].index) for s in sleeves):
        raise ValueError("Unaligned sleeve paths")
    return sum(sleeves)/len(sleeves)


def metrics(path, capital):
    idle = path.nav.to_numpy()
    wealth = idle+path.interest.to_numpy()
    if ((path.cash < -1e-10).any() or not np.isfinite(wealth).all() or (wealth <= 0).any()
            or not path.index.is_unique or not path.index.is_monotonic_increasing):
        raise ValueError("Invalid cash or NAV")

    def compute(x):
        r = x/np.r_[1., x[:-1]]-1
        return research.performance(r, r)

    net = compute(wealth)
    monthly = path.index.to_period("M").nunique()
    turnover = ((path.bought+path.sold)/np.r_[1., idle[:-1]]).sum()/(2*monthly)
    return dict(annualized_return=net["annualized_return"], sharpe_rf0=net["sharpe_rf0"],
                max_drawdown=net["max_drawdown"], worst_5pct_loss=net["daily_cvar95_loss"],
                annualized_volatility=net["annualized_volatility"], sortino_rf0=net["sortino_rf0"],
                total_return=net["total_return"], mean_turnover=turnover, observations=len(path),
                average_exposure=((idle-path.cash)/wealth).mean(), repo_profit_rmb=path.interest.iloc[-1]*capital,
                stock_cost_rmb=path.trading_cost.sum()*capital, stock_only_annualized=compute(idle)["annualized_return"])


def contrast(old, new, x, y):
    diff = {k+"_change": new[k]-old[k] for k in ("annualized_return", "sharpe_rf0", "max_drawdown",
                                                  "worst_5pct_loss", "mean_turnover", "stock_only_annualized")}
    risk = diff["max_drawdown_change"] >= -1e-10 and diff["worst_5pct_loss_change"] <= 1e-10
    gain = diff["annualized_return_change"] > 0 and diff["sharpe_rf0_change"] > 0
    return dict(**diff, **paired_months.compare(x, y), risk_ok=risk, joint=gain and risk)


def evaluate(entries, sample, rates):
    pooled, group = u.merge([e[0] for e in entries])
    sized = u.global_scores(pooled)
    summary, pairs, paths, tickets = [], [], [], []
    for label, start, end in scenarios(sample):
        states = [u.state(entry, start) for entry in entries]
        mean = u.consensus(pooled, states, cautious=False)
        cautious = u.consensus(pooled, states, cautious=True)
        schedule = rates if start >= "2018" else None
        cases = [(BPS, False)]
        if label not in ("fourth", "launch"):
            cases.append((BPS, True))
        for fee, severe in cases:
            capital = 300_000_000 if severe else 100_000_000
            key = dict(sample=label, start=start, end=end, cost_bps=fee, severe=severe,
                       capital=capital, repo=schedule is not None)
            sleeves = []
            for entry, q, name in zip(entries, states, u.MARKETS, strict=True):
                p, t = account(entry[0], q, capital/3, fee, start, end, severe, schedule)
                sleeves.append(p)
                if label != "launch":
                    t[list(u.MARKETS)] = 0
                    t[name] = t.selected
                    tickets.append(t.assign(**key, rule="separate", market=name))
            old = combine(sleeves)
            base = metrics(old, capital)
            summary.append(dict(**key, rule="separate", **base))
            if label != "launch":
                paths.append(old.reset_index().assign(**key, rule="separate"))
            arms = [("unified", sized, cautious)]
            if label in ("review", "course", "development", "fourth", "archive"):
                arms.extend([("pooled", pooled, mean), ("size", sized, mean), ("matched", sized, cautious)])
            for name, panel, q in arms:
                p, t = account(panel, q, capital, fee, start, end, severe, schedule, group, name == "matched")
                stats = metrics(p, capital)
                summary.append(dict(**key, rule=name, **stats))
                pairs.append(dict(**key, rule=name, **contrast(base, stats, old.nav+old.interest, p.nav+p.interest)))
                if label != "launch":
                    paths.append(p.reset_index().assign(**key, rule=name))
                    tickets.append(t.assign(**key, rule=name, market="all"))
        print(label, start, end, "completed", flush=True)
    result = dict(accounts=pd.DataFrame(summary), comparisons=pd.DataFrame(pairs),
                  daily=pd.concat(paths, ignore_index=True), orders=pd.concat(tickets, ignore_index=True))
    if sample == "regular":
        result["scale_check"] = scale_check(entries, sized, group, result["daily"])
    return result


def scale_check(entries, panel, group, daily):
    """事后归因。固定名额和费率，分开比较资金增大与连续持仓，不反馈到交易规则。

    首日净值均从 1 开始。续持只切出实际账本后段，不卖出重买。重开按旧账本
    2021 年末的股票账户净值投入现金。三者都不含逆回购本息，不向重开账户补贴费用。
    """
    start, end = "2022-01-01", "2025-12-31"
    q = u.consensus(panel, [u.state(e, start) for e in entries], cautious=True)
    rows = []
    for (fee, severe), part in daily[daily.rule == "unified"].groupby(["cost_bps", "severe"]):
        def path(label):
            return part[part["sample"] == label].set_index("date").nav

        course = path("course")
        before = course[course.index < start]
        if not before.equals(path("development")):
            raise ValueError("Later history changed prior decisions")
        original = 300_000_000 if severe else 100_000_000
        seats = u.count(original)
        grown = original*before.iloc[-1]
        fresh = path("review")
        carried = course.loc[start:]/before.iloc[-1]
        reset, _ = account(panel, q, grown, fee, start, end, severe, None, group, fixed_count=seats)
        if not fresh.index.equals(carried.index) or not reset.index.equals(fresh.index):
            raise ValueError("Misaligned capital scenarios")
        for name, capital, nav in (("fresh", original, fresh), ("resized", grown, reset.nav),
                                   ("carried", grown, carried)):
            x = nav.to_numpy()
            r = x/np.r_[1., x[:-1]]-1
            m = research.performance(r, r)
            rows.append(dict(cost_bps=fee, severe=severe, holdings=seats, capital=capital, scenario=name,
                             start=nav.index[0], end=nav.index[-1], annualized_return=m["annualized_return"],
                             sharpe_rf0=m["sharpe_rf0"], max_drawdown=m["max_drawdown"],
                             worst_5pct_loss=m["daily_cvar95_loss"]))
    return pd.DataFrame(rows)


def validation(tables):
    rows = tables["comparisons"]
    cols = ["sample", "start", "end", "cost_bps", "severe", "rule"]
    expected = set()
    for sample in ("archive", "regular", "fourth"):
        for label, start, end in scenarios(sample):
            rules = ["unified"]
            if label not in ("launch", "early"):
                rules.extend(["pooled", "size", "matched"])
            fees = [(BPS, False)]
            if label not in ("launch", "fourth"):
                fees.append((BPS, True))
            expected.update((label, start, end, fee, stress, rule) for fee, stress in fees for rule in rules)
    if len(rows) != len(expected) or set(rows[cols].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete study")
    scale = tables["scale_check"]
    scale_keys = set(product(COSTS, (False, True), ("fresh", "resized", "carried")))
    actual = scale[["cost_bps", "severe", "scenario"]].itertuples(index=False, name=None)
    if len(scale) != len(scale_keys) or set(actual) != scale_keys:
        raise ValueError("Missing scale diagnostic")
    primary = rows[rows.rule == "unified"]
    years = primary[primary["sample"] == "review"]
    checks = {}
    for label, frame in primary.groupby("sample"):
        checks[label] = dict(tests=len(frame), joint_wins=int(frame.joint.sum()),
                             risk_passed=int(frame.risk_ok.sum()), return_wins=int((frame.annualized_return_change > 0).sum()))
    return dict(
        research_only=True, through="2025-12-31", development="2016-02 through 2021-12",
        tests=checks, all_joint=bool(primary.joint.all()),
        review_positive_lower_bound=bool((years.block6_low > 0).all()),
        review_survives_year_omissions=bool((years.omit_year_wins == years.omit_year_count).all()),
        definitions=[
            "三市相同总本金。分账初始各三分之一，期间各自持有。每日净值为三者均值。",
            "joint 要求年化复合收益、零利率夏普同时提高，最大回撤幅度和最差5%交易日平均损失均不增加。",
            "全组别通过且后段各项删年、六个月分块检验有正优势才考虑升级。不会自动替换旧策略。",
            "daily 表的 nav 是股票及无息现金，interest 为累计净利息。两者相加得到用于评价的净值。",
            "mean_turnover 按每日成交买卖额之和除以当日期初股票账户净值，再按月加总后取均值的一半。",
            "matched 固定三百只，单股权重上限为原来的三分之一。名额不等同于金额，实际持股受停牌和额度影响。",
            "scale_check 是发现建仓差异后的归因。三组均固定名额，不计利息。续持包含原有仓位、旧信号记忆和未卖出头寸。",
            "分块区间按年化对数收益差计算。逐年剔除和区间均沿用已成交路径，不重新择股，不校正模型筛选偏差。"],
        limits=[
            "三市共用方案在两个开发期比较过17种组合。另试过监督学习、风险约束、权重优化。",
            "历史价格曾在旧研究中使用。第四日新截面与其他时点共享价格路径，只检验时点敏感性。",
            "不同规模、三年窗口与分段结果存在重叠。行情、公告和复权数据可能有事后修订。"])


def study(data, output):
    days, quotes = repo_inputs.read(data)
    rates = (days, quotes, repo_cash.plans(days, quotes["open"]))
    parts = []
    for sample in ("regular", "archive", "fourth"):
        parts.append(evaluate(load(data, sample), sample, rates))
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in parts[0]}
    result = validation(tables)
    save(tables, output)
    research.write_json(output/"validation.json", result)
    print("Joint comparisons", result["tests"], flush=True)
