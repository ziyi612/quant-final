"""量价部分的异地复验。主回测无此依赖。韩国日线只在本地读取，不分发原始文件。

安装 pyarrow 后首次运行 python code/rotation_transfer.py CACHE OUTPUT --fetch
已有缓存时省略 --fetch。固定版本 https://github.com/FinanceData/marcap/tree/24736b7183c1f87631bfc79ae56075d6419bf17c
按交易时点取 KOSPI 和 KOSDAQ 中六位数字且末位为 0 的股票代码，板块变更后仍跟踪
原持仓。筛选是普通股代理，不能排除全部特殊证券。预热 2016—2017，评估 2018—2025。
相对收益取收盘价除以收盘减涨跌额的比值，不含另行派发的股息。价格基准与变更说明见
https://global.krx.co.kr/contents/GLB/06/0602/0602010201/GLB0602010201T6.jsp
采用 29.8% 阈值估计普通交易日的成交阻塞，特殊复牌及上市日可能例外。
无完整退市与并购结算表，连续 20 个交易日完全缺报时全损，另列维持旧标价的敏感性。
出现金额为零的停牌记录则维持标价且禁止成交。纳入正负异常变动并单列去除大幅上涨贡献的压力检验。
不掌握本地同口径财报，不能检验完整中国组合或说明跨市场可直接交易。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

from trading_cost import BPS

import execution
import paired_months
import research
import rotation
import settlement
import unified_study as us
from adaptive import trade_limits
from breadth_study import save
from resilience_inputs import indicators

SOURCE = "https://raw.githubusercontent.com/FinanceData/marcap/24736b7183c1f87631bfc79ae56075d6419bf17c/data/"
ARCHIVE = {
    2016: ("947746ac36de3b3385f4335a6a051fba49007f50dbefe3e0589ec77a3e03f0e2", 537665, 246),
    2017: ("a8a40c5013238e2be8e13d52d306e77667efeef5aaeed16fdad38ed27b7755a4", 551285, 243),
    2018: ("a03348ab0747972c6a353f52c636494abf216392d401cde823b6388e23f1c443", 567521, 244),
    2019: ("7d2f4018558b9409485da83c7f539692ecbb2be206f7a800cc0f3f84cbdbe503", 592396, 246),
    2020: ("565f55ef141f58b3ec74c7ccb733fc551b7c6e30fbc7a1da59a78c23e7230806", 616593, 248),
    2021: ("ede65acaaa9ee61f56564f6a66840133ff4bbab9d2dbc21437f41b4c8d20199e", 637536, 248),
    2022: ("179650f5d1bd6abecb03d1b8eddf5f59c5ca6a0402e7bf2578635790b9ca811c", 648947, 246),
    2023: ("08f96990358f5afc4e17321613cef7126e2f0bd4290b82db952b7808d87f9c22", 669537, 245),
    2024: ("b0c38943e67637d5faf88429880092cf0f46a394be39860dd3bcd0b04231bccb", 687708, 244),
    2025: ("2bfd93c217eb74263bc5020b23fa6debb6b02531c11eaccc2826639bc191559e", 696524, 242),
}
FIELDS = ("Date", "Code", "MarketId", "Close", "Changes", "High", "Low", "Volume", "Amount", "Stocks", "Marcap")
CAPITAL = 10_000_000_000
VENUES = ("STK", "KSQ")


def read_year(folder, year, fetch=False, *, archive=ARCHIVE):
    expected, rows, sessions = archive[year]
    file = folder/f"marcap-{year}.parquet"
    if fetch and not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp, urlopen(SOURCE+file.name, timeout=90) as response:
            obj = response.read(40*1024*1024)
            if sha256(obj).hexdigest() != expected:
                raise ValueError("Incorrect transfer data")
            path = Path(tmp)/file.name
            path.write_bytes(obj)
            path.replace(file)
    if sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError("Unrecognized market data version")
    x = pd.read_parquet(file, columns=list(FIELDS), engine="pyarrow")
    if (len(x) != rows or x.Date.nunique() != sessions or not x.Date.dt.year.eq(year).all()
            or x.duplicated(["Date", "Code"]).any()):
        raise ValueError("Unexpected or repeated market observations")
    if year <= 2000:
        # 早期文件至 2000 年 5 月含丢失前导零的数字代码。先补齐再检验唯一性。
        x = normalize_codes(x)
    return x.loc[x.Code.str.fullmatch(r"[0-9]{5}0", na=False)]


def normalize_codes(frame):
    digits = frame.Code.str.fullmatch(r"[0-9]{1,6}", na=False)
    codes = frame.Code.where(~digits, frame.Code.str.zfill(6))
    result = frame.assign(Code=codes)
    if result.duplicated(["Date", "Code"]).any():
        raise ValueError("Repeated code after restoring leading zeros")
    return result


@dataclass(frozen=True)
class Foreign:
    days: pd.DatetimeIndex
    codes: np.ndarray
    market: np.ndarray
    data: np.ndarray
    size: np.ndarray
    marks: np.ndarray
    change: np.ndarray
    available: np.ndarray
    lost: np.ndarray


def disappear(listed):
    """满二十个连续交易日无记录才减记，不能回到最后一条记录时预先卖出。"""
    t = np.arange(len(listed))[:, None]
    last = np.maximum.accumulate(np.where(listed, t, -1), axis=0)
    return (last >= 0) & (t-last == 20)


def load(folder, fetch=False, *, archive=ARCHIVE):
    records = [read_year(folder, year, fetch, archive=archive) for year in archive]
    codes = pd.Index(np.unique(np.concatenate([x.Code.unique() for x in records])))
    days = pd.DatetimeIndex(np.unique(np.concatenate([x.Date.unique() for x in records])))
    shape = len(days), len(codes)
    code = np.zeros(shape, dtype=np.int8)
    available = np.zeros(shape, bool)
    change = np.zeros(shape)
    size = np.full(shape, np.nan, dtype=np.float32)
    data = np.full((7, *shape), np.nan, dtype=np.float32)
    for x in records:
        i, j = days.get_indexer(x.Date), codes.get_indexer(x.Code)
        code[i, j] = np.where(x.MarketId == VENUES[0], 1, np.where(x.MarketId == VENUES[1], 2, 3))
        prev = x.Close-x.Changes
        live = (x.Volume > 0) & (x.Amount > 0) & (x.Close > 0) & (prev > 0)
        available[i, j] = live
        change[i, j] = (x.Changes/prev).where(live, 0.)
        cap = x.Marcap.where(x.Marcap > 0)
        size[i, j] = -np.log(cap)
        turnover = 100*x.Volume/x.Stocks.where(x.Stocks > 0)
        for k, series in enumerate((x.High, x.Low, x.Close, x.Amount, turnover, x.Volume)):
            data[k, i, j] = series.where(live)
    data[6] = 0.
    if not np.isfinite(change).all() or (change <= -1).any():
        raise ValueError("Unusable return series")
    marks = (1+change).cumprod(axis=0)
    return Foreign(days, codes.to_numpy(), code, data, size, marks, change, available, disappear(code != 0))


@dataclass(frozen=True)
class CrossSection:
    i: int
    ids: np.ndarray
    small: np.ndarray
    volatility: np.ndarray
    adv: np.ndarray
    scores: dict
    loading: float


def observations(market, board, *, start="2018-01-01", months=96):
    days = market.days
    ends = np.flatnonzero(days.month[:-1] != days.month[1:])
    sample = ends[days[ends+1] >= pd.Timestamp(start)]
    if not months or len(sample) != months or sample[0] < 252:
        raise ValueError("Incomplete assessment dates")
    output = []
    for i in sample:
        seen = (market.market[i-252:i+1] != 0).all(axis=0)
        current = market.market[i] == board
        active = market.available[i-252:i+1]
        traded = (active.sum(axis=0) >= 200) & active[-20:].all(axis=0)
        amount = np.nan_to_num(market.data[3, i-19:i+1].astype(float))
        adv = np.where(traded, amount.mean(axis=0)/1000, 0.)
        ok = current & seen & traded & (adv >= 2_000_000) & np.isfinite(market.size[i])
        ids = np.flatnonzero(ok)
        if len(ids) < 5:
            raise ValueError("No transferable market cross section")
        p = market.marks[i-252:i+1, ids]
        size = market.size[i, ids].astype(float)
        a, _, impulse, position, quiet = indicators(p[-64:], market.data[:, i-62:i+1][:, :, ids], size)
        args = p, size, p[-22]/p[0]-1, a, impulse, position, quiet
        main, loading = rotation.score(*args)
        scores = {"rotation": main, "constant": rotation.score(*args, constant=True)[0],
                  "no_pressure": rotation.score(*args, flow=False)[0]}
        vol = np.std(market.change[i-62:i+1, ids], axis=0, ddof=1)
        output.append(CrossSection(i, ids, size, vol, adv, scores, loading))
    return output


def labels(market, samples):
    """月末打分和下一次决策的首笔成交之间的秩相关。标签与交易账户分离。"""
    result = []
    for j, snapshot in enumerate(samples):
        i, ids = snapshot.i, snapshot.ids
        start = i+1
        end = samples[j+1].i+1 if j+1 < len(samples) else len(market.days)-1
        y = market.marks[end, ids]/market.marks[start, ids]-1
        y[market.lost[start+1:end+1, ids].any(axis=0)] = -1
        for rule, s in snapshot.scores.items():
            a, b = rotation.ranks(s), rotation.ranks(y)
            ordered = np.argsort(snapshot.small, kind="stable")
            centered = np.column_stack((a, b))
            for group in np.array_split(ordered, 5):
                centered[group] -= centered[group].mean(axis=0)
            norm = np.linalg.norm(centered, axis=0).prod()
            ic = float(centered[:, 0] @ centered[:, 1]/norm) if norm > 0 else 0.
            result.append(dict(rule=rule, date=market.days[i], last=market.days[end],
                               names=len(ids), within_size_ic=ic, loading=snapshot.loading))
    return pd.DataFrame(result)


def account(market, samples, rule, fee_bps, condition, *, band=.30, controller=None, substitute=None,
            monitor=None):
    """独立韩元账户。按前收盘金额下单，下一收盘按实际价格成交，再下一收盘补买。
    库存以下一收盘重新计价，每笔买卖均受同一信号日成交额上限及价格限制。
    """
    bands = np.asarray(band, dtype=float)
    if bands.ndim == 0:
        bands = np.full(len(market.days), float(bands))
    if (bands.shape != (len(market.days),) or not np.isin(bands, (.12, .15, .30)).all()
            or condition not in ("loss", "carry", "upside")):
        raise ValueError("Unknown trading band or removal assumption")
    prices = np.ones(len(market.codes))
    held = np.zeros_like(prices)
    cash = 1.
    fee = fee_bps/10000
    actions = {s.i+1: s for s in samples}
    if not actions or min(actions) == 0 or max(actions)+1 >= len(market.days):
        raise ValueError("Incomplete trading dates")
    rows = []
    for i in range(min(actions), len(market.days)):
        before = held.sum()+cash
        band = bands[i]
        extra = None
        if monitor is not None:
            monitor.observe(i-1, before)
            if i not in actions and i-1 not in actions:
                extra = monitor.sale(i-1, market.change[i-252:i], market.data[3, i-20:i], held, band)
        if i in actions:
            s = actions[i]
            score = s.scores[rule]+.125*(held[s.ids] > 0)
            selected = research.ranked_selection(score, np.ones(len(score), bool), held[s.ids] > 0, 100, 1.75)
            if substitute is not None:
                selected = substitute(s, selected, held[s.ids] > 0)
            target = np.zeros_like(held)
            target[s.ids[selected]] = .98*research.inverse_volatility_weights(s.volatility[selected], .02)
            limits = trade_limits(s.adv, CAPITAL, .05)
            upper = np.full_like(held, 1.+max(band, bands[i+1]))
            if controller is not None:
                target = controller.target(s.i, market.change[s.i-251:s.i+1], held, cash, target, limits, upper)
            order = execution.plan(held, cash, prices, target, limits, upper)
            buy = settlement.reserve_buy(order.buy, order.ceiling, cash, limits, fee)
            if controller is not None:
                buy = controller.resize(buy, held, cash, second=False)
            sell = np.minimum(order.sell, limits/order.ceiling)
        # 先固定订单，才读取下一天的成交情况。异常上涨的压力情景只削减盈利。
        r = market.change[i]
        relative = 1+r
        writes = market.lost[i] & (condition != "carry")
        removed = held[writes].sum()
        held[writes] = 0.
        adjusted = np.where((r > band) & (condition == "upside"), 1., relative)
        held *= adjusted
        pre = held.sum()+cash
        live = market.available[i] & ~writes
        can_buy = live & (r < band-.002)
        can_sell = live & (r > -band+.002) & (relative <= 1.+band)
        bought = sold = participation = 0.
        if i in actions:
            fills, paid = settlement.match_buy(buy, relative, can_buy, fee)
            proceeds = np.where(can_sell, sell*relative, 0.)
            held += paid-proceeds
            bought, sold = float(paid.sum()), float(proceeds.sum())
            cash += sold*(1-fee)-bought*(1+fee)
            first = paid+proceeds
            rest = np.maximum(order.buy-fills, 0.)*relative
            pending = settlement.reserve_buy(rest, upper, max(cash, 0.), limits-first, fee)
            if controller is not None:
                pending = controller.resize(pending, held, cash, second=True)
        elif i-1 in actions:
            _, paid = settlement.match_buy(pending, relative, can_buy, fee)
            held += paid
            bought = float(paid.sum())
            cash -= bought*(1+fee)
            total = first+paid
            if (total > limits+1e-11).any():
                raise ArithmeticError("Combined fill above participation")
            share = np.divide(total, limits, out=np.zeros_like(total), where=limits > 0)
            participation = float(share.max()*.05)
            if controller is not None:
                controller.measure(i, held, cash)
        elif extra is not None:
            request, ceiling = extra
            actual = np.where(can_sell, request*relative, 0.)
            if (actual < 0.).any() or (actual > held+1.e-10).any() or (actual > ceiling+1.e-10).any():
                raise ArithmeticError("Exceeded emergency trading budget")
            held -= actual
            sold = float(actual.sum())
            cash += sold*(1.-fee)
            share = np.divide(actual, ceiling, out=np.zeros_like(actual), where=ceiling > 0.)
            participation = float(share.max()*.05)
        cost = (bought+sold)*fee
        nav = cash+held.sum()
        if (not np.isfinite(nav) or nav <= 0 or cash < -1e-10 or (held < -1e-10).any()
                or abs(nav-pre+cost) > 1e-10):
            raise ArithmeticError("Unfunded foreign trade")
        rows.append(dict(date=market.days[i], nav=nav, cash=cash, sold=sold, bought=bought, interest=0.,
                         trading_cost=cost, write_off=removed/before, max_participation=participation))
    return pd.DataFrame(rows).set_index("date")


def study(folder, output, fetch=False):
    market = load(folder, fetch)
    totals, monthly, daily, checks = [], [], [], []
    for code, board in enumerate(VENUES, start=1):
        stocks = observations(market, code)
        monthly.append(labels(market, stocks).assign(board=board))
        for fee, condition in ((BPS, "loss"), (BPS, "carry"), (BPS, "upside")):
            paths = {}
            key = dict(board=board, cost_bps=fee, assumption=condition)
            for rule in ("constant", "no_pressure", "rotation"):
                path = account(market, stocks, rule, fee, condition)
                paths[rule] = path
                stats = us.metrics(path, CAPITAL)
                stats["cost_krw"] = stats.pop("stock_cost_rmb")
                del stats["repo_profit_rmb"], stats["stock_only_annualized"]
                totals.append(dict(**key, rule=rule, **stats, write_off_days=path.write_off.gt(0).sum(),
                                   max_participation=path.max_participation.max()))
                daily.append(path.reset_index().assign(**key, rule=rule))
            for other in ("constant", "no_pressure"):
                checks.append(dict(**key, reference=other,
                                   **paired_months.compare(paths[other].nav, paths["rotation"].nav)))
        print("KRX", board, len(stocks), flush=True)
    tables = dict(accounts=pd.DataFrame(totals), comparisons=pd.DataFrame(checks),
                  monthly=pd.concat(monthly, ignore_index=True), daily=pd.concat(daily, ignore_index=True))
    if (tables["accounts"].max_participation > .05+1e-10).any():
        raise ArithmeticError("Invalid reported trading participation")
    save(tables, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    study(args.folder, args.output, args.fetch)
