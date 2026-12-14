"""独立市场的增量因子检验，不当作完整策略的收益。

1998–2003 沪深、北交所和美股没有本项目完整的历史估值与股本。这里只验证新信号能否
区分未来表现。各期独立按过去 63 日波动率分成五层，每层持有信号最高的五分之一，
对比同层全部股票。层间等权。每月在信号日后第一个收盘买入，下一个信号后的首个收盘卖出。
无法买入记现金，能买但期末缺报价同时给出按最后收盘估值和按零计价。月度独立篮子，
不假设能强制卖出。正常买卖双边计费，卖出受阻只计买入费。
有量即假定能按收盘成交，无涨跌停、ST、容量及排队限制。同层信号并列时低波动者优先。

重建 monthly_probes.npz 只需独立日线与美国原始 ZIP。日常复验无需下载。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trading_cost import BPS, COSTS, RATE
from market_data import month_ends
from pressure import features, conviction

POOLS = ("early_sh", "early_sz", "bj", "us")
# 正式口径连续成交 252 天。因早期沪深只有 1、3 个月可用，另列允许最多 12 个缺报日的敏感性。
# 此项是在检查覆盖率之后追加，不参与升版判定，不替换正式结果。
SCOPES = {name: (name, False) for name in POOLS}
SCOPES.update({"gaps_"+name: (name, True) for name in POOLS if name != "us"})


def past(x, i, *, gaps=False):
    """只检查当期及以前的可交易数据。入池不依赖次日开盘或期末能否退出。"""
    cash = x["amount"][i-251:i+1]
    marks = x["marks"][i-252:i+1]
    valid = np.isfinite(cash) & (cash > 0)
    required = 240 if gaps else 252
    eligible = ((valid.sum(0) >= required) & valid[-1] & np.isfinite(marks).all(0)
                & (marks > 0).all(0))
    ids = np.flatnonzero(eligible)
    if len(ids) < 25:
        return ids[:0], np.empty((3, 0))
    # 只要求本市场成交金额排在后 20% 之外，不假设不同币种之间的汇率。
    liquid = np.nansum(cash[-20:, ids], axis=0)/20
    ids = ids[liquid >= np.quantile(liquid, .2)]
    op, high, low, close = (x[k][i-125:i+1, ids].astype(float) for k in ("open", "high", "low", "close"))
    score = features(op-close, high-low)
    vol = np.diff(np.log(marks[-64:, ids]), axis=0).std(axis=0)
    keep = np.isfinite(score).all(0) & np.isfinite(vol) & (vol > 0)
    return ids[keep], np.vstack([score[:, keep], vol[keep]])


def month_data(x, *, gaps=False):
    dates = x["dates"]
    if (dates.has_duplicates or not dates.is_monotonic_increasing or dates[-1].year > 2025
            or len(set(x["codes"])) != len(x["codes"])
            or any(x[k].shape != (len(dates), len(x["codes"])) for k in
                   ("marks", "amount", "open", "high", "low", "close"))):
        raise ValueError("Inconsistent price panel")
    ends = month_ends(dates)
    data, anchors = [], []
    # 不使用尾端残月。对后续缺报只沿用已知估值。
    for i, j in zip(ends[:-2], ends[1:-1], strict=True):
        if i < 252:
            continue
        ids, z = past(x, i, gaps=gaps)
        if len(ids) < 25:
            continue
        first = x["marks"][i+1, ids]
        fills = (x["amount"][i+1, ids] > 0) & np.isfinite(first) & (first > 0)
        sale = (x["amount"][j+1, ids] > 0) & np.isfinite(x["marks"][j+1, ids])
        blocked = fills & ~sale
        last = pd.DataFrame(x["marks"][i:j+2, ids]).ffill().to_numpy()[-1]
        realized = np.divide(last, first, out=np.ones(len(ids)), where=fills)-1
        data.append(np.vstack([z, fills, blocked, realized]).T)
        anchors.append([dates[i], dates[i+1], dates[j+1]])
    if not anchors:
        raise ValueError("No independent signal periods")
    return dict(anchors=np.array(anchors, dtype="datetime64[D]"),
                counts=np.array(list(map(len, data)), np.int32), records=np.vstack(data).astype(np.float32))


def aggregate(a):
    """只留分层后的匿名篮子输入。每层各占 20%，分别记录未买入、受阻和可卖出的本金与期末市值。"""
    sell, stable, risk, bought, blocked, ret = a.T
    if (len(a) < 25 or not np.isfinite(a).all() or (risk <= 0).any() or (np.abs(sell) > 1.00001).any()
            or (stable > 0).any() or not np.isin(a[:, 3:5], [0., 1.]).all()
            or (blocked > bought).any() or (ret < -1).any() or (ret[bought == 0] != 0).any()):
        raise ValueError("Invalid probe input")
    signal = conviction(np.stack((sell, stable)))
    weights = np.zeros((2, len(a)))
    for group in np.array_split(np.argsort(risk, kind="stable"), 5):
        top = group[np.argsort(-signal[group], kind="stable")[:len(group)//5]]
        weights[0, group] = .2/len(group)
        weights[1, top] = .2/len(top)
    np.testing.assert_allclose(weights.sum(1), 1., atol=1e-12)
    regular = bought-blocked
    return weights @ np.column_stack((1-bought, regular, blocked, (1+ret)*regular, (1+ret)*blocked))


def compress(data):
    records = np.split(data["records"].astype(float), data["counts"].cumsum()[:-1])
    return dict(counts=data["counts"], anchors=data["anchors"],
                baskets=np.stack([aggregate(a) for a in records]))


def pack(data, zip_path, dest):
    from price_panels import price_inputs
    from us_panel import us_inputs

    fields = {}
    for key, (market, gaps) in SCOPES.items():
        x = us_inputs(zip_path) if market == "us" else price_inputs(data, market)
        arrays = compress(month_data(x, gaps=gaps))
        fields.update({key+"_"+k: a for k, a in arrays.items()})
        del x
    np.savez_compressed(dest, **fields)


def settle(baskets, bps):
    if (baskets.shape != (2, 5) or not np.isfinite(baskets).all() or (baskets < 0).any()
            or not np.allclose(baskets[:, :3].sum(1), 1., rtol=0., atol=1e-10)):
        raise ValueError("Invalid basket values")
    if bps != BPS:
        raise ValueError(f"Trading cost is fixed at {BPS} bps per fill")
    fee = RATE
    cash, _, frozen, tradable, stuck = baskets.T
    zero = cash + tradable*(1-fee)/(1+fee) - 1
    net = zero + stuck/(1+fee)
    return dict(base=net[0], trial=net[1], delta=net[1]-net[0],
                base_zero=zero[0], trial_zero=zero[1], delta_zero=zero[1]-zero[0],
                base_stuck=frozen[0], trial_stuck=frozen[1])


def check(path):
    rows = []
    with np.load(path, allow_pickle=False) as f:
        for key, (name, gaps) in SCOPES.items():
            counts, anchors, records = (f[key+"_"+k] for k in ("counts", "anchors", "baskets"))
            if (anchors.shape != (len(counts), 3) or records.shape != (len(counts), 2, 5)
                    or not len(counts) or np.isnat(anchors).any() or (counts < 25).any()
                    or not (anchors[:, 0] < anchors[:, 1]).all() or not (anchors[:, 1] < anchors[:, 2]).all()
                    or (anchors[1:, 1] < anchors[:-1, 2]).any() or anchors[-1, 2] >= np.datetime64("2026-01-01")):
                raise ValueError("Misaligned external observations")
            for (signal, first, last), n, frame in zip(anchors, counts, records, strict=True):
                for fee in COSTS:
                    rows.append(dict(market=name, gaps=gaps, signal=signal, entry=first, exit=last,
                                     stocks=int(n), cost_bps=fee, **settle(frame, fee)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="含 price_panels.py 生成的本地三组行情")
    parser.add_argument("us_zip", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.data, args.us_zip, args.destination)
