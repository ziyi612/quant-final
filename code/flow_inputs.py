"""在连续交易中区分放量时的短暂价格偏离与随后仍在的价格变化。

早段原档来自 past_inputs。同一版本的单股行情再补齐其余 1,188 只可能用于预测的股票，
来源清单 flow_sources 只含代码、字节数和散列。2022 年以后用 minute_inputs 的月度原档。
只使用截至当次信号收盘的最近 21 个交易日，不用延伸期的 49 个逐笔交易日。
价格以五分钟最高、最低价的中点代理。不能识别买卖方、实际订单方向或投资者身份。
前后版本的时间标记及缺失比例可能不同。计量不依赖成交额或整日总量。

python code/flow_inputs.py EARLY LATER --pack 重建所需统计量，参数与 past_study 和
minute_study 的缓存目录一致。显式加 --fetch 下载所缺的公开行情。压缩输入只保留
各信号日的四个占比和可计算的天数，无未来收益、回测结果和拟合系数。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import minute_inputs
import past_inputs
import snapshot_forward


FILE = "flow_history.npz"
SOURCES = "flow_sources.npz"
DIGEST = "34a796985884b5951973ca9e032934866bacf0844a6849faa83816c053467c07"
LENGTH = 21
FIELDS = ("up_move", "down_move", "up_deviation", "down_deviation")
# 中心与相邻两根必须都是完整的五分钟，不能跨午休或含最后的短区间。
CENTERS = np.r_[1:23, 25:46]


def activity(bars):
    """每组三根均有成交时才参与统计。分母是所有可比移动的绝对值之和。"""
    if (bars.ndim != 3 or bars.shape[1:] != (48, 3) or bars.dtype != np.uint32
            or (bars[:, :, 0] < bars[:, :, 1]).any() or ((bars[:, :, 2] > 0) & (bars[:, :, 1] == 0)).any()):
        raise ValueError("Invalid minute range or volume")
    price = bars[:, :, 0].astype(float)+bars[:, :, 1]
    size = bars[:, :, 2].astype(float)
    ok = (price > 0.) & (size > 0.)
    level = np.log(np.where(ok, price, 1.))
    j = CENTERS
    valid = ok[:, j-1] & ok[:, j] & ok[:, j+1]
    x = np.where(valid, level[:, j]-level[:, j-1], 0.)
    y = np.where(valid, level[:, j+1]-level[:, j], 0.)
    neighbor = np.maximum(size[:, j-1], size[:, j+1])
    center = size[:, j]
    weight = np.maximum(center-neighbor, 0.)/np.maximum(center+neighbor, 1.)
    denominator = (np.abs(x)+np.abs(y)).sum(1)
    net, deviation = x+y, x-y
    columns = [(weight*np.maximum(z, 0.)).sum(1) for z in (net, -net, deviation, -deviation)]
    return np.column_stack([*columns, denominator, valid.any(1)])


def calculate(bars, batch=10000):
    if not len(bars) or batch < 1:
        raise ValueError("Empty day history")
    return np.concatenate([activity(bars[i:i+batch]) for i in range(0, len(bars), batch)])


def compress(history, indices):
    if (history.ndim != 3 or history.shape[2] != 6 or indices.ndim != 1 or not len(indices)
            or indices.min() < LENGTH-1 or indices.max() >= len(history)
            or indices.dtype.kind not in "iu" or not (indices[1:] > indices[:-1]).all()
            or not np.isfinite(history).all() or (history < 0.).any()
            or not np.isin(history[:, :, -1], [0., 1.]).all()):
        raise ValueError("Invalid signal window")
    values, days = [], []
    for i in indices:
        # 按窗口直接求和，避免累计和相减将更早年份的舍入误差传入当日。
        total = history[i+1-LENGTH:i+1].sum(0)
        base = total[:, 4:5]
        ratio = np.divide(total[:, :4], base, out=np.zeros_like(total[:, :4]), where=base > 0.)
        if ((total[:, :4] > base+1.e-9).any() or (ratio > 1.+1.e-9).any()):
            raise ArithmeticError("Directional quantities exceed measured variation")
        values.append(np.rint(ratio.clip(0., 1.)*65535.).astype(np.uint16))
        days.append(total[:, 5].astype(np.uint8))
    return np.stack(values), np.stack(days)


def calendar(data):
    with np.load(data/"resilience_regular.npz", allow_pickle=False) as z:
        labels = pd.DatetimeIndex(z["regular_days"])
        names, days = z["codes"], pd.DatetimeIndex(z["dates"])
    for sample in ("jitter", "sixth"):
        with np.load(data/(sample+".npz"), allow_pickle=False) as z:
            extra = pd.DatetimeIndex(z[sample+"_days"])
            labels = labels.union(extra[extra >= "2022"] if sample == "sixth" else extra)
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as z:
        live = pd.DatetimeIndex(z["days"])
        main, mid = snapshot_forward.calendar(live)
        if not np.array_equal(names, z["codes"]):
            raise ValueError("Inconsistent signal universe")
    return days.union(live), names, labels.union(main).union(mid)


def archive(data):
    names, files = past_inputs.sources(data)
    more, extra = past_inputs.manifest(data/SOURCES, DIGEST, 1188, 10_172_949_422)
    if len(np.intersect1d(names, more)):
        raise ValueError("Duplicate early session data")
    return dict(zip(np.r_[names, more], files+extra, strict=True))


def build(data, early, recent, fetch=False, *, record=None):
    days, names, signals = calendar(data)
    history = np.zeros((len(days), len(names), 6), float)
    old = days[days < "2022"]
    labels = pd.Index(names)
    sources = archive(data)
    for j, (name, entry) in enumerate(sources.items()):
        path = entry.local(early/name[-2:], fetch)
        quotes = past_inputs.security(path, old, name)[0]
        col = labels.get_loc(name)
        history[:len(old), col] = activity(quotes)
        if record is not None:
            record(np.arange(len(old)), np.array([col]), quotes)
        if (j+1) % 100 == 0:
            print(j+1, "historical stocks", flush=True)
    codes = pd.Index([name[:6] for name in names])
    splits = days.strftime("%Y%m")
    for month in splits[len(old):].unique():
        rows = np.flatnonzero(splits == month)
        quotes = minute_inputs.month(recent, month, days[rows], codes, fetch)[0]
        history[rows] = calculate(quotes).reshape(len(rows), len(names), 6)
        if record is not None:
            record(rows, np.arange(len(names)), quotes)
        print(month, "computed", flush=True)
    return compress(history, days.get_indexer(signals))


def save(data, values, observed):
    days, names, signals = calendar(data)
    np.savez_compressed(data/FILE, dates=signals.to_numpy("datetime64[D]"), names=names,
                        values=values, observed=observed)


def read(data):
    _, names, signals = calendar(data)
    with np.load(data/FILE, allow_pickle=False) as z:
        values, observed = z["values"], z["observed"]
        if (not signals.equals(pd.DatetimeIndex(z["dates"])) or not np.array_equal(names, z["names"])
                or values.shape != (len(signals), len(names), len(FIELDS)) or values.dtype != np.uint16
                or observed.shape != values.shape[:2] or observed.dtype != np.uint8 or (observed > LENGTH).any()
                or values[observed == 0].any()):
            raise ValueError("Inconsistent historical flow archive")
    return signals, pd.Index(names), values, observed


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path)
    parser.add_argument("recent", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    quantities, observed = build(args.data, args.early, args.recent, args.fetch)
    if args.pack:
        save(args.data, quantities, observed)
    check = read(args.data)
    np.testing.assert_array_equal(check[2], quantities)
    np.testing.assert_array_equal(check[3], observed)
    print(quantities.shape, int((observed == LENGTH).sum()))
