"""按股票、信号日计算成交成本分布。由原始库重建用 python code/cost_basis.py bars.sqlite data。

原始行情保留在本机。只保存当期合格股票两项截面排名，0 表示缺失。成交额除以成交量
得到当日成交均价，再按同股当日复权价与原始收盘的比例换算到可比尺度。
逐日用当日换手率替换一部分存量，最终剩余量是当日买入份额乘以后续各日未换手的比例。
仅代表一个近似的成本分布，既不识别交易者，也不知道实际买卖批次。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import resilience_inputs as ri


FILE = "cost_basis.npz"
SOURCES = {"crisis": ("crisis",), "archive": ("archive",),
           "regular": ("regular", "fourth", "sixth", "eighth", "late")}


def estimates(marks, close, amount, turn, volume):
    """最近 252 个交易日。一天重复换手超过 100% 时，最多替换全部存量。"""
    if (marks.ndim != 2 or marks.shape[0] != 252 or not (np.isfinite(marks) & (marks > 0)).all()
            or any(x.shape != marks.shape for x in (close, amount, turn, volume))):
        raise ValueError("Invalid daily price or turnover history")
    close, amount, turn, volume = (x.astype(float) for x in (close, amount, turn, volume))
    active = (amount > 0) & (volume > 0) & (turn > 0) & (close > 0)
    ratio = np.divide(close*volume, amount, out=np.zeros_like(close), where=active)
    valid = active & (ratio > .5) & (ratio < 2.) & np.isfinite(turn)
    replaced = np.where(valid, turn*.01, 0.).clip(0., 1.)
    remaining = np.cumprod((1.-replaced)[::-1], axis=0)[::-1]
    weights = replaced*np.vstack([remaining[1:], np.ones_like(remaining[0])])
    gain = np.log(marks[-1]/marks*np.where(valid, ratio, 1.))
    result = np.stack(((weights*np.abs(gain)).sum(0), (weights*np.maximum(gain, 0.)).sum(0)))
    result[:, ~valid.any(axis=0)] = np.nan
    return result


def signals(raw, dates, codes, panel):
    b, main, mid = panel[:3]
    items = sorted(main+mid, key=lambda s: s.index)
    idx = pd.Index(codes).get_indexer(b.codes)
    if (raw.shape != (7, len(dates), len(codes)) or not dates[:len(b.dates)].equals(b.dates)
            or (idx < 0).any() or not items or items[0].index < 251 or dates[-1].year > 2025):
        raise ValueError("Misaligned cost inputs")
    tape = np.zeros((len(items), 2, len(b.codes)), dtype=np.uint16)
    for j, s in enumerate(items):
        ids = np.flatnonzero(s.eligible)
        history = slice(s.index-251, s.index+1)
        fields = (raw[k, history, :][:, idx[ids]] for k in (2, 3, 4, 5))
        tape[j][:, ids] = ri.encode(estimates(b.marks[history, ids], *fields))
    return dict(values=tape, days=b.dates[[s.index for s in items]].to_numpy("datetime64[D]"),
                codes=np.asarray(b.codes, dtype="U9"))


def read(data, sample, panel):
    b, main, mid = panel[:3]
    items = sorted(main+mid, key=lambda s: s.index)
    dates = pd.DatetimeIndex([s.date for s in items])
    source = "jitter.npz" if sample == "jitter" else FILE
    with np.load(data/source, allow_pickle=False) as src:
        tape = src[sample+"_values"]
        codes, days = src[sample+"_codes"], pd.DatetimeIndex(src[sample+"_days"])
    if (not days.is_unique or not days.equals(dates) or not days.is_monotonic_increasing
            or days[-1].year > 2025 or not np.array_equal(codes, b.codes) or len(set(codes)) != len(codes)
            or tape.shape != (len(items), 2, len(codes)) or tape.dtype != np.uint16):
        raise ValueError("Incorrect cost history or symbol order")
    result = {}
    for s, block in zip(items, tape, strict=True):
        if (block[:, ~s.eligible] != 0).any() or block.max() > 2*s.eligible.sum():
            raise ValueError("Cost rank outside eligible universe")
        raw = block[:, s.eligible].astype(float)
        raw[raw == 0] = np.nan
        result[s.index] = raw.T
    return result


def pack(bars, data, destination):
    result = {}
    for source, samples in SOURCES.items():
        base, _ = ri.panel(ri.load(data, source), source)
        b = base[0]
        raw = ri.extract(bars, b.dates, b.codes)
        for sample in samples:
            panel = base if sample == source else ri.panel(ri.load(data, sample), sample)[0]
            result.update({sample+"_"+k: v for k, v in signals(raw, b.dates, b.codes, panel).items()})
            print("Packed", sample, flush=True)
            del panel
        del raw, base, b
    np.savez_compressed(destination, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bars", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pack(args.bars, args.data, args.output or args.data/FILE)
