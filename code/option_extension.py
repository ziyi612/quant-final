"""中金所股指看跌期权与对应期货的后续核查。仅用于独立的 2026 年新账户。

沿用 option_cover 选取与次月期货结算价 95% 最近的合约和一跳摩擦等假设。
用 1 至 11 月的中金所月档和 12 月 1 至 10 日的日档。下载路径、校验和字段在
cffex_archive.py，另按股票交易日核对覆盖、结算价衔接、交割价值和到期持仓。
原站用 HTTP，固定散列保证复算用相同快照，不能证明网络传输的真实性。
离线只存两类按固定规则滚动的合约信息，不含交易信号和组合收益。
重建命令为 python code/option_extension.py CACHE --fetch，已有原档时可省略 --fetch。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import cffex_archive as exchange
import extension_inputs
import option_cover as options
import snapshot_forward


FILE = "forward_put_terms.npz"
HASHES = {
    "202601": "2ae568fe1052125e9e0ec4fddc6bd1b7be398b5b50dbe2b7c4ea9c2b2abc21a2",
    "202602": "d941d98346893fb6d89294cca8020fd9ce7c31ea2613c5ac1342942ac3c91b6e",
    "202603": "21d7019143ce71b050f5a4078b9fdcc7025f085b91e4c8f7901e86bfc11afc14",
    "202604": "9bb1cb86c5b3731da2f1d014bce280bf7702718528fdc7a9fa900acc01e1294a",
    "202605": "66b7425b6cb0e1fe120d1f437e7c6e6c9a77af763f45a3989db91ae8aa488e90",
    "202606": "de56df1e96fe12f837985ffbd793b8996ab0ae10d28773b2df3f1ef428bd9fdb",
    "202607": "abeff1a696ab0f717bead36a736b77bb1346b4a0ee8abbd11b433b4c5ffe98f7",
    "202608": "887147411a5c56c74aa548400cddbb74566da7f5d69f1aa39cafd6e617cb90d7",
    "202609": "e3452ac97c71652ab75ab2c6080e84d701067d679b6d6d50ae38baeb41784ffc",
    "202610": "118494d3b1b847c0267c232900bbab9e4867bfbfd4b4e8a77d859b6350c260b1",
    "202611": "c1e4b0a1416d71599ce54400200f124a4aecb4203a18d5ea0711a0f13d72b9bd",
    "20261201": "a2abdbb783344cc54b4bc98ffee26528ac4f0c79888a88ad1f9c85c23fa5dade",
    "20261202": "55923683b7c001b878d20e61229b899a6fb531e1229add1ce340c8274db4bad7",
    "20261203": "588201d08b7337f75ce9c964b6028b36d33d65c7c256e7ac96d68eff70347f40",
    "20261204": "ec563c15cc8bf27067cf2d851588365aa7b86cbbbd33fb7e8abbcfbccfd4bc4b",
    "20261207": "174ec11b14dd6f1a7dc9771b81c325a65823fa4a7cf4f2bd0b6296fbbdac352d",
    "20261208": "3736778559185cabb3b080dbabdf383fa250011c76d48e5b943d59c46154429c",
    "20261209": "cad37c848531908270d55c3e286afa2577b2ec52bb3b60f791924218a299c40b",
    "20261210": "f4b28099c60bc2d3367ec152c7369f5f8a904464939f36a2a605ba88ad7298ad",
}


def calendar(data):
    with (np.load(data/snapshot_forward.FILE, allow_pickle=False) as first,
          np.load(data/extension_inputs.FILE, allow_pickle=False) as last):
        days = pd.DatetimeIndex(np.r_[first["days"], last["days"]], name="date")
    days = days[days >= "2026-01-01"]
    if (not days.is_unique or not days.is_monotonic_increasing or len(days) != 227
            or days[177] != snapshot_forward.END or days[-1] != extension_inputs.END):
        raise ValueError("Incomplete 2026 trading calendar")
    return days


def inputs(directory, days, fetch):
    rows = []
    for date, digest in HASHES.items():
        raw = exchange.source(directory, date, digest, fetch)
        lines = exchange.parse(raw, date, puts=True) if len(date) == 6 else exchange.csv_rows(raw, date, puts=True)
        rows.extend(lines)
    x = exchange.table(rows)
    exchange.validate(x, days, puts=True)
    return {symbol: options.market_terms(x[x.symbol.isin([symbol, future])], symbol)
            for symbol, future in options.FUTURE.items()}


def load(data, directory=None, *, fetch=False, pack=False):
    days = calendar(data)
    if directory is None:
        if pack or fetch:
            raise ValueError("Provide a source archive directory")
        with np.load(data/FILE, allow_pickle=False) as z:
            if not pd.DatetimeIndex(z["days"]).equals(days):
                raise ValueError("Unexpected settlement calendar")
            market = {s: pd.DataFrame({k: z[s+"_"+k] for k in options.COLUMNS}, index=days)
                      for s in options.FUTURE}
    else:
        market = inputs(directory, days, fetch)
    arrays = {"days": days.to_numpy("datetime64[D]")}
    for symbol, frame in market.items():
        options.validate(frame, symbol)
        if not frame.index.equals(days):
            raise ValueError("Option terms outside stock calendar")
        frame.index = days
        if pack:
            for key in options.COLUMNS:
                arrays[symbol+"_"+key] = frame[key].to_numpy(dtype="U24" if key == "name" else None)
    if pack:
        np.savez_compressed(data/FILE, **arrays)
    return market


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    result = load(args.data, args.cache, fetch=args.fetch, pack=True)
    for name, series in load(args.data).items():
        pd.testing.assert_frame_equal(result[name], series, check_exact=True)
        print(name, len(series), "verified")
