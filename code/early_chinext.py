"""从另一量化项目的本地行情与财务库重建创业板早期快照。日常复算直接读取随附数据。

python code/early_chinext.py bars.sqlite financial.sqlite data
沿用 history.npz 的日历。月末记录只含当时可得的股本、估值、流动性和成交状态。
同一证券的两组代码按生效日衔接，期间 300114 使用当时的旧代码取数。数据源可能有历史修订。
300186 于 2015 年 11 月初中断报价，按原规则将首次缺报时未卖完的持仓记为零。
"""
import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import research as r
from continuation import readonly
from persistence import calendar_hash, growth_auctions
from settlement import get_openings
from transfer import extract_arrays, from_arrays, period_indices

FIRST = "2011-01-01"
LAST = "2015-12-31"


def calendar(data):
    with np.load(data/"history.npz", allow_pickle=False) as src:
        dates = src["dates"]
        keep = (dates >= np.datetime64("2009-10-01")) & (dates <= np.datetime64(LAST))
        return dates[keep], src["sse_price"][keep]


def pack(bars, financial, data, destination):
    values, _ = calendar(data)
    dates = pd.DatetimeIndex(values)
    with closing(readonly(bars)) as db:
        symbols = [x[0] for x in db.execute(
            "SELECT DISTINCT code FROM daily_bars WHERE code >= 'sz.300000' AND code < 'sz.303000' "
            "AND adjustflag='3' AND date BETWEEN ? AND ? ORDER BY code", (str(values[0]), LAST))]
        x = extract_arrays(bars, financial, dates, symbols=symbols, start=FIRST)
        _, first = period_indices(dates, FIRST)
        x["second_open"], x["second_status"] = get_openings(db, "sz", x["codes"], dates[first+1])
    x.pop("opening")
    x["calendar_sha256"] = calendar_hash(x.pop("dates"))
    np.savez_compressed(destination, **x)


def early_inputs(data, path=None):
    """从 2009 年 10 月预热。2011 年 1 月开始交易，不延续其他账户的持仓。"""
    path = data/"chinext_early.npz" if path is None else path
    dates, levels = calendar(data)
    with np.load(path, allow_pickle=False) as src:
        x = dict(src)
    if (x.pop("calendar_sha256").item() != calendar_hash(dates)
            or str(dates[0]) != "2009-10-09" or str(dates[-1]) != LAST or len(dates) != 1516):
        raise ValueError("Unexpected early ChiNext calendar")
    x.update(dates=dates, opening=np.full_like(x["adv20"], np.nan))
    b, adv, _ = from_arrays(x, dates, levels, path, chinext=True, start=FIRST)
    ended = ~np.isnat(b.out)
    if len(b.codes) != 487 or dict(zip(b.codes[ended], b.out[ended].astype(str))) != {"300186.SZ": "2015-11-03"}:
        raise ValueError("Unexpected scope or quote endings")
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    ss = [s for s in r.build_signals(b, cfg, adv20=adv) if s.execute_index is not None]
    if len(ss) != 60 or any(not s.eligible.any() for s in ss):
        raise ValueError("Missing monthly universe")
    prices = growth_auctions(x, b.dates, start=FIRST)
    return b, ss, prices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bars", "financial", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.data) as directory:
        temp = Path(directory)/"chinext_early.npz"
        pack(args.bars, args.financial, args.data, temp)
        early_inputs(args.data, temp)
        temp.replace(args.data/temp.name)
