"""以相同调仓区间比较交易费用、收益来源和市场下跌时的表现。

运行 python code/holding_review.py --research results --review course_review
输入为基础回测的逐期归因与按交易日对齐的收益，所有数值用小数表示。
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


FACTORS = ["intercept", "value_bp", "small_size", "momentum_12_1", "low_volatility", "residual"]
NET = "net_return_excluding_entry_cost_including_end_rebalance_cost"


def audit(research, review):
    full = pd.read_csv(research / "return_attribution.csv")
    perf = pd.read_csv(review / "daily.csv", index_col="date")
    assert perf.index.is_monotonic_increasing and perf.index.is_unique
    segments = []
    keys = ["execution_date", "end_date"]
    for name in ("baseline", "research"):
        data = full.loc[(full.strategy == name) & ~full.partial_final_period].copy()
        data = data.set_index(keys).sort_index()
        assert data.index.is_unique and len(data) == 95
        if segments:
            assert segments[0].index.equals(data.index)
        values = data[[f"{k}_contribution" for k in FACTORS]].copy()
        values.columns = FACTORS
        values["gross"] = data.gross_return
        values["net"] = data[NET]
        np.testing.assert_allclose(values[FACTORS].sum(axis=1), values.gross, rtol=0, atol=1e-9)
        segments.append(values)
    base, four = segments
    diff = four - base
    joined = pd.concat([v.add_prefix(p) for v, p in zip(
        [base, four, diff], ["base_", "four_", "diff_"])], axis=1).reset_index()
    assert joined.execution_date.iloc[1:].tolist() == joined.end_date.iloc[:-1].tolist()
    # 执行当日的交易费已从期初净值扣除，纳入区间末日的交易费。
    nav = (1 + perf[["index", "baseline", "research"]]).cumprod()
    window = nav.loc[joined.end_date].to_numpy() / nav.loc[joined.execution_date].to_numpy() - 1
    np.testing.assert_allclose(window[:, 1:], joined[["base_net", "four_net"]], rtol=0, atol=1e-9)
    joined["benchmark_net"] = window[:, 0]
    joined["low_positive"] = (joined.four_low_volatility > 0).astype(int)
    joined["win"] = (joined.diff_net > 0).astype(int)
    joined["loss"] = (joined.four_net < 0).astype(int)
    joined["front"] = joined.execution_date < "2021"
    joined["down"] = joined.benchmark_net < 0
    slices = {"all": joined, "down": joined[joined.down], "nonnegative": joined[~joined.down],
              "early": joined[joined.front], "late": joined[~joined.front]}
    rows = []
    for label, frame in slices.items():
        avgs = frame.drop(columns=["front", "down", "low_positive", "loss", "win"]).mean(numeric_only=True)
        rows.append(dict(period=label, n=len(frame), low_positive_count=int(frame.low_positive.sum()),
                         loss_count=int(frame.loss.sum()), win_count=int(frame.win.sum()),
                         base_compound=np.expm1(np.log1p(frame.base_net).sum()),
                         four_compound=np.expm1(np.log1p(frame.four_net).sum()),
                         base_sd=frame.base_net.std(), four_sd=frame.four_net.std(),
                         **avgs.to_dict()))
    summary = pd.DataFrame(rows)
    assert summary.n.tolist()[3:] == [36, 59]
    assert summary.n.iloc[1] + summary.n.iloc[2] == 95
    for data, name in [(joined, "holding_pairs"), (summary, "holding_summary")]:
        data.to_csv(review / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.12g")
    print(summary[["period", "n", "win_count", "loss_count", "low_positive_count",
                   "benchmark_net", "base_net", "four_net", "diff_net", "four_low_volatility"]].to_string(index=False))
    print("Maximum daily-to-period difference",
          np.max(np.abs(window[:, 1:] - joined[["base_net", "four_net"]].to_numpy())))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    args = parser.parse_args()
    audit(args.research, args.review)
