"""用一分钟合并的连续成交与逐笔成交复算同一批交易。python run.py --minute。

沿用 order_window 所有证券、信号、成本、参与率、账户日历和两日至五日委托逻辑。
使用新行情，持仓和现金从头演算。另按 bar_execution.cent_bounds 排除触及取整至分的
涨跌停价的区间，保留原有缓冲。2026 年 7 月 6 日起按变更后的主板风险警示股限幅。
第一段从 2022 年初至 2026 年 9 月
原始样本结束，按 minute_inputs 将一分钟记录组合为五分钟。完整一天 48 段，开盘
前的竞价、14:58 和之后的成交不计，午前午后各先观察一段。第二段为此后 49 个交易日，
只用已核对的逐笔记录重建每个可能执行日的连续竞价。逐笔开收盘时间及版本见 tick_session。
2026 年 11 月起部分科创板分钟数据的量和额存在数量级问题，不用于第二段结算。
两段之间沿用旧账户库存，不能把最后几周当作独立留出。其他限制和压力假设同
bar_execution 与 order_window。均价仅为代理，不能据此保证真实成交率。

python code/minute_study.py CACHE --pack 由固定版本的原始报价重建精简包，加 --fetch
下载缺少的原始文件。独立的事后质量核对见 minute_check。复算后可执行
python code/order_review.py --source results_minute --output results_minute_review
python code/cash_protection.py --intraday results_minute --output results_minute_funded
"""
from __future__ import annotations

import argparse
from pathlib import Path

import minute_inputs
import order_window


def run(data, cache, output, *, fetch=False, pack=False):
    if cache is None:
        if fetch or pack:
            raise ValueError("Full archive required for rebuilding")
        market = minute_inputs.read(data)
    else:
        market = minute_inputs.load(data, cache, fetch, pack)
    result = order_window.finish(order_window.trials(market, data), output)
    if pack:
        minute_inputs.pack(market, data)
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--output", type=Path, default=root/"results_minute")
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.data, args.cache, args.output, fetch=args.fetch, pack=args.pack)
