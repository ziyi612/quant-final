# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26", "pandas>=2.2", "scipy>=1.12", "statsmodels>=0.14.2",
#   "matplotlib>=3.8"
# ]
# ///
"""沪深多因子回测。安装上列依赖后在项目根目录运行 python run.py，无需联网获取行情。

python run.py --with-figures      同时生成原课程图表
python run.py --legacy-limits     复核原报告中按未复权昨收判断涨跌停的对照
python -m unittest discover -s tests  检查关键边界和时序

默认先看 study_overview.csv，比较同样执行规则下的两地净收益。measure 指明是年度复合收益
还是短期累计收益。candidate_net 扣交易费，产品费另列，csi300_price 为不含红利的价格指数。
performance_metrics.csv 是沪市原始收盘定金额对照。research_iv_capacity 是相同成交约束
下的四因子对照，peer 是市值分组模型，peer_breadth 另加市场广度仓位控制。
validation_samples.csv 分开列出早期样本和拆分股票池。forward_baskets.csv 是年末篮子
的后续持有检验，期间没有重新选股。默认配置另运行 execution_comparison.csv 中的按月换股检验。
course 为 2018 至 2025 年，earlier 为 2016 年 2 月至 2017 年底。carry 延续年末资产和缓冲状态，
cash 从空仓和初始资金重新建仓。沪市两种起点都在 2026 年 6 月 4 日截止，只报告区间回报。
close_target 用成交收盘价定金额，signal_units 用前一日份额并允许结算时缩量，staged 先在开盘
卖出再按可用资金下收盘买单。默认还以同样的规则检验深市主板，见 transfer_comparison.csv。
settlement_comparison.csv 另列现金到账后再下单的两日成交检验，next_open 在第二个交易日开盘补买，
next_close 在收盘补买。settlement_decomposition.csv 以四组对照分解选股和仓位的收益差异。
settlement_uncertainty.csv 和 transfer_uncertainty.csv 对沪深同一时段同步抽样，保留共同市场波动。
followup_comparison.csv 是深市后续检验。as_observed 保留当时有报价的股票，exclude_short_histories
排除 19 只历史不足的股票。为避免把集中缺报价当成退市，深市检验在 2026 年 6 月 2 日截止。
历史比较已用于研究，不能据此保证未来表现。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="覆盖默认研究参数的 JSON 文件")
    parser.add_argument("--data-dir", type=Path, help="含 market.npz 或原始课程宽表的目录")
    parser.add_argument("--benchmark-path", type=Path, help="可选的沪深 300 收盘价文件")
    parser.add_argument("--output-dir", type=Path, help="本地计算结果的保存目录")
    parser.add_argument("--with-figures", action="store_true")
    parser.add_argument("--legacy-limits", action="store_true")
    args = parser.parse_args()
    code = project / "code"
    output = args.output_dir or project / ("results_legacy" if args.legacy_limits else "results")
    python = [sys.executable, "-B"]
    data = args.data_dir or project / "data"
    if args.config is None and args.data_dir is None and not args.legacy_limits:
        for name in ("market.npz", "forward.npz", "transfer.npz", "auctions.npz", "followup.npz"):
            if not (data / name).is_file():
                raise FileNotFoundError(f"Missing input in the default study: {name}")
    research = [*python, code / "research.py", "--output-dir", output]
    for flag, value in (("--config", args.config), ("--data-dir", args.data_dir),
                        ("--benchmark-path", args.benchmark_path)):
        if value is not None:
            research.extend([flag, value])
    if args.legacy_limits:
        research.append("--legacy-limits")
    subprocess.run(research, check=True)
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    if summary["replication_expected"]:
        subprocess.run([*python, code / "replication.py", *research[len(python)+1:]], check=True)
    else:
        print("Fixed-calendar rotation checks skipped for legacy or nonmatching data/settings.")
    if summary.get("transfer_input"):
        subprocess.run([*python, code / "transfer.py", "check", output, data / "transfer.npz",
                        data / "market.npz"], check=True)
    if summary.get("settlement_input"):
        subprocess.run([*python, code / "settlement.py", "check", output, data,
                        data / "auctions.npz"], check=True)
    if summary.get("followup_input"):
        subprocess.run([*python, code / "followup.py", "check", output, data], check=True)
    subprocess.run([*python, code / "validate_results.py", "--results", output], check=True)
    if args.with_figures:
        subprocess.run([*python, code / "figures.py", "--results", output,
                        "--output", output / "figures"], check=True)
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
