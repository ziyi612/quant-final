# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26", "pandas>=2.2", "scipy>=1.12", "statsmodels>=0.14.2",
#   "matplotlib>=3.8"
# ]
# ///
"""沪市多因子回测。安装上列依赖后在项目根目录运行 python run.py，无需联网获取行情。

python run.py --with-figures      同时生成原课程图表
python run.py --legacy-limits     复核原报告中按未复权昨收判断涨跌停的对照
python -m unittest discover -s tests  检查关键边界和时序

performance_metrics.csv 包含所有策略和成本情景。research_iv_capacity 是相同成交约束
下的四因子对照，peer 是市值分组模型，peer_breadth 另加市场广度仓位控制。
validation_samples.csv 分开列出早期样本和拆分股票池。forward_baskets.csv 是年末篮子
的后续持有检验，期间没有重新选股。历史比较已经用于研究，不是独立的收益承诺。
"""
import argparse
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
    research = [*python, code / "research.py", "--output-dir", output]
    for flag, value in (("--config", args.config), ("--data-dir", args.data_dir),
                        ("--benchmark-path", args.benchmark_path)):
        if value is not None:
            research.extend([flag, value])
    if args.legacy_limits:
        research.append("--legacy-limits")
    subprocess.run(research, check=True)
    subprocess.run([*python, code / "validate_results.py", "--results", output], check=True)
    if args.with_figures:
        subprocess.run([*python, code / "figures.py", "--results", output,
                        "--output", output / "figures"], check=True)
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
