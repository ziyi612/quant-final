# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26", "pandas>=2.2", "scipy>=1.12", "statsmodels>=0.14.2",
#   "matplotlib>=3.8", "scikit-learn==1.8.0"
# ]
# ///
"""沪深多因子回测。安装上列依赖后在项目根目录运行 python run.py，无需联网获取行情。

python run.py --core-only         只复算沪深核心对照，输出 results_core/study_overview.csv
python run.py --cushion           按季度高点和市场广度调整风险，见 results_cushion/validation.json
python run.py --balanced          复验市值分组和每日广度触发，见 results_balanced/validation.json
python run.py --guarded           复验成交偏离的事前防护，见 results_guarded/validation.json
python run.py --joint             复验股票与黄金、国债共用风险预算，见 results_joint/validation.json
python run.py --net               复验股票交易成本、持仓和组合风险的联合约束，见 results_net/validation.json
python run.py --crossfit          复验按证券与年份隔离的学习排序，见 results_crossfit/validation.json
python run.py --rotation          复验独立选股、风格轮换与股基共用账户，见 results_rotation/validation.json
python run.py --resilience        复验财报与量价选股、逐日风控及异日交易，见 results_resilience/validation.json
python code/family_review.py      按默认目录读以上六项结果，检查重复比较和收益集中程度
python code/new_listings.py       只买校准结束后出现的新代码，复验更严格的成交限制
python code/guard_transfer.py -h   可选的韩国历史复验，另需 pyarrow 和指定版本的外部行情
python run.py --unified           复验沪深及创业板共用现金的组合，见 results_unified/validation.json
python run.py --sweep             复验股票账户的逆回购、佣金和结算压力，见 results_sweep/validation.json
python run.py --ownership         复验不同持有期浮盈比例和仓位恢复，见 results_ownership/validation.json
python run.py --dollars           复验美元账户、两组基金与交易压力，见 results_dollars/validation.json
python run.py --priority          复验股票优先买入、波动限价、ETF 退出额度及替代品种，见 results_priority/validation.json
python run.py --reserve           复验股票与黄金、国债基金的联合交易，见 results_reserve/validation.json
python run.py --inventory         复验旧仓约束、月中净交易和韩国样本，见 results_inventory/validation.json
python run.py --neighbors         复验近邻选股、月中调仓及六组境外选股对照，见 results_neighbors/validation.json
python run.py --intramonth        复验月中仓位触发、历史交接和跨市场表现，见 results_intramonth/validation.json
python run.py --breadth           复验两轮仓位调整、错日成交和跨市场表现，见 results_breadth/validation.json
python run.py --pressure          复验盘中抛压、振幅、换手与错日交易，见 results_pressure/validation.json
python run.py --regime            对比长短期广度，复算早期创业板、换股及成交压力，见 results_regime/overview.csv
python run.py --stability         检验风格权重与下行风险控制，按年份复算，见 results_stability/overview.csv
python run.py --generalization    对比六种选股和仓位组合，按不同年份建仓，见 results_generalization/overview.csv
python run.py --capacity-stress   仅复算 180 组规模和冲击情景，输出 results_capacity/capacity_stress_comparison.csv
python code/cohorts.py            比较不同建仓年份和剔除单年的结果
python code/turnover.py           检验降低换手的交易方法，分解仓位、持股、补买和费用影响
python code/persistence.py        逐段剔除检验趋势，比较沪市、深市主板与创业板的同口径结果
python code/persistence_forward.py 以相同的七个模型复算 2026 年三个股票池的 97 个共同交易日
python code/fill_risk.py          检查买单部分成交时的风险预算，比较跨库连续账户和独立建仓
python code/transfer_weights.py   只用其他股票池过去的完整年份估计权重，检查历史最优规则的后续排名
python run.py --with-figures      同时生成原课程图表
python run.py --legacy-limits     复核原报告的停牌估值和未复权昨收涨跌停口径
python -m unittest discover -s tests  检查关键边界和时序

沪市课程行情只在有成交时更新复权标记，停牌沿用最近一次成交估值。复牌后一次反映期间
权益调整和价格变化。suspension_marks.csv 记录旧算法出现非交易日价格变动的日期和复牌信息。
quote_discrepancies.csv 列出与历史库共同可比记录中，任一算法日收益差异超过 1 个百分点的观测。
两库对送股等事件处理可能不同。复牌日期及跨库比较只用于事后核对，不能用于调仓。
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
attribution_summary.csv 按日初实有持仓做逐日截面回归，分解各区间、自然年和最大回撤。
peer_increment 是剔除四个原有风格后的评分贡献。补买日内盈亏、交易费及截面外持仓单列。
各项按日初净值连接，合计为扣交易费后、扣产品费前的区间累计收益。详见 settlement_attribution.csv
和 followup_attribution.csv。每日回归系数用于事后解释，不参与选股。
outside_contributions.csv 逐股列出当月不再合格但尚未卖完的旧仓对区间收益的贡献。首日和
此后贡献合计为该股截面外损益。no_capacity_pnl 统计缺少完整成交额窗口时的子集，不能重复相加。
这些股票的日初权重可能因涨跌或卖出限制超过单股目标上限。
exit_comparison.csv 并列展示退出压力测试。original 要求 20 个交易日成交额均为正，halt_zero
仅在卖出不合格旧仓时把明确停牌日的成交额计零，same_start 从原年末持仓起只改变后续退出。
这是发现深市续持组合对个别旧仓敏感后追加的检验。结果应与 study_overview.csv 一起解读。
settlement_uncertainty.csv 和 transfer_uncertainty.csv 对沪深同一时段同步抽样，保留共同市场波动。
settlement_rolling.csv 逐月滚动比较连续 36 个月，窗口彼此重叠。settlement_omit_year.csv
从已有收益路径中依次剔除一年，用于检查单一年份的影响，期间不重新拟合或重置仓位。
timing_diagnostic.csv 固定选股组合，在首个成交日收盘后比较广度信号、滞后信号及事后等均值
和循环移位对照。该表不额外收取仓位调整成本，不可用移位结果挑选交易规则。
深市股票池将 000022 与 001872、000043 与 001914 分别视为同一只股票。按代码变更日期
衔接交易记录，同一只股票只出现一次，换代码时持仓和上市历史延续。
followup_comparison.csv 是深市后续检验。as_observed 保留当时有报价的股票，exclude_short_histories
排除 19 只历史不足的股票。为避免把集中缺报价当成退市，深市检验在 2026 年 6 月 2 日截止。
impact_comparison.csv 按第八讲的平方根冲击模型，分别模拟 5,000 万、1 亿和 3 亿元初始资金。
在每边 15 个基点基础上另加冲击成本。κ 取 0、0.5、1 作为压力假设，未用实盘成交估计。
history_comparison.csv 沿用同一规则和初始资金。archive 从 2005 年 2 月到 2014 年底，早于
原始数据。bridge 从 2015 年 1 月至 2016 年 1 月，部分日期与原预热期重叠，持仓连续，只列
累计回报。两地各自用同市场同成本的四因子策略作对照，上证综指仅用于说明同期市场表现。
history_coverage.csv 每月列出可用股票数，数量不足时保留原单股上限和空余现金。history_rolling.csv
和 history_uncertainty.csv 只使用 archive。history_events.csv 记录日初持仓绝对涨跌达到 50%
以及末次报价后归零的事件。history_stress.csv 固定原来每日的日初权重，分别去掉上述大涨的
贡献或按末价收回退出票，只改变当日收益并复利。该表仅用于归因，未重新模拟买卖。
risk_comparison.csv 是看到早期回撤后追加的防御性实验，所有时期都参与过研究。original 为原组合，
volatility 以 63 和 252 日历史波动率中较大值控制仓位。split 分别计算同向涨跌的风险上界。
inventory 先为受成交额度限制的旧仓留出预算。recheck 在收到首日卖款后再核对补买额度。
risk_rebalances.csv 中 planned_weight 是按卖出上限保留旧仓、尚未按可用现金缩量的仓位需求，
可能超过 100%。realized_weight 是实际成交后的股票仓位，realized_bound 用成交后持仓和原信号
窗口估计风险。18% 是事前预算，成交后可能超出，详见 over_budget_after_fills。
risk_matched.csv 按全期波动率将同一对照中的较高风险组合与现金混合，便于比较同样风险下的表现。
该表是事后分析，假设现金收益为零，未追加调仓费用。
continuity_comparison.csv 分别在 2016 年 2 月、2018 年 1 月及 2026 年 1 月比较四个起点。
continuous 从 2005 年 2 月延续资产和份额。wealth_only 保留总资产但空仓，weights_only 保留
持仓和现金比例但重设为 1 亿元，restart 从 1 亿元空仓开始。后三者均为分段假设，不计重设费用。
continuity_effects.csv 按两种改变顺序的平均值拆分资金规模及持仓影响，交互项已包含在内。
continuity_lifetime.csv 列示跨库复利和回撤，through 为 course 时统一截至 2025 年末，recent
包含各地最新日期。边界证券按同日市值换算复权份额，持仓明细见 continuity_positions.csv。
capacity_comparison.csv 检验大额账户的成交约束。origin 为 history 时从 2005 年连续运行，为
course 时从 2018 年重开，之后都延续至 2026 年。original 保留原组合，bounded 在主名单内
按可成交上下限分配，reserve 在主名单不足时允许原排名缓冲区补位。desired 为原策略仓位，
realized 为第二次成交当日收盘的实际仓位，mean_abs_gap 为两者平均绝对差。
capacity_paired.csv 每月从原连续账户相同的持仓和现金重放当次调仓，正的 gap_reduction
表示偏差缩小。逐月差额不可复利。capacity_paired_months.csv 列示两次成交与当月末净值。
capacity_uncertainty.csv 以连续 3、6、12 个月为块同步抽取沪深月份，并逐年剔除做对照。
95% 区间逐项报告，未校正整个研究过程的试验次数。近期月份过少，不估算区间。
以上仓位实验是观察历史后的探索，扣交易费，未计产品费和额外冲击成本。历史表现不能保证未来收益。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def core_study(project: Path, data: Path, output: Path):
    """直接按指定规则回放两个股票池，不读任何已有结果。"""
    import io
    import pandas as pd

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(project / "code"))
    from followup import study as later_study
    from research import DEFAULT_CONFIG
    from settlement import study_market
    from validate_results import overview_table

    output.mkdir(parents=True, exist_ok=True)
    print("Replaying core portfolios from offline inputs...", flush=True)
    sh = study_market(data, data/"auctions.npz", "sh", core_only=True)[0]
    sz = later_study(output, data, core_only=True).assign(market="sz")
    full = pd.concat([sh, sz], ignore_index=True)
    # 与完整流程读回中间表时保持同一输出精度。
    table = pd.read_csv(io.StringIO(full.to_csv(index=False, float_format="%.12g")))
    overview_table(output, DEFAULT_CONFIG, table)
    print("Core results use the original exit rule. For concentration and delayed exits, run the full study.")
    print(f"Core results saved to {(output / 'study_overview.csv').resolve()}")


def main() -> None:
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="覆盖默认研究参数的 JSON 文件")
    parser.add_argument("--data-dir", type=Path, help="含 market.npz 或原始课程宽表的目录")
    parser.add_argument("--benchmark-path", type=Path, help="可选的沪深 300 收盘价文件")
    parser.add_argument("--output-dir", type=Path, help="本地计算结果的保存目录")
    parser.add_argument("--core-only", action="store_true", help="仅回放默认规则的核心对照")
    parser.add_argument("--capacity-stress", action="store_true", help="只检验起始资金与冲击成本")
    parser.add_argument("--generalization", action="store_true", help="在三个股票池逐年重开账户，分解选股与仓位贡献")
    parser.add_argument("--stability", action="store_true", help="比较风格权重、尾部损失和交易成本")
    parser.add_argument("--balanced", action="store_true", help="按市值分组并每日检查市场广度，含错日和金价复验")
    parser.add_argument("--cushion", action="store_true", help="按账户实际损失和市场广度收缩风险，含错日和金价复验")
    parser.add_argument("--guarded", action="store_true", help="调仓、首次买入和补单前预留成交风险")
    parser.add_argument("--joint", action="store_true", help="股票与防御资产共用风险预算，含异期金价压力测试")
    parser.add_argument("--net", action="store_true", help="纯股票与现金账户，按交易费用、历史风险和流动性构建持仓")
    parser.add_argument("--crossfit", action="store_true", help="按证券分组，冻结 2020 年以后的模型权重")
    parser.add_argument("--rotation", action="store_true", help="比较风格轮换、股票与防御基金的联合配置")
    parser.add_argument("--resilience", action="store_true", help="固定新规则与两套原账户比较，隔离 2026 年")
    parser.add_argument("--unified", action="store_true", help="比较三市共用资金与等本金分账")
    parser.add_argument("--sweep", action="store_true", help="按资金实际可用时间复验逆回购和成交压力")
    parser.add_argument("--ownership", action="store_true", help="按不同持有期的估算盈亏调整仓位")
    parser.add_argument("--dollars", action="store_true", help="在两个互补美股池和合并股票池复验五种组合")
    parser.add_argument("--priority", action="store_true", help="验证股票优先、每次限价和基金可卖额")
    parser.add_argument("--reserve", action="store_true", help="对照留现金、固定比例和按风险分配黄金与国债基金")
    parser.add_argument("--inventory", action="store_true", help="检验旧仓约束、单向委托、异日交易和韩国样本")
    parser.add_argument("--neighbors", action="store_true", help="检验近邻选股、月度版本与跨市场表现")
    parser.add_argument("--intramonth", action="store_true", help="单账户按月中仓位差触发调仓")
    parser.add_argument("--breadth", action="store_true", help="复验风险上限与回补、错日调仓及外部市场")
    parser.add_argument("--pressure", action="store_true", help="隔离 2026 年，复验日内因子、交易约束和错位调仓")
    parser.add_argument("--regime", action="store_true", help="检验短期广度在不同趋势下的仓位和跨期表现")
    parser.add_argument("--with-figures", action="store_true")
    parser.add_argument("--legacy-limits", action="store_true")
    args = parser.parse_args()
    code = project / "code"
    output = args.output_dir or project / ("results_legacy" if args.legacy_limits else "results")
    python = [sys.executable, "-B"]
    data = args.data_dir or project / "data"
    experiments = (args.breadth, args.intramonth, args.neighbors, args.inventory, args.reserve, args.priority, args.dollars, args.ownership,
                   args.sweep, args.unified, args.resilience, args.rotation, args.crossfit, args.net, args.joint, args.guarded,
                   args.balanced, args.cushion)
    if any(experiments):
        if (sum(experiments) > 1 or args.pressure or args.regime
                or args.stability or args.generalization or args.core_only
                or args.capacity_stress or args.legacy_limits or args.with_figures or args.config or args.benchmark_path):
            parser.error("Choose one study with its fixed comparison settings")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        if args.balanced or args.cushion:
            from balanced_study import study
            rule = "balanced" if args.balanced else "cushion"
            study(data, args.output_dir or project/("results_"+rule), rule=rule)
        elif args.guarded:
            from joint_study import study
            study(data, args.output_dir or project/"results_guarded", trial="guarded")
        elif args.joint:
            from joint_study import study
            study(data, args.output_dir or project/"results_joint")
        elif args.net:
            from net_study import study
            study(data, args.output_dir or project/"results_net")
        elif args.crossfit:
            from crossfit_study import study
            study(data, args.output_dir or project/"results_crossfit")
        elif args.rotation:
            from rotation_study import study
            study(data, args.output_dir or project/"results_rotation")
        elif args.resilience:
            from resilience_study import study
            study(data, args.output_dir or project/"results_resilience")
        elif args.unified:
            from unified_study import study
            study(data, args.output_dir or project/"results_unified")
        elif args.sweep:
            from sweep_study import study
            study(data, args.output_dir or project/"results_sweep")
        elif args.ownership:
            from ownership_study import study
            study(data, args.output_dir or project/"results_ownership")
        elif args.dollars:
            from dollar_study import study
            study(data, args.output_dir or project/"results_dollars")
        elif args.priority:
            from priority_study import study
            study(data, args.output_dir or project/"results_priority")
        elif args.reserve:
            from reserve import study
            study(data, args.output_dir or project/"results_reserve")
        elif args.inventory:
            from inventory import study
            study(data, args.output_dir or project/"results_inventory")
        elif args.neighbors:
            from neighbors import study
            study(data, args.output_dir or project/"results_neighbors")
        elif args.intramonth:
            from intramonth import study
            study(data, args.output_dir or project/"results_intramonth")
        else:
            from breadth_study import study
            study(data, args.output_dir or project/"results_breadth")
        return
    if args.pressure:
        if (args.regime or args.stability or args.generalization or args.core_only or args.capacity_stress
                or args.legacy_limits or args.with_figures or args.config or args.benchmark_path):
            parser.error("--pressure uses fixed comparison settings")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        from pressure_study import study
        study(data, args.output_dir or project/"results_pressure")
        return
    if args.regime:
        if (args.stability or args.generalization or args.core_only or args.capacity_stress or args.legacy_limits
                or args.with_figures or args.config or args.benchmark_path):
            parser.error("--regime uses a separate fixed research protocol")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        from regime import study
        study(data, args.output_dir or project/"results_regime")
        return
    if args.stability:
        if (args.generalization or args.core_only or args.capacity_stress or args.legacy_limits
                or args.with_figures or args.config or args.benchmark_path):
            parser.error("--stability is a separate study with fixed settings")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        from stability import study
        study(data, args.output_dir or project/"results_stability")
        return
    if args.generalization:
        if (args.core_only or args.capacity_stress or args.legacy_limits or args.with_figures
                or args.config or args.benchmark_path):
            parser.error("--generalization uses fixed inputs and calendar rules")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        from generalization import study
        study(data, args.output_dir or project/"results_generalization")
        return
    if args.capacity_stress:
        if args.core_only or args.legacy_limits or args.with_figures or args.config or args.benchmark_path:
            parser.error("--capacity-stress is a separate fixed-calendar comparison")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(code))
        from capacity_stress import study as stress
        stress(args.output_dir or project/"results_capacity", data)
        return
    if args.config is None and args.data_dir is None and not args.legacy_limits:
        inputs = ["market.npz", "forward.npz", "transfer.npz", "auctions.npz", "followup.npz"]
        if not args.core_only:
            inputs.extend(["exit.npz", "history.npz"])
        for name in inputs:
            if not (data / name).is_file():
                raise FileNotFoundError(f"Missing input in the default study: {name}")
    if args.core_only:
        if args.legacy_limits or args.with_figures or args.config or args.benchmark_path:
            parser.error("--core-only uses the fixed comparison rules. Use the full run for custom studies.")
        core_study(project, data, args.output_dir or project/"results_core")
        return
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
    if summary.get("exit_input"):
        subprocess.run([*python, code / "liquidation.py", "check", output, data], check=True)
    if summary.get("history_input"):
        subprocess.run([*python, code / "history.py", "check", output, data / "history.npz", "--defer-audit"], check=True)
        for script in ("risk.py", "continuity.py", "capacity.py"):
            subprocess.run([*python, code / script, output, data], check=True)
    subprocess.run([*python, code / "validate_results.py", "--results", output, "--data-dir", data], check=True)
    if args.with_figures:
        subprocess.run([*python, code / "figures.py", "--results", output,
                        "--output", output / "figures"], check=True)
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
