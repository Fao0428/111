"""
量化交易系统 —— 主入口
======================
用法（在项目根目录执行）：
    python run.py

流程：
    数据接入 → 策略信号 → 回测引擎 → 指标计算 → 图表与报告数据输出
所有产物保存在 results/ 下。
"""
# 开启类型注解延迟求值，避免旧版 Python 对新式类型写法报错
from __future__ import annotations

# os 用于路径拼接，sys 用于修改模块搜索路径
import os
import sys

# 确保项目根目录在 sys.path 中（无论从哪里启动）
# 这样即使在别的目录下执行脚本，也能正确 import 项目内的 config、data、backtest 等包
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# json 用于写汇总文件；pandas 用于表格型数据处理
import json
import pandas as pd

# 导入本项目各模块：配置、数据加载、策略信号、回测引擎、分析器、绘图
import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period
from backtest import analyzers
from output.plotting import make_all_figures


# 把小数值格式化成百分比字符串，例如 0.1234 → "12.34%"；缺失值（NaN）显示为 NA
def _fmt_pct(x):
    return f"{x*100:.2f}%" if pd.notna(x) else "NA"


# 通用数值格式化：保留 digits 位小数；缺失值显示为 NA
def _fmt(x, digits=3):
    return f"{x:.{digits}f}" if pd.notna(x) else "NA"


# 主流程：串联"数据 → 信号 → 回测 → 指标 → 图表/报告数据"整条流水线
def main():
    # 打印标题分隔线，方便在控制台定位各阶段输出
    print("=" * 64)
    print("量化交易系统：多因子资产轮动 + 市场择时")
    print("=" * 64)

    # 1) 数据接入
    print("\n[1/4] 数据接入：拉取资产池与基准行情 ...")
    # 按资产池的代码列表，拉取从 DATA_START 到 TRADE_END 的日行情，拼成"日期×资产"的价格矩阵
    prices = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    # 单独加载基准（沪深300ETF）的价格序列，用于择时和业绩对比
    benchmark = load_benchmark(config.DATA_START, config.TRADE_END)
    # 打印矩阵形状与数据实际起止日期，便于核对是否缺数据
    print(f"  资产价格矩阵: {prices.shape}, 区间 {prices.index.min().date()} ~ {prices.index.max().date()}")

    # 2) 策略信号
    print("\n[2/4] 策略信号：计算因子、生成目标权重 ...")
    # 返回三样东西：每个调仓日的目标权重 weights、每日市场状态 regime、每期持仓明细 holdings
    weights, regime, holdings = generate_target_weights(prices, benchmark)
    # 打印调仓次数和风险开关（risk_on/risk_off）的天数分布
    print(f"  调仓次数: {len(weights)} 次, 风险开关分布: {regime.value_counts().to_dict()}")

    # 3) 回测
    print("\n[3/4] 回测引擎：运行向量回测 ...")
    # 用历史行情 + 事先算好的目标权重/状态，回测出策略净值、基准净值、换手率等结果
    res = run_backtest(prices, benchmark, weights, regime, holdings)
    # 打印策略与基准的期末净值（初始净值 1.0 时的倍数）
    print(f"  策略期末净值: {res.nav.iloc[-1]:.4f}, 基准期末净值: {res.nav_bm.iloc[-1]:.4f}")
    # 只统计真正发生调仓的日子（换手率>0），求平均换手率
    avg_turnover = res.turnover[res.turnover > 0].mean()
    print(f"  调仓日平均换手率: {avg_turnover*100:.2f}%")

    # 数值自检：净值不应出现 NaN 或非正值，否则说明权重/收益率对齐有误
    # assert 断言：条件不成立会直接抛错，提醒此处数据算错了
    assert not res.nav.isna().any(), "净值出现 NaN，请检查权重与收益对齐"
    assert (res.nav > 0).all(), "净值出现非正值，请检查成本或收益计算"

    # 4) 指标 + 图表
    print("\n[4/4] 输出：计算指标、绘制图表 ...")
    # 按 样本内/样本外/全样本 三个区间分别计算年化、夏普、最大回撤等绩效指标
    period_metrics = metrics_by_period(res)
    # 把字典形式的指标整理成二维表格行，后续便于转 DataFrame 和导出 CSV
    rows = []
    for period, m in period_metrics.items():
        # 每行第一个字段是区间名（样本内/样本外/全样本）
        row = {"区间": period}
        # 把该区间的所有指标字段合并进当前行
        row.update(m)
        rows.append(row)
    # 转成 DataFrame，并用"区间"作索引，形成规整的绩效表
    metrics_df = pd.DataFrame(rows).set_index("区间")

    # 打印指标表
    print("\n" + "-" * 64)
    print("绩效指标表（策略 vs 基准）")
    print("-" * 64)
    # 复制一份用于显示，避免改动原始指标表（原始值稍后还要导出 CSV）
    display = metrics_df.copy()
    # 收益率类指标按百分比格式展示，更直观
    for col in ["累计收益率", "年化收益率", "年化波动率", "最大回撤",
                "基准累计收益", "基准年化收益", "超额收益(累计)"]:
        if col in display:
            display[col] = display[col].map(_fmt_pct)
    # 比率类指标保留 3 位小数展示
    for col in ["夏普比率", "Calmar比率", "信息比率IR"]:
        if col in display:
            display[col] = display[col].map(lambda x: _fmt(x, 3))
    # to_string() 让表格在控制台对齐输出
    print(display.to_string())

    # 保存指标表
    # 结果放 results/data/metrics.csv，utf-8-sig 带 BOM，用 Excel 打开中文不乱码
    metrics_csv = os.path.join(config.DATA_DIR, "metrics.csv")
    metrics_df.to_csv(metrics_csv, encoding="utf-8-sig")
    print(f"\n指标表已保存: {metrics_csv}")

    # 保存持仓明细（便于报告标注关键买卖点）
    # 把"每期持仓"这种嵌套结构拍平成一行一条（日期、状态、代码、名称、权重、得分）
    holdings_records = []
    for h in holdings:
        for hh in h["holds"]:
            holdings_records.append({
                "date": h["date"].strftime("%Y-%m-%d"),
                "regime": h["regime"],
                "code": hh["code"], "name": hh["name"],
                "weight": hh["weight"], "score": hh["score"],
            })
    # 转为表格并导出，index=False 表示不把行号写进 CSV
    holdings_df = pd.DataFrame(holdings_records)
    holdings_csv = os.path.join(config.DATA_DIR, "holdings.csv")
    holdings_df.to_csv(holdings_csv, index=False, encoding="utf-8-sig")
    print(f"持仓明细已保存: {holdings_csv}")

    # 分析器：分年度收益（借鉴 backtrader TimeReturn 的独立分析器设计）
    # 对比策略和基准每年的收益率，导出便于报告做年度归因
    yearly = analyzers.yearly_table(res.nav, res.nav_bm)
    yearly_csv = os.path.join(config.DATA_DIR, "yearly_returns.csv")
    yearly.to_csv(yearly_csv, encoding="utf-8-sig")
    print(f"分年度收益已保存: {yearly_csv}")

    # 绘图
    # 一次性生成净值曲线、回撤等全部图表，返回 {图名: 文件路径} 映射
    figs = make_all_figures(res)
    for name, p in figs.items():
        print(f"图表已生成: {p}")

    # 保存汇总 JSON（报告撰写用）
    # 把本次回测的配置参数和关键指标打包，方便报告引用与结果复现核对
    summary = {
        "universe": config.UNIVERSE,
        "benchmark": config.BENCHMARK,
        "benchmark_name": config.BENCHMARK_NAME,
        "trade_start": config.TRADE_START,
        "trade_end": config.TRADE_END,
        "in_sample_end": config.IN_SAMPLE_END,
        "params": {
            "MOM_LOOKBACK": config.MOM_LOOKBACK, "MOM_SKIP": config.MOM_SKIP,
            "VOL_WINDOW": config.VOL_WINDOW, "TREND_WINDOW": config.TREND_WINDOW,
            "HOLD_K": config.HOLD_K, "REGIME_WINDOW": config.REGIME_WINDOW,
            "ONE_WAY_COST": config.ONE_WAY_COST,
            "SLIPPAGE_BPS": config.SLIPPAGE_BPS,
            "WEIGHT_SCHEME": config.WEIGHT_SCHEME,
            "FACTOR_WEIGHTS": config.FACTOR_WEIGHTS,
            "DEFENSIVE_ASSETS": config.DEFENSIVE_ASSETS,
        },
        "rebalance_count": int(len(weights)),   # 调仓次数
        "risk_days": int((res.regime == "risk_on").sum()),       # 进攻状态天数
        "defensive_days": int((res.regime == "risk_off").sum()),  # 防御状态天数
        "avg_turnover": float(avg_turnover),    # 平均换手率
        # 各区间指标转成普通 float；NaN 转成 None，因为标准 JSON 不支持 NaN
        "metrics": {p: {k: (None if pd.isna(v) else float(v)) for k, v in m.items()}
                    for p, m in period_metrics.items()},
    }
    # 写 JSON：ensure_ascii=False 保留中文，indent=2 缩进美观
    with open(os.path.join(config.DATA_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n全部完成。产物位于 results/ 目录。")
    # 返回结果对象、指标表和图表路径，供交互式环境进一步分析
    return res, metrics_df, figs


# 只有直接运行 python run.py 时才执行主流程；被其他脚本 import 时不自动运行
if __name__ == "__main__":
    main()
