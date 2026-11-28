"""
量化交易系统 —— 主入口
======================
用法（在项目根目录执行）：
    python run.py

流程：
    数据接入 → 策略信号 → 回测引擎 → 指标计算 → 图表与报告数据输出
所有产物保存在 results/ 下。
"""
from __future__ import annotations

import os
import sys

# 确保项目根目录在 sys.path 中（无论从哪里启动）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import json
import pandas as pd

import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period
from backtest import analyzers
from output.plotting import make_all_figures


def _fmt_pct(x):
    return f"{x*100:.2f}%" if pd.notna(x) else "NA"


def _fmt(x, digits=3):
    return f"{x:.{digits}f}" if pd.notna(x) else "NA"


def main():
    print("=" * 64)
    print("量化交易系统：多因子资产轮动 + 市场择时")
    print("=" * 64)

    # 1) 数据接入
    print("\n[1/4] 数据接入：拉取资产池与基准行情 ...")
    prices = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    benchmark = load_benchmark(config.DATA_START, config.TRADE_END)
    print(f"  资产价格矩阵: {prices.shape}, 区间 {prices.index.min().date()} ~ {prices.index.max().date()}")

    # 2) 策略信号
    print("\n[2/4] 策略信号：计算因子、生成目标权重 ...")
    weights, regime, holdings = generate_target_weights(prices, benchmark)
    print(f"  调仓次数: {len(weights)} 次, 风险开关分布: {regime.value_counts().to_dict()}")

    # 3) 回测
    print("\n[3/4] 回测引擎：运行向量回测 ...")
    res = run_backtest(prices, benchmark, weights, regime, holdings)
    print(f"  策略期末净值: {res.nav.iloc[-1]:.4f}, 基准期末净值: {res.nav_bm.iloc[-1]:.4f}")
    avg_turnover = res.turnover[res.turnover > 0].mean()
    print(f"  调仓日平均换手率: {avg_turnover*100:.2f}%")

    # 数值自检：净值不应出现 NaN 或非正值，否则说明权重/收益率对齐有误
    assert not res.nav.isna().any(), "净值出现 NaN，请检查权重与收益对齐"
    assert (res.nav > 0).all(), "净值出现非正值，请检查成本或收益计算"

    # 4) 指标 + 图表
    print("\n[4/4] 输出：计算指标、绘制图表 ...")
    period_metrics = metrics_by_period(res)
    rows = []
    for period, m in period_metrics.items():
        row = {"区间": period}
        row.update(m)
        rows.append(row)
    metrics_df = pd.DataFrame(rows).set_index("区间")

    # 打印指标表
    print("\n" + "-" * 64)
    print("绩效指标表（策略 vs 基准）")
    print("-" * 64)
    display = metrics_df.copy()
    for col in ["累计收益率", "年化收益率", "年化波动率", "最大回撤",
                "基准累计收益", "基准年化收益", "超额收益(累计)"]:
        if col in display:
            display[col] = display[col].map(_fmt_pct)
    for col in ["夏普比率", "Calmar比率", "信息比率IR"]:
        if col in display:
            display[col] = display[col].map(lambda x: _fmt(x, 3))
    print(display.to_string())

    # 保存指标表
    metrics_csv = os.path.join(config.DATA_DIR, "metrics.csv")
    metrics_df.to_csv(metrics_csv, encoding="utf-8-sig")
    print(f"\n指标表已保存: {metrics_csv}")

    # 保存持仓明细（便于报告标注关键买卖点）
    holdings_records = []
    for h in holdings:
        for hh in h["holds"]:
            holdings_records.append({
                "date": h["date"].strftime("%Y-%m-%d"),
                "regime": h["regime"],
                "code": hh["code"], "name": hh["name"],
                "weight": hh["weight"], "score": hh["score"],
            })
    holdings_df = pd.DataFrame(holdings_records)
    holdings_csv = os.path.join(config.DATA_DIR, "holdings.csv")
    holdings_df.to_csv(holdings_csv, index=False, encoding="utf-8-sig")
    print(f"持仓明细已保存: {holdings_csv}")

    # 分析器：分年度收益（借鉴 backtrader TimeReturn 的独立分析器设计）
    yearly = analyzers.yearly_table(res.nav, res.nav_bm)
    yearly_csv = os.path.join(config.DATA_DIR, "yearly_returns.csv")
    yearly.to_csv(yearly_csv, encoding="utf-8-sig")
    print(f"分年度收益已保存: {yearly_csv}")

    # 绘图
    figs = make_all_figures(res)
    for name, p in figs.items():
        print(f"图表已生成: {p}")

    # 保存汇总 JSON（报告撰写用）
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
        "rebalance_count": int(len(weights)),
        "risk_days": int((res.regime == "risk_on").sum()),
        "defensive_days": int((res.regime == "risk_off").sum()),
        "avg_turnover": float(avg_turnover),
        "metrics": {p: {k: (None if pd.isna(v) else float(v)) for k, v in m.items()}
                    for p, m in period_metrics.items()},
    }
    with open(os.path.join(config.DATA_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n全部完成。产物位于 results/ 目录。")
    return res, metrics_df, figs


if __name__ == "__main__":
    main()
