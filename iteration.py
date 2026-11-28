"""
参数与信号迭代实验 (Iteration Experiments)
==========================================
在基线策略之外做两类迭代检验，结果写入 results/data/iteration.csv：

  1) 成本敏感性：在 0.1% 佣金之上叠加不同滑点(0/5/10/20 bps)，
     检验策略收益是否只是"零成本假设"的幻觉；
  2) 持仓权重信号迭代：对比 等权(equal) 与 波动率倒数加权(inv_vol)。

用法：
    python iteration.py
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period
from backtest.broker import Broker, CommissionModel, SlippageModel


def _row(name: str, setting: str, pm: dict, avg_turnover: float) -> dict:
    return {
        "实验": name,
        "设定": setting,
        "全样本_年化": pm["全样本"]["年化收益率"],
        "全样本_夏普": pm["全样本"]["夏普比率"],
        "样本外_年化": pm["样本外"]["年化收益率"],
        "样本外_最大回撤": pm["样本外"]["最大回撤"],
        "样本外_夏普": pm["样本外"]["夏普比率"],
        "平均换手率": avg_turnover,
    }


def main():
    print("加载数据（使用本地缓存）...")
    prices = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    benchmark = load_benchmark(config.DATA_START, config.TRADE_END)

    rows = []

    # 基线权重固定为等权，便于成本实验只改变成本一个变量
    config.WEIGHT_SCHEME = "equal"
    w, reg, h = generate_target_weights(prices, benchmark)

    # 1) 成本敏感性
    print("\n[1/2] 成本敏感性（佣金 0.1% + 不同滑点）...")
    for bps in [0, 5, 10, 20]:
        broker = Broker(CommissionModel(config.ONE_WAY_COST), SlippageModel(bps))
        res = run_backtest(prices, benchmark, w, reg, h, broker=broker)
        pm = metrics_by_period(res)
        at = res.turnover[res.turnover > 0].mean()
        rows.append(_row("成本敏感性", f"滑点 {bps} bps", pm, at))
        print(f"  滑点 {bps:>2} bps: 样本外年化 {pm['样本外']['年化收益率']*100:5.2f}%  "
              f"夏普 {pm['样本外']['夏普比率']:.3f}")

    # 2) 信号迭代：等权 vs 波动率倒数加权
    print("\n[2/2] 持仓权重信号迭代...")
    for scheme in ["equal", "inv_vol"]:
        config.WEIGHT_SCHEME = scheme
        w2, reg2, h2 = generate_target_weights(prices, benchmark)
        res2 = run_backtest(prices, benchmark, w2, reg2, h2)
        pm2 = metrics_by_period(res2)
        at2 = res2.turnover[res2.turnover > 0].mean()
        label = "等权 equal" if scheme == "equal" else "波动率倒数加权 inv_vol"
        rows.append(_row("信号迭代", label, pm2, at2))
        print(f"  {label}: 样本外年化 {pm2['样本外']['年化收益率']*100:5.2f}%  "
              f"夏普 {pm2['样本外']['夏普比率']:.3f}")
    config.WEIGHT_SCHEME = "equal"  # 恢复默认，避免影响其他脚本

    df = pd.DataFrame(rows)
    out = os.path.join(config.DATA_DIR, "iteration.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n迭代实验结果已保存: {out}")

    show = df.copy()
    for c in ["全样本_年化", "样本外_年化", "样本外_最大回撤", "平均换手率"]:
        show[c] = (show[c] * 100).round(2)
    for c in ["全样本_夏普", "样本外_夏普"]:
        show[c] = show[c].round(3)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
