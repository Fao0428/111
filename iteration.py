"""
参数与信号迭代实验 (Iteration Experiments)
==========================================
在基线策略之外做三类迭代检验，结果写入 results/data/iteration.csv：

  1) 成本敏感性：在 0.1% 佣金之上叠加不同滑点(0/5/10/20 bps)，
     检验策略收益是否只是"零成本假设"的幻觉；
  2) 持仓权重信号迭代：对比 等权(equal) 与 波动率倒数加权(inv_vol)；
  3) 执行滞后敏感性：对比 EXEC_LAG=1（次日成交）与 2（再次日成交），
     量化"当日收盘成交"假设带来的乐观偏差。

用法：
    python iteration.py
"""
# 开启类型注解延迟求值（兼容旧版 Python）
from __future__ import annotations

# os 用于路径拼接，sys 用于修改模块搜索路径
import os
import sys

# 把项目根目录加入模块搜索路径，保证脚本在任意目录启动都能 import 项目包
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# pandas 用于汇总实验结果并导出表格
import pandas as pd

# 导入配置、数据加载、策略信号、回测引擎；以及券商成本模型（佣金/滑点）
import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period
from backtest.broker import Broker, CommissionModel, SlippageModel


# 把一个实验的结果整理成一行记录（统一字段，方便最后拼成 DataFrame）
def _row(name: str, setting: str, pm: dict, avg_turnover: float) -> dict:
    return {
        "实验": name,                              # 实验类别：成本敏感性 / 信号迭代
        "设定": setting,                           # 该行对应的具体设定（滑点值或权重方案）
        "全样本_年化": pm["全样本"]["年化收益率"],
        "全样本_夏普": pm["全样本"]["夏普比率"],
        "样本外_年化": pm["样本外"]["年化收益率"],
        "样本外_最大回撤": pm["样本外"]["最大回撤"],
        "样本外_夏普": pm["样本外"]["夏普比率"],
        "平均换手率": avg_turnover,
    }


# 主流程：先做成本敏感性，再做权重方案对比，最后统一输出
def main():
    print("加载数据（使用本地缓存）...")
    # 一次加载行情和基准，供所有实验复用
    prices = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    benchmark = load_benchmark(config.DATA_START, config.TRADE_END)

    # 收集所有实验的结果行
    rows = []

    # 基线权重固定为等权，便于成本实验只改变成本一个变量
    # 控制变量法：权重方案不变，只改成本，才能看出成本对收益的净影响
    config.WEIGHT_SCHEME = "equal"
    w, reg, h = generate_target_weights(prices, benchmark)

    # 1) 成本敏感性
    print("\n[1/3] 成本敏感性（佣金 0.1% + 不同滑点）...")
    # 依次叠加 0/5/10/20 个基点的滑点，越往后交易摩擦越大
    for bps in [0, 5, 10, 20]:
        # 构造券商模型：佣金按单边 0.1%，滑点按当前 bps
        broker = Broker(CommissionModel(config.ONE_WAY_COST), SlippageModel(bps))
        # 使用同一套目标权重和券商模型跑回测，保证只改变成本变量
        res = run_backtest(prices, benchmark, w, reg, h, broker=broker)
        pm = metrics_by_period(res)
        # 只统计调仓日的平均换手率，忽略不交易的 0 值
        at = res.turnover[res.turnover > 0].mean()
        rows.append(_row("成本敏感性", f"滑点 {bps} bps", pm, at))
        # 打印该滑点下的样本外年化与夏普，实时观察成本侵蚀程度
        print(f"  滑点 {bps:>2} bps: 样本外年化 {pm['样本外']['年化收益率']*100:5.2f}%  "
              f"夏普 {pm['样本外']['夏普比率']:.3f}")

    # 2) 信号迭代：等权 vs 波动率倒数加权
    print("\n[2/3] 持仓权重信号迭代...")
    # 依次测试两种持仓权重方案
    for scheme in ["equal", "inv_vol"]:
        # 先改全局配置中的权重方案，策略函数据此决定单只资产配多少权重
        config.WEIGHT_SCHEME = scheme
        # 重新生成权重并回测（权重方案变了，目标权重也会变）
        w2, reg2, h2 = generate_target_weights(prices, benchmark)
        res2 = run_backtest(prices, benchmark, w2, reg2, h2)
        pm2 = metrics_by_period(res2)
        at2 = res2.turnover[res2.turnover > 0].mean()
        # 把英文方案名转成中文标签，便于报告展示
        label = "等权 equal" if scheme == "equal" else "波动率倒数加权 inv_vol"
        rows.append(_row("信号迭代", label, pm2, at2))
        # 打印该方案的样本外绩效
        print(f"  {label}: 样本外年化 {pm2['样本外']['年化收益率']*100:5.2f}%  "
              f"夏普 {pm2['样本外']['夏普比率']:.3f}")
    config.WEIGHT_SCHEME = "equal"  # 恢复默认，避免影响其他脚本

    # 3) 执行滞后敏感性：只改"成交延迟"，其余参数全部固定
    print("\n[3/3] 执行滞后敏感性（1 日 vs 2 日）...")
    default_lag = config.EXEC_LAG  # 记录默认滞后天数，跑完恢复
    for lag in [1, 2]:  # 1=次日成交（基线）；2=再推迟一个交易日，作为更保守的假设
        config.EXEC_LAG = lag  # 回测引擎读取该配置决定权重后移几天
        res3 = run_backtest(prices, benchmark, w, reg, h)  # 同一套权重，只改变执行时点
        pm3 = metrics_by_period(res3)  # 计算各区间指标
        at3 = res3.turnover[res3.turnover > 0].mean()  # 平均换手率
        rows.append(_row("执行滞后敏感性", f"滞后 {lag} 个交易日", pm3, at3))  # 记录一行
        print(f"  滞后 {lag} 日: 样本外年化 {pm3['样本外']['年化收益率']*100:5.2f}%  "
              f"夏普 {pm3['样本外']['夏普比率']:.3f}")
    config.EXEC_LAG = default_lag  # 恢复默认配置

    # 汇总所有实验行并导出 CSV
    df = pd.DataFrame(rows)
    out = os.path.join(config.DATA_DIR, "iteration.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n迭代实验结果已保存: {out}")

    # 打印前先复制一份，把比例类字段转成百分数、比率类保留 3 位小数
    show = df.copy()
    for c in ["全样本_年化", "样本外_年化", "样本外_最大回撤", "平均换手率"]:
        show[c] = (show[c] * 100).round(2)
    for c in ["全样本_夏普", "样本外_夏普"]:
        show[c] = show[c].round(3)
    # 控制台打印完整实验对比表
    print(show.to_string(index=False))


# 仅在直接运行本脚本时执行主流程
if __name__ == "__main__":
    main()
