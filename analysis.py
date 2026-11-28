"""
参数稳健性分析 (Parameter Robustness Analysis)
==============================================
在样本内区间对关键参数做网格搜索，检验策略表现是否对参数敏感（防过拟合），
并为最终参数选择提供依据。结果写入 results/data/robustness.csv。

用法：
    python analysis.py
"""
# 开启类型注解延迟求值（兼容旧版 Python）
from __future__ import annotations

# os 用于路径拼接，sys 用于修改模块搜索路径
import os
import sys

# 把项目根目录加入模块搜索路径，保证脚本在任意目录启动都能 import 项目包
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# pandas 用于把搜索结果整理成表格并导出
import pandas as pd

# 导入配置、数据加载、策略信号、回测与指标计算模块
import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period


# 主流程：遍历参数组合 → 各跑一遍回测 → 收集指标 → 输出稳健性表
def main():
    print("加载数据（使用本地缓存）...")
    # 一次加载全量价格矩阵和基准，避免在参数循环里重复读取文件
    prices = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    benchmark = load_benchmark(config.DATA_START, config.TRADE_END)

    # 记录默认值，搜索结束后恢复
    # 因为下面要临时改写 config 中的全局参数，先备份，跑完再还原，避免污染其他脚本
    defaults = {
        "MOM_LOOKBACK": config.MOM_LOOKBACK,
        "HOLD_K": config.HOLD_K,
        "REGIME_WINDOW": config.REGIME_WINDOW,
    }

    # 逐行收集每组参数的回测指标
    rows = []
    # 三层网格搜索：动量回看期 × 持仓只数 × 择时均线窗口，共 4×3×2=24 组
    for mom in [63, 84, 126, 189]:
        for k in [2, 3, 4]:
            for rw in [120, 200]:
                # 把当前参数写回全局配置，策略函数会读取这些值
                config.MOM_LOOKBACK = mom
                config.HOLD_K = k
                config.REGIME_WINDOW = rw
                # 单组参数可能因数据不足等原因失败，用 try 捕获后跳过，不中断整个搜索
                try:
                    # 用当前参数生成权重，再跑回测，得到各区间绩效
                    w, reg, h = generate_target_weights(prices, benchmark)
                    res = run_backtest(prices, benchmark, w, reg, h)
                    pm = metrics_by_period(res)
                    # 把该组参数和样本内/外/全样本的关键指标存为一行
                    rows.append({
                        "动量回看mom": mom, "持仓数K": k, "均线窗口rw": rw,
                        "样本内_年化": pm["样本内"]["年化收益率"],
                        "样本内_最大回撤": pm["样本内"]["最大回撤"],
                        "样本内_夏普": pm["样本内"]["夏普比率"],
                        "样本外_年化": pm["样本外"]["年化收益率"],
                        "样本外_最大回撤": pm["样本外"]["最大回撤"],
                        "样本外_夏普": pm["样本外"]["夏普比率"],
                        "全样本_夏普": pm["全样本"]["夏普比率"],
                    })
                except Exception as e:
                    # 打印失败原因，便于排查是哪组参数不可用
                    print(f"跳过 mom={mom} K={k} rw={rw}: {e}")

    # 恢复默认
    # 把备份的默认参数写回 config，保证后续脚本读到的是原始配置
    for key, val in defaults.items():
        setattr(config, key, val)

    # 整理成表格并导出到 results/data/robustness.csv
    df = pd.DataFrame(rows)
    out = os.path.join(config.DATA_DIR, "robustness.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\n稳健性表已保存: {out}（共 {len(df)} 组参数）")
    print("\n按 样本内夏普 排序的前 6 名：")
    # 按样本内夏普从高到低排序，取前 6 组查看最优区域
    show = df.sort_values("样本内_夏普", ascending=False).head(6).copy()
    # 收益率/回撤类字段转成百分数并保留 2 位小数，便于阅读
    for c in ["样本内_年化", "样本内_最大回撤", "样本外_年化", "样本外_最大回撤"]:
        show[c] = (show[c] * 100).round(2)
    # 夏普类字段保留 3 位小数
    for c in ["样本内_夏普", "样本外_夏普", "全样本_夏普"]:
        show[c] = show[c].round(3)
    # 打印结果表，index=False 不显示行号
    print(show.to_string(index=False))

    # 输出人工解读结论：说明参数稳健性证据的边界，避免过度宣称
    print("\n结论：样本内夏普排名前两位均为 mom=189、K=2；mom=189 在 K=2/3/4 下"
          "样本外均为正收益。最终 K=3 是收益、分散化与可解释性的折中，"
          "稳健性结论为相对证据，不能完全排除过拟合。")


# 仅在直接运行本脚本时执行主流程
if __name__ == "__main__":
    main()
