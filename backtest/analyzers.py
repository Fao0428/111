"""
绩效分析器 (Analyzers)
======================
借鉴 backtrader 的 Analyzer 设计：把"分年度收益(TimeReturn)""滚动夏普"
"回撤序列"等分析功能做成独立函数，与回测内核解耦——回测内核只产出净值与
日收益率，分析器按需调用。

对应 backtrader：TimeReturn、SharpeRatio、DrawDown 等 Analyzer。
本文件为自行实现，仅借鉴"分析器与内核解耦"的设计思想。
"""
from __future__ import annotations  # 延迟解析类型注解，兼容旧版本 Python

import numpy as np   # 数值计算：inf、nan、sqrt 等
import pandas as pd  # 时间序列：Series / DataFrame / rolling 等

import config  # 全局配置：无风险利率、每年交易日数


def yearly_returns(nav: pd.Series) -> pd.Series:
    """按自然年计算收益率（对应 backtrader TimeReturn，timeframe=Years）。"""
    out: dict[int, float] = {}  # 用"年份 → 收益率"的字典暂存结果
    for year, sub in nav.groupby(nav.index.year):  # 按日期中的年份分组，逐组取出该年的净值子序列
        if len(sub) < 2:  # 不足两个观测点则无法算收益率（如只交易了 1 天）
            continue  # 跳过该年
        out[int(year)] = float(sub.iloc[-1] / sub.iloc[0] - 1.0)  # 该年收益 = 年末净值 / 年初净值 - 1
    return pd.Series(out).sort_index()  # 转成以年份为索引的 Series，并按年份升序排列


def yearly_table(nav: pd.Series, nav_bm: pd.Series) -> pd.DataFrame:
    """分年度收益对比表：策略 / 基准 / 超额。"""
    ys = yearly_returns(nav)  # 策略各年收益
    yb = yearly_returns(nav_bm)  # 基准各年收益
    df = pd.DataFrame({"策略收益": ys, "基准收益": yb})  # 两列拼成对比表（索引为年份，自动对齐）
    df["超额收益"] = df["策略收益"] - df["基准收益"]  # 新增一列：策略减基准的年度超额
    df.index.name = "年份"  # 给索引起个名字，输出更易读
    return df  # 返回年度对比表


def rolling_sharpe(returns: pd.Series, window: int = 252,
                   rf_annual: float = None) -> pd.Series:
    """滚动窗口夏普比率（年化）。"""
    rf_annual = config.RISK_FREE_ANNUAL if rf_annual is None else rf_annual  # 未指定则取配置中的年化无风险利率
    rf_daily = (1 + rf_annual) ** (1 / config.TRADING_DAYS) - 1  # 年化无风险利率折算为等效日利率
    excess = returns - rf_daily  # 每日超额收益（策略日收益 - 无风险日收益）
    roll_mean = excess.rolling(window).mean()  # 滚动窗口内的日均超额收益
    roll_std = excess.rolling(window).std(ddof=0)  # 滚动窗口内的超额收益标准差
    sharpe = roll_mean / roll_std * np.sqrt(config.TRADING_DAYS)  # 滚动夏普并按 √交易日数年化
    return sharpe.replace([np.inf, -np.inf], np.nan)  # 窗口内标准差为 0 会产生 ±inf，统一替换成缺失值


def drawdown_series(nav: pd.Series) -> pd.Series:
    """回撤序列（非正数）。"""
    return nav / nav.cummax() - 1.0  # 每日净值相对历史最高点的回撤比例，恒 ≤ 0
