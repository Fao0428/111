"""
绩效分析器 (Analyzers)
======================
借鉴 backtrader 的 Analyzer 设计：把"分年度收益(TimeReturn)""滚动夏普"
"回撤序列"等分析功能做成独立函数，与回测内核解耦——回测内核只产出净值与
日收益率，分析器按需调用。

对应 backtrader：TimeReturn、SharpeRatio、DrawDown 等 Analyzer。
本文件为自行实现，仅借鉴"分析器与内核解耦"的设计思想。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def yearly_returns(nav: pd.Series) -> pd.Series:
    """按自然年计算收益率（对应 backtrader TimeReturn，timeframe=Years）。"""
    out: dict[int, float] = {}
    for year, sub in nav.groupby(nav.index.year):
        if len(sub) < 2:
            continue
        out[int(year)] = float(sub.iloc[-1] / sub.iloc[0] - 1.0)
    return pd.Series(out).sort_index()


def yearly_table(nav: pd.Series, nav_bm: pd.Series) -> pd.DataFrame:
    """分年度收益对比表：策略 / 基准 / 超额。"""
    ys = yearly_returns(nav)
    yb = yearly_returns(nav_bm)
    df = pd.DataFrame({"策略收益": ys, "基准收益": yb})
    df["超额收益"] = df["策略收益"] - df["基准收益"]
    df.index.name = "年份"
    return df


def rolling_sharpe(returns: pd.Series, window: int = 252,
                   rf_annual: float = None) -> pd.Series:
    """滚动窗口夏普比率（年化）。"""
    rf_annual = config.RISK_FREE_ANNUAL if rf_annual is None else rf_annual
    rf_daily = (1 + rf_annual) ** (1 / config.TRADING_DAYS) - 1
    excess = returns - rf_daily
    roll_mean = excess.rolling(window).mean()
    roll_std = excess.rolling(window).std(ddof=0)
    sharpe = roll_mean / roll_std * np.sqrt(config.TRADING_DAYS)
    return sharpe.replace([np.inf, -np.inf], np.nan)


def drawdown_series(nav: pd.Series) -> pd.Series:
    """回撤序列（非正数）。"""
    return nav / nav.cummax() - 1.0
