"""
绩效指标 (Performance Metrics)
==============================
基于策略净值与日收益率计算作业要求的全部指标：
  累计收益率、年化收益率、年化波动率、最大回撤、夏普比率、Calmar 比率；
  以及相对基准的超额收益与信息比率(IR)。
"""
from __future__ import annotations  # 延迟解析类型注解，兼容旧版本 Python

import numpy as np   # 数值计算：sqrt、nan 等
import pandas as pd  # 时间序列：Series 等

import config  # 全局配置：每年交易日数、无风险利率等


def _years(nav: pd.Series) -> float:
    # 年数应按"收益区间数"算：N 个净值点之间只有 N-1 段收益，故用 (len-1)/每年交易日数
    return (len(nav) - 1) / config.TRADING_DAYS


def cumulative_return(nav: pd.Series) -> float:
    return float(nav.iloc[-1] / nav.iloc[0] - 1.0)  # 累计收益率 = 末期净值 / 期初净值 - 1


def annualized_return(nav: pd.Series) -> float:
    yrs = _years(nav)  # 先估算区间年数
    if yrs <= 0:  # 防御：样本为空时无法年化
        return np.nan  # 返回缺失值
    return float(nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0  # 几何年化：(期末/期初)^(1/年数) - 1


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=0) * np.sqrt(config.TRADING_DAYS))  # 日波动率(ddof=0，总体口径) × √交易日数 → 年化波动率


def sharpe_ratio(returns: pd.Series, rf_annual: float = None) -> float:
    rf_annual = config.RISK_FREE_ANNUAL if rf_annual is None else rf_annual  # 未指定则用配置里的年化无风险利率
    rf_daily = (1 + rf_annual) ** (1 / config.TRADING_DAYS) - 1  # 把年化无风险利率折算成等效日利率（复利口径）
    excess = returns - rf_daily  # 每日超额收益 = 策略日收益 - 无风险日收益
    vol = returns.std(ddof=0)  # 日收益标准差，作为风险度量
    if vol == 0 or np.isnan(vol):  # 波动为 0 或无数据时，夏普无意义
        return np.nan  # 返回缺失值，避免除零
    return float(excess.mean() / vol * np.sqrt(config.TRADING_DAYS))  # (日均超额 / 日波动) × √交易日数 → 年化夏普


def max_drawdown(nav: pd.Series) -> tuple[float, pd.Series]:
    """返回 (最大回撤值, 回撤序列)。最大回撤为非正数（如 -0.3 表示回撤 30%）。"""
    peak = nav.cummax()  # 历史最高净值序列（滚动最大值）
    drawdown = nav / peak - 1.0  # 每日相对历史高点的回撤幅度，恒 ≤ 0
    return float(drawdown.min()), drawdown  # 返回最深回撤值（负数）及整条回撤曲线


def calmar_ratio(nav: pd.Series) -> float:
    ann = annualized_return(nav)  # 分子：年化收益率
    mdd, _ = max_drawdown(nav)  # 分母：最大回撤（负数）
    if mdd == 0 or np.isnan(mdd):  # 无回撤或数据缺失时无法计算
        return np.nan  # 返回缺失值
    return float(ann / abs(mdd))  # Calmar = 年化收益 / 最大回撤绝对值，衡量单位回撤换来的收益


def excess_return(nav: pd.Series, nav_bm: pd.Series) -> float:
    """策略累计收益 - 基准累计收益（区间内）。"""
    return cumulative_return(nav) - cumulative_return(nav_bm)  # 两个累计收益率直接相减，得到区间超额收益


def information_ratio(returns: pd.Series, returns_bm: pd.Series) -> float:
    """年化超额收益 / 跟踪误差。"""
    diff = returns - returns_bm  # 每日相对基准的超额收益序列
    te = diff.std(ddof=0)  # 跟踪误差：超额收益的标准差（日频口径）
    if te == 0 or np.isnan(te):  # 跟踪误差为 0 或缺失时无意义
        return np.nan  # 返回缺失值，避免除零
    return float(diff.mean() / te * np.sqrt(config.TRADING_DAYS))  # (日均超额 / 跟踪误差) × √交易日数 → 年化 IR


def compute_metrics(nav: pd.Series, returns: pd.Series,
                    nav_bm: pd.Series = None, returns_bm: pd.Series = None,
                    rf_annual: float = None) -> dict:
    """汇总单期（如全样本/样本内/样本外）的指标表。"""
    mdd, _ = max_drawdown(nav)  # 先算出最大回撤值，下面表格要用
    out = {  # 组装指标字典（键为中文指标名，方便直接展示）
        "累计收益率": cumulative_return(nav),  # 区间累计涨幅
        "年化收益率": annualized_return(nav),  # 折算到每年的复合收益
        "年化波动率": annualized_volatility(returns),  # 收益的波动程度
        "最大回撤": mdd,  # 区间内从高点到低点的最大跌幅
        "夏普比率": sharpe_ratio(returns, rf_annual),  # 单位风险的超额收益
        "Calmar比率": calmar_ratio(nav),  # 年化收益 / 最大回撤
    }
    if nav_bm is not None and returns_bm is not None:  # 只有提供了基准数据才补充相对指标
        out["基准累计收益"] = cumulative_return(nav_bm)  # 基准区间涨幅
        out["基准年化收益"] = annualized_return(nav_bm)  # 基准年化收益
        out["超额收益(累计)"] = excess_return(nav, nav_bm)  # 策略相对基准的累计超额
        out["信息比率IR"] = information_ratio(returns, returns_bm)  # 超额收益的稳定性（年化）
    return out  # 返回本期完整指标表
