"""
绩效指标 (Performance Metrics)
==============================
基于策略净值与日收益率计算作业要求的全部指标：
  累计收益率、年化收益率、年化波动率、最大回撤、夏普比率、Calmar 比率；
  以及相对基准的超额收益与信息比率(IR)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _years(nav: pd.Series) -> float:
    return len(nav) / config.TRADING_DAYS


def cumulative_return(nav: pd.Series) -> float:
    return float(nav.iloc[-1] / nav.iloc[0] - 1.0)


def annualized_return(nav: pd.Series) -> float:
    yrs = _years(nav)
    if yrs <= 0:
        return np.nan
    return float(nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=0) * np.sqrt(config.TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, rf_annual: float = None) -> float:
    rf_annual = config.RISK_FREE_ANNUAL if rf_annual is None else rf_annual
    rf_daily = (1 + rf_annual) ** (1 / config.TRADING_DAYS) - 1
    excess = returns - rf_daily
    vol = returns.std(ddof=0)
    if vol == 0 or np.isnan(vol):
        return np.nan
    return float(excess.mean() / vol * np.sqrt(config.TRADING_DAYS))


def max_drawdown(nav: pd.Series) -> tuple[float, pd.Series]:
    """返回 (最大回撤值, 回撤序列)。最大回撤为非正数（如 -0.3 表示回撤 30%）。"""
    peak = nav.cummax()
    drawdown = nav / peak - 1.0
    return float(drawdown.min()), drawdown


def calmar_ratio(nav: pd.Series) -> float:
    ann = annualized_return(nav)
    mdd, _ = max_drawdown(nav)
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    return float(ann / abs(mdd))


def excess_return(nav: pd.Series, nav_bm: pd.Series) -> float:
    """策略累计收益 - 基准累计收益（区间内）。"""
    return cumulative_return(nav) - cumulative_return(nav_bm)


def information_ratio(returns: pd.Series, returns_bm: pd.Series) -> float:
    """年化超额收益 / 跟踪误差。"""
    diff = returns - returns_bm
    te = diff.std(ddof=0)
    if te == 0 or np.isnan(te):
        return np.nan
    return float(diff.mean() / te * np.sqrt(config.TRADING_DAYS))


def compute_metrics(nav: pd.Series, returns: pd.Series,
                    nav_bm: pd.Series = None, returns_bm: pd.Series = None,
                    rf_annual: float = None) -> dict:
    """汇总单期（如全样本/样本内/样本外）的指标表。"""
    mdd, _ = max_drawdown(nav)
    out = {
        "累计收益率": cumulative_return(nav),
        "年化收益率": annualized_return(nav),
        "年化波动率": annualized_volatility(returns),
        "最大回撤": mdd,
        "夏普比率": sharpe_ratio(returns, rf_annual),
        "Calmar比率": calmar_ratio(nav),
    }
    if nav_bm is not None and returns_bm is not None:
        out["基准累计收益"] = cumulative_return(nav_bm)
        out["基准年化收益"] = annualized_return(nav_bm)
        out["超额收益(累计)"] = excess_return(nav, nav_bm)
        out["信息比率IR"] = information_ratio(returns, returns_bm)
    return out
