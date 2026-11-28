"""
回测引擎 (Backtest Engine)
==========================
向量化事件回测内核（非静态页面）：
  - 把调仓日的目标权重前推填充为日频权重，并做 1 日错位(shfit)以杜绝前视偏差；
  - 按每日实际持仓计算组合收益，调仓日按换手率扣除单边交易成本；
  - 输出策略净值、基准净值（均在回测起点归一化到 1.0）、日收益率、换手率等。

回测结果随后送入 metrics 计算指标、送入 output 绘图。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from backtest import metrics
from backtest.broker import Broker


class BacktestResult:
    """打包回测产物，便于下游取用。"""
    def __init__(self):
        self.nav: pd.Series = None              # 策略净值（起点=1）
        self.nav_bm: pd.Series = None           # 基准净值（起点=1）
        self.returns: pd.Series = None          # 策略日收益率
        self.returns_bm: pd.Series = None       # 基准日收益率
        self.weights: pd.DataFrame = None       # 日频持仓权重
        self.turnover: pd.Series = None         # 每日换手率
        self.regime: pd.Series = None           # 日频市场状态
        self.holdings: list[dict] = None        # 调仓持仓明细


def run_backtest(prices: pd.DataFrame, benchmark: pd.Series,
                 weights: pd.DataFrame, regime: pd.Series,
                 holdings: list[dict], broker: Broker = None) -> BacktestResult:
    """
    prices / benchmark : 从 DATA_START 开始的全历史（含预热期）
    weights           : 调仓日目标权重（index=调仓日）
    regime            : 调仓日市场状态
    broker            : 交易成本模型；默认使用 config 中的佣金与滑点
    """
    broker = broker or Broker.default()
    # 交易窗口（含预热期数据仅用于计算，净值从 TRADE_START 起算）
    trade_dates = prices.loc[config.TRADE_START:config.TRADE_END].index

    # 日收益率（全历史）
    ret_all = prices.pct_change(fill_method=None)

    # --- 构造日频权重：调仓权重前推填充，再整体后移 1 日 ---
    w_daily = weights.reindex(trade_dates).ffill().fillna(0.0)
    w_daily = w_daily.shift(1).fillna(0.0)   # t 日收益用 t-1 日可知的权重

    # 对齐收益到交易窗口
    ret = ret_all.loc[trade_dates].reindex(columns=w_daily.columns).fillna(0.0)

    # --- 换手率与交易成本 ---
    w_prev = w_daily.shift(1).fillna(0.0)
    turnover = (w_daily - w_prev).abs().sum(axis=1) / 2.0
    # 交易成本由 Broker 统一给出（佣金 + 滑点），默认与旧版完全一致
    cost = turnover * broker.cost_rate()

    # --- 组合日收益 = 持仓收益 - 交易成本 ---
    port_ret = (w_daily * ret).sum(axis=1) - cost
    port_ret.name = "strategy"

    # --- 净值：起点归一化到 1.0 ---
    nav = (1.0 + port_ret).cumprod()
    # 强制起点为 1（第一日若全现金则为 1）
    nav = nav / nav.iloc[0] if nav.iloc[0] != 0 else nav

    # --- 基准净值 ---
    bm_ret_all = benchmark.pct_change(fill_method=None).fillna(0.0)
    bm_ret = bm_ret_all.loc[trade_dates]
    nav_bm = (1.0 + bm_ret).cumprod()
    nav_bm = nav_bm / nav_bm.iloc[0]

    # --- 日频市场状态（前推填充） ---
    regime_daily = regime.reindex(trade_dates).ffill()

    res = BacktestResult()
    res.nav = nav
    res.nav_bm = nav_bm
    res.returns = port_ret
    res.returns_bm = bm_ret
    res.weights = w_daily
    res.turnover = turnover
    res.regime = regime_daily
    res.holdings = holdings
    return res


def metrics_by_period(res: BacktestResult) -> dict:
    """分别计算全样本 / 样本内 / 样本外的指标，返回嵌套字典。"""
    def sub(s: pd.Series, start, end):
        return s.loc[start:end]

    periods = {
        "全样本": (config.TRADE_START, config.TRADE_END),
        "样本内": (config.TRADE_START, config.IN_SAMPLE_END),
        "样本外": (pd.Timestamp(config.IN_SAMPLE_END) + pd.Timedelta(days=1), config.TRADE_END),
    }
    out = {}
    for name, (s, e) in periods.items():
        nav = sub(res.nav, s, e)
        ret = sub(res.returns, s, e)
        nav_bm = sub(res.nav_bm, s, e)
        ret_bm = sub(res.returns_bm, s, e)
        # 归一化子区间起点为 1（便于看该区间自身收益）
        nav = nav / nav.iloc[0]
        nav_bm = nav_bm / nav_bm.iloc[0]
        out[name] = metrics.compute_metrics(nav, ret, nav_bm, ret_bm)
    return out
