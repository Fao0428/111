"""
因子计算 (Factor Computation)
=============================
输入：价格矩阵 prices (index=交易日, columns=资产代码, values=前复权收盘价)
输出：各因子的同维度面板 DataFrame

三个因子均为学术界公认的横截面异象，对应课程中的"多因子 / 资产定价"内容：

1. mom  —— 中期动量（Momentum）
   过去 MOM_LOOKBACK 个交易日的累计收益，但剔除最近 MOM_SKIP 个交易日。
   依据：Jegadeesh & Titman (1993)；剔除最近 1 个月是为规避 A 股显著的
   短期反转（short-term reversal）微观结构噪声。

2. vol  —— 低波动（Low Volatility）
   过去 VOL_WINDOW 个交易日日收益率的标准差（年化）。
   组合打分时取负值，代表"偏好低波动"。
   依据：低波动异象（Frazzini & Pedersen, 2014 等）—— 低波资产长期
   风险调整后收益更优。

3. trend —— 趋势强度（Trend Strength）
   当前价相对过去 TREND_WINDOW 日均线的偏离度：close / MA - 1。
   用于确认中期趋势方向，与动量互补。

所有因子在 t 日只使用 t 日及之前的数据，无前视偏差（look-ahead bias）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None)


def calc_momentum(prices: pd.DataFrame) -> pd.DataFrame:
    """中期动量：MOM_LOOKBACK 日收益，剔除最近 MOM_SKIP 日。"""
    lookback = config.MOM_LOOKBACK
    skip = config.MOM_SKIP
    # t 日的动量 = (t-skip 日收盘) / (t-skip-lookback 日收盘) - 1
    mom = prices.shift(skip) / prices.shift(skip + lookback) - 1.0
    return mom


def calc_volatility(prices: pd.DataFrame) -> pd.DataFrame:
    """过去 VOL_WINDOW 日的年化波动率。"""
    ret = _daily_returns(prices)
    vol = ret.rolling(config.VOL_WINDOW).std(ddof=0) * np.sqrt(config.TRADING_DAYS)
    return vol


def calc_trend(prices: pd.DataFrame) -> pd.DataFrame:
    """趋势强度：close / MA(TREND_WINDOW) - 1。"""
    ma = prices.rolling(config.TREND_WINDOW).mean()
    return prices / ma - 1.0


def build_factor_panel(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """一次性计算全部因子面板。"""
    return {
        "mom": calc_momentum(prices),
        "vol": calc_volatility(prices),
        "trend": calc_trend(prices),
    }
