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
from __future__ import annotations  # 延迟解析类型注解，可直接使用 dict[str, ...] 等新语法

# 数值计算（开方等）与表格处理依赖
import numpy as np
import pandas as pd

# 全局参数：各因子窗口长度、年化交易日数等
import config


def _daily_returns(prices: pd.DataFrame) -> pd.DataFrame:  # 计算每只资产的日收益率
    return prices.pct_change(fill_method=None)  # 相邻两日价格的变化率；fill_method=None 禁止自动填补缺失值，避免凭空造出收益


def calc_momentum(prices: pd.DataFrame) -> pd.DataFrame:  # 中期动量因子
    """中期动量：MOM_LOOKBACK 日收益，剔除最近 MOM_SKIP 日。"""
    lookback = config.MOM_LOOKBACK  # 回看窗口长度（约 9 个月）
    skip = config.MOM_SKIP  # 需要跳过的最近交易日数（约 1 个月，规避短期反转）
    # t 日的动量 = (t-skip 日收盘) / (t-skip-lookback 日收盘) - 1
    mom = prices.shift(skip) / prices.shift(skip + lookback) - 1.0  # shift(n)=取 n 个交易日前的价格；两价相除减 1 得区间累计收益
    return mom  # 返回与输入同形状的动量面板


def calc_volatility(prices: pd.DataFrame) -> pd.DataFrame:  # 波动率因子
    """过去 VOL_WINDOW 日的年化波动率。"""
    ret = _daily_returns(prices)  # 先算每日收益率
    vol = ret.rolling(config.VOL_WINDOW).std(ddof=0) * np.sqrt(config.TRADING_DAYS)  # 滚动窗口求标准差，再乘 √244 年化；ddof=0 为总体标准差
    return vol  # 返回年化波动率面板（数值越小表示越“稳”）


def calc_trend(prices: pd.DataFrame) -> pd.DataFrame:  # 趋势强度因子
    """趋势强度：close / MA(TREND_WINDOW) - 1。"""
    ma = prices.rolling(config.TREND_WINDOW).mean()  # 过去 N 日收盘价的移动平均线
    return prices / ma - 1.0  # 现价相对均线的偏离度：大于 0 表示站在均线上方（趋势偏强）


def build_factor_panel(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:  # 统一入口：一次算完三个因子
    """一次性计算全部因子面板。"""
    return {
        "mom": calc_momentum(prices),  # 动量因子
        "vol": calc_volatility(prices),  # 波动率因子
        "trend": calc_trend(prices),  # 趋势因子
    }
