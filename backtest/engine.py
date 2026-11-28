"""
回测引擎 (Backtest Engine)
==========================
向量化事件回测内核（非静态页面）：
  - 把调仓日的目标权重前推填充为日频权重，并做 EXEC_LAG 日错位(shift)以避免使用未来信息；
  - 按每日实际持仓计算组合收益，调仓日按换手率扣除单边交易成本；
  - 输出策略净值、基准净值（均在回测起点归一化到 1.0）、日收益率、换手率等。

回测结果随后送入 metrics 计算指标、送入 output 绘图。
"""
from __future__ import annotations  # 延迟解析类型注解，允许注解里直接写尚未定义的类名

import numpy as np   # 数值计算：这里主要用 nan 等常量
import pandas as pd  # 时间序列与表格：Series / DataFrame / pct_change 等

import config                       # 项目全局配置（回测起止日期、交易日数、样本内终点等）
from backtest import metrics        # 绩效指标计算模块，用于分区间汇总指标
from backtest.broker import Broker  # 交易成本模型（佣金 + 滑点）


class BacktestResult:
    """打包回测产物，便于下游取用。"""
    def __init__(self):
        # 先全部初始化为空，等 run_backtest 算完后逐项赋值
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
    broker = broker or Broker.default()  # 未传入成本模型时，用 config 中默认的佣金率与滑点
    # 交易窗口（含预热期数据仅用于计算，净值从 TRADE_START 起算）
    trade_dates = prices.loc[config.TRADE_START:config.TRADE_END].index  # 截取回测区间内的全部交易日，作为统一时间轴

    # 日收益率（全历史）
    ret_all = prices.pct_change(fill_method=None)  # 逐日简单收益率；fill_method=None 表示不填补缺失价，避免造出假收益

    # --- 构造日频权重：调仓权重前推填充，再整体后移 1 日 ---
    w_daily = weights.reindex(trade_dates).ffill().fillna(0.0)  # 对齐到每个交易日并前向填充：两个调仓日之间沿用上次的目标权重；开头无权重处视为空仓
    # 后移 EXEC_LAG 日：t 日收盘后才得到信号，最快只能 t+1 日成交，所以 t 日收益仍用 t-1 日权重
    w_daily = w_daily.shift(config.EXEC_LAG).fillna(0.0)

    # 对齐收益到交易窗口
    ret = ret_all.loc[trade_dates].reindex(columns=w_daily.columns).fillna(0.0)  # 只取回测区间收益，并按权重列顺序对齐资产；缺失收益按 0 处理

    # --- 换手率与交易成本 ---
    # 把"现金"也当作一个资产列参与换手计算：现金权重 = 1 - 各风险资产权重之和。
    # 若只算资产列，从空仓（100% 现金）首次建仓时，现金减少的那部分没有被计入，
    # 会把首次建仓的单边换手率低估一半（100% 买入被算成 50%）。
    w_with_cash = w_daily.copy()  # 复制一份，避免污染下游使用的 w_daily（不含现金列）
    w_with_cash["__CASH__"] = 1.0 - w_daily.sum(axis=1)  # 隐含现金仓位：资产没占满的部分
    w_prev = w_with_cash.shift(1).fillna(0.0)  # 昨日持仓（含现金）；回测首日视为空仓
    turnover = (w_with_cash - w_prev).abs().sum(axis=1) / 2.0  # 单边换手率：含现金后各仓位变动绝对值之和的一半
    turnover.iloc[0] = 0.0  # 回测首日不产生真实交易，避免把初始状态误算成一次换手
    # 交易成本由 Broker 统一给出（佣金 + 滑点），默认与旧版完全一致
    cost = turnover * broker.cost_rate()  # 成本 = 单边换手率 × 单位换手成本率

    # --- 组合日收益 = 持仓收益 - 交易成本 ---
    port_ret = (w_daily * ret).sum(axis=1) - cost  # 权重×各资产日收益后横向加总，再扣掉当日交易成本
    port_ret.name = "strategy"  # 命名，便于后续拼接/绘图时区分策略与基准

    # --- 净值：起点归一化到 1.0 ---
    nav = (1.0 + port_ret).cumprod()  # 日收益逐日复利累乘，得到净值曲线
    # 强制起点为 1（第一日若全现金则为 1）
    nav = nav / nav.iloc[0] if nav.iloc[0] != 0 else nav  # 除以首日净值做归一化；若首值为 0 则原样返回（防止除零）

    # --- 基准净值 ---
    bm_ret_all = benchmark.pct_change(fill_method=None).fillna(0.0)  # 基准指数逐日收益率，首日等缺失收益补 0
    bm_ret = bm_ret_all.loc[trade_dates]  # 对齐到与策略相同的交易日区间
    nav_bm = (1.0 + bm_ret).cumprod()  # 基准收益同样复利累乘成净值
    nav_bm = nav_bm / nav_bm.iloc[0]  # 基准净值也归一化到起点 1.0，方便与策略直接比较

    # --- 日频市场状态（前推填充） ---
    regime_daily = regime.reindex(trade_dates).ffill()  # 调仓日的市场状态前向填充到每一天，供绘图/分析使用

    res = BacktestResult()  # 创建结果容器
    res.nav = nav  # 填入策略净值
    res.nav_bm = nav_bm  # 填入基准净值
    res.returns = port_ret  # 填入策略日收益率（已扣成本）
    res.returns_bm = bm_ret  # 填入基准日收益率
    res.weights = w_daily  # 填入日频权重（已滞后 1 日）
    res.turnover = turnover  # 填入每日换手率
    res.regime = regime_daily  # 填入日频市场状态
    res.holdings = holdings  # 填入调仓持仓明细
    return res  # 返回打包好的回测结果


def metrics_by_period(res: BacktestResult) -> dict:
    """分别计算全样本 / 样本内 / 样本外的指标，返回嵌套字典。"""
    def sub(s: pd.Series, start, end):
        return s.loc[start:end]  # 小工具：按日期区间切片（闭区间）

    periods = {
        "全样本": (config.TRADE_START, config.TRADE_END),  # 全区间：整个回测窗口
        "样本内": (config.TRADE_START, config.IN_SAMPLE_END),  # 样本内：用于参数拟合的区间
        "样本外": (pd.Timestamp(config.IN_SAMPLE_END) + pd.Timedelta(days=1), config.TRADE_END),  # 样本外：紧接样本内结束日之后一天开始
    }
    out = {}  # 存放三个区间各自的指标字典
    for name, (s, e) in periods.items():  # 逐个区间遍历
        nav = sub(res.nav, s, e)  # 取该区间的策略净值
        ret = sub(res.returns, s, e)  # 取该区间的策略日收益
        nav_bm = sub(res.nav_bm, s, e)  # 取该区间的基准净值
        ret_bm = sub(res.returns_bm, s, e)  # 取该区间的基准日收益
        # 归一化子区间起点为 1（便于看该区间自身收益）
        nav = nav / nav.iloc[0]  # 策略净值按区间首日重新归一
        nav_bm = nav_bm / nav_bm.iloc[0]  # 基准净值按区间首日重新归一
        out[name] = metrics.compute_metrics(nav, ret, nav_bm, ret_bm)  # 交给 metrics 统一算出该区间全部指标
    return out  # 返回 {"全样本": {...}, "样本内": {...}, "样本外": {...}}
