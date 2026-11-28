"""
策略/信号层 (Strategy & Signal Layer)
=====================================
根据因子面板，在每个调仓日生成目标持仓权重。

流程（每个调仓日 t）：
1. 确定可投资产（上市满 MIN_HISTORY 个交易日 + 当日有报价）；
2. 市场择时：基准收盘价 > 其 REGIME_WINDOW 日均线 → risk_on，否则 risk_off；
3. 横截面 z-score 标准化三个因子，按 FACTOR_WEIGHTS 线性加权得综合得分；
   （波动率因子取负号后参与打分，即偏好低波）
4. risk_on：在全部可投资产中选得分前 HOLD_K 只，等权；
   risk_off：仅在防御资产池 DEFENSIVE_ASSETS 中选前 DEFENSIVE_K 只，等权；
   若无合格资产 → 空仓（持有现金，收益 0）。

输出：
- weights : DataFrame (index=调仓日, columns=资产代码) 目标权重
- regime  : Series (index=调仓日) 'risk_on' / 'risk_off'
- holdings: list[dict] 每次调仓的持仓明细，用于报告标注关键买卖点
"""
from __future__ import annotations  # 延迟解析类型注解，可直接使用 dict[str, ...] 等新语法

# numpy 用于开方、无穷值判断等；pandas 用于面板数据运算
import numpy as np
import pandas as pd

# 全局配置（因子参数、持仓只数、权重方式等）
import config
# 因子计算模块（动量/波动率/趋势）
from strategy import factors


def _monthly_rebalance_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:  # 找出每个月的第一个交易日
    """取区间内每月第一个交易日作为调仓日。"""
    s = pd.Series(idx, index=idx)  # 把日期索引包装成 Series（值与索引都是日期），便于分组
    first_days = s.groupby([idx.year, idx.month]).first()  # 按“年、月”分组后取每组第一个值，即该月首个交易日
    return pd.DatetimeIndex(first_days.values)  # 转回 DatetimeIndex 返回


def _cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:  # 在每一行（每个调仓日）内部做标准化
    """横截面（每行即每个调仓日）做 z-score 标准化。"""
    mean = df.mean(axis=1)  # 每行（同一天所有资产）的均值
    std = df.std(axis=1, ddof=0)  # 每行的标准差；ddof=0 表示总体标准差
    z = df.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)  # (值-均值)/标准差；标准差为 0 时替换成 NaN，避免除以 0
    return z.fillna(0.0)  # 无法计算的位置填 0（视为中性分），保证结果里没有 NaN


def _eligible_mask(prices: pd.DataFrame, rebal_dates: pd.DatetimeIndex) -> pd.DataFrame:  # 生成“某调仓日哪些资产可投”的布尔表
    """可投资产矩阵：调仓日 t 时，资产 c 上市满 MIN_HISTORY 日且 t 日报价非空。"""
    # 截至每个调仓日，每只资产的有效历史长度
    valid_count = prices.notna().cumsum()  # 有报价记 1、无报价记 0 后逐日累加 → 累计有效交易日数
    mask = valid_count.loc[rebal_dates] >= config.MIN_HISTORY  # 累计有效交易日达到 MIN_HISTORY 才算“上市够久”
    # 当日必须有报价
    mask = mask & prices.loc[rebal_dates].notna()  # 再与“当日有报价”取交集，两个条件都满足才可投
    return mask  # 返回 调仓日 × 资产 的布尔矩阵


def _regime(benchmark: pd.Series, rebal_dates: pd.DatetimeIndex) -> pd.Series:  # 判断每个调仓日的市场状态
    """市场状态：基准收盘 > 其 N 日均线 → risk_on，否则 risk_off。"""
    ma = benchmark.rolling(config.REGIME_WINDOW).mean()  # 基准的 N 日（约 200 日）移动平均线
    is_risk_on = benchmark > ma  # 收盘价在均线上方视为风险偏好
    regime_s = is_risk_on.loc[rebal_dates].map(lambda x: "risk_on" if x else "risk_off")  # 只取调仓日，把 True/False 映射成文字标签
    return regime_s  # 返回调仓日对应的市场状态序列


def generate_target_weights(
    prices: pd.DataFrame,
    benchmark: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:  # 输出（目标权重表, 市场状态序列, 调仓明细）
    """
    生成目标权重、市场状态与持仓记录。
    prices / benchmark 都应从 DATA_START 开始，以保证因子与均线有足够预热。
    """
    # 调仓日限制在实际交易区间内
    trade_idx = prices.loc[config.TRADE_START:config.TRADE_END].index  # 取回测建仓区间内的全部交易日
    rebal_dates = _monthly_rebalance_dates(trade_idx)  # 从中挑出每月首个交易日作为调仓日

    # 因子面板（全历史），只取调仓日截面
    panel = factors.build_factor_panel(prices)  # 用全历史价格计算三因子（包含预热期，保证调仓日因子有值）
    mom = panel["mom"].loc[rebal_dates]  # 只保留调仓日那几行（动量）
    vol = panel["vol"].loc[rebal_dates]  # 只保留调仓日那几行（波动率）
    trend = panel["trend"].loc[rebal_dates]  # 只保留调仓日那几行（趋势）

    # 低波 = 波动率的相反数
    neg_vol = -vol  # 取负号：波动率越低得分越高，从而在打分中偏好低波资产

    eligible = _eligible_mask(prices, rebal_dates)  # 可投资产布尔矩阵
    regime_s = _regime(benchmark, rebal_dates)  # 每个调仓日的市场状态

    # 横截面 z-score（仅在可投资产上计算）
    def masked_z(f: pd.DataFrame) -> pd.DataFrame:  # 内部小函数：先屏蔽不合格资产，再做标准化
        f_masked = f.where(eligible)  # eligible 为 False 的位置置为 NaN，不参与统计
        return _cross_sectional_zscore(f_masked)  # 标准化后缺失值会被填 0

    z_mom = masked_z(mom)  # 动量的标准化得分
    z_vol = masked_z(neg_vol)  # 低波的标准化得分
    z_trend = masked_z(trend)  # 趋势的标准化得分

    w = config.FACTOR_WEIGHTS  # 三个因子的权重配置
    score = w["mom"] * z_mom + w["vol"] * z_vol + w["trend"] * z_trend  # 按权重线性加权，得到综合得分

    weights = pd.DataFrame(0.0, index=rebal_dates, columns=prices.columns)  # 目标权重表，先全填 0（0 表示不持有）
    holdings: list[dict] = []  # 记录每次调仓的明细，供报告标注买卖点

    for t in rebal_dates:  # 逐个调仓日做决策
        state = regime_s.loc[t]  # 该调仓日的市场状态
        if state == "risk_on":  # 风险偏好：在全市场选股
            candidates = eligible.columns[eligible.loc[t]]  # 当天所有可投资产
            k = config.HOLD_K  # 持有综合得分最高的 K 只
        else:  # 风险厌恶：只在防御资产池中选
            candidates = [c for c in config.DEFENSIVE_ASSETS if c in eligible.columns and eligible.loc[t, c]]  # 防御资产里当天可投的那些
            k = config.DEFENSIVE_K  # 防御状态下持有只数

        if len(candidates) == 0:  # 一个合格资产都没有
            # 无合格资产 → 空仓（现金）
            holdings.append({"date": t, "regime": state, "holds": []})  # 记录一次空仓
            continue  # 跳过选股，该日权重保持 0

        ranked = score.loc[t, candidates].sort_values(ascending=False)  # 候选资产按综合得分从高到低排序
        chosen = ranked.head(k).index.tolist()  # 取前 k 只作为本期持仓

        # 权重方式：等权(equal) / 波动率倒数加权(inv_vol，信号迭代实验)
        if config.WEIGHT_SCHEME == "inv_vol":  # 实验分支：按波动率倒数分配权重
            vols = vol.loc[t, chosen].astype(float)  # 选中资产当天的波动率
            inv = 1.0 / vols.replace(0.0, np.nan)  # 取倒数；波动率为 0 视作缺失，避免除以 0
            inv = inv.replace([np.inf, -np.inf], np.nan)  # 无穷大也视作缺失
            if inv.notna().sum() == 0:  # 所有资产的波动率都缺失
                # 全部缺失波动率 → 退回等权，避免丢资产
                w_map = {c: 1.0 / len(chosen) for c in chosen}  # 等权：每只 1/k
            else:  # 至少有一只资产有有效波动率
                # 个别资产波动率缺失时用有效资产的均值填补，保证不丢持仓
                inv = inv.fillna(inv.mean())  # 用有效倒数的均值填补缺失值
                w_map = (inv / inv.sum()).to_dict()  # 归一化让权重之和为 1，再转成字典
        else:  # 默认等权
            w_map = {c: 1.0 / len(chosen) for c in chosen}  # 等权：每只 1/k

        for c, wv in w_map.items():  # 把本期权重写进权重表
            weights.loc[t, c] = wv  # t 日资产 c 的目标权重

        # 记录持仓（含得分，便于报告标注买卖点）
        holds = [{"code": c, "name": config.UNIVERSE.get(c, c),  # 资产代码与中文名称（查不到就用代码代替）
                  "weight": round(w_map[c], 4), "score": round(float(ranked[c]), 4)}  # 权重和得分各保留 4 位小数
                 for c in chosen]  # 对每只入选资产生成一条记录
        holdings.append({"date": t, "regime": state, "holds": holds})  # 保存本期调仓记录

    return weights, regime_s, holdings  # 返回权重表、市场状态、持仓明细
