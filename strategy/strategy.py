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
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from strategy import factors


def _monthly_rebalance_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """取区间内每月第一个交易日作为调仓日。"""
    s = pd.Series(idx, index=idx)
    first_days = s.groupby([idx.year, idx.month]).first()
    return pd.DatetimeIndex(first_days.values)


def _cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """横截面（每行即每个调仓日）做 z-score 标准化。"""
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=0)
    z = df.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)
    return z.fillna(0.0)


def _eligible_mask(prices: pd.DataFrame, rebal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """可投资产矩阵：调仓日 t 时，资产 c 上市满 MIN_HISTORY 日且 t 日报价非空。"""
    # 截至每个调仓日，每只资产的有效历史长度
    valid_count = prices.notna().cumsum()
    mask = valid_count.loc[rebal_dates] >= config.MIN_HISTORY
    # 当日必须有报价
    mask = mask & prices.loc[rebal_dates].notna()
    return mask


def _regime(benchmark: pd.Series, rebal_dates: pd.DatetimeIndex) -> pd.Series:
    """市场状态：基准收盘 > 其 N 日均线 → risk_on，否则 risk_off。"""
    ma = benchmark.rolling(config.REGIME_WINDOW).mean()
    is_risk_on = benchmark > ma
    regime_s = is_risk_on.loc[rebal_dates].map(lambda x: "risk_on" if x else "risk_off")
    return regime_s


def generate_target_weights(
    prices: pd.DataFrame,
    benchmark: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """
    生成目标权重、市场状态与持仓记录。
    prices / benchmark 都应从 DATA_START 开始，以保证因子与均线有足够预热。
    """
    # 调仓日限制在实际交易区间内
    trade_idx = prices.loc[config.TRADE_START:config.TRADE_END].index
    rebal_dates = _monthly_rebalance_dates(trade_idx)

    # 因子面板（全历史），只取调仓日截面
    panel = factors.build_factor_panel(prices)
    mom = panel["mom"].loc[rebal_dates]
    vol = panel["vol"].loc[rebal_dates]
    trend = panel["trend"].loc[rebal_dates]

    # 低波 = 波动率的相反数
    neg_vol = -vol

    eligible = _eligible_mask(prices, rebal_dates)
    regime_s = _regime(benchmark, rebal_dates)

    # 横截面 z-score（仅在可投资产上计算）
    def masked_z(f: pd.DataFrame) -> pd.DataFrame:
        f_masked = f.where(eligible)
        return _cross_sectional_zscore(f_masked)

    z_mom = masked_z(mom)
    z_vol = masked_z(neg_vol)
    z_trend = masked_z(trend)

    w = config.FACTOR_WEIGHTS
    score = w["mom"] * z_mom + w["vol"] * z_vol + w["trend"] * z_trend

    weights = pd.DataFrame(0.0, index=rebal_dates, columns=prices.columns)
    holdings: list[dict] = []

    for t in rebal_dates:
        state = regime_s.loc[t]
        if state == "risk_on":
            candidates = eligible.columns[eligible.loc[t]]
            k = config.HOLD_K
        else:
            candidates = [c for c in config.DEFENSIVE_ASSETS if c in eligible.columns and eligible.loc[t, c]]
            k = config.DEFENSIVE_K

        if len(candidates) == 0:
            # 无合格资产 → 空仓（现金）
            holdings.append({"date": t, "regime": state, "holds": []})
            continue

        ranked = score.loc[t, candidates].sort_values(ascending=False)
        chosen = ranked.head(k).index.tolist()

        # 权重方式：等权(equal) / 波动率倒数加权(inv_vol，信号迭代实验)
        if config.WEIGHT_SCHEME == "inv_vol":
            vols = vol.loc[t, chosen].astype(float)
            inv = 1.0 / vols.replace(0.0, np.nan)
            inv = inv.replace([np.inf, -np.inf], np.nan)
            if inv.notna().sum() == 0:
                # 全部缺失波动率 → 退回等权，避免丢资产
                w_map = {c: 1.0 / len(chosen) for c in chosen}
            else:
                # 个别资产波动率缺失时用有效资产的均值填补，保证不丢持仓
                inv = inv.fillna(inv.mean())
                w_map = (inv / inv.sum()).to_dict()
        else:
            w_map = {c: 1.0 / len(chosen) for c in chosen}

        for c, wv in w_map.items():
            weights.loc[t, c] = wv

        # 记录持仓（含得分，便于报告标注买卖点）
        holds = [{"code": c, "name": config.UNIVERSE.get(c, c),
                  "weight": round(w_map[c], 4), "score": round(float(ranked[c]), 4)}
                 for c in chosen]
        holdings.append({"date": t, "regime": state, "holds": holds})

    return weights, regime_s, holdings
