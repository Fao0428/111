"""
数据接入层 (Data Layer)
=======================
职责：
1. 从免费数据源 akshare 拉取 A 股 ETF 日线行情（前复权）；
2. 本地缓存为 CSV，避免重复请求、保证可复现；
3. 输出统一格式的价格矩阵（index=交易日, columns=资产代码, values=前复权收盘价）。

设计为可插拔：未来若要切换 yfinance / tushare，只需新增同名接口函数，
上层（策略/回测）不依赖具体数据源。
"""
from __future__ import annotations

import os
import time
from typing import Iterable

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# 单只 ETF 拉取（带本地缓存）
# ---------------------------------------------------------------------------
def fetch_etf_daily(code: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """
    拉取单只 ETF 的日线行情（前复权 qfq）。
    返回 DataFrame，index 为交易日（DatetimeIndex），至少包含 'close' 列。
    """
    cache_path = os.path.join(config.DATA_DIR, f"{code}.csv")
    if use_cache and os.path.exists(cache_path):
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        # 若缓存已覆盖请求区间，直接返回
        if len(df) and df.index.min() <= pd.Timestamp(start) and df.index.max() >= pd.Timestamp(end):
            return df.loc[start:end]

    import akshare as ak
    # 日期格式转为 akshare 需要的 YYYYMMDD
    s = pd.Timestamp(start).strftime("%Y%m%d")
    e = pd.Timestamp(end).strftime("%Y%m%d")
    raw = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=s, end_date=e, adjust="qfq")

    if raw is None or len(raw) == 0:
        raise ValueError(f"akshare 返回空数据: {code} {start}~{end}")

    # 统一字段名
    df = raw.rename(columns={
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
    })
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)

    if use_cache:
        df.to_csv(cache_path, encoding="utf-8-sig")
    time.sleep(0.15)  # 礼貌限速，避免被数据源封禁
    return df.loc[start:end]


# ---------------------------------------------------------------------------
# 构建价格矩阵
# ---------------------------------------------------------------------------
def build_price_matrix(codes: Iterable[str], start: str, end: str) -> pd.DataFrame:
    """
    拉取多只资产，对齐到统一交易日，返回前复权收盘价矩阵。
    行列：index=日期, columns=资产代码。缺失（未上市）为 NaN。
    """
    codes = list(codes)
    series = {}
    for code in codes:
        try:
            df = fetch_etf_daily(code, start, end)
            series[code] = df["close"]
        except Exception as ex:
            print(f"[WARN] 跳过 {code}: {ex}")
    prices = pd.DataFrame(series)
    prices = prices.sort_index()
    # 仅保留至少有一只资产有报价的交易日
    prices = prices.dropna(how="all")
    return prices


def load_benchmark(start: str, end: str) -> pd.Series:
    """加载基准收盘价序列。"""
    df = fetch_etf_daily(config.BENCHMARK, start, end)
    return df["close"].rename(config.BENCHMARK)


if __name__ == "__main__":
    px = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
    print("价格矩阵:", px.shape)
    print("起始:", px.index.min(), "结束:", px.index.max())
    print(px.tail(3))
