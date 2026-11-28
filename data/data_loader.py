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
from __future__ import annotations  # 延迟解析类型注解，可直接使用 list[str] 等新语法

# 标准库：os 处理文件路径，time 做请求间限速，Iterable 仅用于类型标注
import os
import time
from typing import Iterable

# 第三方库：numpy 做数值计算，pandas 处理表格型行情数据
import numpy as np
import pandas as pd

# 项目全局配置：资产池、数据目录、回测区间等参数都在 config.py 中
import config


# ---------------------------------------------------------------------------
# 单只 ETF 拉取（带本地缓存）
# ---------------------------------------------------------------------------
def fetch_etf_daily(code: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:  # 拉取单只 ETF 日线；use_cache=True 时优先读本地缓存
    """
    拉取单只 ETF 的日线行情（前复权 qfq）。
    返回 DataFrame，index 为交易日（DatetimeIndex），至少包含 'close' 列。
    """
    cache_path = os.path.join(config.DATA_DIR, f"{code}.csv")  # 缓存文件路径：results/data/<代码>.csv
    if use_cache and os.path.exists(cache_path):  # 允许用缓存且缓存文件确实存在 → 尝试读缓存
        df = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")  # 读 CSV，把 date 解析成日期并设为索引
        # 缓存是否足够用，不能盲目要求"从 DATA_START（2012 年）开始"：
        # 很多 ETF 本身上市就晚（如医疗 ETF 2019 年上市），根本不存在更早的数据，
        # 联网重下也补不出来，反而会在无网/无 akshare 时直接失败。
        # 因此判断口径改为：
        #   1) 终点：缓存覆盖到回测结束日（留 7 天容忍节假日）；
        #   2) 历史长度：不少于因子预热所需的最长窗口，保证至少能算出一次有效因子。
        # 各资产"何时开始可入选"由策略层的 MIN_HISTORY 逐日控制，不在这里一刀切。
        need_hist = max(
            config.MIN_HISTORY,                      # 配置里的最少历史要求
            config.MOM_LOOKBACK + config.MOM_SKIP,   # 动量所需最长回看
            config.TREND_WINDOW,                     # 趋势均线窗口
            config.VOL_WINDOW,                       # 波动率窗口
        )
        covers_end = len(df) > 0 and df.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=7)  # 是否覆盖到终点
        enough_hist = len(df) >= need_hist  # 历史长度是否够预热
        if covers_end and enough_hist:  # 两个条件都满足 → 直接用缓存，完全不联网
            return df.loc[start:end]  # 只截取所需区间返回

    try:
        import akshare as ak  # 延迟导入：只有真正需要联网时才加载 akshare
    except ImportError as exc:  # 没装 akshare 且缓存不够用：给出可操作的报错，而不是裸 ModuleNotFoundError
        raise RuntimeError(
            f"{code} 无可用缓存或缓存区间不足，且当前环境未安装 akshare，无法联网补数据。"
            f"请执行 pip install akshare，或补齐 results/data/{code}.csv"
            f"（需覆盖到回测结束日 {config.TRADE_END}）。"
        ) from exc
    # 日期格式转为 akshare 需要的 YYYYMMDD
    s = pd.Timestamp(start).strftime("%Y%m%d")  # 起始日期格式化成 20150101 这种形式
    e = pd.Timestamp(end).strftime("%Y%m%d")  # 结束日期格式化成 20251031 这种形式
    raw = ak.fund_etf_hist_em(symbol=code, period="daily", start_date=s, end_date=e, adjust="qfq")  # 调东方财富接口取日线，adjust="qfq" 即前复权

    if raw is None or len(raw) == 0:  # 数据源没有返回任何数据（代码错误/停牌/区间内无行情等）
        raise ValueError(f"akshare 返回空数据: {code} {start}~{end}")  # 抛出异常，由上层决定是否跳过该资产

    # 统一字段名
    df = raw.rename(columns={  # 把 akshare 返回的中文列名改成英文，便于后续统一处理
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
    })
    df["date"] = pd.to_datetime(df["date"])  # 确保 date 列是日期类型
    df = df.sort_values("date").set_index("date")  # 按日期升序排序，并把日期设为索引（时间序列的标准形态）
    df = df[["open", "high", "low", "close", "volume"]].astype(float)  # 只保留需要的 5 列，并统一转为浮点数

    if use_cache:  # 需要缓存时
        df.to_csv(cache_path, encoding="utf-8-sig")  # 写成本地 CSV；utf-8-sig 让 Excel 打开中文不乱码
    time.sleep(0.15)  # 礼貌限速，避免频繁请求被数据源封禁
    return df.loc[start:end]  # 返回请求区间内的行情


# ---------------------------------------------------------------------------
# 构建价格矩阵
# ---------------------------------------------------------------------------
def build_price_matrix(codes: Iterable[str], start: str, end: str) -> pd.DataFrame:  # 把多只资产的价格拼成“日期 × 资产”的宽表
    """
    拉取多只资产，对齐到统一交易日，返回前复权收盘价矩阵。
    行列：index=日期, columns=资产代码。缺失（未上市）为 NaN。
    """
    codes = list(codes)  # 允许传入 dict_keys 等可迭代对象，先转成列表方便遍历
    series = {}  # 字典收集每只资产的收盘价序列：键=代码，值=价格序列
    for code in codes:  # 逐只资产拉取
        try:  # 单只失败不影响整体（例如该 ETF 当时还没上市）
            df = fetch_etf_daily(code, start, end)  # 拉取该资产行情（优先读缓存）
            series[code] = df["close"]  # 只取收盘价一列放进字典
        except Exception as ex:  # 捕获所有异常（网络失败、空数据等）
            print(f"[WARN] 跳过 {code}: {ex}")  # 打印警告并继续处理下一只
    prices = pd.DataFrame(series)  # 字典转宽表：pandas 自动按日期索引对齐，缺失处为 NaN
    prices = prices.sort_index()  # 按日期升序排列，保证时间顺序正确
    # 仅保留至少有一只资产有报价的交易日
    prices = prices.dropna(how="all")  # 删掉所有资产都是 NaN 的行（例如节假日残留的空行）
    return prices  # 返回价格矩阵


def load_benchmark(start: str, end: str) -> pd.Series:  # 单独加载基准（沪深300ETF）收盘价
    """加载基准收盘价序列。"""
    df = fetch_etf_daily(config.BENCHMARK, start, end)  # 用统一的拉取函数获取基准行情（走缓存）
    return df["close"].rename(config.BENCHMARK)  # 只保留收盘价，并把序列名设为基准代码，便于对齐和作图


if __name__ == "__main__":  # 仅在直接运行本文件时执行下面的自检代码
    px = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)  # 用配置的资产池和区间构建价格矩阵
    print("价格矩阵:", px.shape)  # 打印矩阵形状（行=交易日数，列=资产数）
    print("起始:", px.index.min(), "结束:", px.index.max())  # 打印首尾日期，检查数据区间是否符合预期
    print(px.tail(3))  # 打印最后 3 行，肉眼确认数据正常
