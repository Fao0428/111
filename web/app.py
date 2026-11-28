# -*- coding: utf-8 -*-
"""
带后端的 Web 应用（Flask）
==========================
不再只是"读现成结果"，而是提供真实后端 API：网页上调参 → 后端实时跑回测 → 返回指标。

路由：
  GET  /         交互页面（参数面板 + 指标表 + 净值曲线 + 逐年收益）
  POST /api/run  接收参数，调用 strategy/backtest 模块跑回测，返回 JSON
  GET  /figures/*  静态图片（默认参数下的三张回测图）

运行：python web/app.py   （或双击 启动网页.bat）
"""
# ---------- 标准库导入 ----------
import os            # 路径拼接
import sys           # 修改模块搜索路径
import threading     # 定时器，用于启动后自动打开浏览器
import webbrowser    # 调用系统默认浏览器

# ---------- 第三方库导入 ----------
import numpy as np                     # 数值计算（这里主要用来判 NaN/inf）
import pandas as pd                    # 数据处理（本文件未直接使用，保留原样）
from flask import Flask, jsonify, render_template, request  # Web 框架核心组件

# 项目根目录（web/ 的上一级）
# __file__ 是本文件路径，取两次 dirname 得到项目根目录，再转绝对路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 把项目根目录插到模块搜索路径最前面，这样下面才能 import config / data / strategy 等包
sys.path.insert(0, BASE_DIR)

# ---------- 项目内部模块导入 ----------
import config                                        # 全局配置（资产池、起止日期、成本等）
from data.data_loader import build_price_matrix, load_benchmark  # 构建行情矩阵、读取基准
from strategy.strategy import generate_target_weights            # 生成目标权重与择时状态
from backtest.engine import run_backtest, metrics_by_period      # 回测主引擎、分区间指标
from backtest.broker import Broker, CommissionModel, SlippageModel  # 撮合/手续费/滑点模型
from backtest import analyzers                                   # 各类分析表（如逐年收益）

# 结果目录与图片子目录
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# 创建 Flask 应用：
#   static_folder 指定静态资源目录（回测图片），对外 URL 前缀为 /figures
#   template_folder 指定 HTML 模板目录（web/templates）
app = Flask(
    __name__,
    static_folder=FIGURES_DIR,
    static_url_path="/figures",
    template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"),
)

# 价格数据只加载一次（有本地缓存，很快）
# 用两个全局变量做进程内缓存，避免每次请求都重新读文件
_PRICES = None
_BENCH = None


def _data():
    # 首次调用时加载行情与基准数据，之后直接复用缓存
    # 声明要修改的是模块级全局变量（而非创建同名局部变量）
    global _PRICES, _BENCH
    # 只在缓存为空时加载，实现"懒加载 + 只加载一次"
    if _PRICES is None:
        # 按资产池代码、数据起始日、交易截止日构建价格矩阵（宽表：行=日期，列=资产）
        _PRICES = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
        # 读取基准指数（如沪深300）的净值序列
        _BENCH = load_benchmark(config.DATA_START, config.TRADE_END)
    # 返回（可能来自缓存的）行情与基准
    return _PRICES, _BENCH


def _clean(x):
    """把 NaN / inf 转为 None，保证返回合法 JSON。"""
    # 空值直接返回空（JSON 里对应 null）
    if x is None:
        return None
    # 尝试转成浮点数；转不了（如本身是字符串）就原样返回
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    # NaN 或 无穷大都不是合法 JSON 数值，统一返回 None
    if np.isnan(xf) or np.isinf(xf):
        return None
    # 其余正常的数字返回浮点值
    return xf


def _clamp(v, lo, hi, default):
    # 把参数限制在 [lo, hi] 区间内；无法转换时使用默认值
    # 尝试把前端传来的值转成浮点数
    try:
        v = float(v)
    except (TypeError, ValueError):
        # 转换失败（如传了空串/"abc"）就用默认值
        return default
    # 先取不超过上界，再取不低于下界，实现区间夹紧
    return max(lo, min(hi, v))


def _parse_params(body: dict) -> dict:
    """读取并约束前端传入的参数。"""
    # 取加权方式，默认等权 equal
    scheme = body.get("weight_scheme", "equal")
    # 只允许两种合法取值，其他一律回退为等权，防止非法参数导致报错
    if scheme not in ("equal", "inv_vol"):
        scheme = "equal"
    # 返回清洗后的参数字典：整数参数转 int，浮点参数转 float，且各自限定合理范围
    return {
        # 动量回看窗口：21~400 个交易日
        "mom": int(_clamp(body.get("mom", config.MOM_LOOKBACK), 21, 400, config.MOM_LOOKBACK)),
        # 持仓数量 K：1~8 只
        "k": int(_clamp(body.get("k", config.HOLD_K), 1, 8, config.HOLD_K)),
        # 择时均线窗口：20~400 日
        "regime_window": int(_clamp(body.get("regime_window", config.REGIME_WINDOW), 20, 400, config.REGIME_WINDOW)),
        # 单边滑点（基点）：0~100 bp
        "slippage_bps": float(_clamp(body.get("slippage_bps", 0), 0, 100, 0)),
        # 加权方式（已校验）
        "weight_scheme": scheme,
    }


def _run_backtest_with(p: dict) -> dict:
    """按参数跑一次回测，返回前端需要的全部数据。"""
    # 拿到（缓存的）行情矩阵与基准序列
    prices, bench = _data()

    # 保存原配置，跑完恢复，避免请求间互相污染
    # 因为策略模块直接读 config 里的全局常量，所以要临时改、事后还原
    saved = {
        "MOM_LOOKBACK": config.MOM_LOOKBACK,
        "HOLD_K": config.HOLD_K,
        "REGIME_WINDOW": config.REGIME_WINDOW,
        "WEIGHT_SCHEME": config.WEIGHT_SCHEME,
        "SLIPPAGE_BPS": config.SLIPPAGE_BPS,
    }
    # try/finally 保证即使回测抛异常，配置也一定能恢复
    try:
        # 用本次请求的参数临时覆盖全局配置
        config.MOM_LOOKBACK = p["mom"]
        config.HOLD_K = p["k"]
        config.REGIME_WINDOW = p["regime_window"]
        config.WEIGHT_SCHEME = p["weight_scheme"]

        # 生成目标权重 w、择时状态 reg、调仓持仓明细 h（三者都基于当前配置）
        w, reg, h = generate_target_weights(prices, bench)
        # 构造撮合器：手续费模型用配置的单边成本，滑点模型用本次请求的滑点
        broker = Broker(CommissionModel(config.ONE_WAY_COST), SlippageModel(p["slippage_bps"]))
        # 跑回测，得到净值、回撤、换手率等结果对象
        res = run_backtest(prices, bench, w, reg, h, broker=broker)
        # 计算分区间指标（如全样本、样本内、样本外的收益/夏普等）
        pm = metrics_by_period(res)
        # 生成逐年收益表（策略/基准/超额）
        yearly = analyzers.yearly_table(res.nav, res.nav_bm)
    finally:
        # 无论成功失败，都把配置逐项还原成请求前的值
        for key, val in saved.items():
            setattr(config, key, val)

    # 指标表（NaN 安全）
    # 嵌套字典推导：每个区间下的每个指标都过一遍 _clean，避免 NaN 让 JSON 序列化失败
    metrics = {period: {k: _clean(v) for k, v in m.items()} for period, m in pm.items()}

    # 净值序列（降采样到约 500 点，减小传输体积）
    # 取策略与基准净值
    nav, nav_bm = res.nav, res.nav_bm
    # 计算抽样步长：总长度除以 500 取整，至少为 1（即不抽样的下限）
    step = max(1, len(nav) // 500)
    # 按步长抽样得到索引列表（控制前端渲染点数，提升加载速度）
    idx = list(nav.index[::step])
    # 若抽样没包含最后一天，则手动补上，保证曲线终点是最新日期
    if idx[-1] != nav.index[-1]:
        idx.append(nav.index[-1])
    # 组装前端图表需要的数据：日期字符串 + 策略净值 + 基准净值（各保留 4 位小数）
    nav_payload = {
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "strategy": [round(float(nav.loc[d]), 4) for d in idx],
        "benchmark": [round(float(nav_bm.loc[d]), 4) for d in idx],
    }

    # 把逐年收益表逐行转成前端易用的列表结构（年份 + 三项收益，保留 4 位小数）
    yearly_payload = [
        {
            "year": int(y),
            "strategy": round(float(row["策略收益"]), 4),
            "benchmark": round(float(row["基准收益"]), 4),
            "excess": round(float(row["超额收益"]), 4),
        }
        for y, row in yearly.iterrows()
    ]

    # 平均换手率：只统计大于 0 的换手日（忽略空仓/无交易日）；若没有交易日则记 0
    avg_turnover = float(res.turnover[res.turnover > 0].mean()) if (res.turnover > 0).any() else 0.0

    # 返回给前端的完整数据结构
    return {
        # 本次实际生效的参数
        "params": p,
        # 分区间指标表
        "metrics": metrics,
        # 净值曲线数据
        "nav": nav_payload,
        # 逐年收益
        "yearly": yearly_payload,
        # 其他元信息（用于页面展示文案/统计）
        "meta": {
            # 调仓次数
            "rebalance_count": int(len(w)),
            # 进攻（risk_on）天数
            "risk_days": int((res.regime == "risk_on").sum()),
            # 防御（risk_off）天数
            "defensive_days": int((res.regime == "risk_off").sum()),
            # 平均换手率（已做 NaN 清洗）
            "avg_turnover": _clean(avg_turnover),
            # 交易区间起止、样本内截止日、基准名称
            "trade_start": config.TRADE_START,
            "trade_end": config.TRADE_END,
            "in_sample_end": config.IN_SAMPLE_END,
            "benchmark_name": config.BENCHMARK_NAME,
        },
        # 资产池列表（代码 + 中文名），供前端下拉框/说明使用
        "universe": [{"code": c, "name": n} for c, n in config.UNIVERSE.items()],
    }


@app.route("/")
def index():
    # 首页：直接渲染交互页面模板
    # render_template 会在 templates 目录里找 index.html 并渲染返回
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    # 回测接口：接收 JSON 参数 → 跑回测 → 返回 JSON 结果
    # 解析请求体里的 JSON；silent=True 表示解析失败不抛异常，配合 or {} 得到空字典
    body = request.get_json(silent=True) or {}
    # 清洗并约束参数
    params = _parse_params(body)
    try:
        # 跑回测并组装结果
        data = _run_backtest_with(params)
        # 统一用 {ok: True, data: ...} 结构返回，前端据此判断成功
        return jsonify({"ok": True, "data": data})
    except Exception as ex:  # 把后端异常回传，便于页面提示
        # 失败时返回 400 及错误类型+信息，供前端弹提示，而不是白屏 500
        return jsonify({"ok": False, "error": f"{type(ex).__name__}: {ex}"}), 400


if __name__ == "__main__":
    # 只在直接运行时启动：1.5 秒后自动用默认浏览器打开页面（延迟是为了等服务起来）
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    # 启动提示（控制台美化输出）
    print("=" * 60)
    print("  量化交易系统 · 带后端 Web 应用已启动")
    print("  浏览器访问: http://127.0.0.1:5000")
    print("  关闭此窗口即可停止服务")
    print("=" * 60)
    # 启动开发服务器：只监听本机回环地址，关闭 debug（避免重载器重复加载数据）
    app.run(host="127.0.0.1", port=5000, debug=False)
