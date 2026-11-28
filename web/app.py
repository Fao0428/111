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
import os
import sys
import threading
import webbrowser

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

# 项目根目录（web/ 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import config
from data.data_loader import build_price_matrix, load_benchmark
from strategy.strategy import generate_target_weights
from backtest.engine import run_backtest, metrics_by_period
from backtest.broker import Broker, CommissionModel, SlippageModel
from backtest import analyzers

RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

app = Flask(
    __name__,
    static_folder=FIGURES_DIR,
    static_url_path="/figures",
    template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"),
)

# 价格数据只加载一次（有本地缓存，很快）
_PRICES = None
_BENCH = None


def _data():
    global _PRICES, _BENCH
    if _PRICES is None:
        _PRICES = build_price_matrix(config.UNIVERSE.keys(), config.DATA_START, config.TRADE_END)
        _BENCH = load_benchmark(config.DATA_START, config.TRADE_END)
    return _PRICES, _BENCH


def _clean(x):
    """把 NaN / inf 转为 None，保证返回合法 JSON。"""
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    if np.isnan(xf) or np.isinf(xf):
        return None
    return xf


def _clamp(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _parse_params(body: dict) -> dict:
    """读取并约束前端传入的参数。"""
    scheme = body.get("weight_scheme", "equal")
    if scheme not in ("equal", "inv_vol"):
        scheme = "equal"
    return {
        "mom": int(_clamp(body.get("mom", config.MOM_LOOKBACK), 21, 400, config.MOM_LOOKBACK)),
        "k": int(_clamp(body.get("k", config.HOLD_K), 1, 8, config.HOLD_K)),
        "regime_window": int(_clamp(body.get("regime_window", config.REGIME_WINDOW), 20, 400, config.REGIME_WINDOW)),
        "slippage_bps": float(_clamp(body.get("slippage_bps", 0), 0, 100, 0)),
        "weight_scheme": scheme,
    }


def _run_backtest_with(p: dict) -> dict:
    """按参数跑一次回测，返回前端需要的全部数据。"""
    prices, bench = _data()

    # 保存原配置，跑完恢复，避免请求间互相污染
    saved = {
        "MOM_LOOKBACK": config.MOM_LOOKBACK,
        "HOLD_K": config.HOLD_K,
        "REGIME_WINDOW": config.REGIME_WINDOW,
        "WEIGHT_SCHEME": config.WEIGHT_SCHEME,
        "SLIPPAGE_BPS": config.SLIPPAGE_BPS,
    }
    try:
        config.MOM_LOOKBACK = p["mom"]
        config.HOLD_K = p["k"]
        config.REGIME_WINDOW = p["regime_window"]
        config.WEIGHT_SCHEME = p["weight_scheme"]

        w, reg, h = generate_target_weights(prices, bench)
        broker = Broker(CommissionModel(config.ONE_WAY_COST), SlippageModel(p["slippage_bps"]))
        res = run_backtest(prices, bench, w, reg, h, broker=broker)
        pm = metrics_by_period(res)
        yearly = analyzers.yearly_table(res.nav, res.nav_bm)
    finally:
        for key, val in saved.items():
            setattr(config, key, val)

    # 指标表（NaN 安全）
    metrics = {period: {k: _clean(v) for k, v in m.items()} for period, m in pm.items()}

    # 净值序列（降采样到约 500 点，减小传输体积）
    nav, nav_bm = res.nav, res.nav_bm
    step = max(1, len(nav) // 500)
    idx = list(nav.index[::step])
    if idx[-1] != nav.index[-1]:
        idx.append(nav.index[-1])
    nav_payload = {
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "strategy": [round(float(nav.loc[d]), 4) for d in idx],
        "benchmark": [round(float(nav_bm.loc[d]), 4) for d in idx],
    }

    yearly_payload = [
        {
            "year": int(y),
            "strategy": round(float(row["策略收益"]), 4),
            "benchmark": round(float(row["基准收益"]), 4),
            "excess": round(float(row["超额收益"]), 4),
        }
        for y, row in yearly.iterrows()
    ]

    avg_turnover = float(res.turnover[res.turnover > 0].mean()) if (res.turnover > 0).any() else 0.0

    return {
        "params": p,
        "metrics": metrics,
        "nav": nav_payload,
        "yearly": yearly_payload,
        "meta": {
            "rebalance_count": int(len(w)),
            "risk_days": int((res.regime == "risk_on").sum()),
            "defensive_days": int((res.regime == "risk_off").sum()),
            "avg_turnover": _clean(avg_turnover),
            "trade_start": config.TRADE_START,
            "trade_end": config.TRADE_END,
            "in_sample_end": config.IN_SAMPLE_END,
            "benchmark_name": config.BENCHMARK_NAME,
        },
        "universe": [{"code": c, "name": n} for c, n in config.UNIVERSE.items()],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    body = request.get_json(silent=True) or {}
    params = _parse_params(body)
    try:
        data = _run_backtest_with(params)
        return jsonify({"ok": True, "data": data})
    except Exception as ex:  # 把后端异常回传，便于页面提示
        return jsonify({"ok": False, "error": f"{type(ex).__name__}: {ex}"}), 400


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("=" * 60)
    print("  量化交易系统 · 带后端 Web 应用已启动")
    print("  浏览器访问: http://127.0.0.1:5000")
    print("  关闭此窗口即可停止服务")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
