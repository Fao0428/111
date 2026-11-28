# -*- coding: utf-8 -*-
"""
网页版展示层（薄 Web 层）：
不重算策略，只读取 run.py 已生成的 results/ 结果，
用 Flask 起一个本地服务，浏览器打开即可查看指标表与回测图表。

运行：python web/app.py   （或双击 启动网页.bat）
"""
import json
import os
import threading
import webbrowser

from flask import Flask, render_template

# 项目根目录（web/ 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "data", "summary.json")
METRICS_PATH = os.path.join(RESULTS_DIR, "data", "metrics.csv")

app = Flask(
    __name__,
    static_folder=FIGURES_DIR,   # 把 results/figures 映射为静态资源
    static_url_path="/figures",
    template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"),
)


def load_summary():
    """读取回测结果汇总。"""
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    """把小数转成百分比字符串。"""
    if x is None:
        return "-"
    return f"{x * 100:.2f}%"


def num(x, digits=3):
    if x is None:
        return "-"
    return f"{x:.{digits}f}"


@app.route("/")
def index():
    data = load_summary()
    params = data["params"]
    metrics = data["metrics"]

    # 三张主打卡（与 PPT 呼应）
    hero = {
        "excess": pct(metrics["全样本"]["超额收益(累计)"]),
        "oos_annual": pct(metrics["样本外"]["年化收益率"]),
        "oos_drawdown": pct(metrics["样本外"]["最大回撤"]),
        "bench_annual": pct(metrics["全样本"]["基准年化收益"]),
    }

    # 指标表行
    rows = []
    for zone in ["全样本", "样本内", "样本外"]:
        m = metrics[zone]
        rows.append({
            "zone": zone,
            "cum": pct(m["累计收益率"]),
            "annual": pct(m["年化收益率"]),
            "vol": pct(m["年化波动率"]),
            "drawdown": pct(m["最大回撤"]),
            "sharpe": num(m["夏普比率"]),
            "calmar": num(m["Calmar比率"]),
            "bench_annual": pct(m["基准年化收益"]),
            "excess": pct(m["超额收益(累计)"]),
            "ir": num(m["信息比率IR"]),
        })

    # 资产池名称列表
    universe = [f"{code} {name}" for code, name in data["universe"].items()]

    # 防御占比
    total_days = data.get("risk_days", 0) + data.get("defensive_days", 0)
    defensive_ratio = (data.get("defensive_days", 0) / total_days * 100) if total_days else 0

    context = {
        "benchmark_name": data["benchmark_name"],
        "trade_start": data["trade_start"],
        "trade_end": data["trade_end"],
        "in_sample_end": data["in_sample_end"],
        "rebalance_count": data["rebalance_count"],
        "defensive_ratio": f"{defensive_ratio:.1f}",
        "avg_turnover": pct(data.get("avg_turnover")),
        "hero": hero,
        "rows": rows,
        "universe": universe,
        "params": params,
    }
    return render_template("index.html", **context)


if __name__ == "__main__":
    # 启动 1.5 秒后自动打开浏览器
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("=" * 60)
    print("  量化交易系统 · 网页版已启动")
    print("  浏览器访问: http://127.0.0.1:5000")
    print("  关闭此窗口即可停止服务")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
