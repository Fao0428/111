"""
展示层 (Output / Plotting)
==========================
生成作业要求的图表：
  1. 归一化净值对比曲线（策略 vs 基准，均从 1.0 起算），叠加市场状态阴影，
     标注风险开关切换点与关键调仓持仓；
  2. 策略回撤曲线；
  3. 持仓权重堆叠图（展示每期持有哪些资产）。

中文字体在 Windows 下自动回退到 Microsoft YaHei / SimHei。
"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

import config

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _shade_regime(ax, regime: pd.Series):
    """在坐标轴上用浅灰底色标出 risk_off 区间。"""
    is_off = (regime == "risk_off").astype(int)
    if is_off.sum() == 0:
        return
    diff = is_off.diff().fillna(is_off.iloc[0])
    starts = regime.index[diff == 1]
    ends = regime.index[diff == -1]
    # 处理边界：若最后仍处于 risk_off，补一个终点
    if len(starts) > len(ends):
        ends = list(ends) + [regime.index[-1]]
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color="gray", alpha=0.12, label="_nolegend_")


def plot_equity(res, out_path: str):
    """图1：净值对比 + 回撤（双子图），标注择时切换点。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    # 上：净值曲线
    ax1.plot(res.nav.index, res.nav.values, label="多因子轮动策略", color="#1f77b4", lw=1.8)
    ax1.plot(res.nav_bm.index, res.nav_bm.values, label=f"{config.BENCHMARK_NAME}(基准)", color="#d62728", lw=1.4, alpha=0.85)
    _shade_regime(ax1, res.regime)

    # 标注风险开关切换点（regime 变化的调仓日）—— 即关键买卖点
    changes = res.regime[res.regime != res.regime.shift(1)].dropna()
    for dt, state in changes.items():
        color = "#2ca02c" if state == "risk_on" else "#ff7f0e"
        ax1.axvline(dt, color=color, ls="--", lw=0.8, alpha=0.7)

    from matplotlib.lines import Line2D
    handles, labels = ax1.get_legend_handles_labels()
    handles += [Line2D([0], [0], color="#2ca02c", ls="--", lw=1.2),
                Line2D([0], [0], color="#ff7f0e", ls="--", lw=1.2)]
    labels += ["转入进攻", "转入防御"]
    ax1.legend(handles, labels, loc="upper left", fontsize=10)
    ax1.set_ylabel("归一化净值（起点=1.0）")
    ax1.set_title("策略 vs 基准：归一化净值曲线（灰底=防御区间，虚线=择时切换并标注持仓）")
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale("log")   # 对数坐标便于长周期对比
    # 右侧留出标注空间，避免最末期文字被裁切
    ax1.set_xlim(res.nav.index[0], res.nav.index[-1] + pd.Timedelta(days=180))

    # 在每次择时切换处标注当时持仓（关键买卖点）
    if res.holdings:
        hbd = {h["date"]: h for h in res.holdings}
        for dt, state in changes.items():
            h = hbd.get(dt)
            if not h:
                continue
            tag = "进攻" if state == "risk_on" else "防御"
            names = "/".join(x["name"] for x in h["holds"][:2])
            yval = float(res.nav.asof(dt))
            ax1.annotate(f"{tag}:{names}", xy=(dt, yval), fontsize=7, alpha=0.9,
                         xytext=(0, 10), textcoords="offset points", ha="center",
                         arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    # 下：回撤
    _, dd = __import__("backtest.metrics", fromlist=["max_drawdown"]).max_drawdown(res.nav)
    ax2.fill_between(dd.index, dd.values, 0, color="#1f77b4", alpha=0.4)
    ax2.set_ylabel("回撤")
    ax2.set_title("策略回撤曲线")
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_drawdown(res, out_path: str):
    """图2：独立回撤曲线（含基准回撤对比）。"""
    from backtest.metrics import max_drawdown
    _, dd_s = max_drawdown(res.nav)
    _, dd_b = max_drawdown(res.nav_bm)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.fill_between(dd_s.index, dd_s.values, 0, color="#1f77b4", alpha=0.45, label="策略回撤")
    ax.plot(dd_b.index, dd_b.values, color="#d62728", lw=1.2, label="基准回撤")
    ax.set_title("回撤对比：策略 vs 基准")
    ax.set_ylabel("回撤")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_holdings(res, out_path: str):
    """图3：持仓权重堆叠图（展示每期持有资产）。"""
    # 用调仓日权重（避免日频噪音），重采样到月度并前推
    w = res.weights.resample("ME").last().ffill().fillna(0.0)
    # 仅保留曾持有的资产
    w = w.loc[:, (w.sum() > 0)]
    # 用资产中文名
    w = w.rename(columns=lambda c: config.UNIVERSE.get(c, c))

    fig, ax = plt.subplots(figsize=(14, 5))
    w.plot.area(ax=ax, stacked=True, alpha=0.85, linewidth=0.5, cmap="tab20")
    ax.set_title("持仓权重变化（月度）")
    ax.set_ylabel("权重")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_all_figures(res) -> dict[str, str]:
    paths = {
        "equity": os.path.join(config.FIG_DIR, "equity_comparison.png"),
        "drawdown": os.path.join(config.FIG_DIR, "drawdown.png"),
        "holdings": os.path.join(config.FIG_DIR, "holdings.png"),
    }
    plot_equity(res, paths["equity"])
    plot_drawdown(res, paths["drawdown"])
    plot_holdings(res, paths["holdings"])
    return paths
