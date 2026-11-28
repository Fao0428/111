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
# 让类型注解（如 dict[str, str]、pd.Series）在旧版 Python 里也不会报错
from __future__ import annotations

# ---------- 依赖导入 ----------
import os                      # 拼接文件路径用
import matplotlib              # 绘图主库
matplotlib.use("Agg")          # 使用无界面的 Agg 后端，只把图存成文件而不弹窗（服务器/脚本环境必需）
import matplotlib.pyplot as plt        # 常规绘图接口
import matplotlib.dates as mdates      # 时间轴刻度格式化（按年显示）
import pandas as pd                    # 处理时间序列数据

import config                          # 项目全局配置（基准名称、资产池、图片目录等）

# 中文字体配置
# 指定字体优先级，避免图里的中文显示成方块；最后用 DejaVu Sans 兜底
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# 关闭 Unicode 负号问题，否则负号会显示成方块
plt.rcParams["axes.unicode_minus"] = False


def _shade_regime(ax, regime: pd.Series):
    """在坐标轴上用浅灰底色标出 risk_off 区间。"""
    # 把"防御/进攻"状态转成 0/1 序列，1 表示处于 risk_off（防御）
    is_off = (regime == "risk_off").astype(int)
    # 如果没有一天是防御状态，就没必要画阴影，直接返回
    if is_off.sum() == 0:
        return
    # 做一阶差分：元素变成 1 说明"从进攻切到防御"，-1 说明"从防御切回进攻"
    # fillna 用首日状态补齐第一天的 NaN，避免漏掉开头就处于防御的情况
    diff = is_off.diff().fillna(is_off.iloc[0])
    # 差分为 1 的日期 = 每段防御区间的起点
    starts = regime.index[diff == 1]
    # 差分为 -1 的日期 = 每段防御区间的终点
    ends = regime.index[diff == -1]
    # 处理边界：若最后仍处于 risk_off，补一个终点
    # （否则区间画不出来，因为序列结束时没有"离开防御"的那一天）
    if len(starts) > len(ends):
        ends = list(ends) + [regime.index[-1]]
    # 逐段画半透明灰色竖带，label="_nolegend_" 表示这些色块不进图例
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color="gray", alpha=0.12, label="_nolegend_")


def plot_equity(res, out_path: str):
    """图1：净值对比 + 回撤（双子图），标注择时切换点。"""
    # 建一张 2 行 1 列的画布，高宽比 3:1（上面净值图高、下面回撤图矮）
    # sharex=True 让两个子图共用 X 轴（时间轴对齐，缩放联动）
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    # 上：净值曲线
    # 画策略曲线：X 是日期，Y 是归一化净值（起点统一为 1，便于和基准比较）
    ax1.plot(res.nav.index, res.nav.values, label="多因子轮动策略", color="#1f77b4", lw=1.8)
    # 画基准曲线：label 里拼上配置中的基准名称（如沪深300），线稍细、透明度略低做区分
    ax1.plot(res.nav_bm.index, res.nav_bm.values, label=f"{config.BENCHMARK_NAME}(基准)", color="#d62728", lw=1.4, alpha=0.85)
    # 在净值图上叠加防御区间的灰色阴影，方便看出"防御期净值表现如何"
    _shade_regime(ax1, res.regime)

    # 标注风险开关切换点（regime 变化的调仓日）—— 即关键买卖点
    # 把状态序列错位一格再比较：不相等的位置就是状态发生变化的日期
    # dropna 去掉第一天（错位后首日必然是 NaN）
    changes = res.regime[res.regime != res.regime.shift(1)].dropna()
    # 每个切换日画一条竖直虚线：绿色代表转入进攻，橙色代表转入防御
    for dt, state in changes.items():
        color = "#2ca02c" if state == "risk_on" else "#ff7f0e"
        ax1.axvline(dt, color=color, ls="--", lw=0.8, alpha=0.7)

    # 局部导入图例用的线对象（Line2D），只为手工构造两条虚线的图例项
    from matplotlib.lines import Line2D
    # 取出坐标轴自动收集的图例句柄和标签（即两条净值曲线）
    handles, labels = ax1.get_legend_handles_labels()
    # 手工追加两条虚线样例，让读者知道绿/橙虚线分别代表什么
    handles += [Line2D([0], [0], color="#2ca02c", ls="--", lw=1.2),
                Line2D([0], [0], color="#ff7f0e", ls="--", lw=1.2)]
    # 对应追加这两个图例项的说明文字
    labels += ["转入进攻", "转入防御"]
    # 用合并后的句柄和标签重画图例，放在左上角
    ax1.legend(handles, labels, loc="upper left", fontsize=10)
    # 设置 Y 轴标题
    ax1.set_ylabel("归一化净值（起点=1.0）")
    # 设置图标题，说明灰底和虚线的含义
    ax1.set_title("策略 vs 基准：归一化净值曲线（灰底=防御区间，虚线=择时切换并标注持仓）")
    # 打开浅色网格，方便读数
    ax1.grid(True, alpha=0.3)
    # Y 轴改用对数坐标，长周期下（净值翻几倍）涨幅差异看得更清楚
    ax1.set_yscale("log")   # 对数坐标便于长周期对比
    # 右侧留出标注空间，避免最末期文字被裁切
    # 把 X 轴右边界往后延 180 天，给末端注释文字留白
    ax1.set_xlim(res.nav.index[0], res.nav.index[-1] + pd.Timedelta(days=180))

    # 在每次择时切换处标注当时持仓（关键买卖点）
    # 只有存在持仓记录时才标注（holdings 是回测输出的调仓明细列表）
    if res.holdings:
        # 把持仓列表转成 日期→持仓字典 的映射，方便按日期快速查
        hbd = {h["date"]: h for h in res.holdings}
        # 遍历每个状态切换日
        for dt, state in changes.items():
            # 取该切换日对应的持仓记录，没有就跳过（可能不是调仓日）
            h = hbd.get(dt)
            if not h:
                continue
            # 用中文标记当前是进攻还是防御
            tag = "进攻" if state == "risk_on" else "防御"
            # 只取前两只持仓的资产名称，用 "/" 连接，避免文字过长
            names = "/".join(x["name"] for x in h["holds"][:2])
            # 取该日期对应的策略净值，作为标注点的纵坐标
            yval = float(res.nav.asof(dt))
            # 在曲线上打一个文字标注（如"进攻:贵州茅台/宁德时代"），
            # 文字相对点位向上偏 10 点，并用一根细灰线连到曲线上
            ax1.annotate(f"{tag}:{names}", xy=(dt, yval), fontsize=7, alpha=0.9,
                         xytext=(0, 10), textcoords="offset points", ha="center",
                         arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))

    # 下：回撤
    # 动态导入回撤计算函数（避免模块级循环依赖），只用返回的第二个值（回撤序列）
    _, dd = __import__("backtest.metrics", fromlist=["max_drawdown"]).max_drawdown(res.nav)
    # 用"面积图"填充回撤曲线与 0 轴之间的区域，视觉上更直观
    ax2.fill_between(dd.index, dd.values, 0, color="#1f77b4", alpha=0.4)
    # 设置 Y 轴标题
    ax2.set_ylabel("回撤")
    # 设置子图标题
    ax2.set_title("策略回撤曲线")
    # 打开浅色网格
    ax2.grid(True, alpha=0.3)
    # 把 Y 轴数值格式化为百分比（如 -0.15 → -15%）
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # X 轴主刻度按"年"划分（长周期只显示年份，避免标签挤在一起）
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    # X 轴标签格式化为四位年份（如 2023）
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    # 自动旋转日期标签角度，防止重叠
    fig.autofmt_xdate()
    # 自动调整子图间距，避免标题/标签被裁掉
    fig.tight_layout()
    # 保存图片到指定路径：150 DPI 保证清晰度，bbox_inches="tight" 裁掉多余白边
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    # 关闭图形对象，释放内存（批量出图时很重要）
    plt.close(fig)


def plot_drawdown(res, out_path: str):
    """图2：独立回撤曲线（含基准回撤对比）。"""
    # 从回测指标模块导入回撤计算函数
    from backtest.metrics import max_drawdown
    # 计算策略回撤序列，只要回撤部分（第一个返回值通常是最大回撤值）
    _, dd_s = max_drawdown(res.nav)
    # 计算基准回撤序列，用于对比
    _, dd_b = max_drawdown(res.nav_bm)
    # 建一张单子图画布，宽而扁
    fig, ax = plt.subplots(figsize=(14, 4.5))
    # 策略回撤用填充面积表示
    ax.fill_between(dd_s.index, dd_s.values, 0, color="#1f77b4", alpha=0.45, label="策略回撤")
    # 基准回撤用红色线条表示，与策略形成对比
    ax.plot(dd_b.index, dd_b.values, color="#d62728", lw=1.2, label="基准回撤")
    # 设置标题
    ax.set_title("回撤对比：策略 vs 基准")
    # 设置 Y 轴标题
    ax.set_ylabel("回撤")
    # Y 轴按百分比显示
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    # 图例放在左下角（回撤图上方通常是 0 线附近，左下更空）
    ax.legend(loc="lower left")
    # 打开浅色网格
    ax.grid(True, alpha=0.3)
    # 自动调整布局
    fig.tight_layout()
    # 保存图片并裁掉白边
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    # 释放图形对象
    plt.close(fig)


def plot_holdings(res, out_path: str):
    """图3：持仓权重堆叠图（展示每期持有资产）。"""
    # 用调仓日权重（避免日频噪音），重采样到月度并前推
    # resample("ME") 按"月末"分组取每组最后一个权重，ffill 向下填满整月，fillna 把空仓补 0
    w = res.weights.resample("ME").last().ffill().fillna(0.0)
    # 仅保留曾持有的资产
    # 按列求和，过滤掉权重始终为 0 的资产（从未买入过，不必上色）
    w = w.loc[:, (w.sum() > 0)]
    # 用资产中文名
    # 把列名（代码）替换成配置里的中文名，找不到就保留原代码
    w = w.rename(columns=lambda c: config.UNIVERSE.get(c, c))

    # 建一张单子图画布
    fig, ax = plt.subplots(figsize=(14, 5))
    # 画堆叠面积图：每期各资产权重叠起来，堆叠总高度代表仓位（0~1 之间）
    w.plot.area(ax=ax, stacked=True, alpha=0.85, linewidth=0.5, cmap="tab20")
    # 设置标题
    ax.set_title("持仓权重变化（月度）")
    # 设置 Y 轴标题
    ax.set_ylabel("权重")
    # 固定 Y 轴范围 0~1，即 0%~100% 仓位，便于横向比较
    ax.set_ylim(0, 1)
    # 图例移到坐标轴右侧外部，避免遮挡面积图，字号调小
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
    # 打开浅色网格
    ax.grid(True, alpha=0.3)
    # 自动调整布局
    fig.tight_layout()
    # 保存图片并裁掉白边
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    # 释放图形对象
    plt.close(fig)


def make_all_figures(res) -> dict[str, str]:
    # 统一约定三张图的输出路径（都放在配置里的图片目录下）
    paths = {
        "equity": os.path.join(config.FIG_DIR, "equity_comparison.png"),   # 图1：净值+回撤
        "drawdown": os.path.join(config.FIG_DIR, "drawdown.png"),          # 图2：回撤对比
        "holdings": os.path.join(config.FIG_DIR, "holdings.png"),          # 图3：持仓堆叠
    }
    # 依次生成三张图
    plot_equity(res, paths["equity"])
    plot_drawdown(res, paths["drawdown"])
    plot_holdings(res, paths["holdings"])
    # 返回路径字典，供调用方（如网页/报告）引用
    return paths
