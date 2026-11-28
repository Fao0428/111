"""
交易成本与执行模型 (Broker / Execution Model)
=============================================
借鉴 backtrader 的 Broker 设计：把"佣金"和"滑点"拆成独立、可替换的模型，
而不是把成本写死成一个常量。这样同一套回测内核可以在不同成本假设下重复运行，
用于成本敏感性分析（见 iteration.py）。

对应 backtrader 的 CommissionInfo / set_slippage：
- CommissionModel：按成交额比例收取佣金（ETF 免印花税，主要是佣金与冲击成本）；
- SlippageModel  ：按成交额比例额外扣除滑点，单位为基点(bps)，1bp = 0.01%；
- Broker         ：组合上述两个模型，对外只暴露"单位换手率的成本率"。

说明：本文件为自行实现，仅借鉴 backtrader 的"成本模型可插拔"这一设计思想，
未复制其源码。
"""
from __future__ import annotations

import config


class CommissionModel:
    """佣金模型：按成交额比例收取。"""

    def __init__(self, rate: float = None):
        self.rate = config.ONE_WAY_COST if rate is None else float(rate)

    def __repr__(self) -> str:
        return f"CommissionModel(rate={self.rate:.4%})"


class SlippageModel:
    """滑点模型：按成交额比例额外扣除，单位为基点(bps)。"""

    def __init__(self, bps: float = 0.0):
        self.bps = float(bps)

    @property
    def rate(self) -> float:
        return self.bps / 10000.0

    def __repr__(self) -> str:
        return f"SlippageModel(bps={self.bps:g})"


class Broker:
    """交易成本组合：单位换手率的总成本率 = 佣金率 + 滑点率。"""

    def __init__(self, commission: CommissionModel = None,
                 slippage: SlippageModel = None):
        self.commission = commission or CommissionModel()
        self.slippage = slippage or SlippageModel(config.SLIPPAGE_BPS)

    def cost_rate(self) -> float:
        """单位换手率(0~1)对应的总成本率（含佣金与滑点）。"""
        return self.commission.rate + self.slippage.rate

    @classmethod
    def default(cls) -> "Broker":
        """默认券商：佣金取 config.ONE_WAY_COST，滑点取 config.SLIPPAGE_BPS。"""
        return cls(CommissionModel(config.ONE_WAY_COST),
                   SlippageModel(config.SLIPPAGE_BPS))

    def __repr__(self) -> str:
        return f"Broker({self.commission}, {self.slippage})"
