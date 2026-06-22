"""Factor taxonomy — formal categorization of factor types and research directions.

Derived from the 40+ research directions catalogued in the research archive,
this module provides a structured taxonomy that every search engine, evaluator,
and portfolio builder can reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FactorCategory(Enum):
    """Top-level factor categories based on data source and construction method."""
    PRICE_MOMENTUM = "price_momentum"
    PRICE_REVERSAL = "price_reversal"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    VWAP = "vwap"
    LIQUIDITY = "liquidity"
    CORRELATION = "correlation"
    CALENDAR = "calendar"
    FUNDAMENTAL = "fundamental"
    ANALYST = "analyst"
    CAPITAL_FLOW = "capital_flow"
    CROSS_ASSET = "cross_asset"
    EVENT_DRIVEN = "event_driven"
    COMPOSITE = "composite"
    REGIME_CONDITIONED = "regime_conditioned"


@dataclass
class ResearchDirection:
    """A single research direction with evidence metadata.

    Maps directly to rows in the research archive (attached file).
    """
    name: str
    category: FactorCategory
    core_hypothesis: str
    evidence_level: int  # 1-5, 5=strongest
    sharpe_range: tuple[float, float] = (0.0, 0.0)
    ic_range: tuple[float, float] = (0.0, 0.0)
    status: str = "active"  # active | observation | disabled
    key_files: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


class FactorTaxonomy:
    """Formal taxonomy of all known factor types and research directions.

    Provides:
    - Classification of factors by category, data source, and construction
    - Evidence-level-based filtering for production vs experimental use
    - Cross-reference between research directions and search engine types
    """

    # Known categories with their metadata
    CATEGORY_META: dict[FactorCategory, dict[str, Any]] = {
        FactorCategory.PRICE_MOMENTUM: {
            "description": "Price trend following signals",
            "typical_operators": ["ts_delta", "ts_mean", "ts_rank"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "bull_only",
            "data_requirements": ["close"],
        },
        FactorCategory.PRICE_REVERSAL: {
            "description": "Short-term mean reversion signals",
            "typical_operators": ["ts_delta", "negate", "ts_std"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "bear_only",
            "data_requirements": ["close"],
        },
        FactorCategory.VOLATILITY: {
            "description": "Volatility and risk signals",
            "typical_operators": ["ts_std", "atr", "ts_delta"],
            "max_orthogonal_factors": 3,
            "regime_sensitivity": "low_vol",
            "data_requirements": ["close", "returns"],
        },
        FactorCategory.VOLUME: {
            "description": "Volume and liquidity signals",
            "typical_operators": ["ts_mean", "ts_std", "ts_corr"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "all",
            "data_requirements": ["volume", "turnover_rate"],
        },
        FactorCategory.VWAP: {
            "description": "VWAP deviation and regression signals",
            "typical_operators": ["ts_zscore", "ts_mean"],
            "max_orthogonal_factors": 1,
            "regime_sensitivity": "all",
            "data_requirements": ["close", "vwap"],
        },
        FactorCategory.LIQUIDITY: {
            "description": "Liquidity-based signals",
            "typical_operators": ["ts_mean", "ts_std", "rank"],
            "max_orthogonal_factors": 1,
            "regime_sensitivity": "all",
            "data_requirements": ["volume", "amount", "turnover_rate"],
        },
        FactorCategory.CORRELATION: {
            "description": "Cross-asset or cross-field correlation signals",
            "typical_operators": ["ts_corr", "ts_cov"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "all",
            "data_requirements": ["close", "volume"],
        },
        FactorCategory.CALENDAR: {
            "description": "Calendar and seasonal effects",
            "typical_operators": [],
            "max_orthogonal_factors": 3,
            "regime_sensitivity": "all",
            "data_requirements": [],
        },
        FactorCategory.FUNDAMENTAL: {
            "description": "Fundamental and financial signals",
            "typical_operators": ["rank", "ts_delta", "ts_mean", "ts_corr"],
            "max_orthogonal_factors": 4,
            "regime_sensitivity": "all",
            "data_requirements": ["roe", "pe", "pb", "eps_ttm", "yoy_ni"],
        },
        FactorCategory.ANALYST: {
            "description": "Analyst coverage and forecast signals",
            "typical_operators": ["rank", "ts_delta"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "all",
            "data_requirements": ["analyst_coverage"],
        },
        FactorCategory.CAPITAL_FLOW: {
            "description": "Capital flow and money movement signals",
            "typical_operators": ["rank", "ts_mean", "ts_delta", "ts_corr"],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "all",
            "data_requirements": ["big_order_net_pct", "margin_balance", "north_net_inflow"],
        },
        FactorCategory.CROSS_ASSET: {
            "description": "Cross-asset class signals",
            "typical_operators": ["ts_corr", "ts_delta"],
            "max_orthogonal_factors": 5,
            "regime_sensitivity": "all",
            "data_requirements": [],
        },
        FactorCategory.EVENT_DRIVEN: {
            "description": "Event-driven signals (earnings, etc.)",
            "typical_operators": [],
            "max_orthogonal_factors": 2,
            "regime_sensitivity": "all",
            "data_requirements": [],
        },
        FactorCategory.COMPOSITE: {
            "description": "Composite multi-factor signals",
            "typical_operators": ["add", "mul", "sign_power"],
            "max_orthogonal_factors": 1,
            "regime_sensitivity": "all",
            "data_requirements": [],
        },
        FactorCategory.REGIME_CONDITIONED: {
            "description": "Regime-dependent signals",
            "typical_operators": [],
            "max_orthogonal_factors": 3,
            "regime_sensitivity": "regime_adaptive",
            "data_requirements": [],
        },
    }

    def __init__(self) -> None:
        self._directions: dict[str, ResearchDirection] = {}

    def register(self, direction: ResearchDirection) -> None:
        self._directions[direction.name] = direction

    def get(self, name: str) -> ResearchDirection | None:
        return self._directions.get(name)

    def list_by_category(self, category: FactorCategory) -> list[ResearchDirection]:
        return [d for d in self._directions.values() if d.category == category]

    def list_by_evidence(self, min_evidence: int = 4) -> list[ResearchDirection]:
        return [d for d in self._directions.values() if d.evidence_level >= min_evidence]

    def list_active(self) -> list[ResearchDirection]:
        return [d for d in self._directions.values() if d.status == "active"]

    def max_orthogonal_factors(self, category: FactorCategory) -> int:
        """Return the maximum number of orthogonal factors for a category."""
        meta = self.CATEGORY_META.get(category, {})
        return meta.get("max_orthogonal_factors", 1)

    def total_orthogonal_capacity(self) -> int:
        """Return total orthogonal factor capacity across all categories."""
        return sum(
            meta.get("max_orthogonal_factors", 1)
            for meta in self.CATEGORY_META.values()
        )

    @classmethod
    def create_default(cls) -> FactorTaxonomy:
        """Create a taxonomy pre-populated with all known research directions."""
        tax = cls()

        # High-potential / production-grade directions (evidence 5)
        tax.register(ResearchDirection(
            name="WQ已提交三因子",
            category=FactorCategory.VWAP,
            core_hypothesis="VWAP回归、收益量能衰减、债务动量能产生外部有效Alpha",
            evidence_level=5,
            sharpe_range=(1.60, 1.77),
            status="active",
            tags=["wq_brain", "gold_seed", "external_validated"],
        ))
        tax.register(ResearchDirection(
            name="SW6 VP板块策略",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="板块内Alpha+波动率平价配置能提升收益风险比",
            evidence_level=5,
            sharpe_range=(1.60, 2.11),
            status="active",
            tags=["sector", "vp", "portfolio"],
        ))
        tax.register(ResearchDirection(
            name="CSI1000低波稳定10因子",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="小盘低波/成交稳定/价量低相关有持续Alpha",
            evidence_level=5,
            sharpe_range=(0.81, 1.62),
            status="active",
            tags=["low_vol", "small_cap", "oos_validated"],
        ))
        tax.register(ResearchDirection(
            name="BEST_V4 12因子",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="CSI1000里安静股票存在低波动异象",
            evidence_level=5,
            sharpe_range=(1.23, 1.36),
            status="active",
            tags=["low_vol", "short_vol", "small_cap"],
        ))
        tax.register(ResearchDirection(
            name="WQ6单因子CSI2000 K30",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="-1*ts_std(rank(vwap+close),15)在小盘低波有效",
            evidence_level=5,
            sharpe_range=(1.90, 1.90),
            status="active",
            tags=["low_vol", "vwap", "small_cap"],
        ))
        tax.register(ResearchDirection(
            name="52周高点效应",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="接近52周高点的股票动量延续",
            evidence_level=5,
            sharpe_range=(3.16, 3.16),
            status="active",
            tags=["momentum", "52week_high"],
        ))

        # Medium-potential directions (evidence 4)
        tax.register(ResearchDirection(
            name="月末效应",
            category=FactorCategory.CALENDAR,
            core_hypothesis="A股月末/月初存在资金流与日历异常",
            evidence_level=4,
            sharpe_range=(0.70, 0.70),
            status="active",
            tags=["calendar", "month_end"],
        ))
        tax.register(ResearchDirection(
            name="HS300正交因子组",
            category=FactorCategory.CORRELATION,
            core_hypothesis="大盘股池存在少量低相关稳定信号",
            evidence_level=4,
            sharpe_range=(1.32, 2.23),
            status="active",
            tags=["orthogonal", "large_cap"],
        ))
        tax.register(ResearchDirection(
            name="发薪日异常",
            category=FactorCategory.CALENDAR,
            core_hypothesis="每月10/25日前后现金流入效应",
            evidence_level=4,
            sharpe_range=(1.99, 1.99),
            status="active",
            tags=["calendar", "payday"],
        ))
        tax.register(ResearchDirection(
            name="盈利公告溢价",
            category=FactorCategory.EVENT_DRIVEN,
            core_hypothesis="财报发布前3天~后1天存在事件驱动溢价",
            evidence_level=4,
            sharpe_range=(1.72, 1.72),
            status="active",
            tags=["event", "earnings"],
        ))
        tax.register(ResearchDirection(
            name="卖空兴趣效应",
            category=FactorCategory.CAPITAL_FLOW,
            core_hypothesis="融券余额高者未来收益负向",
            evidence_level=4,
            sharpe_range=(2.77, 2.77),
            status="active",
            tags=["short_interest", "capital_flow"],
        ))
        tax.register(ResearchDirection(
            name="一致动量策略",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="价格与基本面一致动量延续",
            evidence_level=4,
            sharpe_range=(2.24, 2.24),
            status="active",
            tags=["momentum", "fundamental"],
        ))
        tax.register(ResearchDirection(
            name="B群稳健基本面/分析师因子",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="EPS/ROE/市值/分析师覆盖带来正交Alpha",
            evidence_level=4,
            sharpe_range=(1.40, 2.00),
            ic_range=(0.035, 0.050),
            status="active",
            tags=["fundamental", "analyst", "orthogonal"],
        ))
        tax.register(ResearchDirection(
            name="v7_close_amount_neut家族",
            category=FactorCategory.VOLUME,
            core_hypothesis="行业中性化后成交额/价格波动低的股票有Alpha",
            evidence_level=4,
            sharpe_range=(1.40, 2.85),
            status="active",
            tags=["volume", "industry_neutral", "low_vol"],
        ))
        tax.register(ResearchDirection(
            name="mom_lowvol CSI500 K30",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="动量+低波组合在CSI500稳健",
            evidence_level=4,
            sharpe_range=(0.87, 0.87),
            status="active",
            tags=["momentum", "low_vol", "composite"],
        ))
        tax.register(ResearchDirection(
            name="anti_beta_market_corr",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="低beta/市场相关性负向有低beta异象",
            evidence_level=4,
            sharpe_range=(0.83, 0.83),
            ic_range=(0.031, 0.031),
            status="active",
            tags=["beta", "defensive"],
        ))

        # Observation directions (evidence 3)
        tax.register(ResearchDirection(
            name="vol_vwap",
            category=FactorCategory.VWAP,
            core_hypothesis="VWAP波动结构跨池稳定",
            evidence_level=3,
            sharpe_range=(0.60, 0.78),
            status="observation",
            tags=["vwap", "volatility", "cross_pool"],
        ))
        tax.register(ResearchDirection(
            name="v8a HS300精选5因子",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="5因子即可逼近35因子表现",
            evidence_level=3,
            sharpe_range=(1.76, 1.76),
            status="observation",
            tags=["orthogonal", "large_cap"],
        ))
        tax.register(ResearchDirection(
            name="roa_roe_growth",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="质量/盈利增长稳健",
            evidence_level=3,
            sharpe_range=(1.57, 1.76),
            ic_range=(0.044, 0.044),
            status="observation",
            tags=["fundamental", "quality"],
        ))
        tax.register(ResearchDirection(
            name="共同基金收益动量",
            category=FactorCategory.CAPITAL_FLOW,
            core_hypothesis="机构持仓动量跟踪",
            evidence_level=3,
            sharpe_range=(1.94, 1.94),
            status="observation",
            tags=["institutional", "momentum"],
        ))


        # Medium-potential / observation directions (evidence 4, continued)
        tax.register(ResearchDirection(
            name="高收益算子模板自动挖矿",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="成功算子结构可迁移，rank/ts_corr/decay/indneut高频出现",
            evidence_level=4,
            status="active",
            tags=["operator_template", "alpha_zoo", "seed_injection"],
        ))
        tax.register(ResearchDirection(
            name="跨资产数据",
            category=FactorCategory.CROSS_ASSET,
            core_hypothesis="A股内部正交性上限低，跨资产可突破单市场7个正交因子限制",
            evidence_level=4,
            status="active",
            tags=["cross_asset", "orthogonal", "expansion"],
        ))
        tax.register(ResearchDirection(
            name="v8b 15风格全覆盖",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="15因子跨4池+Markowitz+RC可分散，质量>数量",
            evidence_level=4,
            sharpe_range=(1.82, 1.82),
            status="observation",
            tags=["diversification", "markowitz", "multi_pool"],
        ))
        tax.register(ResearchDirection(
            name="合成借贷利率预测市场",
            category=FactorCategory.CAPITAL_FLOW,
            core_hypothesis="融券成本信号预测市场方向",
            evidence_level=3,
            sharpe_range=(1.75, 1.75),
            status="observation",
            tags=["short_interest", "macro", "hedging"],
        ))

        # Observation directions (evidence 3)
        tax.register(ResearchDirection(
            name="vol_ind_cross",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="v8因子族提供低相关Alpha",
            evidence_level=3,
            sharpe_range=(0.30, 0.70),
            status="observation",
            tags=["v8", "low_correlation"],
        ))
        tax.register(ResearchDirection(
            name="price_struct",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="价格结构因子跨池正向但回撤大",
            evidence_level=3,
            sharpe_range=(0.30, 0.70),
            status="observation",
            tags=["price_structure", "v8"],
        ))
        tax.register(ResearchDirection(
            name="vol_log",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="对数波动率因子有独立Alpha",
            evidence_level=3,
            sharpe_range=(0.30, 0.70),
            status="observation",
            tags=["volatility", "log_transform"],
        ))
        tax.register(ResearchDirection(
            name="trend_adv",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="高级趋势跟踪因子",
            evidence_level=3,
            sharpe_range=(0.30, 0.70),
            status="observation",
            tags=["trend", "momentum"],
        ))
        tax.register(ResearchDirection(
            name="autocorr_our",
            category=FactorCategory.CORRELATION,
            core_hypothesis="自相关因子提供独立信号",
            evidence_level=3,
            sharpe_range=(0.30, 0.70),
            status="observation",
            tags=["autocorrelation", "time_series"],
        ))
        tax.register(ResearchDirection(
            name="L1 s1/s2/s3正交组合",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="深度正交(r<0.7/0.8/0.85)比多因子更重要",
            evidence_level=3,
            sharpe_range=(0.87, 0.97),
            status="observation",
            tags=["orthogonal", "l1", "diversification"],
        ))
        tax.register(ResearchDirection(
            name="Beta+Alpha VP/EW/EW+TF",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="板块配置+板块内复合因子(动量/低波/量价)",
            evidence_level=3,
            sharpe_range=(1.49, 1.80),
            status="observation",
            tags=["sector", "beta_rotation", "composite"],
        ))
        tax.register(ResearchDirection(
            name="LV20+VP",
            category=FactorCategory.VOLATILITY,
            core_hypothesis="20日低波选股+VP配置",
            evidence_level=2,
            sharpe_range=(0.47, 0.60),
            status="observation",
            tags=["low_vol", "sector", "technical"],
        ))
        tax.register(ResearchDirection(
            name="v110因子组合扫描",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="brute-force组合扫描找最优",
            evidence_level=3,
            sharpe_range=(1.08, 1.08),
            status="observation",
            tags=["brute_force", "screening", "composite"],
        ))
        tax.register(ResearchDirection(
            name="turnover_volume_ratio",
            category=FactorCategory.VOLUME,
            core_hypothesis="换手率/成交量波动比有量价结构Alpha",
            evidence_level=4,
            sharpe_range=(0.69, 0.69),
            status="active",
            tags=["turnover", "volume", "liquidity"],
        ))
        tax.register(ResearchDirection(
            name="analyst_coverage_signal",
            category=FactorCategory.ANALYST,
            core_hypothesis="分析师覆盖提供另类基本面Alpha",
            evidence_level=4,
            sharpe_range=(1.95, 1.95),
            ic_range=(0.049, 0.049),
            status="active",
            tags=["analyst", "alternative_data"],
        ))
        tax.register(ResearchDirection(
            name="close_amount_neut",
            category=FactorCategory.VOLUME,
            core_hypothesis="市值/成交/ROE-PB的行业中性组合有稳健Alpha",
            evidence_level=4,
            sharpe_range=(1.63, 1.98),
            ic_range=(0.035, 0.050),
            status="active",
            tags=["industry_neutral", "volume", "fundamental"],
        ))
        tax.register(ResearchDirection(
            name="volume_dynamics_h60",
            category=FactorCategory.VOLUME,
            core_hypothesis="量能动力学当前IC坚挺",
            evidence_level=4,
            status="observation",
            tags=["volume_dynamics", "rolling_ic"],
        ))
        tax.register(ResearchDirection(
            name="growth_value_h20",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="成长价值当前IC坚挺",
            evidence_level=4,
            status="observation",
            tags=["growth", "value", "rolling_ic"],
        ))
        tax.register(ResearchDirection(
            name="Value/PB",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="低估值长期溢价",
            evidence_level=3,
            sharpe_range=(1.13, 1.13),
            status="observation",
            tags=["value", "pb", "classic"],
        ))
        tax.register(ResearchDirection(
            name="小市值溢价",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="A股壳价值/小盘偏好",
            evidence_level=3,
            sharpe_range=(0.70, 0.70),
            status="observation",
            tags=["size", "small_cap", "classic"],
        ))
        tax.register(ResearchDirection(
            name="资产增长/动量",
            category=FactorCategory.FUNDAMENTAL,
            core_hypothesis="资产扩张慢/动量组合有效",
            evidence_level=3,
            sharpe_range=(1.26, 1.26),
            status="observation",
            tags=["asset_growth", "momentum", "classic"],
        ))
        tax.register(ResearchDirection(
            name="期权到期周效应",
            category=FactorCategory.CALENDAR,
            core_hypothesis="期权到期/1月收益存在日历效应",
            evidence_level=2,
            sharpe_range=(0.15, 0.45),
            status="observation",
            tags=["options", "calendar", "experimental"],
        ))
        tax.register(ResearchDirection(
            name="一月晴雨表",
            category=FactorCategory.CALENDAR,
            core_hypothesis="1月收益预示全年走势",
            evidence_level=2,
            sharpe_range=(0.15, 0.45),
            status="observation",
            tags=["january", "calendar", "experimental"],
        ))

        # Disabled / toxic directions (evidence 1-2, status=disabled)
        tax.register(ResearchDirection(
            name="Bear mode自动现金",
            category=FactorCategory.REGIME_CONDITIONED,
            core_hypothesis="下跌时现金保护能改善回撤",
            evidence_level=2,
            sharpe_range=(-1.31, -1.00),
            status="disabled",
            tags=["bear_mode", "cash", "risk_management"],
        ))
        tax.register(ResearchDirection(
            name="纯CSI500技术堆叠",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="多技术因子能分散",
            evidence_level=2,
            status="disabled",
            tags=["technical", "overlap", "toxic"],
        ))
        tax.register(ResearchDirection(
            name="北向/融资原始因子",
            category=FactorCategory.CAPITAL_FLOW,
            core_hypothesis="资金流可预测收益",
            evidence_level=1,
            status="disabled",
            tags=["north_flow", "margin", "data_dead"],
        ))
        tax.register(ResearchDirection(
            name="K=3集中策略",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="极少数强票能放大Alpha",
            evidence_level=1,
            status="disabled",
            tags=["concentrated", "overfit", "toxic"],
        ))
        tax.register(ResearchDirection(
            name="Mom10/Mom20毒药组",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="短动量有效",
            evidence_level=1,
            status="disabled",
            tags=["momentum", "toxic", "short_term"],
        ))
        tax.register(ResearchDirection(
            name="板块轮动独立层",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="行业动量择时",
            evidence_level=1,
            sharpe_range=(0.48, 0.48),
            status="disabled",
            tags=["sector_rotation", "toxic", "wasted"],
        ))
        tax.register(ResearchDirection(
            name="4f_mom40 CSI500",
            category=FactorCategory.PRICE_MOMENTUM,
            core_hypothesis="40日动量复合有效",
            evidence_level=1,
            status="disabled",
            tags=["momentum", "toxic", "long_momentum"],
        ))
        tax.register(ResearchDirection(
            name="跨资产信号_h20",
            category=FactorCategory.CROSS_ASSET,
            core_hypothesis="跨资产信号有Alpha",
            evidence_level=1,
            status="disabled",
            tags=["cross_asset", "low_coverage", "toxic"],
        ))
        tax.register(ResearchDirection(
            name="资金流质量_h20",
            category=FactorCategory.CAPITAL_FLOW,
            core_hypothesis="资金流质量有Alpha",
            evidence_level=1,
            status="disabled",
            tags=["capital_flow", "low_coverage", "toxic"],
        ))
        tax.register(ResearchDirection(
            name="量价换手_h5",
            category=FactorCategory.VOLUME,
            core_hypothesis="高换手有Alpha",
            evidence_level=1,
            status="disabled",
            tags=["turnover", "high_frequency", "toxic"],
        ))
        tax.register(ResearchDirection(
            name="短期反转效应",
            category=FactorCategory.PRICE_REVERSAL,
            core_hypothesis="5日收益反转有效",
            evidence_level=1,
            status="disabled",
            tags=["reversal", "short_term", "2026_failed"],
        ))
        tax.register(ResearchDirection(
            name="v106原始22因子配置",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="含多数据源综合配置",
            evidence_level=2,
            sharpe_range=(0.38, 0.38),
            status="disabled",
            tags=["legacy", "archived", "toxic"],
        ))

        return tax
