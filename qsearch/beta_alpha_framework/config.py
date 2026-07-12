"""Default configuration for the beta + alpha framework PoC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BetaDefinition:
    beta_id: str
    name: str
    beta_type: str
    industries: tuple[str, ...] = ()
    parent_beta: str | None = None
    mode: str = "beta_plus_alpha"
    max_weight: float = 0.35


@dataclass(frozen=True)
class FrameworkConfig:
    panel_path: Path = Path("data/panel_with_correct_returns_extended.parquet")
    data_root: Path = Path("data")
    output_dir: Path = Path("output/beta_alpha_framework")
    start_date: str = "2024-01-01"
    end_date: str | None = None
    forward_return_col: str = "correct_fwd_ret_5"
    cost_bps: float = 15.0
    top_beta_n: int = 3
    top_stock_n: int = 30
    rebalance_every_n_days: int = 5
    min_beta_members: int = 8
    beta_promote_threshold: float = 0.60
    beta_watch_threshold: float = 0.52
    risk_on_threshold: float = 0.52
    crowded_threshold: float = 0.72


CONCEPT_KEYWORDS_BY_BETA: dict[str, tuple[str, ...]] = {
    "tech_hard_manufacturing": (
        "半导体",
        "芯片",
        "光刻",
        "算力",
        "人工智能",
        "AI",
        "CPO",
        "光模块",
        "通信",
        "PCB",
        "电子",
        "机器人",
        "人形机器人",
        "工业母机",
    ),
    "ai_compute_communication": ("算力", "人工智能", "AI", "CPO", "光模块", "通信", "数据中心", "云计算"),
    "semiconductor": ("半导体", "芯片", "光刻", "存储", "MCU", "第三代半导体"),
    "electronics_pcb": ("PCB", "电子", "消费电子", "AI手机", "AI PC", "光学光电子"),
    "robotics_equipment": ("机器人", "人形机器人", "工业母机", "自动化", "高端装备"),
    "pharma_innovation": ("创新药", "医药", "CRO", "CXO", "医疗器械", "中医药"),
    "dividend_defense": ("高股息", "股息", "红利", "银行", "煤炭", "电力"),
    "cyclical_resources": ("小金属", "黄金", "铜", "铝", "煤炭", "化工", "钢铁"),
}


DEFAULT_BETAS: tuple[BetaDefinition, ...] = (
    BetaDefinition(
        beta_id="tech_hard_manufacturing",
        name="科技硬制造",
        beta_type="tech",
        industries=("半导体", "通信设备", "元器件", "软件服务", "IT设备", "互联网", "电气设备", "专用机械", "电器仪表"),
        max_weight=0.55,
    ),
    BetaDefinition(
        beta_id="ai_compute_communication",
        name="AI算力/通信",
        beta_type="tech_sub",
        parent_beta="tech_hard_manufacturing",
        industries=("通信设备", "软件服务", "IT设备", "互联网"),
        max_weight=0.30,
    ),
    BetaDefinition(
        beta_id="semiconductor",
        name="半导体",
        beta_type="tech_sub",
        parent_beta="tech_hard_manufacturing",
        industries=("半导体",),
        max_weight=0.30,
    ),
    BetaDefinition(
        beta_id="electronics_pcb",
        name="电子/PCB代理",
        beta_type="tech_sub",
        parent_beta="tech_hard_manufacturing",
        industries=("元器件",),
        max_weight=0.25,
    ),
    BetaDefinition(
        beta_id="robotics_equipment",
        name="机器人/高端设备",
        beta_type="tech_sub",
        parent_beta="tech_hard_manufacturing",
        industries=("专用机械", "电气设备", "电器仪表", "机械基件"),
        max_weight=0.25,
    ),
    BetaDefinition(
        beta_id="pharma_innovation",
        name="创新药/医药",
        beta_type="pharma",
        industries=("化学制药", "生物制药", "医疗保健", "中成药", "医药商业"),
        mode="beta_plus_simple_basket",
        max_weight=0.30,
    ),
    BetaDefinition(
        beta_id="dividend_defense",
        name="红利防守",
        beta_type="defense",
        industries=("银行", "煤炭开采", "火力发电", "水务", "供气供热", "港口", "路桥"),
        mode="beta_plus_simple_basket",
        max_weight=0.50,
    ),
    BetaDefinition(
        beta_id="cyclical_resources",
        name="周期资源",
        beta_type="cyclical",
        industries=("小金属", "铜", "铝", "铅锌", "黄金", "化工原料", "普钢", "特种钢", "煤炭开采"),
        max_weight=0.30,
    ),
    BetaDefinition(
        beta_id="smallcap_expansion",
        name="小盘弹性代理",
        beta_type="smallcap",
        industries=(),
        mode="beta_plus_alpha",
        max_weight=0.20,
    ),
)
