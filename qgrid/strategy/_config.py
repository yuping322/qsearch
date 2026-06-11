"""MiningConfig — 单一策略运行的配置 dataclass。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MiningConfig:
    """一条挖掘策略的完整配置。

    所有参数有合理默认值，策略文件只覆盖需要的字段。

    用法:
        config = MiningConfig(name="v8", pool="csi500", horizon=20)
        results = run_mining(factors, config=config)
    """

    # ── 标识 ──
    name: str = "unnamed"  # 策略名称，用于输出文件命名
    description: str = ""

    # ── 评估参数 ──
    pool: str = "csi500"
    horizon: int = 5
    start_date: str = ""
    end_date: str = ""

    # ── 评估行为 ──
    fast_mode: bool = False
    force_oos: bool = True
    eval_cache: str = "0"  # "0" 关闭 QUANTGPT_EVAL_CACHE

    # ── I/O ──
    output_dir: str = "output"
    zoo_path: str = "alpha_zoo.db"
    write_to_zoo: bool = True

    # ── 断点续跑 ──
    checkpoint: bool = False

    # ── 回调 ──
    grade_fn: Callable | None = None  # 自定义评分函数

    # ── 运行时 ──
    verbose: bool = True


@dataclass
class FactorSpec:
    """一个因子的完整规格。"""

    name: str
    expr: str
    family: str = ""


# 兼容：接受 (name, expr) 元组或 [name, expr] 列表
FactorLike = tuple[str, str] | list[str] | FactorSpec


def normalize_factors(
    factors: list[tuple[str, str] | list[str] | FactorSpec],
) -> list[FactorSpec]:
    """将各种形式的因子列表统一为 ``list[FactorSpec]``。"""
    result = []
    for f in factors:
        if isinstance(f, FactorSpec):
            result.append(f)
        elif isinstance(f, (tuple, list)) and len(f) >= 2:
            name, expr = f[0], f[1]
            family = f[2] if len(f) >= 3 else ""
            result.append(FactorSpec(name=str(name), expr=str(expr), family=str(family)))
        else:
            raise TypeError(f"Unexpected factor entry: {f!r}")
    return result
