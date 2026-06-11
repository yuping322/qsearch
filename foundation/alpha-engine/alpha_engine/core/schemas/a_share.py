"""A-share (CN market) backtest schemas."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, field_validator
from alpha_engine.core.constants import (
    VALID_UNIVERSES_AS, INDUSTRY_ALIASES, VALID_BENCHMARKS_AS,
    EXPRESSION_MAX_LEN, TAG_MAX_LEN,
)
from alpha_engine.core.schemas.common import DateRange, HoldingPeriod, NGroups, validate_date_format
from alpha_engine.core.defaults import (
    DEFAULT_UNIVERSE_AS, DEFAULT_BENCHMARK_AS, DEFAULT_N_GROUPS,
    DEFAULT_HOLDING_PERIOD, DEFAULT_COST_RATE,
    DEFAULT_NEUTRALIZE_INDUSTRY, DEFAULT_NEUTRALIZE_CAP,
)

AShareUniverse = Literal[
    "small_scale", "hs300", "csi500", "csi1000", "csi2000", "all_a", "sz50",
]
AShareBenchmark = Literal["hs300", "zz500", "csi1000", "sz50"]


def _validate_universe_as(cls, v: str) -> str:
    if v.startswith("行业_") or v.startswith("概念_"):
        suffix = v.split("_", 1)[1] if "_" in v else ""
        if not suffix or any(c in suffix for c in ("/", "\\", ".", "\x00", "\n", "\r")):
            raise ValueError(f"universe 行业_/概念_ 后缀不能为空或包含路径字符: {v!r}")
        return v
    if v in VALID_UNIVERSES_AS or v in INDUSTRY_ALIASES:
        return v
    raise ValueError(f"universe 必须是 {sorted(VALID_UNIVERSES_AS | INDUSTRY_ALIASES)} 之一或 行业_*/概念_*")


def _validate_benchmark_as(cls, v: str) -> str:
    if v not in VALID_BENCHMARKS_AS:
        raise ValueError(f"benchmark 必须是 {sorted(VALID_BENCHMARKS_AS)} 之一")
    return v


class AShareBacktestRequest(DateRange, BaseModel):
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN, description="FASTEXPR 表达式")
    universe: str = Field(DEFAULT_UNIVERSE_AS, description="股票池")
    n_groups: NGroups = Field(DEFAULT_N_GROUPS, description="分位组数")
    holding_period: HoldingPeriod = Field(DEFAULT_HOLDING_PERIOD, description="持有期(天)")
    benchmark: AShareBenchmark = Field(DEFAULT_BENCHMARK_AS, description="基准")
    neutralize_industry: bool = Field(DEFAULT_NEUTRALIZE_INDUSTRY)
    neutralize_cap: bool = Field(DEFAULT_NEUTRALIZE_CAP)
    cost_rate: float = Field(DEFAULT_COST_RATE, ge=0, le=0.1)
    session_id: str | None = Field(None)

    _v_universe = field_validator("universe")(_validate_universe_as)
    _v_benchmark = field_validator("benchmark")(_validate_benchmark_as)


class ExpressionSpec(BaseModel):
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN)
    weight: float = Field(1.0, ge=0, le=10)
    name: str | None = Field(None, max_length=64)


class CompositeBacktestRequest(AShareBacktestRequest):
    # Inherits universe/n_groups/holding_period/benchmark/cost_rate/session_id
    # from AShareBacktestRequest, but expression is optional — the composite
    # expression is auto-generated from components.
    expression: str = Field("", min_length=0, max_length=EXPRESSION_MAX_LEN, description="手动指定组合表达式（留空则自动生成）")
    components: list[ExpressionSpec] = Field(..., min_length=2, max_length=10)
    method: Literal["equal", "ic_weighted", "max_ic"] = "equal"


class CompareFactorItem(BaseModel):
    expression: str = Field(..., min_length=1, max_length=EXPRESSION_MAX_LEN)
    name: str | None = Field(None, max_length=64)


class CompareFactorsRequest(DateRange, BaseModel):
    factors: list[CompareFactorItem] = Field(..., min_length=2, max_length=6)
    universe: str = Field(DEFAULT_UNIVERSE_AS)
    n_groups: NGroups = Field(DEFAULT_N_GROUPS)
    holding_period: HoldingPeriod = Field(DEFAULT_HOLDING_PERIOD)
    session_id: str | None = Field(None)

    _v_universe = field_validator("universe")(_validate_universe_as)
