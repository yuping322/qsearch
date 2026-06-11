"""Pydantic schemas — re-export everything for convenience."""
from alpha_engine.core.schemas.common import (
    DateRange, HoldingPeriod, NGroups, validate_date_format,
)
from alpha_engine.core.schemas.a_share import (
    AShareUniverse, AShareBenchmark, AShareBacktestRequest,
    ExpressionSpec, CompositeBacktestRequest,
    CompareFactorItem, CompareFactorsRequest,
)
from alpha_engine.core.schemas.factor import FactorValuesRequest
from alpha_engine.core.schemas.wq_brain import (
    WQRegion, WQUniverse, WQNeutralization, WQDelay, WQAccount,
    WQBrainSubmitRequest, WQBrainBatchRequest,
    BatchSubmitByIdRequest, BatchAlphaStatusRequest, BatchFinalizeRequest,
)
# Legacy re-exports (kept for backward compat with route modules).
from alpha_engine.core.schemas._legacy import (
    VALID_UNIVERSES,
    VALID_BENCHMARKS,
    _INDUSTRY_ALIASES,
    validate_universe_value,
    validate_benchmark_value,
    fetch_market_data,
)

__all__ = [
    "DateRange", "HoldingPeriod", "NGroups", "validate_date_format",
    "AShareUniverse", "AShareBenchmark", "AShareBacktestRequest",
    "ExpressionSpec", "CompositeBacktestRequest",
    "CompareFactorItem", "CompareFactorsRequest",
    "FactorValuesRequest",
    "WQRegion", "WQUniverse", "WQNeutralization", "WQDelay", "WQAccount",
    "WQBrainSubmitRequest", "WQBrainBatchRequest",
    "BatchSubmitByIdRequest", "BatchAlphaStatusRequest", "BatchFinalizeRequest",
    "VALID_UNIVERSES", "VALID_BENCHMARKS", "_INDUSTRY_ALIASES",
    "validate_universe_value", "validate_benchmark_value", "fetch_market_data",
]
