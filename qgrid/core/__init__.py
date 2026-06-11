"""qgrid.core — public core API (stub forwarding to alpha_engine).

Re-exports settings, constants, defaults, and thresholds via PEP 562 __getattr__.
"""
from alpha_engine.core import constants, defaults, thresholds
from alpha_engine.core.config.pipeline import (
    PipelineConfig, DataConfig, PipelineMCTSConfig, GAConfig,
    SmartConfig, LLMConfig, LLMAgentConfig, GateConfig,
)
from alpha_engine.core.config.miner import MinerConfig
from alpha_engine.core.config.search import MCTSConfig, SearchSpaceConfig
from alpha_engine.core.config.wq import ExperimentConfig
from alpha_engine.core.config.diff import DiffSearchConfig
from alpha_engine.core.config.governor import GovernorConfig
from alpha_engine.core.schemas.common import (
    DateRange, validate_date_format, HoldingPeriod, NGroups,
)
from alpha_engine.core.schemas.a_share import (
    AShareUniverse, AShareBenchmark, AShareBacktestRequest, ExpressionSpec,
    CompareFactorsRequest, CompareFactorItem, CompositeBacktestRequest,
)
from alpha_engine.core.schemas.factor import FactorValuesRequest
from alpha_engine.core.schemas.wq_brain import (
    WQAccount, WQBrainBatchRequest, WQBrainSubmitRequest, WQDelay,
    WQNeutralization, WQRegion, WQUniverse, BatchAlphaStatusRequest,
    BatchFinalizeRequest, BatchSubmitByIdRequest,
)

__all__ = [
    "constants", "defaults", "thresholds",
    "settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings",
    "PipelineConfig", "DataConfig", "MCTSConfig", "MinerConfig",
    "SearchSpaceConfig", "ExperimentConfig", "DateRange",
    "PipelineMCTSConfig", "GAConfig", "SmartConfig",
    "LLMConfig", "LLMAgentConfig", "GateConfig",
    "DiffSearchConfig", "GovernorConfig",
    "HoldingPeriod", "NGroups",
    "validate_date_format",
    "AShareUniverse", "AShareBenchmark", "AShareBacktestRequest",
    "ExpressionSpec", "CompareFactorsRequest", "CompareFactorItem",
    "FactorValuesRequest", "CompositeBacktestRequest",
    "WQAccount", "WQBrainBatchRequest", "WQBrainSubmitRequest", "WQDelay",
    "WQNeutralization", "WQRegion", "WQUniverse",
    "BatchAlphaStatusRequest", "BatchFinalizeRequest", "BatchSubmitByIdRequest",
]


def __getattr__(name: str):
    """PEP 562: lazy settings access (qgrid.core.settings, not quantgpt)."""
    if name in ("settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings"):
        from qgrid.core.settings import (
            settings as _settings_instance,
            wq_settings as _wq_settings_instance,
            QuantGPTSettings as _QuantGPTSettings,
            WQBrainSettings as _WQBrainSettings,
        )
        if name == "settings":
            return _settings_instance
        if name == "wq_settings":
            return _wq_settings_instance
        if name == "QuantGPTSettings":
            return _QuantGPTSettings
        if name == "WQBrainSettings":
            return _WQBrainSettings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + [
        "settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings",
    ])
