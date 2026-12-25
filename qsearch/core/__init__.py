"""qsearch.core — public core API.

Re-exports settings, constants, defaults, thresholds, and active config/schema
dataclasses. Uses PEP 562 ``__getattr__`` for settings singletons so submodule
imports like ``import qsearch.core.settings as s`` are never shadowed.
"""

from qsearch.core import constants, defaults, thresholds
from qsearch.core.config.diff import DiffSearchConfig
from qsearch.core.config.miner import MinerConfig
from qsearch.core.config.pipeline import (
    DataConfig,
    GAConfig,
    GateConfig,
    LLMAgentConfig,
    LLMConfig,
    PipelineConfig,
    PipelineMCTSConfig,
    SmartConfig,
)
from qsearch.core.config.search import MCTSConfig, SearchSpaceConfig
from qsearch.core.schemas.a_share import (
    AShareBacktestRequest,
    AShareBenchmark,
    AShareUniverse,
    CompareFactorItem,
    CompareFactorsRequest,
    CompositeBacktestRequest,
    ExpressionSpec,
)
from qsearch.core.schemas.common import (
    DateRange,
    HoldingPeriod,
    NGroups,
    validate_date_format,
)
from qsearch.core.schemas.factor import FactorValuesRequest

__all__ = [
    "constants",
    "defaults",
    "thresholds",
    "settings",
    "wq_settings",
    "QuantGPTSettings",
    "WQBrainSettings",
    "PipelineConfig",
    "DataConfig",
    "MCTSConfig",
    "MinerConfig",
    "SearchSpaceConfig",
    "DateRange",
    "PipelineMCTSConfig",
    "GAConfig",
    "SmartConfig",
    "LLMConfig",
    "LLMAgentConfig",
    "GateConfig",
    "DiffSearchConfig",
    "HoldingPeriod",
    "NGroups",
    "validate_date_format",
    "AShareUniverse",
    "AShareBenchmark",
    "AShareBacktestRequest",
    "ExpressionSpec",
    "CompareFactorsRequest",
    "CompareFactorItem",
    "FactorValuesRequest",
    "CompositeBacktestRequest",
]


def __getattr__(name: str):  # noqa: D401
    if name in ("settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings"):
        from qsearch.core.settings import (
            QuantGPTSettings as _QuantGPTSettings,
        )
        from qsearch.core.settings import (
            WQBrainSettings as _WQBrainSettings,
        )
        from qsearch.core.settings import (
            settings as _settings_instance,
        )
        from qsearch.core.settings import (
            wq_settings as _wq_settings_instance,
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
    return sorted(
        list(globals().keys())
        + ["settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings"]
    )
