"""qsearch.core — public core API.

Re-exports settings, constants, defaults, and thresholds via PEP 562 __getattr__.

Note: We deliberately do NOT bind ``settings`` / ``wq_settings`` / etc. as
top-level attributes on this package, because that would shadow the
``qsearch.core.settings`` submodule and break
``import qsearch.core.settings as s`` (which the regression test suite
relies on). The submodule is accessible via
``from qsearch.core.settings import settings`` directly, or as a
fallback we expose ``settings`` etc. on this package via a module-level
``__getattr__`` (PEP 562).
"""
from qsearch.core import constants, defaults, thresholds
from qsearch.core.config.pipeline import (
    PipelineConfig, DataConfig, PipelineMCTSConfig, GAConfig,
    SmartConfig, LLMConfig, LLMAgentConfig, GateConfig,
)
from qsearch.core.config.miner import MinerConfig
from qsearch.core.config.search import MCTSConfig, SearchSpaceConfig
from qsearch.core.config.wq import ExperimentConfig
from qsearch.core.config.diff import DiffSearchConfig
from qsearch.core.config.governor import GovernorConfig
from qsearch.core.schemas.common import (
    DateRange, validate_date_format, HoldingPeriod, NGroups,
)
from qsearch.core.schemas.a_share import (
    AShareUniverse, AShareBenchmark, AShareBacktestRequest, ExpressionSpec,
    CompareFactorsRequest, CompareFactorItem, CompositeBacktestRequest,
)
from qsearch.core.schemas.factor import FactorValuesRequest
from qsearch.core.schemas.wq_brain import (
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


# ────────────────────────────────────────────────────────────────────
# PEP 562: lazy module-level attribute access for settings symbols
# ────────────────────────────────────────────────────────────────────
# We do NOT bind ``settings`` / ``wq_settings`` / ``QuantGPTSettings`` /
# ``WQBrainSettings`` as top-level attributes above, because that would
# shadow the ``qsearch.core.settings`` submodule and break
# ``import qsearch.core.settings as s`` (the regression suite depends
# on that form). Instead, expose them on demand via __getattr__.

def __getattr__(name: str):  # noqa: D401 — module-level PEP 562 hook
    """Lazily expose settings names on this package.

    Accessed by:
      - ``from qsearch.core import settings``  → instance
      - ``from qsearch.core import wq_settings``  → instance
      - ``from qsearch.core import QuantGPTSettings``  → class
      - ``from qsearch.core import WQBrainSettings``  → class
    """
    if name in ("settings", "wq_settings", "QuantGPTSettings", "WQBrainSettings"):
        # Import the submodule (without binding it as an attribute on
        # this package) and forward the requested name from it.
        from qsearch.core.settings import (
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
