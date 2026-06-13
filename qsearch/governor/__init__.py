"""Factor Governor v1.0 — 因子治理与自适应集成框架

在 Unified Alpha Factory 之上，构建因子元分析、动态选优、自适应集成的完整治理层。
"""
from __future__ import annotations

from qsearch.governor.adaptive_ensemble import (
    AdaptiveEnsemble,
    CapacityModel,
    ConvictionFilter,
    FactorSelector,
    PoisonGuard,
    SignalOutput,
)
from qsearch.governor.config import GovernorConfig
from qsearch.governor.data_provider import GovernorDataProvider
from qsearch.governor.factor_momentum import (
    BreakDetector,
    DailyRanker,
    DecayAlert,
    FactorMomentumSnapshot,
    FactorRanking,
    LifecycleClassifier,
    LifecycleReport,
    LifecycleStage,
    MomentumComputer,
)
from qsearch.governor.frontier_miner import (
    ComplementarityRanker,
    CorrelationReport,
    CoverageAnalyzer,
    CoverageGap,
    DataDimensionProposal,
    DataDimensionProposer,
    MarginalICResult,
    MCICalculator,
)
from qsearch.governor.governor_db import GovernorDB
from qsearch.governor.ingestion import ActiveFactorsManager
from qsearch.governor.selection import FactorSelector as OnlineFactorSelector, SelectionConfig

# ── regime_atlas (Phase 1) — lazy-loaded via __getattr__ because            ──
# ── regime_atlas.py pulls sklearn (imported by < 5% of                       ──
# ── callers).  All Phase-1 names are in __all__ so type-checkers see them.  ──
_LAZY_REGIME_ATLAS = frozenset({
    "AtlasBuilder", "AtlasMatrix", "AtlasQuery", "PermanentFactor",
    "RegimeClusterer", "RegimeComputer", "RegimeStats",
})


def __getattr__(name: str):
    if name in _LAZY_REGIME_ATLAS:
        import importlib as _il
        mod = _il.import_module("qsearch.governor.regime_atlas")
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    if name == "__path__":
        raise AttributeError(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ActiveFactorsManager",
    "OnlineFactorSelector",
    "SelectionConfig",

    "GovernorConfig",
    "GovernorDB",
    "GovernorDataProvider",
    # Phase 1
    "RegimeComputer",
    "RegimeClusterer",
    "AtlasBuilder",
    "AtlasQuery",
    "AtlasMatrix",
    "RegimeStats",
    "PermanentFactor",
    # Phase 2
    "MomentumComputer",
    "BreakDetector",
    "LifecycleClassifier",
    "DailyRanker",
    "FactorMomentumSnapshot",
    "FactorRanking",
    "DecayAlert",
    "LifecycleReport",
    "LifecycleStage",
    # Phase 3
    "CoverageAnalyzer",
    "MCICalculator",
    "DataDimensionProposer",
    "ComplementarityRanker",
    "CoverageGap",
    "MarginalICResult",
    "DataDimensionProposal",
    "CorrelationReport",
    # Phase 4
    "AdaptiveEnsemble",
    "FactorSelector",
    "ConvictionFilter",
    "CapacityModel",
    "PoisonGuard",
    "SignalOutput",
]
