"""qgrid.engine — public API surface.

Most symbols are re-exported from ``alpha_engine`` or ``alpha_search``
foundation packages.  This module adds:
  - Lazy loading for optional dependencies (torch, etc.)
  - BUG-R22-01 deferred retry for optional-import failures
"""

try:
    from qgrid.engine._batch_run import create_evaluator, create_llm
except ImportError:
    # BUG-R22-01: leave names un-bound — __getattr__ retries on first access.
    SEEDS: list = []
    pass

try:
    from qgrid.engine._continuous_search import ContinuousSearch
except ImportError:
    pass

from qgrid.data.provider import DataProvider
from qgrid.engine._cross_pool_validator import CrossPoolResult, CrossPoolValidator
from qgrid.engine._expression_tools import ExpressionTools, ExpressionValidationError
from qgrid.engine._factor_family import FIELD_FAMILIES, classify_expression, classify_fields
from qgrid.engine._factor_loader import FactorRecord, load_pool_factors, query_factors
from qgrid.engine._factor_selector import (
    FamilyCapConfig,
    JaccardConfig,
    select_diverse_by_family,
    select_diverse_jaccard,
)
from qgrid.engine._family_balancer import FamilyBalancer
from qgrid.engine._neutralize import (
    cap_neutralize,
    industry_neutralize,
    neutralize,
)
from qgrid.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
from qgrid.engine._forward_ic import (
    ForwardICConfig,
    ForwardICResult,
    forward_ic,
)
from qgrid.engine._long_only_backtest import (
    LongOnlyConfig,
    LongOnlyResult,
    long_only_backtest,
)
from qgrid.engine._monthly_rebalance import (
    RebalanceConfig,
    RebalanceResult,
    monthly_rebalance_backtest,
)
from qgrid.engine._oos_validator import OOSResult, OOSValidator
from qgrid.engine._parallel_search import ParallelContinuousSearch
from qgrid.engine._search_state import CheckpointManager, SearchState
from qgrid.engine.evaluator import Evaluator
from qgrid.engine.ga.search import GAResult, GASearch
from qgrid.engine.llm.client import AlphaPortrait, DeepSeekClient, MockLLM
from qgrid.engine.zoo import AlphaEntry, AlphaZoo, SourceType

try:
    from qgrid.engine.diff.config import DiffSearchConfig
except ImportError:
    pass

# ── Make zoo_stats available as a submodule ──
from . import zoo_stats  # noqa: F811

# Defer DiffAlphaSearcher / DiffSearchResult (torch-backed) so
# qgrid.engine import time stays torch-free.

# BUG-R22-01: deferred lazy retry for symbols whose source module may
# fail to import (optional deps).  On first attribute access we
# re-attempt the import and raise a clear ImportError if it still fails.
_DEFERRED_LAZY_LOADERS: dict[str, str] = {
    "create_evaluator": "qgrid.engine._batch_run",
    "create_llm":       "qgrid.engine._batch_run",
    "ContinuousSearch": "qgrid.engine._continuous_search",
    "DiffSearchConfig": "qgrid.engine.diff.config",
}


def __getattr__(name: str):
    """Lazy retry for optionally-imported symbols + torch-backed diff."""
    if name in _DEFERRED_LAZY_LOADERS:
        mod_name = _DEFERRED_LAZY_LOADERS[name]
        try:
            import importlib
            module = importlib.import_module(mod_name)
            value = getattr(module, name)
        except ImportError as exc:
            raise ImportError(
                f"qgrid.engine.{name} is unavailable because "
                f"importing {mod_name!r} failed at first use: {exc}. "
                f"This usually means an optional dependency "
                f"(e.g. torch, pydantic_settings) is missing."
            ) from exc
        globals()[name] = value
        return value

    if name in ("DiffAlphaSearcher", "DiffSearchResult"):
        from qgrid.engine import diff as _diff_pkg
        value = getattr(_diff_pkg, name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
