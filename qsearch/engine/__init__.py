try:
    from qsearch.engine._batch_run import create_evaluator, create_llm
except ImportError:
    # BUG-R22-01 (2026-06-08): do NOT bind these names to ``None`` on a
    # failed import. A subsequent ``qsearch.engine.create_llm("deepseek")``
    # would then raise ``TypeError: 'NoneType' object is not callable`` deep
    # in the runner with no hint that the root cause was a missing optional
    # dependency at package-init time. Instead, leave the names un-bound so
    # the lazy ``__getattr__`` below retries the import on first attribute
    # access and raises a clear, actionable ``ImportError`` if it still
    # fails. SEEDS is the only one we keep binding (to an empty list) since
    # it's a static value, not a callable that would surprise a caller.
    SEEDS: list = []
    # Names are already un-bound because ``from X import a, b`` is atomic —
    # ``del`` here would raise ``NameError`` since the names never existed.
    pass
try:
    from qsearch.engine._continuous_search import ContinuousSearch
except ImportError:
    # BUG-R22-01: same fix — leave the name un-bound so the lazy
    # ``__getattr__`` retries on first access.
    # Names are already un-bound because ``from X import a, b`` is atomic.
    pass
from qsearch.engine._cross_pool_validator import CrossPoolResult, CrossPoolValidator
from qsearch.engine._expression_tools import ExpressionTools, ExpressionValidationError
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._factor_family import FIELD_FAMILIES, classify_expression, classify_fields
from qsearch.engine._factor_loader import FactorRecord, load_pool_factors, query_factors
from qsearch.engine._factor_selector import (
    FamilyCapConfig,
    JaccardConfig,
    select_diverse_by_family,
    select_diverse_jaccard,
)
from qsearch.engine._forward_ic import ForwardICConfig, ForwardICResult, forward_ic
from qsearch.engine._long_only_backtest import LongOnlyConfig, LongOnlyResult, long_only_backtest
from qsearch.engine._monthly_rebalance import RebalanceConfig, RebalanceResult, monthly_rebalance_backtest
from qsearch.lib._neutralize_core import (
    cap_neutralize, industry_neutralize, neutralize,
)
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
from qsearch.engine._oos_validator import OOSResult, OOSValidator
from qsearch.engine._parallel_search import ParallelContinuousSearch
from qsearch.engine._search_state import CheckpointManager, SearchState
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.zoo import AlphaEntry, AlphaZoo, SourceType

try:
    from qsearch.engine.diff.config import DiffSearchConfig
except ImportError:
    # BUG-R22-01: same fix — leave the name un-bound so the lazy
    # ``__getattr__`` retries on first access. The previous ``= None``
    # binding silently broke ``DiffSearchConfig(...)`` calls with a
    # confusing ``TypeError: 'NoneType' object is not callable``.
    # Names are already un-bound because ``from X import a, b`` is atomic.
    pass

# Defer DiffAlphaSearcher / DiffSearchResult.  The first time these are
# accessed the diff package's lazy __getattr__ will load the searcher
# (which transitively imports torch).  We never trigger that at
# qsearch.engine import time, so the canonical engine surface stays
# torch-free and pytest's batch torch re-imports on Python 3.12 are
# avoided.  Tests / callers that actually need them should use
# `qsearch.engine.diff` directly.

# BUG-R22-01 (2026-06-08): ``create_evaluator`` / ``create_llm`` /
# ``ContinuousSearch`` / ``DiffSearchConfig`` used to be left as ``None``
# when their source module failed to import. A subsequent
# ``qsearch.engine.create_llm("deepseek")`` would then raise
# ``TypeError: 'NoneType' object is not callable`` deep in the runner,
# with no hint that the original cause was a missing optional dependency
# at package-init time. Add a lazy retry: on first attribute access,
# re-attempt the import and raise a clear, actionable ``ImportError`` if
# it still fails. The package import itself stays non-fatal (good for
# tooling), but the failure becomes self-explanatory at the call site.
_DEFERRED_LAZY_LOADERS: dict[str, str] = {
    "create_evaluator": "qsearch.engine._batch_run",
    "create_llm":       "qsearch.engine._batch_run",
    "ContinuousSearch": "qsearch.engine._continuous_search",
    "DiffSearchConfig": "qsearch.engine.diff.config",
}


def __getattr__(name: str):
    """Lazy loader for symbols whose source module is wrapped in
    ``try/except ImportError`` at the top of this file.

    The original ``__getattr__`` only handled ``DiffAlphaSearcher`` /
    ``DiffSearchResult`` (torch-backed). It did NOT cover the four
    names above, so a missing optional dep (or a transitive
    ImportError in ``_batch_run`` / ``_continuous_search`` / the diff
    config) silently left them as ``None`` until the first call site
    dereferenced them. Now we:
      1. Re-attempt the import on first access
      2. Cache the resolved value (or the import error) in ``globals()``
         so subsequent calls are cheap
      3. Raise a clear ``ImportError`` if the source module is still
         unimportable, with a hint about which module failed

    Existing torch-backed ``DiffAlphaSearcher`` / ``DiffSearchResult``
    handling is preserved below so behaviour is unchanged for those.
    """
    # BUG-R22-01 lazy retry: covers the four names that used to be
    # bound to ``None`` on a failed import.
    if name in _DEFERRED_LAZY_LOADERS:
        mod_name = _DEFERRED_LAZY_LOADERS[name]
        try:
            import importlib
            module = importlib.import_module(mod_name)
            value = getattr(module, name)
        except ImportError as exc:
            raise ImportError(
                f"qsearch.engine.{name} is unavailable because "
                f"importing {mod_name!r} failed at first use: {exc}. "
                f"This usually means an optional dependency "
                f"(e.g. torch, pydantic_settings) is missing or the "
                f"module itself has a transitive ImportError. "
                f"Install the missing dep or fix the upstream import "
                f"and retry."
            ) from exc
        # Cache the resolved value so __getattr__ is only hit once.
        globals()[name] = value
        return value

    # Existing torch-backed diff symbol handling (unchanged).
    if name in ("DiffAlphaSearcher", "DiffSearchResult"):
        from qsearch.engine import diff as _diff_pkg
        value = getattr(_diff_pkg, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]
from qsearch.engine.ga.search import GAResult, GASearch
from qsearch.engine.llm.client import AlphaPortrait, DeepSeekClient, MockLLM
