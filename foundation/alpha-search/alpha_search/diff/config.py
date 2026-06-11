"""Re-export shell for backward compat — see alpha_engine.core.config.diff

DEVICE and DTYPE are lazy-loaded so that ``import alpha_search.diff.config``
does NOT pull torch into the process. The canonical config layer
(``alpha_engine.core.config.diff``) defines them via module-level ``__getattr__``,
and we re-export through our own ``__getattr__`` to preserve that property
for the legacy shell.
"""
from alpha_engine.core.config.diff import (  # noqa: F401
    DiffSearchConfig,
    VAR_NAMES,
    TREE_DEPTH,
    N_VARS,
    SEARCH_ITERS,
    HARDENING_ITERS,
    LR,
    LR_HARDEN_FLOOR,
    TAU_SEARCH,
    TAU_HARD,
    TAU_WINDOW_SEARCH,
    TAU_WINDOW_HARD,
    HARDENING_POWER,
    PATIENCE,
    PATIENCE_THRESHOLD,
    PLATEAU_RTOL,
    LAM_ENTROPY_HARD,
    LAM_BINARITY_HARD,
    LAM_INTERMEDIATE,
    INTER_THRESHOLD,
    LAM_SPARSE,
    LAM_CONSISTENCY,
    CONSISTENCY_INTERVAL,
    MIN_WINDOW,
    MAX_WINDOW,
    RANK_TAU,
    SIGN_ALPHA,
    SOFTMAX_TEMP,
    SNAP_THRESHOLD,
)


def __getattr__(name: str):
    """Lazy torch-backed re-exports (DEVICE, DTYPE)."""
    if name in ("DEVICE", "DTYPE"):
        from alpha_engine.core.config import diff as _core
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
