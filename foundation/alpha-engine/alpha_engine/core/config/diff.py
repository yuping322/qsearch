"""DiffSearch config — moved from quantgpt.engine.diff.config.

Pure config + constants. ``DEVICE`` and ``DTYPE`` resolve torch lazily via
``__getattr__`` so that ``import alpha_engine.core.config`` does not pull in torch
(most test modules import ``quantgpt.core`` transitively and would otherwise
fail collection in environments without torch installed).
"""
from dataclasses import dataclass, field
from typing import Any

# ── Variables available to the differentiable tree ──
# P1.8 (2026-06-06): added ``industry`` and ``pool`` so that
# ``industry_zscore(close)`` and ``pool_rank(close, pool)`` can resolve
# the canonical group/industry columns in init_from_formula. The
# Phase-1 fix in smart_pipeline.py:1611-1629 already accepted these
# names in the diff-compat allowlist, but the soft tree's
# ``OP_NAME_TO_IDX`` lookup would silently fall back to identity
# without the names here. ``init_from_formula`` can also match
# ``industry_zscore(close)`` (one-arg) because it routes through
# ``_soft_industry_zscore`` which reads the cached leaf set by
# ``set_industry_leaf(...)`` at init time.
#
# R15 (2026-06-08): expanded from 20 → 47 fields to cover the
# fundamental + money-flow fields produced by GA theme_generator
# (e.g. ``rank(roe_waa)``, ``rank(yoy_ni)``, ``rank(revenue_yoy)``).
# Previously these were silently rejected by ``_is_diff_compatible``
# because they were not in ``VAR_NAMES`` — even though the columns
# exist in ``ALL_COLUMNS`` (engine/_expression_tools.py:81-108) and
# the data loader (engine/diff/data.py) silently zero-fills any
# missing column. Now they flow through P5; the data loader warns
# at WARNING level for fields marked in ``NO_DATA_SOURCE_FIELDS``
# (defined in engine/diff/data.py — fields that have no upstream
# loader and would always be zero). All non-alias fields are subsets
# of ``ALL_COLUMNS`` (SSOT); the alias keys (np_margin, ocfps,
# yoy_ni, yoy_pni) resolve to canonical names via FIELD_ALIAS_MAP
# at parse time. ``pool`` is a soft-tree-internal column. The
# ``rank(<field>)`` smoke test in
# tests/test_p15_r15_var_names_expansion.py pins this.
VAR_NAMES: list[str] = [
    # ── OHLCV (10) ──
    "close", "volume", "amount", "vwap", "returns",
    "open", "high", "low", "adv20", "pct_change",
    # ── Fundamental: valuation (5) ──
    "pe", "pb", "ps", "nav", "pe_static",
    # ── Fundamental: profitability (8) ──
    "roe", "roe_waa", "roa",
    "eps", "dt_eps", "bps",
    "netprofit_margin", "np_margin",  # np_margin is alias key
    # ── Fundamental: margin / efficiency (2) ──
    "gp_margin", "grossprofit_margin",
    # ── Fundamental: leverage / liquidity (2) ──
    "current_ratio", "ocf_to_profit",  # ocfps is alias key
    # ── Fundamental: YoY growth (6) ──
    "netprofit_yoy", "yoy_ni",  # yoy_ni is alias key
    "equity_yoy", "assets_yoy", "revenue_yoy",
    "dt_netprofit_yoy", "yoy_pni",  # yoy_pni is alias key
    # ── Money flow (5) ──
    "turnover_rate",
    "north_net_inflow", "north_avg_inflow_5d",
    "margin_balance", "margin_buy_amount", "margin_sell_amount",
    "big_order_net_pct",
    # ── Limit flags + structural (3) ──
    "limit_up_flag", "limit_down_flag", "dividend_yield",
    # ── Group / industry (2) ──
    "industry", "pool",
]

# ── Tree structure ──
TREE_DEPTH = 3
N_VARS = len(VAR_NAMES)

# ── Search phase ──
SEARCH_ITERS = 8000
HARDENING_ITERS = 5000
LR = 0.02
LR_HARDEN_FLOOR = 0.001
TAU_SEARCH = 2.5
TAU_HARD = 0.02
TAU_WINDOW_SEARCH = 1.0
TAU_WINDOW_HARD = 0.05
HARDENING_POWER = 2.0

# ── Patience / early stopping ──
PATIENCE = 2000
PATIENCE_THRESHOLD = 0.001
PLATEAU_RTOL = 1e-4

# ── Regularization ──
LAM_ENTROPY_HARD = 0.02
LAM_BINARITY_HARD = 0.02
LAM_INTERMEDIATE = 1e-5
INTER_THRESHOLD = 100.0
LAM_SPARSE = 0.001
LAM_CONSISTENCY = 0.1
CONSISTENCY_INTERVAL = 100

# ── Window ──
MIN_WINDOW = 5.0
MAX_WINDOW = 120.0

# ── Soft operator parameters ──
RANK_TAU = 1.0
SIGN_ALPHA = 5.0
SOFTMAX_TEMP = 1.0

# ── Snap ──
SNAP_THRESHOLD = 0.02


def __getattr__(name: str) -> Any:
    """Resolve torch-dependent module attributes lazily.

    Importing ``quantgpt.core`` (which transitively imports this module via
    ``quantgpt.core.config.__init__``) must not require torch. Search code
    that actually needs ``DEVICE`` / ``DTYPE`` will hit this ``__getattr__``
    and pay the import cost once.
    """
    if name == "DEVICE":
        try:
            import torch
        except ImportError:
            raise AttributeError(
                "torch is required for DEVICE but not installed.\n"
                "Install with: pip install torch"
            )
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "DTYPE":
        try:
            import torch
        except ImportError:
            raise AttributeError(
                "torch is required for DTYPE but not installed.\n"
                "Install with: pip install torch"
            )
        return torch.float32
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class DiffSearchConfig:
    search_iters: int = SEARCH_ITERS
    hardening_iters: int = HARDENING_ITERS
    lr: float = LR
    tau_search: float = TAU_SEARCH
    tau_hard: float = TAU_HARD
    tau_window_search: float = TAU_WINDOW_SEARCH
    tau_window_hard: float = TAU_WINDOW_HARD
    hardening_power: float = HARDENING_POWER
    patience: int = PATIENCE
    patience_threshold: float = PATIENCE_THRESHOLD
    lam_entropy_hard: float = LAM_ENTROPY_HARD
    lam_binarity_hard: float = LAM_BINARITY_HARD
    lam_sparse: float = LAM_SPARSE
    lam_consistency: float = LAM_CONSISTENCY
    consistency_interval: int = CONSISTENCY_INTERVAL
    tree_depth: int = TREE_DEPTH
    min_window: float = MIN_WINDOW
    max_window: float = MAX_WINDOW
    var_names: list = field(default_factory=lambda: list(VAR_NAMES))
    device: str = "auto"
    verbose: bool = True
    # R15 (2026-06-08): L1 IC floor — push the search out of the
    # "all-zero, all-gates-off" basin. The penalty is
    # ``lam_ic_floor * max(0, ic_floor - |IC|)`` and only fires
    # in the search phase (hardening has its own consistency
    # regulariser). Defaults (0.01, 0.1) match the operational
    # guidance in the R15 audit: any soft tree with |IC| < 0.01
    # is almost certainly going to ``empty_snap``.
    ic_floor: float = 0.01
    lam_ic_floor: float = 0.1
