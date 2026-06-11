"""Centralized gate thresholds — single source of truth for all filter/quality thresholds.

All modules should import from here instead of hardcoding values.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Level 0 gate: lightweight IC pre-filter
L0_IC_MIN = 0.02       # |IC| >= 0.02
L0_IR_MIN = 0.3        # |IC_IR| >= 0.3

# Pool-size adaptive IR scaling: rank-IC IR noise ~ 1/sqrt(n_stocks).
# Below this stock count the IR threshold is relaxed proportional to sqrt(n/2000).
# This is the same heuristic that 50ce376 introduced inline in
# services/batch_ic.py:lightweight_filter; centralizing it here so the
# evaluator, zoo, and any future gate can use the same scaling curve.
L0_IR_SCALE_BREAKPOINT = 1000
L0_IR_SCALE_REFERENCE = 2000


def adjusted_ir_threshold(n_stocks: int | None, base: float = L0_IR_MIN) -> float:
    """Pool-size-adaptive IR threshold for L0 gates.

    For large pools (n_stocks >= L0_IR_SCALE_BREAKPOINT, default 1000),
    returns ``base`` unchanged. For smaller pools the threshold is scaled
    down proportional to sqrt(n_stocks / L0_IR_SCALE_REFERENCE), matching
    the empirical rank-IC IR noise floor (noise ~ 1/sqrt(n_stocks)).

    Examples (base=0.3):
      n_stocks=2000 → 0.30
      n_stocks=1000 → 0.30 (breakpoint — no scaling)
      n_stocks=500  → 0.21
      n_stocks=300  → 0.18
      n_stocks=50   → 0.067
      n_stocks=5    → 0.021
      n_stocks=None or 0 → 0.30 (no info, use strict)

    Downstream L1/L2/cloud gates keep their strict (unscaled) thresholds;
    this helper is for L0-style pre-filters only.
    """
    if n_stocks is None or n_stocks <= 0 or n_stocks >= L0_IR_SCALE_BREAKPOINT:
        return base
    scale = (n_stocks / L0_IR_SCALE_REFERENCE) ** 0.5
    effective = base * scale
    logger.debug(
        f"[L0] n_stocks={n_stocks}<{L0_IR_SCALE_BREAKPOINT}, IR threshold "
        f"relaxed {base:.3f}→{effective:.3f} (scale={scale:.2f})"
    )
    return effective

# Zoo entry: minimum |RankIC| to enter F_zoo
ZOO_ENTRY_IC = 0.005

# Cloud pass prediction (all conditions must be met)
CLOUD_IC_MEAN = 0.015
CLOUD_IC_IR = 0.15
CLOUD_TURNOVER_MAX = 0.35
CLOUD_DATA_DAYS = 120

# Local→Cloud IR calibration (fitted 2026-06-03 against 19 csi1000 active
# factors, mean ratio ~ 0.4, soft cap 0.4). SSOT for calibration.py —
# was previously hardcoded inside calibrate_ir() / cloud_pass_predicted().
CLOUD_IR_CALIBRATION_SLOPE = 0.4
CLOUD_IR_CALIBRATION_CAP = 0.4

# Calibrated gate: predicted cloud IC must be at least this to be worth pushing
# (1.67x the cloud threshold = 0.015) — accounts for calibration noise
CALIBRATED_IC_GATE = 0.025

# Auto-adopt (smart pipeline gate)
AUTO_ADOPT_IC = 0.03

# Scoring normalization benchmarks
IC_FULL_SCORE = 0.03   # IC at which scoring reaches 100% (was 0.05)
IR_FULL_SCORE = 0.5    # IR at which scoring reaches 100% (was 1.0)
# BUG-AUDIT (2026-06-08, BUG-OOS-SSOT): the OOS composite score
# previously hardcoded ``oos_sharpe / 2.0 * 100`` as the Sharpe
# ceiling with no SSOT. Promote the 2.0 to a named constant so the
# validator and any future composite-scorer (e.g. cross-pool gate)
# can share the same full-score benchmark.
OOS_SHARPE_FULL_SCORE = 2.0

OOS_IC_IR_MIN = 0.15
OOS_DIRECTION_CONSISTENCY = 0.75
OOS_IC_STABILITY_MIN = 0.3

# Validation gate (P6) hardcoded thresholds — single source of truth.
# _validation_gate.py imports these instead of magic numbers.
OOS_HL_MIN = 10           # IC half-life must be >= 10 days (baseline — use adjusted_hl_min for horizon-aware)
OOS_HL_MAX = 365          # IC half-life above 365d is treated as "non-decaying" (rejected, baseline)
PLACEBO_P_MAX = 0.05      # Placebo p-value must be < 0.05 to pass

# Pool-size-adaptive IC full-score for GA scoring normalization.
# For large pools (n_stocks >= 1000) returns base.
# For smaller pools, scales down proportional to sqrt(n_stocks / ref_stocks),
# same curve as adjusted_ir_threshold.
def adjusted_ic_full_score(n_stocks: int | None = None,
                           base: float = IC_FULL_SCORE,
                           ref_stocks: int = L0_IR_SCALE_REFERENCE) -> float:
    if n_stocks is None or n_stocks <= 0 or n_stocks >= L0_IR_SCALE_BREAKPOINT:
        return base
    scale = (n_stocks / ref_stocks) ** 0.5
    return base * scale

# Pool-size-adaptive OOS IC_IR threshold.
# Uses the same scaling curve as adjusted_ir_threshold (noise ~ 1/sqrt(n_stocks)).
# n_stocks available from entry.metrics.get("n_stocks_evaluated") most call paths.
def adjusted_oos_ir_threshold(n_stocks: int | None, base: float = OOS_IC_IR_MIN) -> float:
    """Pool-size-adaptive OOS IC_IR threshold for gates.

    For large pools (n_stocks >= L0_IR_SCALE_BREAKPOINT, default 1000),
    returns base unchanged. For smaller pools the threshold is scaled
    down proportional to sqrt(n_stocks / L0_IR_SCALE_REFERENCE), matching
    the empirical rank-IC IR noise floor (noise ~ 1/sqrt(n_stocks)).

    This is the OOS counterpart of :func: — while
    L0 gates use their own adaptive IR threshold, the OOS gate was still
    using the bare OOS_IC_IR_MIN=0.15 on all pool sizes, causing
    small pools (sz50/hs300) to be systematically rejected by the OOS
    gate even when their L0 IR was reached via adaptive scaling.

    Examples (base=0.15):
      n_stocks=2000 -> 0.150
      n_stocks=1000 -> 0.150 (breakpoint — no scaling)
      n_stocks=500  -> 0.106
      n_stocks=300  -> 0.092
      n_stocks=50   -> 0.034
      n_stocks=5    -> 0.011
      n_stocks=None or 0 -> 0.150 (no info, use strict)
    """
    if n_stocks is None or n_stocks <= 0 or n_stocks >= L0_IR_SCALE_BREAKPOINT:
        return base
    scale = (n_stocks / L0_IR_SCALE_REFERENCE) ** 0.5
    return base * scale


# Horizon-aware half-life thresholds.
def adjusted_hl_min(horizon: int) -> int:
    """Return horizon-appropriate minimum IC half-life (days).

    The minimum half-life should be long enough to filter out random noise
    (hl < 5 days is meaningless for daily factors) but proportional to the
    prediction horizon: a factor predicting 20-day returns needs at least
    40 days of signal persistence.

    Changed from max(2, horizon//3) to max(5, horizon*2) in v3.8:
    the old floor of 2 days was too permissive, letting through noise factors
    whose IC vanished within a week.
    """
    return max(5, horizon * 2)


def adjusted_hl_max(horizon: int) -> int:
    """Return horizon-appropriate maximum IC half-life (days).

    The default data span is ~3 years (1095 days). The IC decay fit routinely
    caps at the old max of 365 days, causing 95%+ of factors to be rejected
    by the validation gate even when they carry genuine slow-decay signals.
    The cap is raised to 3650 days (10 years) to cover the full data span
    and prevent false rejection of valid slow-decay factors.

    Changed from min(365, max(60, horizon*6)) to min(3650, max(365, horizon*180))
    in v3.8: the old cap of 365 was hit by 94-99% of all evaluations (data span
    is ~1095 days), making the half-life gate a near-total blockade.
    """
    return min(3650, max(365, horizon * 180))


# BUG-17: strict cross-pool gate. New entry with same formula but different
# stock_pool needs cross_pool_score >= this to be accepted in strict mode.
# NOTE: cross_pool_score is on a 0-100 scale (see _cross_pool_validator.py
# _compute_score which returns min(100, max(0, score))). The value 5.0
# corresponds to 0.05 on a 0-1 scale.
STRICT_CROSS_POOL_MIN = 5.0
