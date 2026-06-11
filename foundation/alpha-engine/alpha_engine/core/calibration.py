"""Local→Cloud IC calibration.

Fitted on 2026-06-03 against 19 csi1000 active factors on quant-gpt.com
(pulled from API, matched against local alpha_zoo by expression string).

Findings:
  - For local |rank_ic| ≤ 0.04, ratio (cloud / local) is 0.4 - 1.05.
  - For local |rank_ic| > 0.04, ratio drops to 0.25 - 0.45 (overstatement).
  - Cloud IC has a soft ceiling around 0.045 regardless of how high
    local IC climbs (max observed = 0.0445 at local=0.1212).
  - No observed local IC ≥ 0.05 maps to cloud IC < 0.020.

Calibration: a piecewise cap that maps local IC to predicted cloud IC.
Conservative enough to use as a "passes cloud" gate.

All threshold constants are imported from alpha_engine.core.thresholds (SSOT)
to avoid magic-number duplication.
"""

from __future__ import annotations

import math

from alpha_engine.core.thresholds import (
    CLOUD_IC_MEAN,
    CLOUD_IC_IR,
    CLOUD_IR_CALIBRATION_CAP,
    CLOUD_IR_CALIBRATION_SLOPE,
)

# ── Empirical constants (from 2026-06-03 fit) ──────────────────────────
# Kept as module-level constants for backward compat with any external
# caller that imports them by name. The SSOT lives in thresholds.py.
LOCAL_CALIBRATION_CAP = 0.04      # Above this, no further cloud-side gain
LOCAL_CALIBRATION_SLOPE = 1.0     # Below cap, predict ~1:1 (slight pessimistic)
LOCAL_CALIBRATION_FLOOR = 0.005   # Below this, no signal (consistent with cloud noise)


def calibrate_ic(local_rank_ic: float | None,
                 pool: str | None = None) -> float:
    """Predict cloud IC from local backtest rank_ic.

    Returns signed calibrated IC. 0.0 if input is None / non-finite.
    Cloud IC has a soft ceiling around 0.045, so we cap.

    Args:
        local_rank_ic: Local backtest rank_ic (signed, e.g. -0.04 to +0.15)
        pool: Optional stock_pool hint (currently no per-pool calibration,
              but reserved for future per-universe fit)

    Returns:
        Predicted cloud IC (signed, capped at LOCAL_CALIBRATION_CAP)
    """
    if local_rank_ic is None:
        return 0.0
    try:
        v = float(local_rank_ic)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v) or math.isinf(v):
        return 0.0
    sign = 1.0 if v >= 0 else -1.0
    abs_v = abs(v)
    if abs_v < LOCAL_CALIBRATION_FLOOR:
        return 0.0
    # Piecewise: 1:1 below cap, flat cap above
    calibrated = min(abs_v * LOCAL_CALIBRATION_SLOPE, LOCAL_CALIBRATION_CAP)
    return sign * calibrated


def calibrate_ir(local_ic_ir: float | None) -> float:
    """Predict cloud IC_IR from local IC_IR.

    Cloud IR is roughly 30-50% of local IR based on the 19-fit sample
    (mean ratio ~ 0.4). Apply slope with soft cap.
    The slope (0.4) and cap (0.4) come from CLOUD_IR_CALIBRATION_SLOPE
    and CLOUD_IR_CALIBRATION_CAP in quantgpt.core.thresholds (SSOT).
    Note: IR calibration is noisier than IC — use only as a secondary signal.
    """
    if local_ic_ir is None:
        return 0.0
    try:
        v = float(local_ic_ir)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v) or math.isinf(v):
        return 0.0
    sign = 1.0 if v >= 0 else -1.0
    return sign * min(abs(v) * CLOUD_IR_CALIBRATION_SLOPE, CLOUD_IR_CALIBRATION_CAP)


def cloud_pass_predicted(local_rank_ic: float | None,
                         local_ic_ir: float | None,
                         ic_mean_threshold: float | None = None,
                         ic_ir_threshold: float | None = None) -> bool:
    """Predict whether a factor would pass quant-gpt.com cloud validation.

    Uses calibrate_ic / calibrate_ir and compares against cloud thresholds.
    Default thresholds come from alpha_engine.core.thresholds (SSOT):
      - CLOUD_IC_MEAN (0.015) — primary gate
      - CLOUD_IC_IR (0.15) — soft gate (only checked if local IR is available)
    IC_MEAN is the primary gate; IC_IR is a soft gate (only checked if
    the local IR is available — missing IR defaults to passing).
    """
    pred_ic = abs(calibrate_ic(local_rank_ic))
    if pred_ic < (ic_mean_threshold if ic_mean_threshold is not None else CLOUD_IC_MEAN):
        return False
    if local_ic_ir is None:
        return True  # No IR data, don't block on it
    pred_ir = abs(calibrate_ir(local_ic_ir))
    return pred_ir >= (ic_ir_threshold if ic_ir_threshold is not None else CLOUD_IC_IR)
