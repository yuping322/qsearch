"""IC utility functions — pure numpy computations.

Functions moved here from services/offline/batch_ic.py because they are
used by both engine/evaluator.py and services/offline/batch_ic.py.
Placing them in lib/ avoids an upward dependency from engine → services.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def _estimate_half_life_from_ic_series(ic_series: np.ndarray) -> float:
    """Estimate IC decay half-life from per-date IC series auto-correlation.

    Uses lag-1 auto-correlation (Bartlett's formula) to estimate effective
    sample size, then converts to half-life.

    Returns 0.0 when the series is too short (< 10) or the estimate is
    degenerate (r1 near ±1).  A value of 0.0 signals "no adjustment".
    """
    if len(ic_series) < 10:
        return 0.0
    a = np.asarray(ic_series[:-1], dtype=np.float64)
    b = np.asarray(ic_series[1:], dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 0.0
    r1 = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r1) or abs(r1) >= 1.0:
        return 0.0
    n_eff_ratio = (1.0 - r1) / (1.0 + r1)
    n_eff_ratio = max(0.0001, min(1.0, n_eff_ratio))
    with np.errstate(divide='ignore', invalid='ignore'):
        hl = -1.0 / np.log(max(1e-10, 1.0 - n_eff_ratio))
    hl = float(hl)
    return hl if np.isfinite(hl) and hl > 0 else 0.0


def decay_adjusted_ir(
    ic_series: np.ndarray,
    half_life: float | None = None,
    min_dates_for_ir: int = 5,
) -> float:
    """Compute IC IR with optional half-life decay adjustment.

    Standard IR = mean(IC) / std(IC).  When *half_life* is provided, the std
    is computed over effective independent observations rather than raw
    date count, making the IR consistent with the evaluator's ICDecay path.

    When *half_life* is None (default), it is auto-estimated from the
    IC series via :func:`_estimate_half_life_from_ic_series` — matching
    the evaluator's data-driven approach instead of a static config value.

    The adjustment uses N_eff = N * (1 - exp(-1/half_life)) so that
    rapidly-decaying signals (short half_life) are penalized with fewer
    effective observations, matching the evaluator's conservative IR path.
    """
    if len(ic_series) < min_dates_for_ir:
        return 0.0
    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))
    if ic_std <= 0:
        if ic_mean != 0.0:
            logger.warning(
                "[decay_adjusted_ir] constant IC series detected "
                "(ic_mean=%.6f, n=%d) — IR undefined, returning 0.0",
                ic_mean, len(ic_series),
            )
        return 0.0
    if half_life is None:
        half_life = _estimate_half_life_from_ic_series(ic_series)
    if half_life is not None and half_life > 0:
        n_eff = len(ic_series) * (1.0 - np.exp(-float(half_life) / len(ic_series)))
        ic_std = ic_std * np.sqrt(len(ic_series) / max(n_eff, 1e-12))
    return ic_mean / ic_std if ic_std > 0 else 0.0


def _cross_sectional_ic_numpy(
    factor_values: np.ndarray,
    forward_returns: np.ndarray,
    dates: np.ndarray,
    valid_mask: np.ndarray,
    min_stocks: int = 10,
    return_n_effective: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Compute per-date Spearman rank IC using numpy (vectorized by date)."""
    unique_dates = np.unique(dates)
    ic_list = []

    for d in unique_dates:
        mask = (dates == d) & valid_mask
        idx = np.where(mask)[0]
        if len(idx) < min_stocks:
            continue

        fv = factor_values[idx]
        fr = forward_returns[idx]
        joint_valid = np.isfinite(fv) & np.isfinite(fr)
        fv_clean = fv[joint_valid]
        fr_clean = fr[joint_valid]

        if len(fv_clean) < min_stocks:
            continue

        if fv_clean.std() <= 1e-12 or fr_clean.std() <= 1e-12:
            continue

        corr, _ = spearmanr(fv_clean, fr_clean)
        if not np.isnan(corr):
            ic_list.append(corr)

    ic_arr = np.array(ic_list, dtype=np.float64)
    if return_n_effective:
        n_effective = sum(1 for d in unique_dates if sum((dates == d) & valid_mask) >= min_stocks)
        return ic_arr, n_effective
    return ic_arr



@dataclass
class ICSummary:
    """Summary of Rank IC computation for a single factor expression."""
    expression: str
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_win_rate: float
    n_dates: int
    passed: bool
    n_effective_dates: int = 0
    ic_decay_half_life: float = 0.0




def lightweight_filter(
    factors: list['ICSummary'],
    ic_threshold: float = 0.02,
    ic_ir_threshold: float = 0.3,
    n_stocks: int | None = None,
    use_decay_adjusted_ir: bool = False,
) -> list['ICSummary']:
    """Apply Level 0 lightweight filter to a list of IC summaries.

    Keeps factors where |IC_mean| >= threshold AND |IC_IR| >= threshold.

    The IR threshold is pool-size adaptive: when n_stocks is provided
    and below the breakpoint (1000 by default), it is scaled by
    sqrt(n_stocks / 2000) — the empirical noise floor of rank-IC IR
    (noise ~ 1/sqrt(n_stocks)). See adjusted_ir_threshold in
    qsearch.core.thresholds for the exact curve.

    Downstream L1/L2/cloud gates keep their strict (unscaled) thresholds.
    """
    from qsearch.core.thresholds import adjusted_ir_threshold
    effective_ir = adjusted_ir_threshold(n_stocks, ic_ir_threshold)
    if effective_ir != ic_ir_threshold:
        logger.info(
            f"[L0] n_stocks={n_stocks}, IR threshold relaxed "
            f"{ic_ir_threshold:.2f}→{effective_ir:.2f}"
        )
    return [
        f for f in factors
        if abs(f.ic_mean) >= ic_threshold and abs(f.ic_ir) >= effective_ir
    ]


def compute_ic_summary_from_series(
    ic_series: np.ndarray,
    expression: str,
    half_life: float | None = None,
    ic_threshold: float = 0.02,
    ic_ir_threshold: float = 0.3,
) -> 'ICSummary':
    """Build an ICSummary from a pre-computed IC series, with optional decay-adjusted IR.

    Args:
        ic_series: Per-date IC values.
        expression: Factor expression string.
        half_life: IC half-life for decay-adjusted IR.  None = no adjustment.
        ic_threshold: |IC_mean| must be >= this to pass.
        ic_ir_threshold: |IC_IR| must be >= this to pass.

    Returns:
        ICSummary with decay-adjusted IR when half_life is provided.
    """
    if len(ic_series) == 0:
        return ICSummary(
            expression=expression,
            ic_mean=0.0, ic_std=0.0, ic_ir=0.0, ic_win_rate=0.0,
            n_dates=0, n_effective_dates=0,
            ic_decay_half_life=half_life or 0.0,
            passed=False,
        )
    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))
    ic_ir = decay_adjusted_ir(ic_series, half_life=half_life)
    ic_win_rate = float(np.sum(ic_series > 0) / len(ic_series))
    passed = abs(ic_mean) >= ic_threshold and abs(ic_ir) >= ic_ir_threshold
    return ICSummary(
        expression=expression,
        ic_mean=round(ic_mean, 6),
        ic_std=round(ic_std, 6),
        ic_ir=round(ic_ir, 4),
        ic_win_rate=round(ic_win_rate, 4),
        n_dates=len(ic_series),
        n_effective_dates=len(ic_series),
        ic_decay_half_life=half_life or 0.0,
        passed=passed,
    )


__all__ = [
    "_estimate_half_life_from_ic_series",
    "decay_adjusted_ir",
    "_cross_sectional_ic_numpy",
    "ICSummary",
    "lightweight_filter",
    "compute_ic_summary_from_series",
]
