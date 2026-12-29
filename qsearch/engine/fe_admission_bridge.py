"""Canonical bridge connecting QSearch factor discovery -> factor-evaluation -> factor-compute.

Responsibilities (strict repository boundary):
1. **In-QSearch Causality Redline** (``audit_expression_causality``):
   Because ``factor-evaluation`` unconditionally trusts pre-computed factor values,
   QSearch MUST verify strict causality locally before handoff. Any expression or
   callable whose historical values (``t <= cutoff_date``) change when future rows
   (``t > cutoff_date``) are perturbed is quarantined as ``CAUSALITY_VIOLATION``.
2. **PIT Long-to-Wide Adapter** (``long_to_wide_panel``):
   Converts QSearch's long ``(trade_date, stock_code)`` DataFrame into aligned
   wide ``(date x stock)`` panels (``close``, optional ``execution_price``,
   ``eligible``, ``tradable``, ``style_controls``, ``industry``).
3. **Hardened 6/7-Gate Batch Admission** (``run_fe_batch_admission``):
   Delegates all cross-sectional IC, half-life, 2x slippage/cost stress, staggered
   multi-tranche long-only tradability, optional Gate 7 style/industry de-shelling,
   greedy intra-batch & library deduplication, and BH/BY FDR to ``factor-evaluation``.
4. **Certificate & Manifest Export**:
   Emits JSON-safe ``oos_certificate`` dicts (compliant with ``AGENTS.md`` rule #4)
   and a clean ``factor-compute`` registration manifest for admitted factors only.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd


def _import_factor_evaluation():
    """Import ``factor_evaluation`` lazily with an actionable installation hint."""
    try:
        import factor_evaluation as fe
    except ImportError as exc:
        raise ImportError(
            "factor-evaluation is required for QSearch hard admission gating. "
            "Install it via `pip install -e /path/to/factor-evaluation` or "
            "`pip install qsearch[evaluation]`."
        ) from exc
    return fe


@dataclass(frozen=True)
class FEAdmissionConfig:
    """Fail-closed QSearch -> factor-evaluation admission configuration."""

    horizons: tuple[int, ...] = (5, 10, 20)
    primary_horizon: int = 20
    entry_shift: int = 1
    min_coverage: float = 0.70
    min_cross_section: int = 10
    min_icir: float = 0.45
    min_half_life_days: float = 5.0
    max_library_corr: float = 0.75
    require_long_only: bool = True
    n_groups: int = 5
    rebalance_every: int | None = None
    n_tranches: int = 4
    buy_cost_bps: float = 15.0
    sell_cost_bps: float = 20.0
    stress_cost_multiplier: float = 2.0
    min_stress_top_active_excess: float = 0.0
    min_top_active_excess: float = 0.0
    min_long_short_spread: float = 0.0
    min_monotonicity: float = 0.50
    min_gate_short_avoidance: float = 0.03
    min_neutralized_icir: float = 0.30
    min_ic_retention: float = 0.50
    fdr_alpha: float | None = 0.05
    fdr_method: Literal["BH", "BY"] = "BH"
    run_causality_audit: bool = True
    causality_cutoff_ratio: float = 0.75
    causality_atol: float = 1e-10
    causality_seed: int = 20261220

    def __post_init__(self) -> None:
        def _chk_int(v: Any, name: str, lo: int) -> None:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise TypeError(f"FEAdmissionConfig.{name} must be an int, got {type(v).__name__}")
            if int(v) < lo:
                raise ValueError(f"FEAdmissionConfig.{name} must be >= {lo}, got {v}")

        def _chk_flt(
            v: Any,
            name: str,
            *,
            lo: float | None = None,
            lo_exc: float | None = None,
            hi: float | None = None,
            hi_exc: float | None = None,
        ) -> None:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise TypeError(f"FEAdmissionConfig.{name} must be a real number, got {type(v).__name__}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"FEAdmissionConfig.{name} must be finite, got {v}")
            if lo is not None and fv < lo:
                raise ValueError(f"FEAdmissionConfig.{name} must be >= {lo}, got {fv}")
            if lo_exc is not None and fv <= lo_exc:
                raise ValueError(f"FEAdmissionConfig.{name} must be > {lo_exc}, got {fv}")
            if hi is not None and fv > hi:
                raise ValueError(f"FEAdmissionConfig.{name} must be <= {hi}, got {fv}")
            if hi_exc is not None and fv >= hi_exc:
                raise ValueError(f"FEAdmissionConfig.{name} must be < {hi_exc}, got {fv}")

        if not self.horizons or any(
            isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or int(h) < 1
            for h in self.horizons
        ):
            raise ValueError(f"FEAdmissionConfig.horizons must be non-empty positive ints, got {self.horizons!r}")
        _chk_int(self.primary_horizon, "primary_horizon", 1)
        _chk_int(self.entry_shift, "entry_shift", 0)
        _chk_flt(self.min_coverage, "min_coverage", lo=0.0, hi=1.0)
        _chk_int(self.min_cross_section, "min_cross_section", 2)
        _chk_flt(self.min_icir, "min_icir", lo=0.0)
        _chk_flt(self.min_half_life_days, "min_half_life_days", lo=0.0)
        _chk_flt(self.max_library_corr, "max_library_corr", lo_exc=0.0, hi=1.0)
        _chk_int(self.n_groups, "n_groups", 2)
        if self.rebalance_every is not None:
            _chk_int(self.rebalance_every, "rebalance_every", 1)
        _chk_int(self.n_tranches, "n_tranches", 1)
        _chk_flt(self.buy_cost_bps, "buy_cost_bps", lo=0.0, hi_exc=10000.0)
        _chk_flt(self.sell_cost_bps, "sell_cost_bps", lo=0.0, hi_exc=10000.0)
        _chk_flt(self.stress_cost_multiplier, "stress_cost_multiplier", lo=1.0)
        _chk_flt(self.min_stress_top_active_excess, "min_stress_top_active_excess")
        _chk_flt(self.min_top_active_excess, "min_top_active_excess")
        _chk_flt(self.min_long_short_spread, "min_long_short_spread")
        _chk_flt(self.min_monotonicity, "min_monotonicity", lo=-1.0, hi=1.0)
        _chk_flt(self.min_gate_short_avoidance, "min_gate_short_avoidance", lo=0.0)
        _chk_flt(self.min_neutralized_icir, "min_neutralized_icir")
        _chk_flt(self.min_ic_retention, "min_ic_retention")
        if self.fdr_alpha is not None:
            _chk_flt(self.fdr_alpha, "fdr_alpha", lo_exc=0.0, hi=1.0)
        if not isinstance(self.fdr_method, str) or self.fdr_method.upper() not in ("BH", "BY"):
            raise ValueError(f"FEAdmissionConfig.fdr_method must be 'BH' or 'BY', got {self.fdr_method!r}")
        _chk_flt(self.causality_cutoff_ratio, "causality_cutoff_ratio", lo=0.2, hi=0.95)
        _chk_flt(self.causality_atol, "causality_atol", lo=0.0)
        _chk_int(self.causality_seed, "causality_seed", 0)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["horizons"] = list(self.horizons)
        return raw


CausalAuditStatus = Literal["PASS", "CAUSALITY_VIOLATION", "COMPUTE_ERROR"]


@dataclass(frozen=True)
class CausalAuditResult:
    """Result of future-perturbation causality check for a single QSearch candidate."""

    factor_name: str
    passed: bool
    cutoff_date: str | None
    n_checked_cells: int
    n_changed_cells: int
    max_abs_diff: float
    detail: str
    status: CausalAuditStatus = "PASS"

    def to_dict(self) -> dict[str, Any]:
        mad = float(self.max_abs_diff)
        return {
            "factor_name": self.factor_name,
            "status": self.status,
            "passed": bool(self.passed),
            "cutoff_date": self.cutoff_date,
            "n_checked_cells": int(self.n_checked_cells),
            "n_changed_cells": int(self.n_changed_cells),
            "max_abs_diff": mad if math.isfinite(mad) else None,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WidePITPanel:
    """Strictly aligned wide (date x stock) PIT panel for factor-evaluation."""

    close: pd.DataFrame
    eligible: pd.DataFrame
    execution_price: pd.DataFrame | None = None
    tradable: pd.DataFrame | None = None
    benchmark_returns: pd.Series | None = None
    style_controls: dict[str, pd.DataFrame] | None = None
    industry: pd.DataFrame | None = None


@dataclass(frozen=True)
class QSearchAdmissionReport:
    """Complete QSearch -> factor-evaluation batch admission audit report."""

    config: FEAdmissionConfig
    causality_audits: dict[str, CausalAuditResult]
    causality_violations: tuple[str, ...]
    main_pool: tuple[str, ...]
    gate_only: tuple[str, ...]
    entry_overlay: tuple[str, ...]
    rejected: tuple[str, ...]
    certificates: dict[str, dict[str, Any]]
    summary: pd.DataFrame
    expressions: dict[str, str] = field(default_factory=dict)
    batch_result: Any = None
    compute_errors: tuple[str, ...] = ()
    regime_scoped: tuple[str, ...] = ()
    conditional_regime: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "main_pool": list(self.main_pool),
            "gate_only": list(self.gate_only),
            "entry_overlay": list(self.entry_overlay),
            "regime_scoped": list(self.regime_scoped),
            "conditional_regime": list(self.conditional_regime),
            "rejected": list(self.rejected),
            "causality_violations": list(self.causality_violations),
            "compute_errors": list(self.compute_errors),
            "causality_audits": {k: v.to_dict() for k, v in self.causality_audits.items()},
            "certificates": self.certificates,
        }

    def to_factor_compute_manifest(self) -> dict[str, Any]:
        """Export a clean registration manifest for factor-compute (admitted factors only)."""
        admitted_names = (
            list(self.main_pool) + list(self.gate_only) + list(self.entry_overlay)
        )
        entries: list[dict[str, Any]] = []
        for name in admitted_names:
            cert = self.certificates[name]
            entries.append(
                {
                    "factor_name": name,
                    "expression": self.expressions.get(name, ""),
                    "route": cert["route"],
                    "effective_direction": cert["effective_direction"],
                    "non_overlapping_icir": cert["non_overlapping_icir"],
                    "half_life_days": cert["half_life_days"],
                    "top_active_excess": cert["top_active_excess"],
                    "stress_top_active_excess": cert.get("stress_top_active_excess"),
                    "neutralized_icir": cert.get("neutralized_icir"),
                    "ic_retention_ratio": cert.get("ic_retention_ratio"),
                    "causality_passed": bool(cert.get("causality_passed", True)),
                    "oos_certificate": cert,
                }
            )
        return {
            "schema_version": "qsearch_fe_manifest_v1",
            "entry_shift": self.config.entry_shift,
            "primary_horizon": self.config.primary_horizon,
            "n_admitted": len(entries),
            "factors": entries,
        }

    def save_report(self, output_path: str | Path) -> Path:
        """Persist strict JSON audit report (``allow_nan=False``)."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return target

    def export_factor_manifest(
        self,
        output_path: str | Path | None = None,
        *,
        factor_compute_commit: str = "",
        factor_evaluation_commit: str = "",
        generated_at: str | None = None,
    ) -> dict[str, Any]:
        """Export admitted factors as ``factor_manifest/1.0`` via ``factor-evaluation``."""
        if self.batch_result is None:
            raise ValueError(
                "batch_result is unavailable (e.g., all candidates failed Gate 0 causality/compute)."
            )
        fe = _import_factor_evaluation()
        return fe.export_admitted_factors_manifest(
            self.batch_result,
            output_path=output_path,
            factor_compute_commit=factor_compute_commit,
            factor_evaluation_commit=factor_evaluation_commit,
            generated_at=generated_at,
            default_horizon=self.config.primary_horizon,
        )


def long_to_wide_panel(
    long_df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    close_col: str = "close",
    execution_price_col: str | None = "open",
    eligible_col: str | None = None,
    tradable_col: str | None = None,
    volume_col: str | None = "volume",
    style_cols: tuple[str, ...] = (),
    industry_col: str | None = None,
    benchmark_returns: pd.Series | None = None,
) -> WidePITPanel:
    """Convert QSearch long-format market DataFrame into a strictly aligned ``WidePITPanel``."""
    required = {date_col, symbol_col, close_col}
    missing = required - set(long_df.columns)
    if missing:
        raise ValueError(f"long_df missing required columns: {sorted(missing)}")

    df = long_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[symbol_col] = df[symbol_col].astype(str)
    df = df.sort_values([date_col, symbol_col]).drop_duplicates(
        subset=[date_col, symbol_col], keep="last"
    )

    def _piv(col: str, *, numeric: bool = True) -> pd.DataFrame:
        wide = df.pivot(index=date_col, columns=symbol_col, values=col)
        wide.index = pd.DatetimeIndex(wide.index)
        wide = wide.sort_index().sort_index(axis=1)
        if numeric:
            wide = wide.astype(np.float64)
        return wide

    close = _piv(close_col, numeric=True)
    close = close.where(close > 0.0)

    exec_price: pd.DataFrame | None = None
    if execution_price_col is not None and execution_price_col in df.columns:
        exec_price = _piv(execution_price_col, numeric=True).reindex_like(close)
        exec_price = exec_price.where(exec_price > 0.0)

    def _piv_bool(col: str) -> pd.DataFrame:
        raw = df.pivot(index=date_col, columns=symbol_col, values=col).reindex_like(close)
        # Avoid object-dtype .fillna(False) FutureWarning on Pandas 2.x/3.0
        return raw.eq(True) & close.notna()

    if eligible_col is not None and eligible_col in df.columns:
        eligible = _piv_bool(eligible_col)
    elif "in_universe" in df.columns:
        eligible = _piv_bool("in_universe")
    else:
        eligible = close.notna()

    tradable: pd.DataFrame | None = None
    if tradable_col is not None and tradable_col in df.columns:
        tradable = _piv_bool(tradable_col)
    elif volume_col is not None and volume_col in df.columns:
        vol = _piv(volume_col, numeric=True).reindex_like(close)
        tradable = close.notna() & (vol > 0.0)

    style_controls: dict[str, pd.DataFrame] | None = None
    if style_cols:
        style_controls = {}
        for col in style_cols:
            if col not in df.columns:
                raise ValueError(f"Style control column {col!r} not found in long_df")
            style_controls[col] = _piv(col, numeric=True).reindex_like(close)

    industry: pd.DataFrame | None = None
    if industry_col is not None and industry_col in df.columns:
        industry = _piv(industry_col, numeric=False).reindex_like(close)

    bench: pd.Series | None = None
    if benchmark_returns is not None:
        bench = benchmark_returns.copy()
        bench.index = pd.DatetimeIndex(bench.index)
        bench = bench.reindex(close.index).astype(np.float64)

    return WidePITPanel(
        close=close,
        eligible=eligible,
        execution_price=exec_price,
        tradable=tradable,
        benchmark_returns=bench,
        style_controls=style_controls,
        industry=industry,
    )


def evaluate_qsearch_expression_wide(
    expression: str,
    long_df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    strict_causal: bool = True,
) -> pd.DataFrame:
    """Evaluate a QSearch expression string on ``long_df`` and return wide (date x stock)."""
    from qsearch.lib.expression import parse_expression

    df = long_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[symbol_col] = df[symbol_col].astype(str)
    df = (
        df.sort_values([date_col, symbol_col])
        .drop_duplicates(subset=[date_col, symbol_col], keep="last")
        .reset_index(drop=True)
    )

    fn = parse_expression(expression, strict_causal=strict_causal)
    values = fn(df)
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"Expression {expression!r} returned {values.shape[1]} columns")
        values = values.iloc[:, 0]
    series = pd.Series(np.asarray(values, dtype=np.float64), index=df.index)
    tmp = pd.DataFrame(
        {
            date_col: df[date_col],
            symbol_col: df[symbol_col],
            "_val": series,
        }
    )
    wide = tmp.pivot(index=date_col, columns=symbol_col, values="_val")
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index().sort_index(axis=1).astype(np.float64)


def audit_expression_causality(
    factor_name: str,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame],
    long_df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    cutoff_ratio: float = 0.75,
    atol: float = 1e-10,
    seed: int = 20261220,
) -> tuple[CausalAuditResult, pd.DataFrame | None]:
    """Verify strict causality via future-row perturbation on ``t > cutoff_date``.

    Returns ``(CausalAuditResult, original_wide_factor_or_None)``.
    """
    if not (0.2 <= cutoff_ratio <= 0.95):
        raise ValueError(f"cutoff_ratio must be in [0.2, 0.95], got {cutoff_ratio}")

    df = long_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    unique_dates = pd.DatetimeIndex(sorted(df[date_col].dropna().unique()))
    if len(unique_dates) < 10:
        return (
            CausalAuditResult(
                factor_name=factor_name,
                passed=False,
                cutoff_date=None,
                n_checked_cells=0,
                n_changed_cells=0,
                max_abs_diff=float("nan"),
                detail=f"Insufficient dates ({len(unique_dates)} < 10) for causality audit",
                status="COMPUTE_ERROR",
            ),
            None,
        )

    cutoff_idx = max(2, min(len(unique_dates) - 3, int(len(unique_dates) * cutoff_ratio)))
    cutoff_date = unique_dates[cutoff_idx]

    try:
        orig_wide = compute_fn(df)
    except Exception as exc:
        if isinstance(exc, ValueError) and "lookahead" in str(exc).lower():
            return (
                CausalAuditResult(
                    factor_name=factor_name,
                    passed=False,
                    cutoff_date=str(cutoff_date.date()),
                    n_checked_cells=0,
                    n_changed_cells=0,
                    max_abs_diff=float("nan"),
                    detail=f"CAUSALITY_VIOLATION (static strict_causal block): {exc}",
                    status="CAUSALITY_VIOLATION",
                ),
                None,
            )
        return (
            CausalAuditResult(
                factor_name=factor_name,
                passed=False,
                cutoff_date=str(cutoff_date.date()),
                n_checked_cells=0,
                n_changed_cells=0,
                max_abs_diff=float("nan"),
                detail=f"Compute error on original panel: {type(exc).__name__}: {exc}",
                status="COMPUTE_ERROR",
            ),
            None,
        )

    # Perturb every numeric feature strictly AFTER cutoff_date
    pert_df = df.copy()
    future_mask = pert_df[date_col] > cutoff_date
    rng = np.random.default_rng(seed)
    protected_cols = {date_col, symbol_col}
    for col in pert_df.columns:
        if col in protected_cols:
            continue
        if pd.api.types.is_bool_dtype(pert_df[col]):
            continue
        if pd.api.types.is_numeric_dtype(pert_df[col]):
            n_fut = int(future_mask.sum())
            # Cast column to float64 before float assignment (prevents int64 LossySetitem FutureWarning)
            if not pd.api.types.is_float_dtype(pert_df[col]):
                pert_df[col] = pert_df[col].astype(np.float64)
            vals = pert_df.loc[future_mask, col].to_numpy(dtype=np.float64, copy=True)
            shocks = rng.uniform(0.35, 2.75, size=n_fut)
            # Keep strictly positive columns positive while applying large multiplicative shock
            pert_df.loc[future_mask, col] = vals * shocks + rng.normal(0.0, 0.25, size=n_fut)

    try:
        pert_wide = compute_fn(pert_df)
    except Exception as exc:
        return (
            CausalAuditResult(
                factor_name=factor_name,
                passed=False,
                cutoff_date=str(cutoff_date.date()),
                n_checked_cells=0,
                n_changed_cells=0,
                max_abs_diff=float("nan"),
                detail=f"Compute error on perturbed panel: {type(exc).__name__}: {exc}",
                status="COMPUTE_ERROR",
            ),
            None,
        )

    orig_hist = orig_wide.loc[orig_wide.index <= cutoff_date]
    pert_hist = pert_wide.reindex_like(orig_hist)

    a = orig_hist.to_numpy(dtype=np.float64)
    b = pert_hist.to_numpy(dtype=np.float64)
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    nan_mismatch = a_nan ^ b_nan
    inf_mismatch = (np.isposinf(a) ^ np.isposinf(b)) | (np.isneginf(a) ^ np.isneginf(b))
    both_finite = np.isfinite(a) & np.isfinite(b)
    abs_diff = np.zeros_like(a, dtype=np.float64)
    abs_diff[both_finite] = np.abs(a[both_finite] - b[both_finite])
    val_mismatch = both_finite & (abs_diff > atol)
    changed = nan_mismatch | inf_mismatch | val_mismatch

    n_changed = int(changed.sum())
    n_checked = int(a.size)
    max_diff = float(np.max(abs_diff[both_finite])) if bool(both_finite.any()) else 0.0

    if n_changed > 0:
        return (
            CausalAuditResult(
                factor_name=factor_name,
                passed=False,
                cutoff_date=str(cutoff_date.date()),
                n_checked_cells=n_checked,
                n_changed_cells=n_changed,
                max_abs_diff=max_diff,
                detail=(
                    f"CAUSALITY_VIOLATION: {n_changed}/{n_checked} historical cells "
                    f"(<= {cutoff_date.date()}) changed after future perturbation "
                    f"(max_abs_diff={max_diff:.3e})"
                ),
                status="CAUSALITY_VIOLATION",
            ),
            None,
        )

    return (
        CausalAuditResult(
            factor_name=factor_name,
            passed=True,
            cutoff_date=str(cutoff_date.date()),
            n_checked_cells=n_checked,
            n_changed_cells=0,
            max_abs_diff=max_diff,
            detail=f"PASS: 0/{n_checked} historical cells changed (<= {cutoff_date.date()})",
            status="PASS",
        ),
        orig_wide,
    )


def run_fe_batch_admission(
    *,
    panel: WidePITPanel,
    candidate_factors: dict[str, pd.DataFrame] | None = None,
    candidate_expressions: dict[str, str] | None = None,
    candidate_callables: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None,
    long_df: pd.DataFrame | None = None,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    existing_library: dict[str, pd.DataFrame] | None = None,
    directions: dict[str, Literal[1, -1]] | None = None,
    total_trials: int | None = None,
    config: FEAdmissionConfig | None = None,
) -> QSearchAdmissionReport:
    """Run QSearch causality audit + hardened factor-evaluation 6/7-gate batch admission.

    Supports three candidate input styles (which can be combined):
    - ``candidate_expressions``: QSearch expression strings (evaluated & causality-audited on ``long_df``).
    - ``candidate_callables``: custom callables ``fn(long_df) -> wide_df`` (causality-audited on ``long_df``).
    - ``candidate_factors``: pre-computed wide ``(date x stock)`` DataFrames.
    """
    fe = _import_factor_evaluation()
    cfg = config or FEAdmissionConfig()

    causality_audits: dict[str, CausalAuditResult] = {}
    causality_violations: list[str] = []
    compute_errors: list[str] = []
    verified_factors: dict[str, pd.DataFrame] = {}
    expressions_map: dict[str, str] = {}

    if (candidate_expressions or candidate_callables) and long_df is None:
        raise ValueError(
            "long_df is required when candidate_expressions or candidate_callables are provided."
        )

    def _seen_name(n: str) -> bool:
        return n in verified_factors or n in causality_violations or n in compute_errors

    def _record_gate0_failure(n: str, c_res: CausalAuditResult) -> None:
        causality_audits[n] = c_res
        if c_res.status == "COMPUTE_ERROR":
            compute_errors.append(n)
        else:
            causality_violations.append(n)

    # 1. Evaluate & causality-audit QSearch expression strings
    if candidate_expressions:
        assert long_df is not None
        for name, expr in candidate_expressions.items():
            expressions_map[name] = expr

            def _eval_expr(
                df_in: pd.DataFrame,
                _expr: str = expr,
            ) -> pd.DataFrame:
                return evaluate_qsearch_expression_wide(
                    _expr, df_in, date_col=date_col, symbol_col=symbol_col
                )

            if cfg.run_causality_audit:
                c_res, wide = audit_expression_causality(
                    name,
                    _eval_expr,
                    long_df,
                    date_col=date_col,
                    symbol_col=symbol_col,
                    cutoff_ratio=cfg.causality_cutoff_ratio,
                    atol=cfg.causality_atol,
                    seed=cfg.causality_seed,
                )
                if not c_res.passed or wide is None:
                    _record_gate0_failure(name, c_res)
                    continue
                causality_audits[name] = c_res
                verified_factors[name] = wide
            else:
                try:
                    verified_factors[name] = _eval_expr(long_df)
                except Exception as exc:
                    _record_gate0_failure(
                        name,
                        CausalAuditResult(
                            factor_name=name,
                            passed=False,
                            cutoff_date=None,
                            n_checked_cells=0,
                            n_changed_cells=0,
                            max_abs_diff=float("nan"),
                            detail=f"Compute error: {type(exc).__name__}: {exc}",
                            status="COMPUTE_ERROR",
                        ),
                    )

    # 2. Evaluate & causality-audit custom callables
    if candidate_callables:
        assert long_df is not None
        for name, fn in candidate_callables.items():
            if _seen_name(name):
                raise ValueError(f"Duplicate candidate name: {name!r}")
            if cfg.run_causality_audit:
                c_res, wide = audit_expression_causality(
                    name,
                    fn,
                    long_df,
                    date_col=date_col,
                    symbol_col=symbol_col,
                    cutoff_ratio=cfg.causality_cutoff_ratio,
                    atol=cfg.causality_atol,
                    seed=cfg.causality_seed,
                )
                if not c_res.passed or wide is None:
                    _record_gate0_failure(name, c_res)
                    continue
                causality_audits[name] = c_res
                verified_factors[name] = wide
            else:
                try:
                    verified_factors[name] = fn(long_df)
                except Exception as exc:
                    _record_gate0_failure(
                        name,
                        CausalAuditResult(
                            factor_name=name,
                            passed=False,
                            cutoff_date=None,
                            n_checked_cells=0,
                            n_changed_cells=0,
                            max_abs_diff=float("nan"),
                            detail=f"Compute error: {type(exc).__name__}: {exc}",
                            status="COMPUTE_ERROR",
                        ),
                    )

    # 3. Add pre-computed wide factors
    if candidate_factors:
        for name, f_df in candidate_factors.items():
            if _seen_name(name):
                raise ValueError(f"Duplicate candidate name: {name!r}")
            verified_factors[name] = f_df

    # 4. Run hardened factor-evaluation batch admission on all causal candidates
    certificates: dict[str, dict[str, Any]] = {}
    for bad_name in causality_violations:
        c_audit = causality_audits[bad_name]
        certificates[bad_name] = {
            "factor_name": bad_name,
            "admitted": False,
            "route": "REJECT",
            "causality_passed": False,
            "compute_error": False,
            "causality_audit": c_audit.to_dict(),
            "qsearch_expression": expressions_map.get(bad_name, ""),
            "gates": [
                {
                    "name": "gate0_qsearch_causality",
                    "passed": False,
                    "metric_value": float(c_audit.n_changed_cells),
                    "threshold": 0.0,
                    "detail": c_audit.detail,
                }
            ],
        }
    for err_name in compute_errors:
        c_audit = causality_audits[err_name]
        certificates[err_name] = {
            "factor_name": err_name,
            "admitted": False,
            "route": "REJECT",
            "causality_passed": False,
            "compute_error": True,
            "causality_audit": c_audit.to_dict(),
            "qsearch_expression": expressions_map.get(err_name, ""),
            "gates": [
                {
                    "name": "gate0_qsearch_compute_error",
                    "passed": False,
                    "metric_value": 0.0,
                    "threshold": 0.0,
                    "detail": c_audit.detail,
                }
            ],
        }

    gate0_rejected = list(causality_violations) + list(compute_errors)
    if not verified_factors:
        empty_summary = pd.DataFrame(
            columns=["factor", "admitted", "route", "icir", "causality_passed"]
        )
        return QSearchAdmissionReport(
            config=cfg,
            causality_audits=causality_audits,
            causality_violations=tuple(causality_violations),
            compute_errors=tuple(compute_errors),
            main_pool=(),
            gate_only=(),
            entry_overlay=(),
            rejected=tuple(gate0_rejected),
            certificates=certificates,
            summary=empty_summary,
            expressions=expressions_map,
        )

    audit_kwargs: dict[str, Any] = {
        "horizons": cfg.horizons,
        "primary_horizon": cfg.primary_horizon,
        "entry_shift": cfg.entry_shift,
        "min_coverage": cfg.min_coverage,
        "min_cross_section": cfg.min_cross_section,
        "min_icir": cfg.min_icir,
        "min_half_life_days": cfg.min_half_life_days,
        "max_library_corr": cfg.max_library_corr,
        "require_long_only": cfg.require_long_only,
        "n_groups": cfg.n_groups,
        "rebalance_every": cfg.rebalance_every,
        "n_tranches": cfg.n_tranches,
        "buy_cost_bps": cfg.buy_cost_bps,
        "sell_cost_bps": cfg.sell_cost_bps,
        "stress_cost_multiplier": cfg.stress_cost_multiplier,
        "min_stress_top_active_excess": cfg.min_stress_top_active_excess,
        "min_top_active_excess": cfg.min_top_active_excess,
        "min_long_short_spread": cfg.min_long_short_spread,
        "min_monotonicity": cfg.min_monotonicity,
        "min_gate_short_avoidance": cfg.min_gate_short_avoidance,
        "execution_price": panel.execution_price,
        "benchmark_returns": panel.benchmark_returns,
        "tradable": panel.tradable,
    }
    if panel.style_controls is not None or panel.industry is not None:
        audit_kwargs["style_controls"] = panel.style_controls
        audit_kwargs["industry"] = panel.industry
        audit_kwargs["min_neutralized_icir"] = cfg.min_neutralized_icir
        audit_kwargs["min_ic_retention"] = cfg.min_ic_retention

    if total_trials is not None:
        audit_kwargs["total_trials"] = total_trials
    batch_res = fe.audit_factor_batch(
        verified_factors,
        panel.close,
        eligible=panel.eligible,
        existing_library=existing_library,
        directions=directions,
        fdr_alpha=cfg.fdr_alpha,
        fdr_method=cfg.fdr_method.upper(),
        **audit_kwargs,
    )

    for name, res in batch_res.results.items():
        cert = res.to_dict()
        cert["causality_passed"] = True
        if name in causality_audits:
            cert["causality_audit"] = causality_audits[name].to_dict()
        if name in expressions_map:
            cert["qsearch_expression"] = expressions_map[name]
        certificates[name] = cert

    all_rejected = tuple(gate0_rejected + list(batch_res.rejected))

    return QSearchAdmissionReport(
        config=cfg,
        causality_audits=causality_audits,
        causality_violations=tuple(causality_violations),
        compute_errors=tuple(compute_errors),
        main_pool=tuple(batch_res.main_pool),
        gate_only=tuple(batch_res.gate_only),
        entry_overlay=tuple(batch_res.entry_overlay),
        rejected=all_rejected,
        certificates=certificates,
        summary=batch_res.summary,
        expressions=expressions_map,
        batch_result=batch_res,
    )



@dataclass
class MultiPoolAdmissionReport:
    """Multi-pool wrapper over ``QSearchAdmissionReport`` / ``BatchAdmissionResult``."""

    config: FEAdmissionConfig
    pool_reports: dict[str, QSearchAdmissionReport]
    skipped_factors: dict[str, str]
    n_dates: int
    n_symbols: int
    start_date: str
    end_date: str

    def summary_dataframe(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for pool_id in sorted(self.pool_reports.keys()):
            df = self.pool_reports[pool_id].summary.copy()
            if df.empty:
                continue
            df.insert(0, "pool_id", pool_id)
            frames.append(df)
        if not frames:
            return pd.DataFrame(
                columns=["pool_id", "factor_name", "route", "admitted", "non_overlapping_icir"]
            )
        return pd.concat(frames, ignore_index=True)

    def admitted_dataframe(self) -> pd.DataFrame:
        df = self.summary_dataframe()
        if df.empty or "admitted" not in df.columns:
            return df
        return df[df["admitted"].astype(bool)].reset_index(drop=True)

    def save_artifacts(
        self,
        out_dir: str | Path,
        *,
        manifest_pool: str | None = None,
        factor_compute_commit: str = "",
        factor_evaluation_commit: str = "",
        generated_at: str | None = None,
    ) -> dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary_path = out / "fe_audit_summary.csv"
        admitted_path = out / "fe_admitted_factors.csv"
        self.summary_dataframe().to_csv(summary_path, index=False)
        self.admitted_dataframe().to_csv(admitted_path, index=False)
        paths: dict[str, str] = {
            "summary_csv": str(summary_path),
            "admitted_csv": str(admitted_path),
        }
        target_pools = [manifest_pool] if manifest_pool is not None else sorted(self.pool_reports.keys())
        for pid in target_pools:
            rep = self.pool_reports[pid]
            if rep.batch_result is None:
                continue
            fname = (
                "admitted_factors_manifest.json"
                if manifest_pool is not None
                else f"admitted_factors_manifest_{pid}.json"
            )
            m_path = out / fname
            rep.export_factor_manifest(
                output_path=m_path,
                factor_compute_commit=factor_compute_commit,
                factor_evaluation_commit=factor_evaluation_commit,
                generated_at=generated_at,
            )
            key = "factor_manifest" if manifest_pool is not None else f"factor_manifest_{pid}"
            paths[key] = str(m_path)
        return paths


def run_fe_multi_pool_admission(
    *,
    panel: WidePITPanel,
    pools: dict[str, Any],
    candidate_factors: dict[str, pd.DataFrame] | None = None,
    candidate_expressions: dict[str, str] | None = None,
    candidate_callables: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None,
    long_df: pd.DataFrame | None = None,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    existing_library: dict[str, pd.DataFrame] | None = None,
    directions: dict[str, Literal[1, -1]] | None = None,
    skipped_factors: dict[str, str] | None = None,
    config: FEAdmissionConfig | None = None,
) -> MultiPoolAdmissionReport:
    """Run ``run_fe_batch_admission`` across multiple ``PoolDefinition`` masks."""
    cfg = config or FEAdmissionConfig()
    close = panel.close
    cand_dict = (
        {fid: df.reindex(index=close.index, columns=close.columns) for fid, df in sorted(candidate_factors.items())}
        if candidate_factors
        else None
    )
    lib_dict = (
        {cid: df.reindex(index=close.index, columns=close.columns) for cid, df in sorted(existing_library.items())}
        if existing_library
        else None
    )

    pool_reports: dict[str, QSearchAdmissionReport] = {}
    for pid in sorted(pools.keys()):
        pdef = pools[pid]
        mask = pdef.mask if hasattr(pdef, "mask") else pdef
        base_eligible = (
            panel.eligible.reindex(index=close.index, columns=close.columns).eq(True)
            if panel.eligible is not None
            else close.notna()
        )
        eligible = (
            mask.reindex(index=close.index, columns=close.columns).eq(True)
            & base_eligible
            & close.notna()
        )
        pool_panel = replace(panel, eligible=eligible)
        pool_reports[pid] = run_fe_batch_admission(
            panel=pool_panel,
            candidate_factors=cand_dict,
            candidate_expressions=candidate_expressions,
            candidate_callables=candidate_callables,
            long_df=long_df,
            date_col=date_col,
            symbol_col=symbol_col,
            existing_library=lib_dict,
            directions=directions,
            config=cfg,
        )

    idx = close.index
    return MultiPoolAdmissionReport(
        config=cfg,
        pool_reports=pool_reports,
        skipped_factors=dict(skipped_factors or {}),
        n_dates=len(idx),
        n_symbols=close.shape[1],
        start_date=str(pd.Timestamp(idx[0]).date()) if len(idx) > 0 else "",
        end_date=str(pd.Timestamp(idx[-1]).date()) if len(idx) > 0 else "",
    )


def run_conditional_admission(
    *,
    panel: WidePITPanel,
    regime_series: pd.Series,
    target_regimes_map: dict[str, tuple[str, ...] | list[str]],
    candidate_expressions: dict[str, str] | None = None,
    candidate_factors: dict[str, pd.DataFrame] | None = None,
    long_df: pd.DataFrame | None = None,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    directions: dict[str, Literal[1, -1]] | None = None,
    horizon: int = 5,
    extra_fields: object | None = None,
    config: FEAdmissionConfig | None = None,
    conditional_config: Any | None = None,
) -> QSearchAdmissionReport:
    """Run Gate 0 causality audit + alpha-governor C1-C6 conditional regime admission."""
    from qsearch.engine.conditional_evaluator import (
        admit_conditional_candidates,
        compute_daily_rank_ic_series,
    )

    cfg = config or FEAdmissionConfig(primary_horizon=horizon, horizons=(horizon,))
    causality_audits: dict[str, CausalAuditResult] = {}
    causality_violations: list[str] = []
    compute_errors: list[str] = []
    verified_factors: dict[str, pd.DataFrame] = {}
    expressions_map: dict[str, str] = {}

    if candidate_expressions:
        if long_df is None:
            raise ValueError("long_df is required when candidate_expressions are provided.")
        for name, expr in candidate_expressions.items():
            expressions_map[name] = expr

            def _eval_expr(df_in: pd.DataFrame, _expr: str = expr) -> pd.DataFrame:
                from qsearch.lib.expression import parse_expression

                df = df_in.copy()
                df[date_col] = pd.to_datetime(df[date_col])
                df[symbol_col] = df[symbol_col].astype(str)
                df = (
                    df.sort_values([date_col, symbol_col])
                    .drop_duplicates(subset=[date_col, symbol_col], keep="last")
                    .reset_index(drop=True)
                )
                fn = parse_expression(_expr, strict_causal=True, extra_fields=extra_fields)
                vals = fn(df)
                ser = pd.Series(np.asarray(vals, dtype=np.float64), index=df.index)
                wide = pd.DataFrame(
                    {date_col: df[date_col], symbol_col: df[symbol_col], "_val": ser}
                ).pivot(index=date_col, columns=symbol_col, values="_val")
                wide.index = pd.DatetimeIndex(wide.index)
                return wide.sort_index().sort_index(axis=1).astype(np.float64)

            if cfg.run_causality_audit:
                c_res, wide = audit_expression_causality(
                    name,
                    _eval_expr,
                    long_df,
                    date_col=date_col,
                    symbol_col=symbol_col,
                    cutoff_ratio=cfg.causality_cutoff_ratio,
                    atol=cfg.causality_atol,
                    seed=cfg.causality_seed,
                )
                causality_audits[name] = c_res
                if not c_res.passed or wide is None:
                    if c_res.status == "COMPUTE_ERROR":
                        compute_errors.append(name)
                    else:
                        causality_violations.append(name)
                    continue
                verified_factors[name] = wide
            else:
                try:
                    verified_factors[name] = _eval_expr(long_df)
                except Exception as exc:
                    compute_errors.append(name)
                    causality_audits[name] = CausalAuditResult(
                        factor_name=name,
                        passed=False,
                        cutoff_date=None,
                        n_checked_cells=0,
                        n_changed_cells=0,
                        max_abs_diff=float("nan"),
                        detail=f"Compute error: {type(exc).__name__}: {exc}",
                        status="COMPUTE_ERROR",
                    )

    if candidate_factors:
        for name, f_df in candidate_factors.items():
            verified_factors[name] = f_df

    certificates: dict[str, dict[str, Any]] = {}
    for bad_name in causality_violations + compute_errors:
        c_audit = causality_audits[bad_name]
        certificates[bad_name] = {
            "factor_name": bad_name,
            "admitted": False,
            "route": "REJECT",
            "causality_passed": False,
            "compute_error": c_audit.status == "COMPUTE_ERROR",
            "causality_audit": c_audit.to_dict(),
            "qsearch_expression": expressions_map.get(bad_name, ""),
            "gates": [
                {
                    "name": "gate0_qsearch_causality",
                    "passed": False,
                    "metric_value": float(c_audit.n_changed_cells),
                    "threshold": 0.0,
                    "detail": c_audit.detail,
                }
            ],
        }

    ic_map: dict[str, pd.Series] = {}
    for name, f_wide in verified_factors.items():
        if name not in target_regimes_map:
            continue
        ic_map[name] = compute_daily_rank_ic_series(
            f_wide,
            panel.close,
            horizon=horizon,
            delay=cfg.entry_shift,
            min_cross_section=min(cfg.min_cross_section, max(2, panel.close.shape[1])),
        )

    cond_certs = admit_conditional_candidates(
        ic_map,
        regime_series,
        target_regimes_map,
        directions=directions,
        horizon=horizon,
        config=conditional_config,
    ) if ic_map else {}

    admitted_cond: list[str] = []
    rejected: list[str] = list(causality_violations) + list(compute_errors)
    summary_rows: list[dict[str, Any]] = []

    for name, cert in cond_certs.items():
        cert["causality_passed"] = True
        if name in causality_audits:
            cert["causality_audit"] = causality_audits[name].to_dict()
        if name in expressions_map:
            cert["qsearch_expression"] = expressions_map[name]
        certificates[name] = cert
        if cert["admitted"]:
            admitted_cond.append(name)
        else:
            rejected.append(name)
        summary_rows.append(
            {
                "factor": name,
                "admitted": bool(cert["admitted"]),
                "route": cert["route"],
                "target_regimes": ",".join(cert.get("target_regimes", ())),
                "target_icir_oos": cert.get("target_icir_oos"),
                "interaction_tstat": cert.get("interaction_tstat"),
                "causality_passed": True,
            }
        )

    return QSearchAdmissionReport(
        config=cfg,
        causality_audits=causality_audits,
        causality_violations=tuple(causality_violations),
        compute_errors=tuple(compute_errors),
        main_pool=(),
        gate_only=(),
        entry_overlay=(),
        conditional_regime=tuple(admitted_cond),
        rejected=tuple(rejected),
        certificates=certificates,
        summary=pd.DataFrame(summary_rows),
        expressions=expressions_map,
    )


def export_factor_manifest_v1_1(
    *reports: QSearchAdmissionReport,
    output_path: str | Path | None = None,
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Export admitted factors across unconditional & conditional reports as ``factor_manifest/1.1``.

    The emitted payload is directly validated by ``alpha_governor.contracts.load_factor_metas_from_manifest``.
    """
    from datetime import datetime, timezone

    factors_out: dict[str, dict[str, Any]] = {}
    for rep in reports:
        admitted = (
            list(rep.main_pool)
            + list(rep.gate_only)
            + list(rep.entry_overlay)
            + list(rep.regime_scoped)
            + list(rep.conditional_regime)
        )
        for name in admitted:
            cert = rep.certificates.get(name, {})
            route = str(cert.get("route", "MAIN_POOL"))
            direction = int(cert.get("effective_direction", cert.get("direction", 1)) or 1)
            if direction not in (-1, 1):
                direction = 1
            best_horizon = int(cert.get("best_horizon", rep.config.primary_horizon) or rep.config.primary_horizon)
            entry: dict[str, Any] = {
                "route": route,
                "direction": direction,
                "best_horizon": max(1, best_horizon),
                "gate6_pass": bool(cert.get("gate6_pass", cert.get("admitted", True))),
                "qsearch_expression": rep.expressions.get(name, cert.get("qsearch_expression", "")),
            }
            if cert.get("regime_affinity") in (-1, 0, 1):
                entry["regime_affinity"] = int(cert["regime_affinity"])
            if cert.get("target_regimes"):
                entry["target_regimes"] = [str(r).strip().upper() for r in cert["target_regimes"]]
            if cert.get("valid_regime"):
                entry["valid_regime"] = str(cert["valid_regime"])
            if isinstance(cert.get("conditional_icir_by_regime"), dict):
                cleaned = {
                    str(k).strip().upper(): float(v)
                    for k, v in cert["conditional_icir_by_regime"].items()
                    if v is not None and math.isfinite(float(v))
                }
                if cleaned:
                    entry["conditional_icir_by_regime"] = cleaned
            off_floor = cert.get("off_regime_floor_ic")
            if off_floor is not None and not isinstance(off_floor, bool) and math.isfinite(float(off_floor)):
                entry["off_regime_floor_ic"] = float(off_floor)
            factors_out[name] = entry

    payload: dict[str, Any] = {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": str(factor_compute_commit),
        "factor_evaluation_commit": str(factor_evaluation_commit),
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "factors": factors_out,
    }
    from factor_evaluation import compute_manifest_sha256

    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return payload

