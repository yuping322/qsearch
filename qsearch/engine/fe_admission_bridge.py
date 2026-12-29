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
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from qsearch.engine.manifest import (
    check_admission_evidence,
    publish,
    release_source,
    seal_qsearch_manifest,
    write_json_atomically,
)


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
        if self.run_causality_audit is not True:
            raise ValueError("Gate 0 is mandatory for QSearch admission")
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
        _check_certificates(self)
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
                    "causality_passed": cert["causality_passed"],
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
        _check_certificates(self)
        source = release_source(factor_compute_commit, factor_evaluation_commit, generated_at)
        fe = _import_factor_evaluation()
        manifest = fe.export_admitted_factors_manifest(
            self.batch_result, **source, default_horizon=self.config.primary_horizon,
        )
        for name, entry in manifest["factors"].items():
            _attach_evidence(self, name, entry)
        seal_qsearch_manifest(manifest)
        if output_path is not None:
            write_json_atomically(manifest, output_path)
        return manifest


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
    extra_fields: object | None = None,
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

    fn = parse_expression(expression, strict_causal=strict_causal, extra_fields=extra_fields)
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
    """Audit a user callable against both perturbed and truncated market history."""
    return _audit(
        factor_name, compute_fn, long_df, date_col, symbol_col,
        cutoff_ratio, atol, seed, replay_all=True,
    )


def _audit(
    name: str,
    compute: Callable[[pd.DataFrame], pd.DataFrame],
    long_df: pd.DataFrame,
    date_col: str,
    symbol_col: str,
    cutoff_ratio: float,
    atol: float,
    seed: int,
    *,
    replay_all: bool,
) -> tuple[CausalAuditResult, pd.DataFrame | None]:
    if not 0.2 <= cutoff_ratio <= 0.95 or not math.isfinite(atol) or atol < 0:
        raise ValueError("Invalid Gate 0 cutoff ratio or tolerance")

    df = long_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    dates = pd.DatetimeIndex(sorted(df[date_col].dropna().unique()))
    checked = changed = 0
    max_diff = 0.0
    cutoff = None

    def fail(detail: str, *, leak: bool = False) -> tuple[CausalAuditResult, None]:
        status: CausalAuditStatus = "CAUSALITY_VIOLATION" if leak else "COMPUTE_ERROR"
        return CausalAuditResult(
            name, False, cutoff, checked, changed, max_diff, f"{status}: {detail}", status
        ), None

    if len(dates) < 10 or df[date_col].isna().any():
        return fail("Gate 0 needs at least 10 dates and no missing timestamps")
    idx = max(2, min(len(dates) - 3, int(len(dates) * cutoff_ratio)))
    cut = dates[idx]
    cutoff = str(cut.date())
    try:
        original = compute(df.copy())
        if not original.index.is_unique or not original.columns.is_unique or not original.index.isin(dates).all():
            return fail("Invalid or duplicate factor axes")
        history = original.loc[original.index <= cut]
        if not np.isfinite(history.to_numpy(dtype=float)).any():
            return fail("No finite historical observations to audit")
        future = df[date_col] > cut
        perturbed = df.copy()
        rng = np.random.default_rng(seed)
        for col in df.columns:
            if col in (date_col, symbol_col):
                continue
            if pd.api.types.is_bool_dtype(df[col]):
                perturbed.loc[future, col] = ~df.loc[future, col]
            elif pd.api.types.is_numeric_dtype(df[col]):
                perturbed[col] = df[col].astype(float)
                values = perturbed.loc[future, col].to_numpy(copy=True)
                perturbed.loc[future, col] = (
                    values * rng.uniform(0.35, 2.75, size=len(values))
                    + rng.normal(0, 0.25, size=len(values))
                )

        def compare(expected: pd.DataFrame, actual: pd.DataFrame) -> bool:
            nonlocal checked, changed, max_diff
            # A prefix can lack symbols that only list later. A one-sided
            # missing value (including a newly disappearing date) is a leak.
            a, b = expected.align(actual, join="outer")
            x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            if finite.any():
                max_diff = max(max_diff, float(np.abs(x[finite] - y[finite]).max()))
            checked += int(finite.sum())
            changed += int((~np.isclose(x, y, rtol=0.0, atol=atol, equal_nan=True)).sum())
            return changed == 0

        shock = compute(perturbed)
        if not compare(history, shock.loc[shock.index <= cut]):
            return fail(f"{changed} historical cells changed after future perturbation", leak=True)

        # Arbitrary code can depend on a single gap or a non-numeric feature.
        # Replay the value at each as-of date. The strict DSL also blocks
        # negative shifts statically and checks three independent prefixes.
        indices = range(len(dates) - 1) if replay_all else sorted({idx, len(dates) // 2, len(dates) - 2})
        for i in indices:
            asof = dates[i]
            cutoff = str(asof.date())
            prefix = compute(df.loc[df[date_col] <= asof].copy())
            if (prefix.index > asof).any():
                return fail("Factor computation returned rows beyond available history", leak=True)
            if not compare(original.loc[original.index == asof], prefix.loc[prefix.index == asof]):
                return fail(f"Factor at {cutoff} depends on future rows", leak=True)
    except Exception as exc:
        return fail(f"{type(exc).__name__}: {exc}", leak="lookahead" in str(exc).lower())

    return CausalAuditResult(
        name, True, str(cut.date()), checked, 0, max_diff,
        f"PASS: {checked} finite cells compared, {len(indices)} historical prefixes",
    ), original


def _screen_candidates(
    expressions: dict[str, str] | None,
    callables: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None,
    cached: dict[str, pd.DataFrame] | None,
    long_df: pd.DataFrame | None,
    date_col: str,
    symbol_col: str,
    cfg: FEAdmissionConfig,
    extra_fields: object | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, CausalAuditResult], list[str], list[str]]:
    """Precomputed panels can cross-check a replay but cannot substitute for one."""
    expressions = expressions or {}
    callables = callables or {}
    cached = cached or {}
    if expressions.keys() & callables.keys():
        raise ValueError("Duplicate candidate name across expressions and callables")
    missing = cached.keys() - expressions.keys() - callables.keys()
    if missing:
        raise ValueError(f"Gate 0 requires a replay expression or callable for precomputed factors: {sorted(missing)}")
    verified: dict[str, pd.DataFrame] = {}
    audits: dict[str, CausalAuditResult] = {}
    violations: list[str] = []
    errors: list[str] = []
    for name in (*expressions, *callables):
        if long_df is None:
            raise ValueError("long_df is required to replay candidates for Gate 0")

        def evaluate(frame: pd.DataFrame, key: str = name) -> pd.DataFrame:
            return evaluate_qsearch_expression_wide(
                expressions[key], frame, date_col=date_col, symbol_col=symbol_col, extra_fields=extra_fields,
            )

        audit, wide = _audit(
            name, callables.get(name, evaluate), long_df, date_col, symbol_col,
            cfg.causality_cutoff_ratio, cfg.causality_atol, cfg.causality_seed, replay_all=name in callables,
        )
        audits[name] = audit
        if not audit.passed or wide is None:
            (errors if audit.status == "COMPUTE_ERROR" else violations).append(name)
            continue
        if name in cached:
            cache = cached[name]
            if (
                not cache.index.equals(wide.index) or not cache.columns.equals(wide.columns)
                or not np.allclose(cache, wide, rtol=0.0, atol=cfg.causality_atol, equal_nan=True)
            ):
                raise ValueError(f"Precomputed factor {name!r} differs from Gate 0 replay")
        verified[name] = wide
    return verified, audits, violations, errors


def run_fe_batch_admission(
    *,
    panel: WidePITPanel,
    candidate_factors: dict[str, pd.DataFrame] | None = None,
    candidate_expressions: dict[str, str] | None = None,
    candidate_callables: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None,
    long_df: pd.DataFrame | None = None,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    extra_fields: object | None = None,
    existing_library: dict[str, pd.DataFrame] | None = None,
    directions: dict[str, Literal[1, -1]] | None = None,
    total_trials: int | None = None,
    config: FEAdmissionConfig | None = None,
) -> QSearchAdmissionReport:
    """Run QSearch causality audit + hardened factor-evaluation 6/7-gate batch admission.

    Supports three candidate input styles (which can be combined):
    - ``candidate_expressions``: QSearch expression strings (evaluated & causality-audited on ``long_df``).
    - ``candidate_callables``: custom callables ``fn(long_df) -> wide_df`` (causality-audited on ``long_df``).
    - ``candidate_factors``: optional cached panels requiring same-name replay evidence.
    """
    fe = _import_factor_evaluation()
    cfg = config or FEAdmissionConfig()

    verified_factors, causality_audits, causality_violations, compute_errors = _screen_candidates(
        candidate_expressions, candidate_callables, candidate_factors, long_df, date_col, symbol_col, cfg, extra_fields,
    )
    expressions_map = dict(candidate_expressions or {})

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
        cert["causality_passed"] = causality_audits[name].passed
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
        regime_scoped=tuple(getattr(batch_res, "regime_scoped", ())),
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
    candidate_callables: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None,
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
    verified_factors, causality_audits, causality_violations, compute_errors = _screen_candidates(
        candidate_expressions, candidate_callables, candidate_factors, long_df, date_col, symbol_col, cfg, extra_fields,
    )
    expressions_map = dict(candidate_expressions or {})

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
        cert["causality_passed"] = causality_audits[name].passed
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


def _check_certificates(report: QSearchAdmissionReport) -> dict[str, str]:
    """Tie each emitted route to its own passed Gate 0 and admission evidence."""
    routes: dict[str, str] = {}
    for route in ("MAIN_POOL", "GATE_ONLY", "ENTRY_OVERLAY", "REGIME_SCOPED", "CONDITIONAL_REGIME"):
        for name in getattr(report, route.lower()):
            if name in routes or name in report.rejected + report.causality_violations + report.compute_errors:
                raise ValueError(f"Conflicting admission decisions for {name!r}")
            cert = report.certificates.get(name)
            audit = report.causality_audits.get(name)
            if (
                not cert or cert.get("factor_name") != name or cert.get("route") != route
                or cert.get("admitted") is not True or cert.get("causality_passed") is not True
                or not audit or audit.factor_name != name or audit.passed is not True or audit.status != "PASS"
                or audit.n_checked_cells <= 0 or audit.n_changed_cells != 0
                or cert.get("causality_audit") != audit.to_dict()
                or cert.get("qsearch_expression") != report.expressions.get(name)
            ):
                raise ValueError(f"Missing or inconsistent admission certificate or Gate 0 for {name!r}")
            if route == "CONDITIONAL_REGIME":
                # Registration and previews must also validate C1–C6, even without exporting a release.
                check_admission_evidence(name, {**cert, "qsearch_certificate": cert, "qsearch_gate0": audit.to_dict()})
            else:
                required = "gate6_overlay_tradability" if route == "ENTRY_OVERLAY" else "gate6_long_only_tradability"
                gate6 = [g["passed"] for g in cert.get("gates", []) if g["name"] == required]
                if (
                    len(gate6) != 1
                    or (route in ("MAIN_POOL", "ENTRY_OVERLAY") and gate6[0] is not True)
                    or (route == "GATE_ONLY" and gate6[0] is not False)
                ):
                    raise ValueError(f"Missing or inconsistent Gate 6 for {name!r}")
            routes[name] = route
    unconditional = set(routes) - set(report.conditional_regime)
    results = report.batch_result.results if report.batch_result is not None else {}
    if {name for name, result in results.items() if result.admitted} != unconditional:
        raise ValueError("Inconsistent or missing factor-evaluation batch evidence")
    for name in unconditional:
        if any(report.certificates[name].get(k) != v for k, v in results[name].to_dict().items()):
            raise ValueError(f"Certificate differs from factor-evaluation for {name!r}")
    return routes


def _attach_evidence(report: QSearchAdmissionReport, name: str, entry: dict[str, Any]) -> None:
    entry["qsearch_expression"] = report.expressions.get(name, "")
    entry["qsearch_gate0"] = report.causality_audits[name].to_dict()
    entry["qsearch_certificate"] = deepcopy(report.certificates[name])
    check_admission_evidence(name, entry)


def admitted_entries(
    report: QSearchAdmissionReport, source: dict[str, str] | None,
) -> dict[str, dict[str, Any]]:
    """Use FE's own gate/horizon semantics. A preview never creates a releasable entry."""
    routes = _check_certificates(report)
    if source is None:
        return {name: {"route": route, "qsearch_expression": report.expressions.get(name, "")}
                for name, route in routes.items()}

    entries = {}
    if report.batch_result is not None:
        entries = report.export_factor_manifest(**source)["factors"]
    for name in report.conditional_regime:
        cert = report.certificates[name]
        entries[name] = {
            key: cert[key] for key in (
                "route", "direction", "best_horizon", "gate6_pass", "regime_affinity", "target_regimes",
                "valid_regime", "conditional_icir_by_regime", "off_regime_floor_ic", "conditional_audit_meta",
            ) if cert.get(key) is not None
        }
        _attach_evidence(report, name, entries[name])
    return entries


def export_factor_manifest_v1_1(
    *reports: QSearchAdmissionReport,
    output_path: str | Path | None = None,
    factor_compute_commit: str = "",
    factor_evaluation_commit: str = "",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Merge verified FE and conditional reports into a digested factor_manifest/1.1."""
    source = release_source(factor_compute_commit, factor_evaluation_commit, generated_at)
    factors: dict[str, Any] = {}
    seen: set[str] = set()
    for report in reports:
        entries = admitted_entries(report, source)
        names = entries.keys() | set(report.rejected)
        if seen & names:
            raise ValueError(f"Duplicate factor IDs across reports: {sorted(seen & names)}")
        seen.update(names)
        factors.update(entries)
    return publish(factors, source, output_path)
