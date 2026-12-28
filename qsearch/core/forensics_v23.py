"""Lixinger Forensics v2.3 + Fundamental Quality + Valuation Margin PIT Integration for qsearch.

Provides:
  1. Canonical Forensics v2.3 gate encoding (`PASS`/`WATCH`/`REDUCE`/`VETO`) and pre-trade
     hard/soft exclusion filters (`apply_forensics_gate`).
  2. Strictly Point-in-Time (`ann_date < asof_date`) extraction of Real FCF/ROIC quality,
     Shareholder Yield (dividend + 1Y buyback), and 3Y Valuation Margin Percentiles.
  3. `qsearch.production.pipeline._check_oos_gate`-compatible `oos_certificate` builder
     enforcing `oos_sharpe >= 0.3`, `ic_decay_rate <= 0.70`, `n_windows >= 3`, and `min_k >= 10`.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GATE_ACTION_TO_CODE: dict[str, int] = {
    "PASS": 0,
    "WATCH": 1,
    "REDUCE": 2,
    "VETO": 3,
}

CODE_TO_GATE_ACTION: dict[int, str] = {v: k for k, v in GATE_ACTION_TO_CODE.items()}

# qsearch SSOT OOS gate thresholds (mirrors qsearch/production/pipeline.py)
DEFAULT_MIN_OOS_SHARPE: float = 0.30
DEFAULT_MAX_IC_DECAY: float = 0.70
DEFAULT_MIN_OOS_WINDOWS: int = 3
DEFAULT_MIN_HOLDINGS_K: int = 10


def encode_gate_action(gate_action: str | None) -> int:
    """Encode Forensics v2.3 gate string into ordinal integer (0=PASS .. 3=VETO)."""
    if not gate_action:
        return 0
    return GATE_ACTION_TO_CODE.get(str(gate_action).strip().upper(), 0)


def filter_pit_records(
    df: pd.DataFrame,
    asof_date: str,
    ann_date_col: str = "ann_date",
) -> pd.DataFrame:
    """Strictly Point-in-Time filter: keep ONLY rows with `ann_date < asof_date`."""
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])
    if ann_date_col not in df.columns:
        raise KeyError(f"PIT column {ann_date_col!r} missing from DataFrame")
    asof_ts = pd.to_datetime(asof_date, errors="coerce")
    if pd.isna(asof_ts):
        raise ValueError(f"Invalid asof_date: {asof_date!r}")
    if getattr(asof_ts, "tzinfo", None) is not None:
        asof_ts = asof_ts.tz_localize(None)
    asof_ts = asof_ts.normalize()

    ann_ts = pd.to_datetime(df[ann_date_col], errors="coerce")
    if getattr(ann_ts.dt, "tz", None) is not None:
        ann_ts = ann_ts.dt.tz_localize(None)
    ann_ts = ann_ts.dt.normalize()

    n_bad = int(ann_ts.isna().sum())
    if n_bad > 0:
        logger.warning("filter_pit_records: excluding %d rows with invalid/NaT %r.", n_bad, ann_date_col)
    mask = ann_ts.notna() & (ann_ts < asof_ts)
    return df.loc[mask].copy()


def normalize_forensics_v23_frame(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Convert Forensics v2.3 output dicts into a canonical qsearch-registered DataFrame.

    Columns match `qsearch.core.field_registry.FORENSICS_QUALITY_FIELDS`.
    """
    rows: list[dict[str, Any]] = []
    for rec in records:
        sym = rec.get("symbol") or rec.get("stock_code") or rec.get("ts_code")
        if not sym:
            continue
        pctx = rec.get("peer_context") or {}
        sub = rec.get("subscores") or {}
        gate_str = str(rec.get("peer_adjusted_gate") or rec.get("gate_action") or "PASS").upper()
        gate_code = encode_gate_action(gate_str)
        combos = rec.get("combo_triggers") or []
        def _safe_float(val: Any, default: float = float("nan")) -> float:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return default
            try:
                f = float(val)
                return f if np.isfinite(f) else default
            except (TypeError, ValueError):
                return default

        frag = _safe_float(rec.get("fragility_score"), float("nan"))
        peer_adj = _safe_float(rec.get("peer_adjusted_score"), frag)
        rows.append({
            "stock_code": str(sym),
            "fragility_score": frag,
            "peer_adjusted_score": peer_adj,
            "peer_risk_index": _safe_float(pctx.get("peer_risk_index", rec.get("peer_risk_index")), float("nan")),
            "peer_delta": _safe_float(pctx.get("peer_delta", rec.get("peer_delta")), float("nan")),
            "forensics_gate_code": gate_code,
            "forensics_veto_flag": 1 if gate_str == "VETO" else 0,
            "forensics_reduce_flag": 1 if gate_str == "REDUCE" else 0,
            "forensics_fq_score": _safe_float(sub.get("FQ", rec.get("fq_score")), float("nan")),
            "forensics_bs_score": _safe_float(sub.get("BS", rec.get("bs_score")), float("nan")),
            "forensics_combo_count": int(len(combos) if isinstance(combos, (list, tuple, set)) else 0),
        })
    if not rows:
        return pd.DataFrame(columns=[
            "stock_code", "fragility_score", "peer_adjusted_score", "peer_risk_index",
            "peer_delta", "forensics_gate_code", "forensics_veto_flag", "forensics_reduce_flag",
            "forensics_fq_score", "forensics_bs_score", "forensics_combo_count",
        ])
    return pd.DataFrame(rows)


def apply_forensics_gate(
    df: pd.DataFrame,
    score_col: str,
    mode: str = "hard",
    reduce_penalty: float = 0.15,
    gate_col: str = "forensics_gate_code",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply Forensics v2.3 pre-trade gate to a candidate cross-section.

    Parameters
    ----------
    df : pd.DataFrame
        Cross-section containing `score_col` and `gate_col` (0=PASS, 1=WATCH, 2=REDUCE, 3=VETO).
    score_col : str
        Ranking score column (higher = better).
    mode : {'hard', 'soft', 'veto_only'}
        - 'hard' (Champion default): exclude both VETO (3) and REDUCE (2).
        - 'soft': exclude VETO (3) and subtract `reduce_penalty` from REDUCE (2) score.
        - 'veto_only': exclude only VETO (3).
    reduce_penalty : float
        Score haircut applied to REDUCE names when `mode == 'soft'`.
    gate_col : str
        Column containing integer gate codes (or string gate labels if string dtype).

    Returns
    -------
    (filtered_df, stats)
    """
    out = df.copy()
    if gate_col not in out.columns:
        return out, {"total": len(out), "excluded_veto": 0, "excluded_reduce": 0, "penalized_reduce": 0}

    if out[gate_col].dtype == object or str(out[gate_col].dtype) == "string":
        codes = out[gate_col].map(encode_gate_action)
    else:
        numeric_codes = pd.to_numeric(out[gate_col], errors="coerce")
        n_missing_gate = int(numeric_codes.isna().sum())
        if n_missing_gate > 0:
            logger.warning(
                "apply_forensics_gate: %d rows have missing/unparseable %r; defaulting to PASS(0).",
                n_missing_gate,
                gate_col,
            )
        codes = numeric_codes.fillna(0).astype(int)

    n_total = len(out)
    n_veto = int((codes >= 3).sum())
    n_reduce = int((codes == 2).sum())

    if mode == "hard":
        keep = codes < 2
        out = out.loc[keep].copy()
        stats = {
            "total": n_total,
            "excluded_veto": n_veto,
            "excluded_reduce": n_reduce,
            "penalized_reduce": 0,
            "remaining": len(out),
        }
    elif mode == "soft":
        keep = codes < 3
        out = out.loc[keep].copy()
        reduce_mask = codes.loc[keep] == 2
        if score_col in out.columns:
            out.loc[reduce_mask, score_col] = out.loc[reduce_mask, score_col] - float(reduce_penalty)
        stats = {
            "total": n_total,
            "excluded_veto": n_veto,
            "excluded_reduce": 0,
            "penalized_reduce": int(reduce_mask.sum()),
            "remaining": len(out),
        }
    elif mode == "veto_only":
        keep = codes < 3
        out = out.loc[keep].copy()
        stats = {
            "total": n_total,
            "excluded_veto": n_veto,
            "excluded_reduce": 0,
            "penalized_reduce": 0,
            "remaining": len(out),
        }
    else:
        raise ValueError(f"Unsupported Forensics gate mode: {mode!r}")

    return out, stats


def build_oos_certificate(
    oos_sharpe: float,
    train_ic: float,
    oos_ic: float,
    n_windows: int,
    min_k: int,
    min_sharpe: float = DEFAULT_MIN_OOS_SHARPE,
    max_decay: float = DEFAULT_MAX_IC_DECAY,
    min_windows: int = DEFAULT_MIN_OOS_WINDOWS,
    min_holdings_k: int = DEFAULT_MIN_HOLDINGS_K,
) -> dict[str, Any]:
    """Build a `qsearch.production.pipeline._check_oos_gate`-compatible OOS certificate."""
    if abs(train_ic) > 1e-6:
        ic_decay_rate = max(0.0, (train_ic - oos_ic) / abs(train_ic))
    else:
        ic_decay_rate = 0.0 if oos_ic >= 0 else 1.0

    passed = (
        (oos_sharpe >= min_sharpe)
        and (ic_decay_rate <= max_decay)
        and (n_windows >= min_windows)
        and (min_k >= min_holdings_k)
    )
    return {
        "oos_sharpe": round(float(oos_sharpe), 4),
        "train_ic": round(float(train_ic), 4),
        "oos_ic": round(float(oos_ic), 4),
        "ic_decay_rate": round(float(ic_decay_rate), 4),
        "n_windows": int(n_windows),
        "min_k": int(min_k),
        "oos_data_insufficient": bool(n_windows < min_windows or min_k < min_holdings_k),
        "pass_gate": bool(passed),
    }
