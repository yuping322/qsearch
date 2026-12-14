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

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

GATE_ACTION_TO_CODE: Dict[str, int] = {
    "PASS": 0,
    "WATCH": 1,
    "REDUCE": 2,
    "VETO": 3,
}

CODE_TO_GATE_ACTION: Dict[int, str] = {v: k for k, v in GATE_ACTION_TO_CODE.items()}

# qsearch SSOT OOS gate thresholds (mirrors qsearch/production/pipeline.py)
DEFAULT_MIN_OOS_SHARPE: float = 0.30
DEFAULT_MAX_IC_DECAY: float = 0.70
DEFAULT_MIN_OOS_WINDOWS: int = 3
DEFAULT_MIN_HOLDINGS_K: int = 10


def encode_gate_action(gate_action: Optional[str]) -> int:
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
    asof_norm = str(asof_date).replace("-", "")[:8]
    ann_norm = df[ann_date_col].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
    mask = (ann_norm.str.len() == 8) & (ann_norm < asof_norm)
    return df.loc[mask].copy()


def normalize_forensics_v23_frame(records: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Convert Forensics v2.3 output dicts into a canonical qsearch-registered DataFrame.

    Columns match `qsearch.core.field_registry.FORENSICS_QUALITY_FIELDS`.
    """
    rows: List[Dict[str, Any]] = []
    for rec in records:
        sym = rec.get("symbol") or rec.get("stock_code") or rec.get("ts_code")
        if not sym:
            continue
        pctx = rec.get("peer_context") or {}
        sub = rec.get("subscores") or {}
        gate_str = str(rec.get("peer_adjusted_gate") or rec.get("gate_action") or "PASS").upper()
        gate_code = encode_gate_action(gate_str)
        combos = rec.get("combo_triggers") or []
        rows.append({
            "stock_code": str(sym),
            "fragility_score": float(rec.get("fragility_score", 0.0)),
            "peer_adjusted_score": float(rec.get("peer_adjusted_score", rec.get("fragility_score", 0.0))),
            "peer_risk_index": float(pctx.get("peer_risk_index", rec.get("peer_risk_index", 50.0))),
            "peer_delta": float(pctx.get("peer_delta", rec.get("peer_delta", 0.0))),
            "forensics_gate_code": gate_code,
            "forensics_veto_flag": 1 if gate_str == "VETO" else 0,
            "forensics_reduce_flag": 1 if gate_str == "REDUCE" else 0,
            "forensics_fq_score": float(sub.get("FQ", rec.get("fq_score", 0.0))),
            "forensics_bs_score": float(sub.get("BS", rec.get("bs_score", 0.0))),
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
) -> Tuple[pd.DataFrame, Dict[str, int]]:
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
        codes = pd.to_numeric(out[gate_col], errors="coerce").fillna(0).astype(int)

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
) -> Dict[str, Any]:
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
