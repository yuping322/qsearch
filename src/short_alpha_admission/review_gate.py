from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .review import metrics


def gate_board(
    strategy_daily: pd.DataFrame,
    gate_signals: pd.DataFrame | None = None,
    periods: list[dict] | None = None,
) -> pd.DataFrame:
    """Build gate review board.

    For each gate evaluated, compute on/off return, hit rate, FP/FN.
    When no gate_signals are available (first release), output skeleton.

    Parameters
    ----------
    strategy_daily : pd.DataFrame
        Daily PnL with columns (strategy_id, trade_date, net_return, ...).
    gate_signals : pd.DataFrame | None
        Gate on/off signals with columns (gate_id, gate_version, target_strategy_id,
        trade_date, gate_on, gate_strength). If None, output skeleton.
    periods : list[dict] | None
        Period definitions with label, start, end.
    """
    if gate_signals is None or gate_signals.empty:
        skeleton = _skeleton_board(strategy_daily, periods)
        return skeleton

    gate_signals = gate_signals.copy()
    gate_signals["trade_date"] = pd.to_datetime(gate_signals["trade_date"])
    strategy_daily = strategy_daily.copy()
    strategy_daily["trade_date"] = pd.to_datetime(strategy_daily["trade_date"])

    rows: list[dict] = []
    period_defs = _normalize_periods(periods)

    for (gate_id, gate_version, target_sid), gate_group in gate_signals.groupby(
        ["gate_id", "gate_version", "target_strategy_id"]
    ):
        strategy_returns = strategy_daily[
            strategy_daily["strategy_id"].eq(target_sid)
        ].set_index("trade_date")["net_return"]

        for period in period_defs:
            period_mask = (gate_group["trade_date"] >= period["start"]) & (
                gate_group["trade_date"] <= period["end"]
            )
            p_gate = gate_group[period_mask].copy()
            if p_gate.empty:
                continue

            p_ret = strategy_returns.loc[
                strategy_returns.index.isin(p_gate["trade_date"])
            ].reindex(p_gate["trade_date"])

            on_mask = p_gate["gate_on"].astype(bool)
            off_mask = ~on_mask

            on_ret = p_ret[on_mask.values] if on_mask.any() else pd.Series(dtype=float)
            off_ret = p_ret[off_mask.values] if off_mask.any() else pd.Series(dtype=float)

            on_days = int(on_mask.sum())
            off_days = int(off_mask.sum())

            on_return = float(on_ret.mean() * 252) if len(on_ret) > 0 else np.nan
            off_return = float(off_ret.mean() * 252) if len(off_ret) > 0 else np.nan
            on_minus_off = (
                (on_return - off_return) if not (np.isnan(on_return) or np.isnan(off_return)) else np.nan
            )

            hit_rate = float(on_mask.mean()) if len(p_gate) > 0 else np.nan

            # FP: gate_on=1 but return <= 0 (wrong-side activation)
            # FN: gate_on=0 but return > 0 (missed opportunity)
            fp = int((p_gate["gate_on"].astype(bool) & (p_ret <= 0)).sum()) if len(p_ret) > 0 else 0
            fn = int((~p_gate["gate_on"].astype(bool) & (p_ret > 0)).sum()) if len(p_ret) > 0 else 0
            total_obs = len(p_gate)
            fpr = fp / on_days if on_days > 0 else np.nan
            fnr = fn / off_days if off_days > 0 else np.nan

            rows.append(
                {
                    "gate_id": gate_id,
                    "gate_version": gate_version,
                    "target_strategy_id": target_sid,
                    "period_label": period["label"],
                    "gate_on_days": on_days,
                    "gate_off_days": off_days,
                    "on_return": on_return,
                    "off_return": off_return,
                    "on_minus_off": on_minus_off,
                    "hit_rate": hit_rate,
                    "false_positive_rate": fpr,
                    "false_negative_rate": fnr,
                    "yearly_on_minus_off": on_minus_off,
                    "evidence_status": "ok",
                }
            )

    if not rows:
        return _skeleton_board(strategy_daily, periods)
    return pd.DataFrame(rows)


def _skeleton_board(
    strategy_daily: pd.DataFrame,
    periods: list[dict] | None = None,
) -> pd.DataFrame:
    """Return skeleton gate review board when no gates are evaluated."""
    period_defs = _normalize_periods(periods) if periods else [
        {"label": "total", "start": strategy_daily["trade_date"].min(), "end": strategy_daily["trade_date"].max()}
    ] if not strategy_daily.empty else [{"label": "total", "start": None, "end": None}]

    sids = strategy_daily["strategy_id"].unique() if not strategy_daily.empty else ["not_evaluated"]
    rows = []
    for sid in sids:
        for period in period_defs:
            rows.append({
                "gate_id": "not_evaluated", "gate_version": "",
                "target_strategy_id": str(sid), "period_label": str(period.get("label", "unknown")),
                "gate_on_days": 0, "gate_off_days": 0,
                "on_return": None, "off_return": None, "on_minus_off": None,
                "hit_rate": None, "false_positive_rate": None, "false_negative_rate": None,
                "yearly_on_minus_off": None, "evidence_status": "not_applicable",
            })
    return pd.DataFrame(rows)


def _normalize_periods(periods: list[dict] | None) -> list[dict]:
    if not periods:
        return [{"label": "total", "start": pd.Timestamp.min, "end": pd.Timestamp.max}]
    out = []
    for p in periods:
        out.append({
            "label": str(p.get("label", "unknown")),
            "start": pd.to_datetime(p.get("start", pd.Timestamp.min)),
            "end": pd.to_datetime(p.get("end", pd.Timestamp.max)),
        })
    return out
