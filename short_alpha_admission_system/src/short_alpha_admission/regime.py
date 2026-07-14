from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def market_snapshot(prices: pd.DataFrame, trade_date: str | None = None) -> dict:
    """Create an observable, non-fitted market snapshot from T data only."""
    if prices.empty:
        return {"schema_version": "market_regime/1.0", "status": "UNKNOWN", "reason": "no_price_data", "is_fitted": False}
    frame = prices.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    date = pd.Timestamp(trade_date) if trade_date else frame["trade_date"].max()
    frame = frame[frame.trade_date.le(date)].sort_values(["stock_code", "trade_date"])
    if frame.empty:
        return {"schema_version": "market_regime/1.0", "status": "UNKNOWN", "reason": "no_data_at_trade_date", "is_fitted": False}
    grouped = frame.groupby("stock_code", sort=False)
    frame["ret_5d"] = grouped["close"].pct_change(5)
    frame["ret_20d"] = grouped["close"].pct_change(20)
    latest = frame[frame.trade_date.eq(frame.trade_date.max())].copy()
    ret5 = float(latest["ret_5d"].median()) if latest["ret_5d"].notna().any() else np.nan
    ret20 = float(latest["ret_20d"].median()) if latest["ret_20d"].notna().any() else np.nan
    limit_data_available = (("up_limit" in latest and "down_limit" in latest)
                            or "is_limit_up" in latest or "is_limit_down" in latest)
    if "up_limit" in latest and "down_limit" in latest:
        latest["is_limit_up"] = latest["close"].ge(latest["up_limit"] * 0.999) & latest["up_limit"].notna()
        latest["is_limit_down"] = latest["close"].le(latest["down_limit"] * 1.001) & latest["down_limit"].notna()
    limit_up_rate = float(latest.get("is_limit_up", pd.Series(False, index=latest.index)).mean())
    limit_down_rate = float(latest.get("is_limit_down", pd.Series(False, index=latest.index)).mean())
    amount = float(pd.to_numeric(latest.get("amount_cny", pd.Series(dtype=float)), errors="coerce").sum()) if "amount_cny" in latest else np.nan
    if pd.isna(ret5) or not limit_data_available:
        status = "UNKNOWN"
    elif limit_down_rate >= 0.02 or ret5 <= -0.03:
        status = "STRESS"
    elif ret5 >= 0.03 and limit_up_rate >= 0.01:
        status = "RISK_ON_DIFFUSION"
    elif ret5 >= 0.01 and limit_up_rate > 0:
        status = "RISK_ON_CONCENTRATED"
    elif ret5 <= -0.01 and limit_up_rate > limit_down_rate:
        status = "REPAIR_WINDOW"
    else:
        status = "NEUTRAL_ROTATION"
    return {
        "schema_version": "market_regime/1.0", "model_version": "short_alpha_regime_v1",
        "status": status, "trade_date": str(latest.trade_date.max().date()),
        "known_at": f"{latest.trade_date.max().date()}T18:00:00+08:00", "universe_names": int(latest.stock_code.nunique()),
        "median_ret_5d": ret5, "median_ret_20d": ret20, "limit_up_rate": limit_up_rate,
        "limit_down_rate": limit_down_rate, "total_amount_cny": amount,
        "limit_data_available": limit_data_available,
        "features": {"trend_score": ret5, "limit_ecology_score": limit_up_rate - limit_down_rate,
                      "liquidity_score": amount},
        "input_fingerprints": [], "is_fitted": False, "health_status": "PASS",
    }


def activation_plan(snapshot: dict, decisions: pd.DataFrame, policy: dict | None = None,
                    health_status: str = "PASS", kill_switch: bool = False) -> pd.DataFrame:
    """Generate a deterministic, default-off activation plan."""
    policy = policy or {}
    strategy_policy = policy.get("strategies", {})
    status = snapshot.get("status", "UNKNOWN")
    rows = []
    for row in decisions.to_dict("records"):
        sid = row.get("strategy_id")
        rule = strategy_policy.get(sid, {})
        rule = rule.get("rules", {}).get(status, {}) if isinstance(rule, dict) else {}
        hard_blocks = []
        if kill_switch:
            hard_blocks.append("live_kill_switch")
        if health_status != "PASS":
            hard_blocks.append("market_data_incomplete")
        if status == "UNKNOWN":
            hard_blocks.append("regime_unknown_without_support")
        if row.get("admission_decision") != "Promote":
            hard_blocks.append("admission_not_validated")
        enabled = bool(rule.get("enabled", False)) and not hard_blocks
        if status == "STRESS" and sid in {"industry_heat", "lhb_overlay", "lhb_net_buy_pos", "lhb_inst_hint"}:
            recommended_action = "PAUSE"
        elif status == "RISK_ON_DIFFUSION":
            recommended_action = "CANDIDATE"
        else:
            recommended_action = "WATCH"
        rows.append({
            "strategy_id": sid, "strategy_version": row.get("strategy_version"),
            "market_status": status, "enabled": enabled,
            "recommended_action": recommended_action,
            "weight_multiplier": float(rule.get("weight_multiplier", 0.0)) if enabled else 0.0,
            "profile_id": rule.get("profile_id"), "hard_blocks": ";".join(hard_blocks),
            "reason_codes": "policy_enabled" if enabled else "default_disabled_or_blocked",
            "policy_version": policy.get("policy_version", "not_loaded"),
            "effective_from": snapshot.get("trade_date"),
        })
    return pd.DataFrame(rows)
