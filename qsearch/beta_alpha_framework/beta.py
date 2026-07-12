"""Beta scoring and selection."""

from __future__ import annotations

import pandas as pd

from qsearch.beta_alpha_framework.config import BetaDefinition, FrameworkConfig
from qsearch.beta_alpha_framework.data import filter_beta_panel
from qsearch.beta_alpha_framework.utils import minmax_by_date, safe_mean


def build_beta_features(panel: pd.DataFrame, betas: tuple[BetaDefinition, ...], config: FrameworkConfig) -> pd.DataFrame:
    rows: list[dict] = []
    for beta in betas:
        beta_panel = filter_beta_panel(panel, beta)
        if beta_panel.empty:
            continue
        for date, df in beta_panel.groupby("trade_date", sort=True):
            n_members = int(df["stock_code"].nunique())
            if n_members < config.min_beta_members and beta.beta_type != "smallcap":
                continue
            relative_strength_20 = safe_mean(df["v9_pure_mom20"])
            slope_momentum_r2_25 = safe_mean((df["v9_pure_mom20"] + df["v9_pure_closema20"]) / 2.0)
            breadth = float((df["v9_pure_closema20"] > 0.55).mean())
            amount_expansion = safe_mean(df["v9_pure_amount"])
            flow_score = safe_mean(df.get("v9_ensemble_ca", pd.Series(0.5, index=df.index)))
            catalyst_score = safe_mean(df.get("v9_strong_ensemble", pd.Series(0.5, index=df.index)))
            crowding_penalty = float((df["v9_pure_amount"] > 0.85).mean())
            drawdown_break_penalty = float((df["v9_pure_closema20"] < 0.20).mean())
            raw_score = (
                0.25 * relative_strength_20
                + 0.20 * slope_momentum_r2_25
                + 0.15 * breadth
                + 0.15 * amount_expansion
                + 0.10 * flow_score
                + 0.10 * catalyst_score
                - 0.15 * crowding_penalty
                - 0.10 * drawdown_break_penalty
            )
            rows.append(
                {
                    "trade_date": date,
                    "beta_id": beta.beta_id,
                    "beta_name": beta.name,
                    "beta_type": beta.beta_type,
                    "parent_beta": beta.parent_beta,
                    "mode": beta.mode,
                    "n_members": n_members,
                    "relative_strength_20": relative_strength_20,
                    "slope_momentum_r2_25": slope_momentum_r2_25,
                    "breadth_ma20": breadth,
                    "amount_expansion_5_20": amount_expansion,
                    "flow_score": flow_score,
                    "catalyst_score": catalyst_score,
                    "crowding_penalty": crowding_penalty,
                    "drawdown_break_penalty": drawdown_break_penalty,
                    "beta_score_raw": raw_score,
                    "max_weight": beta.max_weight,
                }
            )

    features = pd.DataFrame(rows)
    if features.empty:
        return features
    features = minmax_by_date(features, "beta_score_raw", "beta_score")
    features["beta_state"] = "avoid"
    features.loc[features["beta_score"] >= config.beta_watch_threshold, "beta_state"] = "watch"
    features.loc[features["beta_score"] >= config.beta_promote_threshold, "beta_state"] = "promote"
    crowded = (features["crowding_penalty"] >= config.crowded_threshold) & (features["breadth_ma20"] < 0.55)
    features.loc[crowded, "beta_state"] = "crowded"
    return features.sort_values(["trade_date", "beta_score"], ascending=[True, False]).reset_index(drop=True)


def apply_etf_lifecycle_gate(beta_features: pd.DataFrame, beta_etf_lifecycle: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    """Blend ETF lifecycle evidence into beta scores when ETF prices exist."""
    if beta_features.empty or beta_etf_lifecycle.empty:
        return beta_features
    needed = {"trade_date", "beta_id", "beta_etf_heat_score", "beta_etf_phase_score"}
    if not needed.issubset(beta_etf_lifecycle.columns):
        return beta_features

    enrich_cols = [
        "trade_date",
        "beta_id",
        "beta_etf_heat_score",
        "beta_etf_phase_score",
        "beta_etf_ret_5",
        "beta_etf_ret_20",
        "dominant_etf_phase",
        "top_etf_code",
        "top_etf_name",
    ]
    lifecycle = beta_etf_lifecycle[[c for c in enrich_cols if c in beta_etf_lifecycle.columns]].copy()
    out = beta_features.merge(lifecycle, on=["trade_date", "beta_id"], how="left")
    out["beta_etf_heat_score"] = pd.to_numeric(out.get("beta_etf_heat_score"), errors="coerce").fillna(0.5)
    out["beta_etf_phase_score"] = pd.to_numeric(out.get("beta_etf_phase_score"), errors="coerce").fillna(0.5)

    # ETF lifecycle is a gate, not a replacement: startup/platform confirms a beta,
    # fade/rollover cuts it. Keep the multiplier modest to preserve stock breadth signal.
    out["etf_lifecycle_multiplier"] = (
        1.0
        + 0.18 * (out["beta_etf_phase_score"] - 0.5)
        + 0.10 * (out["beta_etf_heat_score"] - 0.5)
    ).clip(0.85, 1.15)
    out["beta_score_raw_base"] = out["beta_score_raw"]
    out["beta_score_raw"] = out["beta_score_raw"] * out["etf_lifecycle_multiplier"]
    out = minmax_by_date(out.drop(columns=["beta_score"]), "beta_score_raw", "beta_score")
    out["beta_state"] = "avoid"
    out.loc[out["beta_score"] >= config.beta_watch_threshold, "beta_state"] = "watch"
    out.loc[out["beta_score"] >= config.beta_promote_threshold, "beta_state"] = "promote"
    crowded = (out["crowding_penalty"] >= config.crowded_threshold) & (out["breadth_ma20"] < 0.55)
    out.loc[crowded, "beta_state"] = "crowded"
    return out.sort_values(["trade_date", "beta_score"], ascending=[True, False]).reset_index(drop=True)


def select_betas(beta_features: pd.DataFrame, regime: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    if beta_features.empty:
        return beta_features
    merged = beta_features.merge(regime[["trade_date", "regime_state", "max_attack_weight", "max_smallcap_weight"]], on="trade_date", how="left")
    selected_rows = []
    for _date, df in merged.groupby("trade_date", sort=True):
        state = df["regime_state"].iloc[0]
        candidates = df[df["beta_state"].isin(["promote", "watch"])].copy()
        if state == "risk_off_defense":
            candidates = candidates[candidates["beta_type"].isin(["defense"])]
        elif state == "crowded_top":
            candidates = candidates[candidates["beta_type"].isin(["defense", "pharma", "cyclical"])]
        else:
            candidates = candidates[candidates["beta_type"] != "smallcap"]
        if candidates.empty:
            candidates = df[df["beta_type"].isin(["defense"])].copy()
        candidates = candidates.sort_values("beta_score", ascending=False).head(config.top_beta_n).copy()
        if candidates.empty:
            continue
        raw = candidates["beta_score"].clip(lower=0.01)
        max_attack = float(candidates["max_attack_weight"].iloc[0]) if "max_attack_weight" in candidates else 0.6
        candidates["target_beta_weight"] = raw / raw.sum() * max_attack
        candidates["reason_code"] = candidates["beta_state"] + ":" + state
        selected_rows.append(candidates)
    if not selected_rows:
        return pd.DataFrame()
    return pd.concat(selected_rows, ignore_index=True)
