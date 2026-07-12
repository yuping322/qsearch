"""Beta-aware alpha stock selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qsearch.beta_alpha_framework.config import BetaDefinition, FrameworkConfig
from qsearch.beta_alpha_framework.data import filter_beta_panel


def _rank01_by_date(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(0.5, index=df.index)
    return df.groupby("trade_date")[col].rank(pct=True).fillna(0.5)


def add_alpha_scores(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    mom = _rank01_by_date(out, "v9_pure_mom20")
    amount = _rank01_by_date(out, "v9_pure_amount")
    flow = _rank01_by_date(out, "v9_ensemble_ca")
    growth_proxy = _rank01_by_date(out, "v9_strong_ensemble")
    quality_proxy = _rank01_by_date(out, "v9_ensemble_stock")
    lowvol = _rank01_by_date(out, "v9_pure_lowvol20")
    turnover_low = 1.0 - _rank01_by_date(out, "v9_pure_turnover")

    out["alpha_tech"] = 0.25 * mom + 0.20 * amount + 0.20 * flow + 0.15 * growth_proxy + 0.10 * quality_proxy + 0.10 * lowvol
    out["alpha_pharma"] = 0.25 * growth_proxy + 0.20 * flow + 0.20 * mom + 0.15 * quality_proxy + 0.10 * lowvol + 0.10 * amount
    out["alpha_dividend"] = 0.30 * lowvol + 0.25 * quality_proxy + 0.20 * turnover_low + 0.15 * mom + 0.10 * flow
    out["alpha_cyclical"] = 0.25 * mom + 0.20 * growth_proxy + 0.20 * amount + 0.15 * flow + 0.10 * quality_proxy + 0.10 * lowvol
    out["alpha_smallcap"] = 0.25 * (1.0 - amount) + 0.20 * quality_proxy + 0.20 * turnover_low + 0.20 * mom + 0.15 * lowvol
    out["alpha_fallback"] = 0.35 * mom + 0.25 * quality_proxy + 0.20 * lowvol + 0.20 * amount
    return out


def recipe_for_beta(beta_type: str, mode: str) -> str:
    if mode in {"beta_only", "beta_plus_simple_basket"}:
        return "alpha_fallback"
    if beta_type in {"tech", "tech_sub"}:
        return "alpha_tech"
    if beta_type == "pharma":
        return "alpha_pharma"
    if beta_type == "defense":
        return "alpha_dividend"
    if beta_type == "cyclical":
        return "alpha_cyclical"
    if beta_type == "smallcap":
        return "alpha_smallcap"
    return "alpha_fallback"


def select_alpha(
    panel: pd.DataFrame,
    selected_betas: pd.DataFrame,
    beta_defs: tuple[BetaDefinition, ...],
    config: FrameworkConfig,
    stock_concept_context: pd.DataFrame | None = None,
    news_event_context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if selected_betas.empty:
        return pd.DataFrame()
    beta_map = {b.beta_id: b for b in beta_defs}
    scored = add_alpha_scores(panel)
    rows = []
    for _, beta_row in selected_betas.iterrows():
        beta = beta_map[beta_row["beta_id"]]
        date = beta_row["trade_date"]
        date_panel = scored[scored["trade_date"] == date]
        beta_panel = filter_beta_panel(date_panel, beta)
        if beta_panel.empty:
            continue
        beta_panel = beta_panel.copy()
        beta_panel["beta_id"] = beta.beta_id
        if stock_concept_context is not None and not stock_concept_context.empty:
            beta_panel = beta_panel.merge(
                stock_concept_context,
                on=["trade_date", "stock_code", "beta_id"],
                how="left",
            )
        if news_event_context is not None and not news_event_context.empty:
            beta_panel = beta_panel.merge(
                news_event_context,
                on=["trade_date", "stock_code", "beta_id"],
                how="left",
            )
        beta_panel["concept_heat_score"] = beta_panel.get("concept_heat_score", 0.5)
        beta_panel["concept_phase_score"] = beta_panel.get("concept_phase_score", 0.5)
        beta_panel["concept_crowding_rate"] = beta_panel.get("concept_crowding_rate", 0.0)
        beta_panel["news_event_score"] = beta_panel.get("news_event_score", 0.5)
        beta_panel["news_event_count"] = beta_panel.get("news_event_count", 0.0)
        beta_panel[["concept_heat_score", "concept_phase_score", "news_event_score"]] = beta_panel[
            ["concept_heat_score", "concept_phase_score", "news_event_score"]
        ].fillna(0.5)
        beta_panel[["concept_crowding_rate", "news_event_count"]] = beta_panel[
            ["concept_crowding_rate", "news_event_count"]
        ].fillna(0.0)
        recipe = recipe_for_beta(beta.beta_type, beta.mode)
        picks = beta_panel.dropna(subset=[config.forward_return_col]).copy()
        if picks.empty:
            continue
        if beta.beta_type in {"tech", "tech_sub"}:
            plugin_id = f"{recipe}_concept_event"
            picks["economic_alpha_score"] = (
                0.68 * picks[recipe]
                + 0.17 * picks["concept_phase_score"]
                + 0.10 * picks["concept_heat_score"]
                + 0.05 * picks["news_event_score"]
                - 0.05 * picks["concept_crowding_rate"]
            )
        elif beta.beta_type == "pharma":
            plugin_id = f"{recipe}_pipeline_event_proxy"
            picks["economic_alpha_score"] = (
                0.62 * picks[recipe]
                + 0.12 * picks["concept_phase_score"]
                + 0.08 * picks["concept_heat_score"]
                + 0.18 * picks["news_event_score"]
            )
        elif beta.beta_type == "defense":
            plugin_id = f"{recipe}_dividend_event_proxy"
            picks["economic_alpha_score"] = (
                0.76 * picks[recipe]
                + 0.10 * picks["concept_phase_score"]
                + 0.04 * picks["concept_heat_score"]
                + 0.10 * picks["news_event_score"]
            )
        elif beta.beta_type == "cyclical":
            plugin_id = f"{recipe}_cycle_event_proxy"
            picks["economic_alpha_score"] = (
                0.70 * picks[recipe]
                + 0.12 * picks["concept_phase_score"]
                + 0.10 * picks["concept_heat_score"]
                + 0.08 * picks["news_event_score"]
                - 0.04 * picks["concept_crowding_rate"]
            )
        else:
            plugin_id = recipe
            picks["economic_alpha_score"] = picks[recipe]
        picks = picks.sort_values("economic_alpha_score", ascending=False).head(config.top_stock_n).copy()
        if picks.empty:
            continue
        picks["beta_name"] = beta.name
        picks["beta_type"] = beta.beta_type
        picks["plugin_id"] = plugin_id
        picks["plugin_type"] = "factor_alpha" if beta.mode == "beta_plus_alpha" else "fallback_basket"
        picks["base_alpha_score"] = picks[recipe]
        picks["alpha_score"] = picks["economic_alpha_score"]
        picks["alpha_rank"] = np.arange(1, len(picks) + 1)
        picks["target_beta_weight"] = beta_row["target_beta_weight"]
        picks["target_weight_hint"] = beta_row["target_beta_weight"] / len(picks)
        picks["reason_code"] = beta_row["reason_code"] + ":" + plugin_id
        rows.append(
            picks[
                [
                    "trade_date",
                    "stock_code",
                    "industry",
                    "beta_id",
                    "beta_name",
                    "beta_type",
                    "plugin_id",
                    "plugin_type",
                    "base_alpha_score",
                    "alpha_score",
                    "concept_phase_score",
                    "concept_heat_score",
                    "concept_crowding_rate",
                    "news_event_score",
                    "news_event_count",
                    "alpha_rank",
                    "target_beta_weight",
                    "target_weight_hint",
                    "reason_code",
                    config.forward_return_col,
                ]
            ].rename(columns={config.forward_return_col: "forward_return_pct"})
        )
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
