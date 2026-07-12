"""Concept board lifecycle features rebuilt from THS membership and stock panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from qsearch.beta_alpha_framework.config import CONCEPT_KEYWORDS_BY_BETA, DEFAULT_BETAS, FrameworkConfig
from qsearch.beta_alpha_framework.utils import safe_mean


def _resolve_data_root(config: FrameworkConfig) -> Path:
    root = Path(config.data_root)
    if not root.is_absolute():
        root = Path.cwd() / root
    return root


def _stock_code_to_tushare_panel(code: str) -> str:
    value = str(code)
    if value.startswith(("sh.", "sz.")):
        return value
    pure = value.split(".")[0]
    if pure.startswith("6"):
        return f"sh.{pure}"
    return f"sz.{pure}"


def _phase_from_row(row: pd.Series) -> str:
    heat = row["concept_heat_score"]
    delta = row["heat_delta_5"]
    breadth = row["concept_breadth"]
    amount = row["concept_amount_score"]
    crowding = row["concept_crowding_rate"]
    if heat >= 0.68 and crowding >= 0.25:
        return "climax"
    if heat >= 0.60 and delta > 0.02 and amount >= 0.55:
        return "start"
    if heat >= 0.58 and abs(delta) <= 0.04 and breadth >= 0.55:
        return "platform"
    if delta <= -0.04 and breadth < 0.55:
        return "fade"
    if heat < 0.50 and delta > 0.0:
        return "brewing"
    if heat < 0.48:
        return "cooldown"
    return "neutral"


PHASE_SCORE = {
    "start": 1.00,
    "platform": 0.85,
    "brewing": 0.70,
    "neutral": 0.55,
    "climax": 0.45,
    "cooldown": 0.30,
    "fade": 0.15,
}


def load_ths_concept_map(config: FrameworkConfig) -> pd.DataFrame:
    """Return stock-to-beta concept membership based on THS concept names."""
    root = _resolve_data_root(config)
    index_path = root / "tushare" / "ths_index" / "static.parquet"
    member_path = root / "tushare" / "ths_member" / "static.parquet"
    if not index_path.exists() or not member_path.exists():
        return pd.DataFrame(columns=["beta_id", "index_code", "concept_name", "stock_code"])

    index_df = pd.read_parquet(index_path, columns=["index_code", "name"])
    member_df = pd.read_parquet(member_path, columns=["index_code", "stock_code"])
    rows = []
    names = index_df["name"].astype(str)
    for beta_id, keywords in CONCEPT_KEYWORDS_BY_BETA.items():
        mask = pd.Series(False, index=index_df.index)
        for keyword in keywords:
            mask |= names.str.contains(keyword, case=False, na=False, regex=False)
        selected = index_df.loc[mask, ["index_code", "name"]].copy()
        if selected.empty:
            continue
        selected["beta_id"] = beta_id
        rows.append(selected)
    if not rows:
        return pd.DataFrame(columns=["beta_id", "index_code", "concept_name", "stock_code"])

    concept_df = pd.concat(rows, ignore_index=True).rename(columns={"name": "concept_name"})
    out = concept_df.merge(member_df, on="index_code", how="inner")
    out["stock_code"] = out["stock_code"].map(_stock_code_to_tushare_panel)
    return out.drop_duplicates(["beta_id", "index_code", "stock_code"])


def build_concept_lifecycle_features(
    panel: pd.DataFrame,
    config: FrameworkConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    concept_map = load_ths_concept_map(config)
    panel_cols = [
        "trade_date",
        "stock_code",
        "industry",
        "v9_pure_mom20",
        "v9_pure_closema20",
        "v9_pure_amount",
        "v9_ensemble_ca",
        "v9_strong_ensemble",
    ]
    available = [c for c in panel_cols if c in panel.columns]
    if concept_map.empty:
        fallback_rows = []
        for beta in DEFAULT_BETAS:
            if not beta.industries:
                continue
            beta_panel = panel.loc[panel["industry"].isin(beta.industries), available].copy()
            if beta_panel.empty:
                continue
            beta_panel["beta_id"] = beta.beta_id
            beta_panel["index_code"] = "IND::" + beta_panel["industry"].astype(str)
            beta_panel["concept_name"] = beta_panel["industry"]
            beta_panel["concept_source"] = "industry_fallback"
            fallback_rows.append(beta_panel)
        joined = pd.concat(fallback_rows, ignore_index=True) if fallback_rows else pd.DataFrame()
    else:
        joined = panel[available].merge(concept_map, on="stock_code", how="inner")
        joined["concept_source"] = "ths_concept"
    if joined.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["trade_date", "stock_code", "beta_id"])

    rows = []
    group_cols = ["trade_date", "beta_id", "index_code", "concept_name", "concept_source"]
    for (trade_date, beta_id, index_code, concept_name, concept_source), df in joined.groupby(group_cols, sort=True):
        unique_stock = df.drop_duplicates("stock_code")
        leader = unique_stock["v9_pure_mom20"].nlargest(min(10, len(unique_stock))).mean()
        breadth = float((unique_stock["v9_pure_closema20"] > 0.55).mean())
        mom = safe_mean(unique_stock["v9_pure_mom20"])
        amount = safe_mean(unique_stock["v9_pure_amount"])
        flow = safe_mean(unique_stock.get("v9_ensemble_ca", pd.Series(0.5, index=unique_stock.index)))
        catalyst = safe_mean(unique_stock.get("v9_strong_ensemble", pd.Series(0.5, index=unique_stock.index)))
        crowding = float((unique_stock["v9_pure_amount"] > 0.85).mean())
        heat = np.nanmean([0.30 * mom + 0.25 * breadth + 0.20 * amount + 0.15 * leader + 0.05 * flow + 0.05 * catalyst])
        rows.append(
            {
                "trade_date": trade_date,
                "beta_id": beta_id,
                "index_code": index_code,
                "concept_name": concept_name,
                "concept_source": concept_source,
                "concept_count": int(df["index_code"].nunique()),
                "concept_member_stocks": int(unique_stock["stock_code"].nunique()),
                "concept_momentum_score": mom,
                "concept_leader_score": float(leader) if pd.notna(leader) else 0.5,
                "concept_breadth": breadth,
                "concept_amount_score": amount,
                "concept_flow_score": flow,
                "concept_catalyst_score": catalyst,
                "concept_crowding_rate": crowding,
                "concept_heat_score": float(heat) if pd.notna(heat) else 0.5,
            }
        )

    lifecycle = pd.DataFrame(rows).sort_values(["beta_id", "index_code", "trade_date"]).reset_index(drop=True)
    lifecycle["heat_ma5"] = lifecycle.groupby(["beta_id", "index_code"])["concept_heat_score"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    lifecycle["heat_delta_5"] = lifecycle["concept_heat_score"] - lifecycle.groupby(["beta_id", "index_code"])["heat_ma5"].shift(1).fillna(
        lifecycle["concept_heat_score"]
    )
    lifecycle["concept_phase"] = lifecycle.apply(_phase_from_row, axis=1)
    lifecycle["concept_phase_score"] = lifecycle["concept_phase"].map(PHASE_SCORE).fillna(0.5)

    stock_context = joined[["trade_date", "stock_code", "beta_id", "index_code", "concept_name"]].drop_duplicates()
    stock_context = stock_context.merge(
        lifecycle[
            [
                "trade_date",
                "beta_id",
                "index_code",
                "concept_heat_score",
                "concept_phase",
                "concept_phase_score",
                "concept_crowding_rate",
                "concept_source",
            ]
        ],
        on=["trade_date", "beta_id", "index_code"],
        how="left",
    )
    stock_context = (
        stock_context.sort_values(["concept_phase_score", "concept_heat_score"], ascending=[False, False])
        .drop_duplicates(["trade_date", "stock_code", "beta_id"])
        .reset_index(drop=True)
    )
    return lifecycle, stock_context
