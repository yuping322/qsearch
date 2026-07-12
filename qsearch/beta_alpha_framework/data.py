"""Data loading and feature preparation for beta + alpha PoC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from qsearch.beta_alpha_framework.config import BetaDefinition, FrameworkConfig

BASE_COLUMNS = (
    "trade_date",
    "stock_code",
    "industry",
    "v9_pure_mom20",
    "v9_pure_closema20",
    "v9_pure_amount",
    "v9_pure_lowvol20",
    "v9_pure_turnover",
    "v9_comp_mom20",
    "v9_comp_lowvol20",
    "v9_comp_amount",
    "v9_ensemble_stock",
    "v9_ensemble_ca",
    "v9_ensemble_all",
    "v9_strong_ensemble",
    "v9_mega_ensemble",
    "correct_fwd_ret_1",
    "correct_fwd_ret_5",
    "correct_fwd_ret_10",
    "correct_fwd_ret_20",
)


@dataclass
class FrameworkData:
    panel: pd.DataFrame
    trade_dates: list[pd.Timestamp]


def load_panel(config: FrameworkConfig) -> FrameworkData:
    path = Path(config.panel_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"panel not found: {path}")

    available = pq.read_schema(path).names
    cols = [c for c in BASE_COLUMNS if c in available]
    if config.forward_return_col not in cols:
        cols.append(config.forward_return_col)

    panel = pd.read_parquet(path, columns=cols)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date) if config.end_date else None
    mask = panel["trade_date"] >= start
    if end is not None:
        mask &= panel["trade_date"] <= end
    panel = panel.loc[mask].copy()
    panel = panel.dropna(subset=["trade_date", "stock_code", "industry"])
    panel = panel.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

    numeric_cols = [c for c in panel.columns if c not in {"trade_date", "stock_code", "industry"}]
    for col in numeric_cols:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    trade_dates = sorted(panel["trade_date"].dropna().unique())
    return FrameworkData(panel=panel, trade_dates=list(trade_dates))


def filter_beta_panel(panel: pd.DataFrame, beta: BetaDefinition) -> pd.DataFrame:
    if not beta.industries:
        return panel
    return panel[panel["industry"].isin(beta.industries)]
