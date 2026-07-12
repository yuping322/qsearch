"""Market regime gate built from currently available panel proxies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qsearch.beta_alpha_framework.config import FrameworkConfig
from qsearch.beta_alpha_framework.utils import safe_mean


def build_market_regime(panel: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    rows: list[dict] = []
    grouped = panel.groupby("trade_date", sort=True)
    prev_breadth = None
    for date, df in grouped:
        breadth = float((df["v9_pure_closema20"] > 0.55).mean())
        trend = safe_mean(df["v9_pure_mom20"])
        amount = safe_mean(df["v9_pure_amount"])
        lowvol = safe_mean(df["v9_pure_lowvol20"])
        crowding = float((df["v9_pure_amount"] > 0.85).mean())
        breadth_slope = 0.0 if prev_breadth is None else breadth - prev_breadth
        prev_breadth = breadth

        risk_on_score = np.nanmean([trend, breadth, amount, 1.0 - crowding * 0.5])
        if risk_on_score >= config.risk_on_threshold and breadth_slope >= -0.05:
            state = "risk_on_trend"
        elif crowding >= config.crowded_threshold and breadth_slope < 0:
            state = "crowded_top"
        elif risk_on_score < 0.46:
            state = "risk_off_defense"
        else:
            state = "neutral_rotation"

        smallcap_open = bool(breadth > 0.55 and trend > 0.52 and crowding < 0.65)
        rows.append(
            {
                "trade_date": date,
                "regime_state": state,
                "risk_on_score": float(risk_on_score),
                "market_breadth": breadth,
                "breadth_slope": breadth_slope,
                "amount_score": amount,
                "lowvol_score": lowvol,
                "crowding_rate": crowding,
                "smallcap_open_flag": smallcap_open,
                "max_attack_weight": 0.75 if state == "risk_on_trend" else 0.45 if state == "neutral_rotation" else 0.20,
                "max_smallcap_weight": 0.20 if smallcap_open else 0.0,
                "cash_weight_floor": 0.05 if state == "risk_on_trend" else 0.15 if state == "neutral_rotation" else 0.30,
            }
        )
    return pd.DataFrame(rows)

