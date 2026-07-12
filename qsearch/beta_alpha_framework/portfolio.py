"""Portfolio construction from standardized beta/alpha plugin signals."""

from __future__ import annotations

import pandas as pd

from qsearch.beta_alpha_framework.config import FrameworkConfig


def build_portfolio(alpha_picks: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    if alpha_picks.empty:
        return alpha_picks
    frames = []
    for _date, df in alpha_picks.groupby("trade_date", sort=True):
        out = df.copy()
        raw = out["target_weight_hint"].clip(lower=0)
        if raw.sum() <= 0:
            out["target_weight"] = 1.0 / len(out)
        else:
            out["target_weight"] = raw / raw.sum()
        out["strategy_id"] = "beta_alpha_gate"
        frames.append(out)
    return pd.concat(frames, ignore_index=True)
