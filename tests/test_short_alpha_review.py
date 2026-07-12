from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "short_alpha_review.py"


def load_module():
    spec = importlib.util.spec_from_file_location("short_alpha_review", SCRIPT)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_amount_to_cny_m_handles_thousand_cny_cache() -> None:
    mod = load_module()
    amount = pd.Series([20_000.0, 50_000.0])
    out = mod.amount_to_cny_m(amount)
    assert out.tolist() == [20.0, 50.0]


def test_amount_to_cny_m_handles_raw_cny_cache() -> None:
    mod = load_module()
    amount = pd.Series([20_000_000.0, 50_000_000.0])
    out = mod.amount_to_cny_m(amount)
    assert out.tolist() == [20.0, 50.0]


def test_holding_overlap_normalizes_self_weight_overlap() -> None:
    mod = load_module()
    signals = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "stock_code": ["sz.000001", "sz.000002"],
            "strategy_id": ["a", "a"],
            "hold_days": [1, 1],
            "target_weight": [0.5, 0.5],
        }
    )
    out = mod.holding_overlap(signals, [pd.Timestamp("2024-01-02")])
    row = out[(out["strategy_a"] == "a") & (out["strategy_b"] == "a")].iloc[0]
    assert row["avg_active_jaccard"] == 1.0
    assert row["avg_weight_overlap"] == 1.0
