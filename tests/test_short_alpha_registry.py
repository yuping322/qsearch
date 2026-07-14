from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "short_alpha_admission_system" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.registry import _validate_card, resolve_registry
from short_alpha_admission.schema import normalise_signals, validate_signals


def test_registry_contains_four_engineering_lines() -> None:
    specs = resolve_registry(ROOT / "short_alpha_admission_system")
    assert [spec.strategy_id for spec in specs] == ["e5c", "industry_heat", "lhb_overlay", "moneyflow_repair"]
    assert sum(spec.default_weight for spec in specs) == pytest.approx(1.0)


def test_strategy_card_runtime_contract_is_enforced() -> None:
    project = ROOT / "short_alpha_admission_system"
    spec = resolve_registry(project, ["lhb_overlay"])[0]
    card = yaml.safe_load(spec.card_path.read_text(encoding="utf-8"))
    card["signal_definition"]["hold_days"] = 5
    with pytest.raises(ValueError, match="hold_days"):
        _validate_card(spec, card)


def test_signal_contract_rejects_future_returns() -> None:
    signals = normalise_signals(
        pd.DataFrame({
            "signal_date": [pd.Timestamp("2024-01-02")],
            "stock_code": ["sz.000001"],
            "target_weight": [1.0],
        }),
        "fixture", "v1", 3, "window", "test", "fixture",
    )
    signals["fwd_ret_5d"] = 0.1
    with pytest.raises(ValueError, match="future-return"):
        validate_signals(signals)
