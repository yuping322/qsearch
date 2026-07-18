"""Contract tests for the deliberately small default paper roster."""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
_SRC = _HERE / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from short_alpha_admission.config import load_config, validate_config


def test_paper_roster_v1_is_the_default_runnable_universe():
    config = load_config(_HERE / "config" / "paper_roster_v1.yaml")
    validate_config(config)

    active = [item for item in config.allocations if item.run_state == "ACTIVE"]
    shadow = [item for item in config.allocations if item.run_state == "SHADOW"]

    assert len(active) == 8
    assert len(shadow) == 9
    assert {item.family_id for item in config.allocations} >= {
        "e5c", "industry_heat", "repair", "small_cap", "lhb",
    }
    assert all(item.allocation == 0.0 for item in shadow)
    assert sum(item.allocation for item in active) == 0.72


def test_legacy_research_universe_is_not_the_default_roster():
    default = load_config(_HERE / "config" / "admission.yaml")
    research = load_config(_HERE / "config" / "research_universe.yaml")

    assert len(default.allocations) == 17
    assert len(research.allocations) > len(default.allocations)


def test_forward_v2_keeps_moneyflow_as_zero_weight_legacy_control():
    config = load_config(_HERE / "config" / "strategy_profiles" / "forward_paper_v2.yaml")
    validate_config(config)

    assert [item.strategy_id for item in config.allocations] == [
        "e5c", "industry_heat", "lhb_overlay", "moneyflow_repair",
    ]
    assert config.allocations[0].version == "d10_v2_top30"
    moneyflow = config.allocations[-1]
    assert moneyflow.run_state == "SHADOW"
    assert moneyflow.allocation == 0.0
    assert sum(item.allocation for item in config.allocations if item.run_state == "ACTIVE") == 0.65
