"""Unit tests for QSearch High-Attack Evaluation Profile & Theme Pack."""

from __future__ import annotations

import json
from pathlib import Path

from qsearch.core.high_attack_profile import (
    FALSIFIED_DEAD_ENDS,
    HighAttackMetrics,
    evaluate_high_attack_gate,
)


def test_themes_high_attack_json_valid() -> None:
    path = Path(__file__).resolve().parents[1] / "themes_high_attack_v1.json"
    themes = json.loads(path.read_text(encoding="utf-8"))
    assert len(themes) == 5
    for t in themes:
        assert t["name"].startswith("[HA")
        assert len(t["seed_hints"]) >= 1
        assert len(t["target_operators"]) >= 3


def test_high_attack_gate_passes_promoted_champion() -> None:
    repurchase = HighAttackMetrics(
        factor_name="ha_repurchase_intensity_mom",
        top10_cagr=0.456,
        top20_cagr=0.267,
        sortino=1.64,
        mdd=-0.352,
        payoff_ratio=2.46,
        corr_defensive=0.32,
        cagr_2x_cost=0.417,
        cagr_t2_lag=0.296,
        hit20_rate=0.105,
    )
    res = evaluate_high_attack_gate(repurchase)
    assert res.passed is True
    assert res.failed_rules == ()
    assert res.score > 0.30


def test_high_attack_gate_rejects_dead_ends_and_t2_fragile() -> None:
    lhb_trap = HighAttackMetrics(
        factor_name="lhb_chase",
        top10_cagr=-0.401,
        sortino=-0.74,
        mdd=-0.580,
        payoff_ratio=1.10,
        corr_defensive=-0.36,
        cagr_2x_cost=-0.423,
        cagr_t2_lag=-0.467,
        dead_end_tag="dragon_tiger_net_buy_chasing",
    )
    res = evaluate_high_attack_gate(lhb_trap)
    assert res.passed is False
    assert "falsified_dead_end:dragon_tiger_net_buy_chasing" in res.failed_rules
    assert "dragon_tiger_net_buy_chasing" in FALSIFIED_DEAD_ENDS
