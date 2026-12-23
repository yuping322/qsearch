"""Unit tests for QSearch High-Attack Evaluation Profile, Theme Packs & PIT ST Mask."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from qsearch.core.field_registry import ALL_FIELDS, extract_fields
from qsearch.core.high_attack_profile import (
    FALSIFIED_DEAD_ENDS,
    HighAttackMetrics,
    evaluate_high_attack_gate,
)
from qsearch.core.operators import OperatorRegistry
from qsearch.core.pit_st_mask import build_pit_st_mask, is_st_name


def _assert_theme_pack_canonical(filename: str, expected_count: int) -> None:
    path = Path(__file__).resolve().parents[1] / filename
    themes = json.loads(path.read_text(encoding="utf-8"))
    assert len(themes) == expected_count
    for t in themes:
        assert t["name"].startswith("[HA")
        assert "forbidden_dead_ends" not in t
        assert isinstance(t.get("forbidden_patterns"), list) and len(t["forbidden_patterns"]) >= 1
        assert len(t["seed_hints"]) >= 1
        assert len(t["target_operators"]) >= 3
        for expr in t["seed_hints"]:
            ops = set(OperatorRegistry.names()) | set(t["target_operators"]) | {"where", "add", "sub", "mul", "div", "negate", "log", "rank", "zscore"}
            used = extract_fields(expr) - ops
            unknown = used - ALL_FIELDS
            assert not unknown, f"{filename} / {t['name']} has non-canonical fields: {unknown}"


def test_themes_high_attack_v1_canonical() -> None:
    _assert_theme_pack_canonical("themes_high_attack_v1.json", expected_count=7)


def test_themes_high_attack_v2_four_axis_canonical() -> None:
    _assert_theme_pack_canonical("themes_high_attack_v2.json", expected_count=4)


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


def test_pit_st_mask_causal_intervals_and_name_patterns() -> None:
    assert is_st_name("*ST华微") is True
    assert is_st_name("ST康美") is True
    assert is_st_name("S*ST前锋") is True
    assert is_st_name("退市博天") is True
    assert is_st_name("贵州茅台") is False
    assert is_st_name("科大讯飞") is False

    history = pd.DataFrame([
        {"ts_code": "000001.SZ", "name": "平安银行", "start_date": "2024-01-01", "end_date": None, "ann_date": "2024-01-01"},
        {"ts_code": "000002.SZ", "name": "*ST测试", "start_date": "2024-05-06", "end_date": "2024-05-08", "ann_date": "2024-05-07"},
    ])
    dates = ["2024-05-06", "2024-05-07", "2024-05-08", "2024-05-09"]
    mask = build_pit_st_mask(history, trade_dates=dates, symbols=["000001.SZ", "000002.SZ"])
    assert list(mask["000001.SZ"]) == [False, False, False, False]
    # ann_date=2024-05-07 gates start_date=2024-05-06 to prevent lookahead
    assert list(mask["000002.SZ"]) == [False, True, True, False]


def test_pit_st_mask_delisting_suffix_pt_and_non_ns_units() -> None:
    assert is_st_name("乐视退") is True
    assert is_st_name("中弘退") is True
    assert is_st_name("PT水仙") is True
    assert is_st_name("SST中纺") is True
    assert is_st_name("中国平安") is False

    history = pd.DataFrame([
        {"ts_code": "300104.SZ", "name": "乐视退", "start_date": "2020-06-05", "end_date": "2020-07-20", "ann_date": "2020-06-05"},
    ])
    # Verify microsecond and second resolution DatetimeIndex (e.g. Parquet date32) produce identical masks
    dates_us = pd.to_datetime(["2020-06-04", "2020-06-05", "2020-07-20", "2020-07-21"]).astype("datetime64[us]")
    dates_s = pd.to_datetime(["2020-06-04", "2020-06-05", "2020-07-20", "2020-07-21"]).astype("datetime64[s]")
    mask_us = build_pit_st_mask(history, trade_dates=dates_us, symbols=["300104.SZ"])
    mask_s = build_pit_st_mask(history, trade_dates=dates_s, symbols=["300104.SZ"])
    assert list(mask_us["300104.SZ"]) == [False, True, True, False]
    assert list(mask_s["300104.SZ"]) == [False, True, True, False]


def test_pipeline_config_accepts_high_attack_profile() -> None:
    from qsearch.core.config.pipeline import PipelineConfig

    cfg = PipelineConfig(evaluation_profile="high_attack")
    assert cfg.evaluation_profile == "high_attack"


def test_batch5_champions_and_dead_ends() -> None:
    mainline = HighAttackMetrics(
        factor_name="ha_mainline_follower_revgrowth",
        top10_cagr=0.4586,
        top20_cagr=0.1040,
        sortino=1.79,
        mdd=-0.4291,
        payoff_ratio=2.06,
        corr_defensive=0.164,
        cagr_2x_cost=0.4039,
        cagr_t2_lag=0.4057,
        hit20_rate=0.522,
    )
    assert evaluate_high_attack_gate(mainline).passed is True

    inv_ar = HighAttackMetrics(
        factor_name="ha_inv_ar_quality_inflect",
        top10_cagr=0.4581,
        top20_cagr=0.3868,
        sortino=1.24,
        mdd=-0.3230,
        payoff_ratio=2.48,
        corr_defensive=0.040,
        cagr_2x_cost=0.4153,
        cagr_t2_lag=0.5672,
        hit20_rate=0.160,
    )
    assert evaluate_high_attack_gate(inv_ar).passed is True

    for tag in (
        "cb_cross_market_attack",
        "industry_breadth_thrust_breakout",
        "leader_spillover_ps_chase",
        "orderbook_capex_750pool_artifact",
        "pure_capex_ocf_accel_mom",
    ):
        assert tag in FALSIFIED_DEAD_ENDS
        res = evaluate_high_attack_gate(
            HighAttackMetrics(
                factor_name=f"dead_{tag}",
                top10_cagr=0.30,
                sortino=1.0,
                mdd=-0.30,
                payoff_ratio=1.6,
                corr_defensive=0.20,
                cagr_2x_cost=0.25,
                cagr_t2_lag=0.20,
                dead_end_tag=tag,
            )
        )
        assert res.passed is False
        assert f"falsified_dead_end:{tag}" in res.failed_rules
