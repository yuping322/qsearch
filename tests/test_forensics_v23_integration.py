"""Unit & integration tests for Forensics v2.3 + Fundamental Quality PIT registration in qsearch."""

import pandas as pd
import pytest

from qsearch.core.field_registry import (
    ALL_FIELDS,
    FIELD_ALIAS_MAP,
    FORENSICS_QUALITY_FIELDS,
    LLM_AGENT_ALLOW_FIELDS,
    fields_in_dataframe,
    resolve,
    validate_expression_fields,
)
from qsearch.core.forensics_v23 import (
    apply_forensics_gate,
    build_oos_certificate,
    encode_gate_action,
    filter_pit_records,
    normalize_forensics_v23_frame,
)
from qsearch.production.pipeline import _check_oos_gate


def test_forensics_quality_fields_registered_in_all_and_llm():
    expected_core = {
        "fragility_score",
        "peer_adjusted_score",
        "peer_risk_index",
        "peer_delta",
        "forensics_gate_code",
        "forensics_veto_flag",
        "forensics_reduce_flag",
        "real_roic_ttm",
        "roic_stability_8q",
        "fcf_yield_ttm",
        "fcf_to_ni_ttm",
        "shareholder_yield_ttm",
        "buyback_yield_1y",
        "div_streak_5y",
        "pe_margin_pct_3y",
        "pb_margin_pct_3y",
        "fcf_margin_pct_3y",
        "val_margin_composite",
    }
    assert expected_core.issubset(FORENSICS_QUALITY_FIELDS)
    assert FORENSICS_QUALITY_FIELDS.issubset(ALL_FIELDS)
    assert FORENSICS_QUALITY_FIELDS.issubset(LLM_AGENT_ALLOW_FIELDS)


def test_forensics_aliases_and_expression_validation():
    assert resolve("forensics_score") == "peer_adjusted_score"
    assert resolve("evt_total_sh_yield") == "shareholder_yield_ttm"
    assert resolve("val_fcf_yield") == "fcf_yield_ttm"
    assert resolve("evt_div_streak_5y") == "div_streak_5y"
    assert resolve("qual_roe_stability") == "roe_stability_8q"
    assert resolve("qual_accruals") == "sloan_accruals_ttm"

    expr = (
        "rank(shareholder_yield_ttm) + rank(fcf_yield_ttm) "
        "- rank(peer_adjusted_score) + rank(real_roic_ttm) + rank(val_margin_composite)"
    )
    assert validate_expression_fields(expr) == set()


def test_strict_pit_filter_blocks_future_filings():
    raw = pd.DataFrame({
        "stock_code": ["600519.SH", "600519.SH", "600519.SH"],
        "report_date": ["2025-09-30", "2025-12-31", "2026-03-31"],
        "ann_date": ["2025-10-25", "2026-04-02", "2026-04-28"],
        "net_income": [60e9, 85e9, 24e9],
    })
    pit = filter_pit_records(raw, asof_date="2026-04-02")
    # Strictly < asof_date: 2026-04-02 announcement is NOT yet usable before market open
    assert len(pit) == 1
    assert pit.iloc[0]["report_date"] == "2025-09-30"

    pit_next = filter_pit_records(raw, asof_date="2026-04-03")
    assert len(pit_next) == 2


def test_normalize_forensics_v23_frame_and_gate_modes():
    recs = [
        {"symbol": "600519.SH", "fragility_score": 5.0, "peer_adjusted_score": 3.2,
         "peer_context": {"peer_risk_index": 18.0, "peer_delta": -1.8},
         "peer_adjusted_gate": "PASS", "subscores": {"FQ": 2.0, "BS": 1.0}, "combo_triggers": []},
        {"symbol": "000333.SZ", "fragility_score": 25.0, "peer_adjusted_score": 24.0,
         "peer_context": {"peer_risk_index": 45.0, "peer_delta": -1.0},
         "peer_adjusted_gate": "WATCH", "subscores": {"FQ": 10.0, "BS": 8.0}, "combo_triggers": []},
        {"symbol": "300999.SZ", "fragility_score": 48.8, "peer_adjusted_score": 55.6,
         "peer_context": {"peer_risk_index": 96.0, "peer_delta": 6.8},
         "peer_adjusted_gate": "REDUCE", "subscores": {"FQ": 30.0, "BS": 40.0}, "combo_triggers": ["combo1"]},
        {"symbol": "000938.SZ", "fragility_score": 88.1, "peer_adjusted_score": 94.5,
         "peer_context": {"peer_risk_index": 98.0, "peer_delta": 6.4},
         "peer_adjusted_gate": "VETO", "subscores": {"FQ": 75.0, "BS": 82.0}, "combo_triggers": ["c1", "c2", "c3"]},
    ]
    df = normalize_forensics_v23_frame(recs)
    df["score"] = [0.80, 0.75, 0.90, 0.95]

    # All normalized columns except stock_code are registered in FORENSICS_QUALITY_FIELDS
    assert fields_in_dataframe(df) >= FORENSICS_QUALITY_FIELDS & set(df.columns)
    assert encode_gate_action("VETO") == 3
    assert encode_gate_action("REDUCE") == 2

    # Hard gate excludes both VETO and REDUCE
    hard_df, hard_stats = apply_forensics_gate(df, score_col="score", mode="hard")
    assert set(hard_df["stock_code"]) == {"600519.SH", "000333.SZ"}
    assert hard_stats["excluded_veto"] == 1
    assert hard_stats["excluded_reduce"] == 1

    # Soft gate excludes VETO and penalizes REDUCE
    soft_df, soft_stats = apply_forensics_gate(df, score_col="score", mode="soft", reduce_penalty=0.20)
    assert "000938.SZ" not in set(soft_df["stock_code"])
    assert soft_stats["penalized_reduce"] == 1
    rec_300999 = soft_df.loc[soft_df["stock_code"] == "300999.SZ", "score"].iloc[0]
    assert pytest.approx(rec_300999, rel=1e-6) == 0.70


def test_oos_certificate_compatible_with_pipeline_gate():
    cert_pass = build_oos_certificate(oos_sharpe=1.058, train_ic=0.0772, oos_ic=0.0648, n_windows=3, min_k=60)
    assert cert_pass["pass_gate"] is True
    assert cert_pass["ic_decay_rate"] == pytest.approx(0.1606, abs=1e-3)

    # Pipeline requires >= 5 passing factors
    factors = [{"name": f"f{i}", "oos_certificate": cert_pass} for i in range(5)]
    ok, passed, failed = _check_oos_gate(factors)
    assert ok is True
    assert len(passed) == 5
    assert failed == []

    # Failing certificate (high decay / low sharpe) is rejected by pipeline gate
    cert_fail = build_oos_certificate(oos_sharpe=0.20, train_ic=0.08, oos_ic=0.01, n_windows=3, min_k=60)
    assert cert_fail["pass_gate"] is False
    ok2, _, failed2 = _check_oos_gate([{"name": "bad_factor", "oos_certificate": cert_fail}])
    assert ok2 is False
    assert len(failed2) == 1
