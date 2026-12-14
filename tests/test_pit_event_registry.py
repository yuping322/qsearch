"""Pytest suite for Direction 2 qsearch PIT event field registry & signals."""

import math
import pandas as pd
import pytest

from qsearch.core.field_registry import (
    ALL_FIELDS,
    FIELD_ALIAS_MAP,
    LLM_AGENT_ALLOW_FIELDS,
    PIT_EVENT_FIELDS,
    resolve,
    validate_expression_fields,
)
from qsearch.core.pit_event_signals import (
    align_pit_event_to_trade_date,
    board_price_limit,
    compute_unbuyable_t1_flag,
    is_valid_non_st_a_share,
    score_gdhs_concentration,
    score_pead_mild_gap,
    validate_pit_ann_date,
)


def test_pit_event_fields_wired_into_all_and_llm():
    assert len(PIT_EVENT_FIELDS) == 18
    assert PIT_EVENT_FIELDS.issubset(ALL_FIELDS)
    assert PIT_EVENT_FIELDS.issubset(LLM_AGENT_ALLOW_FIELDS)


def test_pit_event_aliases_resolve_cleanly():
    assert resolve("pead_sue") == "pit_pead_sue_eps"
    assert resolve("pead_gap_flag") == "pit_pead_mild_gap_flag"
    assert resolve("forecast_surprise") == "pit_forecast_chg_pct"
    assert resolve("gdhs_drop_pct") == "pit_gdhs_chg_pct"


def test_validate_expression_fields_accepts_pit_event_formula():
    formula = "pit_event_ab_score * pit_seasonal_window_flag * (1 - pit_t1_unbuyable_limit_flag)"
    unknown = validate_expression_fields(formula)
    assert unknown == set()


def test_validate_expression_fields_rejects_phantom_field():
    unknown = validate_expression_fields("pit_event_ab_score + phantom_end_date_leak")
    assert "phantom_end_date_leak" in unknown


def test_align_pit_event_refuses_missing_ann_date():
    cal = pd.bdate_range("2026-01-01", "2026-02-01")
    bad_df = pd.DataFrame({"code": ["600519"], "end_date": ["2025-12-31"]})
    with pytest.raises(ValueError, match="Strict PIT violation"):
        align_pit_event_to_trade_date(bad_df, cal)


def test_align_pit_event_strict_causality_weekend_and_weekday():
    cal = pd.bdate_range("2026-01-15", "2026-01-23")
    ev = pd.DataFrame({
        "code": ["600519", "000001"],
        "ann_date": ["2026-01-16", "2026-01-17"],  # Fri and Sat
    })
    aligned = align_pit_event_to_trade_date(ev, cal)
    # Fri 1/16 -> T=1/16, T+1=Mon 1/19
    assert aligned.iloc[0]["pit_t_date"] == pd.Timestamp("2026-01-16")
    assert aligned.iloc[0]["pit_t1_date"] == pd.Timestamp("2026-01-19")
    # Sat 1/17 -> T=Mon 1/19, T+1=Tue 1/20
    assert aligned.iloc[1]["pit_t_date"] == pd.Timestamp("2026-01-19")
    assert aligned.iloc[1]["pit_t1_date"] == pd.Timestamp("2026-01-20")
    assert (aligned["pit_seasonal_window_flag"] == 1).all()


def test_restated_ann_date_rejected():
    # 2023 annual report with overwritten 2026-10-30 最新公告日期 must fail
    assert not validate_pit_ann_date(
        pd.Timestamp("2026-10-30"), pd.Timestamp("2023-12-31"), "20231231"
    )
    assert validate_pit_ann_date(
        pd.Timestamp("2024-04-20"), pd.Timestamp("2023-12-31"), "20231231"
    )


def test_unbuyable_one_word_limit_up_main_and_chinext():
    # Main board 10% one-word limit-up -> unbuyable
    assert compute_unbuyable_t1_flag("600519", pd.Timestamp("2026-01-20"), 10.0, 11.0, 11.0, 50000)
    # Main board mild +3% open -> buyable
    assert not compute_unbuyable_t1_flag("600519", pd.Timestamp("2026-01-20"), 10.0, 10.3, 10.6, 50000)
    # ChiNext 20% limit: +11% open is buyable, +20% one-word is unbuyable
    assert board_price_limit("300750", pd.Timestamp("2026-01-20")) == 0.20
    assert not compute_unbuyable_t1_flag("300750", pd.Timestamp("2026-01-20"), 10.0, 11.1, 11.5, 50000)
    assert compute_unbuyable_t1_flag("300750", pd.Timestamp("2026-01-20"), 10.0, 12.0, 12.0, 50000)
    # Suspended (volume=0) -> unbuyable
    assert compute_unbuyable_t1_flag("600519", pd.Timestamp("2026-01-20"), 10.0, 10.0, 10.0, 0)


def test_st_and_bse_filter():
    assert is_valid_non_st_a_share("600519", "贵州茅台")
    assert not is_valid_non_st_a_share("603378", "*ST亚士")
    assert not is_valid_non_st_a_share("830799", "艾融软件")


def test_pead_and_gdhs_scoring():
    s_ok = score_pead_mild_gap(0.035, 2.2, 85.0, 0.01, is_t_limit_up=False)
    assert math.isfinite(s_ok) and s_ok > 0
    assert math.isnan(score_pead_mild_gap(0.035, 2.2, 85.0, 0.01, is_t_limit_up=True))
    assert math.isnan(score_pead_mild_gap(0.005, 2.2, 85.0, 0.01, is_t_limit_up=False))

    g_ok = score_gdhs_concentration(-22.5, 8e9)
    assert g_ok == pytest.approx(22.5)
    assert math.isnan(score_gdhs_concentration(-12.0, 8e9))
    assert math.isnan(score_gdhs_concentration(-22.5, 2e9))
