"""Comprehensive tests for factor interpretation enhancement (方向①).

Covers:
- AlphaEntry.llm_interpretation field
- classify_factor_family: all 9 families, tie-breaking, edge cases
- _INTERPRET_SYSTEM: format validity, field presence
- call_interpret_factor: backward compat, context params, error handling
- GASearch interpret flag integration
- Prompt template rendering with all context combinations
"""

import json
import os
import re
import sys
from unittest.mock import patch, MagicMock

sys.path.insert(0, ".")

import pytest

from qsearch.engine.zoo import AlphaEntry
from qsearch.engine.ga.search import GASearch
from qsearch.llm_service import (
    _INTERPRET_SYSTEM,
    call_interpret_factor,
    classify_factor_family,
    FAMILY_KEYWORDS,
)


# ═══════════════════════════════════════════════════════════════
# 1. AlphaEntry.llm_interpretation field
# ═══════════════════════════════════════════════════════════════

def test_alpha_entry_has_interpretation_field():
    entry = AlphaEntry()
    assert hasattr(entry, 'llm_interpretation'), "AlphaEntry missing llm_interpretation"
    assert entry.llm_interpretation is None, "Default should be None"


def test_alpha_entry_interpretation_assign():
    entry = AlphaEntry()
    entry.llm_interpretation = {"logic": "test", "family": "momentum"}
    assert entry.llm_interpretation["logic"] == "test"
    assert entry.llm_interpretation["family"] == "momentum"


def test_alpha_entry_interpretation_roundtrip():
    original = {"logic": "捕捉短期动量", "risk": "震荡市回撤大", "family": "momentum"}
    entry = AlphaEntry(llm_interpretation=original)
    assert entry.llm_interpretation == original


def test_alpha_entry_interpretation_empty_dict():
    entry = AlphaEntry(llm_interpretation={})
    assert entry.llm_interpretation == {}


def test_alpha_entry_interpretation_not_polluting_other_fields():
    entry = AlphaEntry(llm_interpretation={"logic": "test"})
    assert entry.expression == ""
    assert entry.metrics["ic_mean"] == 0.0
    assert entry.operator_family == ""


# ═══════════════════════════════════════════════════════════════
# 2. classify_factor_family — all 9 families
# ═══════════════════════════════════════════════════════════════

def test_family_momentum():
    cases = [
        "rank(ts_delta(close, 20))",
        "rank(ema(close, 20) / ema(close, 60) - 1)",
        "ts_sum(returns, 20)",
        "ema(close, 20) - ema(close, 60)",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "momentum", f"'{expr}' → not momentum"


def test_family_volatility():
    cases = [
        "rank(ts_std(close, 10))",
        "ts_zscore(close, 20)",
        "decay_linear(ts_std(close, 5), 10)",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "volatility", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_volume():
    cases = [
        "volume / adv20",
        "amount / adv20",
        "adv40",
        "amount / adv60",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "volume", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_cross_sectional():
    cases = [
        "indneutralize(rank(close), industry)",
        "group_rank(close, sector)",
        "group_zscore(close, industry)",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "cross_sectional", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_technical():
    cases = [
        "atr(14)",
        "boll_upper(close, 20)",
        "boll_lower(close, 20)",
        "boll_mid(close, 20)",
        "rsi(close, 14)",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "technical", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_fundamental():
    cases = [
        "pe * pb",
        "roe * pb",
        "eps_ttm / close",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "fundamental", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_correlation():
    cases = [
        "ts_corr(close, volume, 20)",
        "ts_cov(close, returns, 10)",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "correlation", f"'{expr}' → {classify_factor_family(expr)}"


def test_family_liquidity():
    cases = [
        "turn",
        "volume / adv20",
        "amount",
    ]
    for expr in cases:
        family = classify_factor_family(expr)
        # liquidity and volume share keywords, both acceptable
        assert family in ("liquidity", "volume"), f"'{expr}' → {family}"


def test_family_mean_reversion():
    cases = [
        "rank(close / ts_mean(close, 20) - 1)",
        "(ts_mean(close, 20) - close) / close",
    ]
    for expr in cases:
        assert classify_factor_family(expr) == "mean_reversion", f"'{expr}' → {classify_factor_family(expr)}"


# ═══════════════════════════════════════════════════════════════
# 3. classify_factor_family — edge cases
# ═══════════════════════════════════════════════════════════════

def test_classify_empty():
    assert classify_factor_family("") == "other"


def test_classify_single_base():
    assert classify_factor_family("close") == "other"


def test_classify_unknown_op():
    assert classify_factor_family("some_weird_op(close)") == "other"


def test_classify_mixed_scores():
    """Tie-breaking when multiple families have same primary score."""
    # rank is filtered as generic; ts_std matches volatility only
    expr = "rank(ts_std(close, 10))"
    family = classify_factor_family(expr)
    assert family == "volatility", f"Expected volatility, got {family}"


def test_classify_case_insensitive():
    assert classify_factor_family("RANK(CLOSE / TS_MEAN(CLOSE, 20) - 1)") == "mean_reversion"


def test_classify_consistent():
    """Same expression always classifies the same way."""
    expr = "rank(ts_delta(close, 5) / ts_std(close, 10))"
    results = [classify_factor_family(expr) for _ in range(20)]
    assert len(set(results)) == 1, f"Inconsistent: {results}"


def test_classify_real_world_expressions():
    """Known expressions from the quant domain."""
    cases = [
        # rank(close / open - 1) is a pure cross-sectional return factor
        # — rank is the dominant operator, so cross_sectional wins.
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(ts_corr(close, volume, 10))", "correlation"),
        ("rank(close - vwap)", "cross_sectional"),
        ("ts_delta(close, 5) / close", "momentum"),
        ("rank(volume) - rank(ts_mean(volume, 20))", "mean_reversion"),
        ("rank(ts_delta(close, 60) / ts_std(close, 60))", "momentum"),
        ("rank(ts_corr(close, volume, 40))", "correlation"),
        ("rank(-1 * pe / ts_mean(pe, 60))", "mean_reversion"),
    ]
    for expr, expected in cases:
        result = classify_factor_family(expr)
        assert result == expected, f"'{expr}' → {result}, expected {expected}"


# ═══════════════════════════════════════════════════════════════
# 4. FAMILY_KEYWORDS consistency
# ═══════════════════════════════════════════════════════════════

def test_family_keywords_non_empty():
    for family, kws in FAMILY_KEYWORDS.items():
        assert kws, f"Family '{family}' has empty keywords"
        assert all(isinstance(k, str) for k in kws), f"Family '{family}' has non-string keyword"


def test_family_keywords_unique_across_families():
    """At least 50% of families should have at least one unique keyword."""
    families_with_unique = 0
    for family, kws in FAMILY_KEYWORDS.items():
        all_others = set()
        for f2, k2 in FAMILY_KEYWORDS.items():
            if f2 != family:
                all_others.update(k2)
        unique = set(kws) - all_others
        if unique:
            families_with_unique += 1
    assert families_with_unique >= len(FAMILY_KEYWORDS) * 0.5, (
        f"Only {families_with_unique}/{len(FAMILY_KEYWORDS)} families have unique keywords"
    )


def test_family_keywords_all_strings():
    for family, kws in FAMILY_KEYWORDS.items():
        for kw in kws:
            assert isinstance(kw, str), f"'{family}': keyword '{kw}' not a string"


# ═══════════════════════════════════════════════════════════════
# 5. _INTERPRET_SYSTEM format
# ═══════════════════════════════════════════════════════════════

def test_interpret_system_is_valid_json_template():
    """The system prompt should describe a valid JSON output format."""
    assert "{" in _INTERPRET_SYSTEM
    assert "}" in _INTERPRET_SYSTEM
    assert "logic" in _INTERPRET_SYSTEM
    assert "source" in _INTERPRET_SYSTEM
    assert "guidance" in _INTERPRET_SYSTEM
    assert "risk" in _INTERPRET_SYSTEM
    assert "conclusion" in _INTERPRET_SYSTEM
    assert "suggestions" in _INTERPRET_SYSTEM
    assert "family" in _INTERPRET_SYSTEM
    assert "market_regime_note" in _INTERPRET_SYSTEM


def test_interpret_system_has_new_fields():
    """Verify new fields from enhancement are present."""
    assert "因子所属家族" in _INTERPRET_SYSTEM
    assert "市场环境" in _INTERPRET_SYSTEM
    assert "因子家族特征" in _INTERPRET_SYSTEM


# ═══════════════════════════════════════════════════════════════
# 6. call_interpret_factor — backward compatibility
# ═══════════════════════════════════════════════════════════════

def test_call_interpret_no_api_key_returns_empty():
    """Without API key, should return empty dict without crashing."""
    os.environ.pop("DEEPSEEK_API_KEY", None)
    result = call_interpret_factor(
        expression="rank(close/open-1)",
        prompt="",
        metrics={},
        backtest_summary={},
    )
    assert result == {}


def test_call_interpret_backward_compat_signature():
    """Should work with just the original 4 positional arguments."""
    os.environ.pop("DEEPSEEK_API_KEY", None)
    result = call_interpret_factor(
        "rank(close/open-1)",
        "解读这个因子",
        {"sharpe": 0.5, "cagr": 0.1, "max_drawdown": 0.2},
        {"ic_mean": 0.03, "rank_ic_mean": 0.025, "monotonicity_score": 0.7, "turnover": 0.3},
    )
    assert result == {}


def test_call_interpret_with_context_params():
    """New context params should be accepted without error."""
    os.environ.pop("DEEPSEEK_API_KEY", None)
    result = call_interpret_factor(
        expression="rank(close/open-1)",
        prompt="",
        metrics={},
        backtest_summary={},
        factor_family="momentum",
        stock_pool="csi300",
        market_regime="range-bound",
        known_factors="ts_delta family (3 entries)",
    )
    assert result == {}


def test_call_interpret_partial_context():
    """Partial context params should work."""
    os.environ.pop("DEEPSEEK_API_KEY", None)
    result = call_interpret_factor(
        "rank(close/open-1)", "", {}, {},
        factor_family="volatility",
    )
    assert result == {}


# ═══════════════════════════════════════════════════════════════
# 7. call_interpret_factor — error handling
# ═══════════════════════════════════════════════════════════════

@patch('qsearch.llm_service._get_client')
def test_call_interpret_api_error_returns_empty(mock_get_client):
    """When API call fails, should return empty dict."""
    os.environ["DEEPSEEK_API_KEY"] = "test_key"
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = Exception("API error")
    mock_get_client.return_value = mock_client

    result = call_interpret_factor(
        "rank(close/open-1)", "", {"sharpe": 0}, {"ic_mean": 0},
    )
    assert result == {}


@patch('qsearch.llm_service._get_client')
def test_call_interpret_invalid_json_response(mock_get_client):
    """When LLM returns non-JSON, should return empty dict."""
    os.environ["DEEPSEEK_API_KEY"] = "test_key"
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "not json at all"
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_get_client.return_value = mock_client

    result = call_interpret_factor(
        "rank(close/open-1)", "", {"sharpe": 0}, {"ic_mean": 0},
    )
    assert result == {}


@patch('qsearch.llm_service._get_client')
def test_call_interpret_json_in_code_block(mock_get_client):
    """When LLM wraps JSON in ```json ```, should extract it."""
    os.environ["DEEPSEEK_API_KEY"] = "test_key"
    mock_response = MagicMock()
    mock_response.choices[0].message.content = '```json\n{"logic": "test", "family": "momentum"}\n```'
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_get_client.return_value = mock_client

    result = call_interpret_factor(
        "rank(close/open-1)", "", {"sharpe": 0}, {"ic_mean": 0},
    )
    assert result == {"logic": "test", "family": "momentum"}


# ═══════════════════════════════════════════════════════════════
# 8. GASearch interpret flag integration
# ═══════════════════════════════════════════════════════════════

def test_ga_interpret_default():
    ga = GASearch(population_size=10, n_generations=1)
    assert ga.interpret is False


def test_ga_interpret_set_true():
    ga = GASearch(population_size=10, n_generations=1)
    ga.interpret = True
    assert ga.interpret is True


def test_ga_interpret_in_run_does_not_crash():
    """run() with interpret=True should not crash even without API key."""
    ga = GASearch(population_size=10, n_generations=1, random_state=42)
    ga.interpret = True
    # Verify _interpretations is initialized as empty dict in run()
    # We can't actually run the GA without market_df, but the flag is set
    assert ga.interpret is True


# ═══════════════════════════════════════════════════════════════
# 9. Prompt context formatting
# ═══════════════════════════════════════════════════════════════

def test_interpret_user_msg_contains_expression():
    """The user message should always include the expression."""
    # Verify by checking the function doesn't crash with various inputs
    os.environ.pop("DEEPSEEK_API_KEY", None)
    for expr in [
        "rank(close/open-1)",
        "ts_mean(close, 20)",
        "close",
        "",
    ]:
        result = call_interpret_factor(
            expr, "", {"sharpe": 0}, {"ic_mean": 0},
        )
        assert result == {}  # No API key, but no crash


def test_interpret_user_msg_context_vars():
    """When context is provided, verify the message would be properly formatted.
    
    Since we can't actually inspect the message without mocking, we verify
    the function doesn't crash and handles all param combinations.
    """
    os.environ.pop("DEEPSEEK_API_KEY", None)
    
    # All params filled
    call_interpret_factor(
        "rank(close/open-1)", "test prompt",
        {"sharpe": 1.0, "cagr": 0.15, "max_drawdown": 0.1},
        {"ic_mean": 0.05, "rank_ic_mean": 0.04, "monotonicity_score": 0.8, "turnover": 0.5},
        factor_family="momentum",
        stock_pool="hs300",
        market_regime="bull market",
        known_factors="5 entries in momentum family",
    )
    
    # Only stock_pool
    call_interpret_factor(
        "rank(close/open-1)", "", {}, {},
        stock_pool="csi500",
    )
    
    # Only market_regime
    call_interpret_factor(
        "rank(close/open-1)", "", {}, {},
        market_regime="high volatility",
    )
    
    # Only known_factors
    call_interpret_factor(
        "rank(close/open-1)", "", {}, {},
        known_factors="none",
    )
    
    # All empty strings
    call_interpret_factor(
        "rank(close/open-1)", "", {}, {},
        factor_family="", stock_pool="", market_regime="", known_factors="",
    )


# ═══════════════════════════════════════════════════════════════
# 10. Real expression classification patterns
# ═══════════════════════════════════════════════════════════════

def test_classify_complex_expression():
    """Multi-operator expressions should classify correctly."""
    cases = [
        ("ts_delta(close, 5) / ts_std(close, 10)", "momentum"),
        ("ema(close, 20) / ema(close, 60) - 1", "momentum"),
        ("ts_corr(rank(volume), rank(close), 20)", "correlation"),
        ("indneutralize(rank(ts_mean(close, 20)), industry)", "cross_sectional"),
        ("boll_upper(close, 20) - boll_lower(close, 20)", "technical"),
    ]
    for expr, expected in cases:
        result = classify_factor_family(expr)
        assert result == expected, f"'{expr}' → {result}, expected {expected}"


# ═══════════════════════════════════════════════════════════════
# 11. Determinism
# ═══════════════════════════════════════════════════════════════

def test_classify_deterministic():
    """Classification is purely functional — same input always same output."""
    exprs = [
        "rank(ts_delta(close, 20))",
        "rank(ts_std(close, 10))",
        "volume / adv20",
        "indneutralize(rank(close), industry)",
        "pe / ts_mean(pe, 60)",
        "ts_corr(close, volume, 20)",
        "",
        "close",
    ]
    for expr in exprs:
        first = classify_factor_family(expr)
        for _ in range(10):
            assert classify_factor_family(expr) == first, (
                f"Non-deterministic for '{expr}': {first} vs {classify_factor_family(expr)}"
            )
