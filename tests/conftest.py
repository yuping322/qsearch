"""Shared lightweight fixtures for QSearch v2 tests."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QUANTGPT_TASK_BACKEND", "thread")
os.environ["QUANTGPT_EVAL_CACHE"] = "0"


@pytest.fixture(autouse=True)
def _enable_api_context():
    from qsearch.services.offline.backtest import api_context

    with api_context():
        yield


@pytest.fixture(autouse=True)
def _clear_eval_cache():
    """Reset in-process and persistent evaluation caches between tests."""
    try:
        from qsearch.engine.evaluator import eval_cache_clear

        eval_cache_clear()
    except Exception:
        pass
    try:
        from qsearch.infra.evaluation_cache import EvaluationCache

        EvaluationCache.reset_shared()
    except Exception:
        pass
    yield
    try:
        from qsearch.engine.evaluator import eval_cache_clear

        eval_cache_clear()
    except Exception:
        pass
    try:
        from qsearch.infra.evaluation_cache import EvaluationCache

        EvaluationCache.reset_shared()
    except Exception:
        pass


@pytest.fixture
def sample_search_theme():
    """Real SearchTheme instance for SmartPipeline unit tests."""
    from qsearch.pipeline.theme_generator import SearchTheme

    return SearchTheme(
        name="test_theme",
        hypothesis="dummy hypothesis for tests",
        target_operators=["rank"],
        seed_hints=["rank(close / open - 1)"],
        target_dimensions=["price"],
        forbidden_patterns=[],
    )


@pytest.fixture
def sample_validated_theme(sample_search_theme):
    """Real ValidatedTheme instance (passed=True) for SmartPipeline unit tests."""
    from qsearch.pipeline.theme_validator import ValidatedTheme

    return ValidatedTheme(
        theme=sample_search_theme,
        passed=True,
        operators_available=True,
        seed_validity=[0.8],
        conflicts_with_kb=[],
    )
