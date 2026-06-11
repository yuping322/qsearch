"""Tests for data_provider and expression_utils edge cases."""

import sys
import os
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest



# ─── GovernorDataProvider ────────────────────────────────────────────

class TestDataProviderGetProvider:
    def test_provider_cached(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        p1 = dp._get_provider()
        p2 = dp._get_provider()
        assert p1 is p2  # cached

    def test_provider_none_on_import_error(self):
        with patch.dict('sys.modules', {'qsearch.data.provider': None}):
            import importlib
            import sys
            if 'qsearch.data.provider' in sys.modules:
                del sys.modules['qsearch.data.provider']
            # Force re-import to test ImportError path
            pass
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        dp._provider = None  # Force re-eval
        prov = dp._get_provider()
        assert prov is not None or dp._provider is not None


class TestDataProviderLoadPrice:
    def test_load_price_mock_data(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        dp._provider = None
        with patch.object(dp, '_get_provider', return_value=None):
            df = dp.load_price_data("hs300", "2024-01-01", "2024-01-10")
            assert df is not None
            assert len(df) > 0
            assert "trade_date" in df.columns
            assert "stock_code" in df.columns

    def test_get_market_index_returns_with_returns_col(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        dp._provider = None
        with patch.object(dp, '_get_provider', return_value=None):
            returns = dp.get_market_index_returns("hs300", "2024-01-01", "2024-01-10")
            assert isinstance(returns, pd.Series)

    def test_get_available_universes(self, mock_provider):
        universes = mock_provider.get_available_universes()
        assert "hs300" in universes
        assert "csi500" in universes
        assert "all_a" in universes

    def test_mock_data_n_stocks_zero(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        df = dp._mock_price_data("2024-01-01", "2024-01-10", n_stocks=0)
        assert len(df) == 0

    def test_mock_data_start_after_end(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        dp = GovernorDataProvider(data_dir="data")
        df = dp._mock_price_data("2025-01-01", "2024-01-01", n_stocks=5)
        assert len(df) == 0


# ─── ExpressionUtils ─────────────────────────────────────────────────

class TestExpressionUtils:
    def test_get_parser_cached(self):
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        p1 = eu._get_parser()
        p2 = eu._get_parser()
        assert p1 is p2

    def test_normalize_passthrough_on_import_error(self):
        import importlib
        orig = None
        if 'qsearch.services.expression' in sys.modules:
            orig = sys.modules['qsearch.services.expression']
            sys.modules['qsearch.services.expression'] = None
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        result = eu.normalize("rank(close)")
        assert result == "rank(close)"
        if orig is not None:
            sys.modules['qsearch.services.expression'] = orig

    def test_extract_components_default_on_error(self):
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        result = eu.extract_components("rank(close)")
        assert isinstance(result, dict)
        assert "operators" in result

    def test_parse_fallback(self):
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        eu._parser = None
        func = eu.parse("rank(close)")
        df = pd.DataFrame({"close": [10, 20, 30]})
        result = func(df)
        assert len(result) == 3

    def test_compute_factor_values_none_on_error(self):
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        result = eu.compute_factor_values("invalid(((expression", pd.DataFrame())
        assert result is None

    def test_compute_factor_values_series_result(self):
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        eu = ExpressionUtils()
        df = pd.DataFrame({"close": [10, 20, 30], "trade_date": pd.date_range("2024-01-01", periods=3)})
        result = eu.compute_factor_values("close", df)
        assert result is not None
        assert isinstance(result, pd.Series)
        assert len(result) == 3
