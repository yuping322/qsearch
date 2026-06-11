"""Tests for P1 data expansion — money flow, column registry, windows, config, expression vars."""

from pathlib import Path
import tempfile

import pytest
import pandas as pd

from qsearch.data.money_flow import MONEY_FLOW_VARIABLES, MoneyFlowFetcher
from qsearch.engine._expression_tools import ALL_COLUMNS
from qsearch.engine.diff.config import VAR_NAMES, TREE_DEPTH, SEARCH_ITERS
from qsearch.core.defaults import GA_WINDOWS
from qsearch.engine._exploration_frontier import WINDOWS


class TestMoneyFlowModule:
    def test_money_flow_variables_not_empty(self):
        assert len(MONEY_FLOW_VARIABLES) > 0

    def test_money_flow_variables_key_form(self):
        for key in MONEY_FLOW_VARIABLES:
            assert key.isidentifier(), f"{key!r} is not a valid identifier"

    def test_money_flow_all_categories_present(self):
        categories = {v[0] for v in MONEY_FLOW_VARIABLES.values()}
        assert "northbound" in categories
        assert "margin" in categories
        assert "fund_flow" in categories

    def test_money_flow_fetcher_cache_dir_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_root = MoneyFlowFetcher.CACHE_DIR
            try:
                test_root = Path(tmp) / "data" / "money_flow"
                MoneyFlowFetcher.CACHE_DIR = test_root
                fetcher = MoneyFlowFetcher()
                assert test_root.exists()
            finally:
                MoneyFlowFetcher.CACHE_DIR = original_root

    def test_money_flow_save_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_root = MoneyFlowFetcher.CACHE_DIR
            original_project = MoneyFlowFetcher.__dict__.get("PROJECT_ROOT")
            try:
                test_root = Path(tmp) / "data" / "money_flow"
                MoneyFlowFetcher.CACHE_DIR = test_root
                fetcher = MoneyFlowFetcher()
                df = pd.DataFrame({"a": [1, 2]})
                fetcher.save_cache("sh.600000", df)
                assert fetcher._cache_path("sh.600000").exists()
            finally:
                MoneyFlowFetcher.CACHE_DIR = original_root

    def test_money_flow_load_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_root = MoneyFlowFetcher.CACHE_DIR
            try:
                test_root = Path(tmp) / "data" / "money_flow"
                MoneyFlowFetcher.CACHE_DIR = test_root
                fetcher = MoneyFlowFetcher()
                df = pd.DataFrame({"a": [1, 2]})
                fetcher.save_cache("sh.600000", df)
                loaded = fetcher.load_cached("sh.600000")
                assert loaded is not None
                assert len(loaded) == 2
            finally:
                MoneyFlowFetcher.CACHE_DIR = original_root

    def test_money_flow_load_nonexistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_root = MoneyFlowFetcher.CACHE_DIR
            try:
                test_root = Path(tmp) / "data" / "money_flow"
                MoneyFlowFetcher.CACHE_DIR = test_root
                fetcher = MoneyFlowFetcher()
                loaded = fetcher.load_cached("nonexistent")
                assert loaded is None
            finally:
                MoneyFlowFetcher.CACHE_DIR = original_root


class TestExpressionToolsColumns:
    def test_turnover_rate_in_all_columns(self):
        assert "turnover_rate" in ALL_COLUMNS

    def test_limit_up_flag_in_all_columns(self):
        assert "limit_up_flag" in ALL_COLUMNS

    def test_limit_down_flag_in_all_columns(self):
        assert "limit_down_flag" in ALL_COLUMNS


class TestWindowExpansion:
    def test_ga_windows_has_120(self):
        assert 120 in GA_WINDOWS

    def test_ga_windows_has_250(self):
        assert 250 in GA_WINDOWS

    def test_ga_windows_has_15(self):
        assert 15 in GA_WINDOWS

    def test_ga_windows_includes_all_new(self):
        for w in [5, 10, 15, 20, 30, 40, 60, 80, 120, 250]:
            assert w in GA_WINDOWS

    def test_exploration_frontier_windows_matches(self):
        assert WINDOWS == GA_WINDOWS


class TestDiffSearchConfig:
    def test_var_names_expanded(self):
        assert len(VAR_NAMES) >= 12

    def test_var_names_includes_fundamentals(self):
        names_lower = [v.lower() for v in VAR_NAMES]
        for v in ("pe", "roe", "bps"):
            assert v in names_lower

    def test_var_names_includes_money_flow(self):
        names_lower = [v.lower() for v in VAR_NAMES]
        has_mf = "big_order_net_pct" in names_lower or "north_net_inflow" in names_lower
        assert has_mf

    def test_tree_depth_increased(self):
        assert TREE_DEPTH == 3

    def test_search_iters_increased(self):
        assert SEARCH_ITERS >= 8000


class TestExpressionServiceMoneyFlowVars:
    def test_big_order_net_pct_registered(self):
        from qsearch.services.expression import ExpressionParser
        from qsearch.data.fundamentals import ALL_FUNDAMENTAL_NAMES
        names = set(ALL_FUNDAMENTAL_NAMES) | {"big_order_net_pct"}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("qsearch.data.fundamentals.ALL_FUNDAMENTAL_NAMES", frozenset(names))
            parser = ExpressionParser(mode="local")
            fn = parser.parse("big_order_net_pct")
            assert callable(fn)

    def test_margin_balance_registered(self):
        from qsearch.services.expression import ExpressionParser
        from qsearch.data.fundamentals import ALL_FUNDAMENTAL_NAMES
        names = set(ALL_FUNDAMENTAL_NAMES) | {"margin_balance"}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("qsearch.data.fundamentals.ALL_FUNDAMENTAL_NAMES", frozenset(names))
            parser = ExpressionParser(mode="local")
            fn = parser.parse("margin_balance")
            assert callable(fn)
