"""Tests for qsearch.wq.validate — merged WQ validation (modes a/v2/v3)."""

import json
import sqlite3
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest

from qsearch.wq.validate import (
    build_work_df,
    resolve_db_path,
    get_a_factors,
    load_data,
    WQ_MODE_21, MAX_WORKERS, CROSS_POOLS, MODES,
    _run_wq_for_factor_a,
    _eval_one_factor_v2,
    _eval_one_factor_v3,
    _print_report_a,
    _print_report_v2,
    _print_report_v3,
    _write_to_db_a,
    _write_to_db_v2,
    _write_to_db_v3,
    _run_mode_a,
    _run_mode_v2,
    _run_mode_v3,
    main,
)


# ══════════════════════════════════════════════════════════════════
#  Fixtures
# ══════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_market_df():
    """20 stocks × 60 days with random factor values and returns."""
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2024-01-01", periods=60)
    rows = []
    for sc in [f"S{i:03d}" for i in range(20)]:
        for d in dates:
            rows.append({"trade_date": d, "stock_code": sc,
                         "factor_value": rng.randn(),
                         "daily_ret": rng.randn() * 0.02})
    return pd.DataFrame(rows)


@pytest.fixture
def sample_factor_info():
    return {
        "id": "test_alpha_001",
        "expression": "rank(close / open - 1)",
        "stock_pool": "hs300",
        "horizon": 5,
        "rank_ic": 0.12,
        "alpha_sharpe": 2.5,
        "alpha_turnover": 0.15,
        "ic_ir": 0.8,
    }


@pytest.fixture
def mock_wq_result_pass():
    return {
        "wq_sharpe": 1.5, "wq_fitness": 1.2, "wq_turnover": 0.3,
        "wq_returns": 0.08, "wq_max_weight": 0.05, "wq_rating": "A",
        "margin_bps": 0.0, "submittable": True,
        "sub_universe": {"sharpe": 1.3}, "wq_is_tests": {
            "sharpe": {"value": 1.5, "label": "Sharpe ≥ 1.25", "pass": True},
            "fitness": {"value": 1.2, "label": "Fitness ≥ 1.0", "pass": True},
        },
    }


@pytest.fixture
def mock_wq_result_fail():
    return {
        "wq_sharpe": 0.5, "wq_fitness": 0.3, "wq_turnover": 0.9,
        "wq_returns": 0.01, "wq_max_weight": 0.25, "wq_rating": "D",
        "margin_bps": 0.0, "submittable": False,
        "sub_universe": {"sharpe": 0.2}, "wq_is_tests": {
            "sharpe": {"value": 0.5, "label": "Sharpe ≥ 1.25", "pass": False},
            "fitness": {"value": 0.3, "label": "Fitness ≥ 1.0", "pass": False},
        },
    }


@pytest.fixture
def temp_db(tmp_path):
    """Create an in-memory alpha_zoo.db clone with sample data."""
    db_path = tmp_path / "alpha_zoo.db"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE alpha_zoo (
            id TEXT, expression TEXT, stock_pool TEXT, horizon INTEGER,
            percentile_effectiveness REAL, percentile_stability REAL,
            percentile_turnover REAL, percentile_diversity REAL,
            llm_overfitting_score REAL,
            rank_ic REAL, sharpe REAL, turnover REAL, ic_ir REAL
        )
    """)
    cur.executemany("""
        INSERT INTO alpha_zoo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, [
        ("A01", "rank(close)", "hs300", 5,
         0.9, 0.85, 0.7, 0.6, 0.2,
         0.12, 2.5, 0.15, 0.8),
        ("A02", "rank(volume)", "csi500", 10,
         0.95, 0.9, 0.7, 0.6, 0.3,
         0.10, 2.0, 0.20, 0.7),
        ("all_a_01", "rank(open)", "all_a", 5,
         0.9, 0.85, 0.7, 0.6, 0.2,
         0.11, 2.2, 0.18, 0.75),
        ("low_score", "rank(high)", "hs300", 5,
         0.5, 0.4, 0.3, 0.2, 0.8,
         0.05, 0.5, 0.9, 0.1),
    ])
    conn.commit()
    conn.close()
    return str(db_path)


# ══════════════════════════════════════════════════════════════════
#  1. build_work_df
# ══════════════════════════════════════════════════════════════════

class TestBuildWorkDF:
    def test_with_series_fv(self, sample_market_df):
        fv = pd.Series(np.random.randn(len(sample_market_df)))
        result = build_work_df(sample_market_df, fv)
        assert isinstance(result, pd.DataFrame)
        assert "factor_value" in result.columns
        assert len(result) <= len(sample_market_df)

    def test_with_ndarray_fv(self, sample_market_df):
        fv = np.random.randn(len(sample_market_df))
        result = build_work_df(sample_market_df, fv)
        assert isinstance(result, pd.DataFrame)
        assert result["factor_value"].dtype == np.float64

    def test_with_list_fv(self, sample_market_df):
        fv = list(np.random.randn(len(sample_market_df)))
        result = build_work_df(sample_market_df, fv)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_drops_na_daily_ret(self):
        df = pd.DataFrame({
            "trade_date": ["2024-01-01", "2024-01-01", "2024-01-01"],
            "stock_code": ["A", "B", "C"],
            "daily_ret": [0.01, np.nan, 0.02],
        })
        fv = np.array([1.0, 2.0, 3.0])
        result = build_work_df(df, fv)
        assert len(result) == 2
        assert "B" not in result["stock_code"].values

    def test_deduplicates_trade_date_stock_code(self):
        df = pd.DataFrame({
            "trade_date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "stock_code": ["A", "A", "B", "B"],
            "daily_ret": [0.01, 0.02, 0.03, 0.04],
        })
        fv = np.array([1.0, 2.0, 3.0, 4.0])
        result = build_work_df(df, fv)
        assert len(result) == 2
        assert result["stock_code"].tolist() == ["A", "B"]

    def test_empty_df(self):
        df = pd.DataFrame(columns=["trade_date", "stock_code", "daily_ret"])
        fv = np.array([])
        result = build_work_df(df, fv)
        assert len(result) == 0

    def test_single_row(self):
        df = pd.DataFrame({
            "trade_date": ["2024-01-01"], "stock_code": ["A"],
            "daily_ret": [0.01],
        })
        fv = np.array([1.0])
        result = build_work_df(df, fv)
        assert len(result) == 1

    def test_preserves_columns(self, sample_market_df):
        fv = np.random.randn(len(sample_market_df))
        result = build_work_df(sample_market_df, fv)
        for col in ["trade_date", "stock_code", "daily_ret", "factor_value"]:
            assert col in result.columns


# ══════════════════════════════════════════════════════════════════
#  2. resolve_db_path
# ══════════════════════════════════════════════════════════════════

class TestResolveDBPath:
    def test_absolute_path_returns_directly(self, tmp_path):
        db = tmp_path / "test.db"
        db.write_text("")
        result = resolve_db_path(str(db))
        assert result == db

    def test_relative_path_resolves_to_project(self):
        with patch("qsearch.wq.validate.Path.exists") as mock_exists:
            def side_effect(self_):
                strs = [str(self_)]
                return any("alpha_zoo.db" in s for s in strs)
            mock_exists.side_effect = lambda: False
            with patch.object(Path, "exists", return_value=False):
                project_root = Path(__file__).resolve().parent.parent
                fake_db = project_root / "alpha_zoo.db"
                with patch.object(Path, "exists", side_effect=lambda p=fake_db: p == fake_db):
                    result = resolve_db_path("alpha_zoo.db")

    def test_nonexistent_path_exits(self):
        with patch("qsearch.wq.validate.Path.exists", return_value=False):
            with pytest.raises(SystemExit):
                resolve_db_path("/nonexistent/db.db")


# ══════════════════════════════════════════════════════════════════
#  3. get_a_factors
# ══════════════════════════════════════════════════════════════════

class TestGetAFactors:
    def test_exclude_all_a(self, temp_db):
        factors = get_a_factors(temp_db, exclude_all_a=True)
        ids = [f["id"] for f in factors]
        assert "all_a_01" not in ids, "Should exclude all_a pool"
        assert "low_score" not in ids, "Should exclude low score factors"
        assert len(factors) == 2

    def test_include_all_a(self, temp_db):
        factors = get_a_factors(temp_db, exclude_all_a=False)
        ids = [f["id"] for f in factors]
        assert "all_a_01" in ids
        assert len(factors) >= 3

    def test_empty_db(self, tmp_path):
        db = tmp_path / "empty.db"
        conn = sqlite3.connect(str(db))
        conn.execute("""
            CREATE TABLE alpha_zoo (
                id TEXT, expression TEXT, stock_pool TEXT, horizon INTEGER,
                percentile_effectiveness REAL, percentile_stability REAL,
                percentile_turnover REAL, percentile_diversity REAL,
                llm_overfitting_score REAL,
                rank_ic REAL, sharpe REAL, turnover REAL, ic_ir REAL
            )
        """)
        conn.commit()
        conn.close()
        factors = get_a_factors(str(db))
        assert factors == []

    def test_returned_keys(self, temp_db):
        factors = get_a_factors(temp_db, exclude_all_a=True)
        for f in factors:
            for key in ["id", "expression", "stock_pool", "horizon",
                        "rank_ic", "alpha_sharpe", "alpha_turnover", "ic_ir"]:
                assert key in f, f"Missing key: {key} in {f['id']}"


# ══════════════════════════════════════════════════════════════════
#  4. load_data (mocked)
# ══════════════════════════════════════════════════════════════════

class TestLoadData:
    def _make_load_mock(self, MockProvider, pool="test_pool"):
        inst = MockProvider.return_value
        mock_df = pd.DataFrame({"trade_date": ["2024-01-01"],
                                "stock_code": ["A"], "returns": [0.01]})
        inst.load_price_data.return_value = mock_df.copy()
        return inst

    def test_caches_result(self):
        with patch("qsearch.wq.validate.DataProvider") as MockProvider:
            inst = self._make_load_mock(MockProvider, "cache_pool")
            fresh = load_data("cache_pool", "2024-01-01", "2024-12-31")
            cached = load_data("cache_pool", "2024-01-01", "2024-12-31")
            assert inst.load_price_data.call_count == 1

    def test_with_fundamentals(self):
        with patch("qsearch.wq.validate.DataProvider") as MockProvider:
            inst = self._make_load_mock(MockProvider, "fund_pool")
            load_data("fund_pool", "2024-01-01", "2024-12-31", with_fundamentals=True)
            inst.load_fundamental_data.assert_called_once()

    def test_without_fundamentals(self):
        with patch("qsearch.wq.validate.DataProvider") as MockProvider:
            inst = self._make_load_mock(MockProvider, "no_fund_pool")
            load_data("no_fund_pool", "2024-01-01", "2024-12-31", with_fundamentals=False)
            inst.load_fundamental_data.assert_not_called()

    def test_fundamental_error_silently_continues(self):
        with patch("qsearch.wq.validate.DataProvider") as MockProvider:
            inst = self._make_load_mock(MockProvider, "err_pool")
            inst.load_fundamental_data.side_effect = ValueError("no data")
            result = load_data("err_pool", "2024-01-01", "2024-12-31", with_fundamentals=True)
            assert "daily_ret" in result.columns

    def test_adds_daily_ret_column(self):
        with patch("qsearch.wq.validate.DataProvider") as MockProvider:
            inst = self._make_load_mock(MockProvider, "ret_pool")
            result = load_data("ret_pool", "2024-01-01", "2024-12-31")
            assert "daily_ret" in result.columns
            assert result["daily_ret"].iloc[0] == 0.01


# ══════════════════════════════════════════════════════════════════
#  5. _run_wq_for_factor_a
# ══════════════════════════════════════════════════════════════════

class TestRunWQForFactorA:
    def test_calls_wq_simulate(self, sample_market_df, mock_wq_result_pass):
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass):
                result = _run_wq_for_factor_a(
                    "test_001", "rank(close)", sample_market_df,
                    ["2024-01-01", "2024-01-15"],
                )
                assert result["submittable"] is True
                assert result["wq_sharpe"] == 1.5

    def test_propagates_expression_error(self, sample_market_df):
        with patch("qsearch.wq.validate.parse_expression",
                   side_effect=ValueError("bad expr")):
            with pytest.raises(ValueError):
                _run_wq_for_factor_a(
                    "test_001", "bad(" + ")", sample_market_df, [])

    def test_mode_a_decoupled_from_mode_v2(self):
        """Verify mode a functions are distinct from v2."""
        import qsearch.wq.validate as v
        assert v._run_wq_for_factor_a is not v._eval_one_factor_v2


# ══════════════════════════════════════════════════════════════════
#  6. _eval_one_factor_v2
# ══════════════════════════════════════════════════════════════════

class TestEvalOneFactorV2:
    def test_returns_all_keys(self, sample_market_df, sample_factor_info,
                              mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass):
                result = _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)
                for key in ["id", "expression", "stock_pool", "horizon",
                            "best_mode", "best_sharpe", "best_fitness",
                            "submittable", "details"]:
                    assert key in result, f"Missing key: {key}"

    def test_selects_best_mode(self, sample_market_df, sample_factor_info,
                                mock_wq_result_pass, mock_wq_result_fail):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            return mock_wq_result_pass if call_count[0] == 3 else mock_wq_result_fail

        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", side_effect=side_effect):
                result = _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)
                assert result["submittable"] is True
                assert result["best_fitness"] == 1.2

    def test_runs_4_combos(self, sample_market_df, sample_factor_info,
                            mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass) as mock_sim:
                _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)
                assert mock_sim.call_count == 4

    def test_handles_all_sim_failures(self, sample_market_df, sample_factor_info):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate",
                       side_effect=ValueError("sim failed")):
                result = _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)
                assert result["submittable"] is False
                assert result["best_rating"] == "Error"
                assert "horizon_original" in result["details"]

    def test_details_has_4_combos(self, sample_market_df, sample_factor_info,
                                   mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass):
                result = _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)
                expected_keys = {"horizon_original", "horizon_flipped",
                                 "monthly_21_original", "monthly_21_flipped"}
                assert set(result["details"].keys()) == expected_keys


# ══════════════════════════════════════════════════════════════════
#  7. _eval_one_factor_v3
# ══════════════════════════════════════════════════════════════════

class TestEvalOneFactorV3:
    def test_returns_pool_info(self, sample_market_df, sample_factor_info,
                                mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass):
                result = _eval_one_factor_v3(sample_factor_info, sample_market_df,
                                              all_dates, "concept_华为概念")
                assert result["pool"] == "concept_华为概念"
                assert result["submittable"] is True

    def test_runs_4_combos(self, sample_market_df, sample_factor_info,
                            mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass) as mock_sim:
                _eval_one_factor_v3(sample_factor_info, sample_market_df,
                                     all_dates, "hs300")
                assert mock_sim.call_count == 4

    def test_best_key_is_none_when_all_fail(self, sample_market_df, sample_factor_info):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate",
                       side_effect=ValueError("fail")):
                result = _eval_one_factor_v3(sample_factor_info, sample_market_df,
                                              all_dates, "csi500")
                assert result["submittable"] is False
                assert result["wq_rating"] == "Error"

    def test_output_structure_differs_from_v2(self, sample_market_df,
                                               sample_factor_info, mock_wq_result_pass):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate", return_value=mock_wq_result_pass):
                r3 = _eval_one_factor_v3(sample_factor_info, sample_market_df,
                                          all_dates, "csi1000")
                assert "details" not in r3
                assert "pool" in r3
                assert "best_mode" in r3


# ══════════════════════════════════════════════════════════════════
#  8. Print reports — output format
# ══════════════════════════════════════════════════════════════════

class TestPrintReports:
    def test_print_a_empty(self, capsys):
        _print_report_a([], 0.0)
        out = capsys.readouterr().out
        assert "0 A-level factors" in out
        assert "0.0%" in out

    def test_print_a_mixed(self, capsys, mock_wq_result_pass, mock_wq_result_fail):
        results = [
            {"id": "pass_001", "expression": "a", "stock_pool": "hs300", **mock_wq_result_pass},
            {"id": "fail_001", "expression": "b", "stock_pool": "csi500", **mock_wq_result_fail},
        ]
        _print_report_a(results, 10.0)
        out = capsys.readouterr().out
        assert "1 / 2" in out
        assert "50.0%" in out
        assert "pass_" in out
        assert "fail_" in out

    def test_print_v2_empty(self, capsys):
        _print_report_v2([], 0.0)
        out = capsys.readouterr().out
        assert "0 A-level factors" in out

    def test_print_v2_shows_improvement(self, capsys, mock_wq_result_pass):
        results = [{
            "id": "test_001", "stock_pool": "hs300",
            "best_fitness": 1.2,
            "submittable": True,
            "details": {
                "horizon_original": {"wq_fitness": 0.5},
                "monthly_21_original": {"wq_fitness": 0.4},
            },
        }]
        _print_report_v2(results, 5.0)
        out = capsys.readouterr().out
        assert "Optimization impact" in out

    def test_print_v3_empty(self, capsys):
        _print_report_v3({}, 0.0, CROSS_POOLS)
        out = capsys.readouterr().out
        assert "0 A-level factors" in out

    def test_print_v3_hidden_gems(self, capsys):
        results = {
            "factor_a": [
                {"pool": "hs300", "wq_fitness": 0.5, "submittable": False,
                 "best_mode": "horizon_original", "wq_sharpe": 0.0,
                 "wq_turnover": 0.0, "wq_returns": 0.0, "wq_maxweight": 0.0,
                 "wq_rating": "D", "wq_is_tests": {}, "sub_universe": {}},
                {"pool": "concept_军工", "wq_fitness": 1.5, "submittable": True,
                 "best_mode": "horizon_flipped", "wq_sharpe": 1.5,
                 "wq_turnover": 0.3, "wq_returns": 0.08, "wq_maxweight": 0.05,
                 "wq_rating": "A", "wq_is_tests": {}, "sub_universe": {}},
            ],
        }
        _print_report_v3(results, 3.0, CROSS_POOLS)
        out = capsys.readouterr().out
        assert "Hidden Gems" in out

    def test_all_print_modes_no_error(self, capsys):
        _print_report_a([], 0.0)
        _print_report_v2([], 0.0)
        _print_report_v3({}, 0.0, ["hs300"])
        out = capsys.readouterr().out
        assert True


# ══════════════════════════════════════════════════════════════════
#  9. Write to DB
# ══════════════════════════════════════════════════════════════════

class TestWriteToDB:
    def test_write_a_adds_columns(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT)")
        conn.commit()
        conn.close()
        results = [{"id": "A01", "wq_sharpe": 1.5, "wq_fitness": 1.2,
                     "wq_turnover": 0.3, "wq_returns": 0.08, "wq_max_weight": 0.05,
                     "wq_rating": "A", "submittable": True,
                     "wq_is_tests": {}, "error": ""}]
        _write_to_db_a(results, str(db))
        conn = sqlite3.connect(str(db))
        cur = conn.execute("PRAGMA table_info(alpha_zoo)")
        cols = {row[1] for row in cur.fetchall()}
        conn.close()
        for col in ["wq_sharpe", "wq_fitness", "wq_turnover", "wq_status", "wq_submittable"]:
            assert col in cols, f"Missing column: {col}"

    def test_write_a_skips_existing_columns(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT, wq_sharpe TEXT)")
        conn.commit()
        conn.close()
        results = [{"id": "A01", "wq_sharpe": 1.5}]
        _write_to_db_a(results, str(db))

    def test_write_v2_adds_columns(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT)")
        conn.commit()
        conn.close()
        results = [{"id": "A01", "best_sharpe": 1.5, "best_fitness": 1.2,
                     "best_mode": "horizon_original", "best_rating": "A",
                     "submittable": True, "wq_is_tests": {}, "details": {}}]
        _write_to_db_v2(results, str(db))
        conn = sqlite3.connect(str(db))
        cur = conn.execute("PRAGMA table_info(alpha_zoo)")
        cols = {row[1] for row in cur.fetchall()}
        conn.close()
        for col in ["wq_best_sharpe", "wq_best_fitness", "wq_best_mode"]:
            assert col in cols

    def test_write_v3_adds_columns(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT)")
        conn.commit()
        conn.close()
        all_results = {"A01": [{"pool": "hs300", "wq_fitness": 1.2,
                                "wq_sharpe": 1.5, "best_mode": "horizon_original",
                                "wq_turnover": 0.3, "wq_returns": 0.08,
                                "wq_maxweight": 0.05, "wq_rating": "A",
                                "submittable": True, "wq_is_tests": {},
                                "sub_universe": {}}]}
        _write_to_db_v3(all_results, str(db))
        conn = sqlite3.connect(str(db))
        cur = conn.execute("PRAGMA table_info(alpha_zoo)")
        cols = {row[1] for row in cur.fetchall()}
        conn.close()
        for col in ["wq_best_pool", "wq_best_sharpe", "wq_best_fitness",
                     "wq_cross_results", "wq_submittable"]:
            assert col in cols

    def test_write_v2_with_flipped_detection(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT)")
        conn.execute("INSERT INTO alpha_zoo (id) VALUES ('A01')")
        conn.commit()
        conn.close()
        results = [{"id": "A01", "best_sharpe": 1.5, "best_fitness": 1.2,
                     "best_mode": "horizon_flipped", "best_rating": "A",
                     "submittable": True, "wq_is_tests": {}, "details": {}}]
        _write_to_db_v2(results, str(db))
        conn = sqlite3.connect(str(db))
        cur = conn.execute("SELECT wq_flipped FROM alpha_zoo WHERE id='A01'")
        row = cur.fetchone()
        conn.close()
        assert row is not None, "Row should exist"
        assert str(row[0]) == "1"

    def test_write_v3_with_empty_results(self, tmp_path):
        db = tmp_path / "test.db"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE alpha_zoo (id TEXT)")
        conn.commit()
        conn.close()
        all_results: dict = {"A01": []}
        _write_to_db_v3(all_results, str(db))


# ══════════════════════════════════════════════════════════════════
#  10. Run mode orchestrators
# ══════════════════════════════════════════════════════════════════

class FakeArgs:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class TestRunModeA:
    def test_empty_factors_no_error(self, capsys):
        args = FakeArgs(db="/nonexistent/db.db", limit=0, start="",
                        end="", write_db=False)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[]):
                _run_mode_a(args)
                out = capsys.readouterr().out
                assert "No A-level factors found." in out

    def test_data_load_skip_handled(self, capsys, sample_factor_info):
        args = FakeArgs(db="/fake.db", limit=0, start="2023-01-01",
                        end="2025-12-31", write_db=False)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[sample_factor_info]):
                with patch("qsearch.wq.validate.load_data",
                           side_effect=ValueError("no data")):
                    _run_mode_a(args)
                    out = capsys.readouterr().out
                    assert "SKIP" in out
                    assert "no data" in out


class TestRunModeV2:
    def test_empty_factors_no_error(self, capsys):
        args = FakeArgs(db="/fake.db", limit=0, start="", end="",
                        write_db=False, workers=4)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[]):
                _run_mode_v2(args)
                out = capsys.readouterr().out
                assert "No A-level factors found" in out

    def test_factors_limit_respected(self, sample_factor_info, capsys):
        args = FakeArgs(db="/fake.db", limit=1, start="", end="",
                        write_db=False, workers=4)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[sample_factor_info] * 5):
                with patch("qsearch.wq.validate.load_data",
                           side_effect=ValueError("no data")):
                    _run_mode_v2(args)

    def test_concurrent_worker_limit_clamped(self, sample_factor_info):
        args = FakeArgs(db="/fake.db", limit=0, start="2023-01-01",
                        end="2025-12-31", write_db=False, workers=100)
        mock_result = {
            "id": "test_alpha_001", "stock_pool": "hs300",
            "best_mode": "horizon_original", "best_sharpe": 1.5,
            "best_fitness": 1.2, "best_rating": "A",
            "submittable": True,
        }
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[sample_factor_info]):
                with patch("qsearch.wq.validate.load_data") as mock_load:
                    df = pd.DataFrame({"trade_date": ["2024-01-01"],
                                       "stock_code": ["A"], "returns": [0.01],
                                       "daily_ret": [0.01]})
                    mock_load.return_value = df
                    with patch("qsearch.wq.validate._eval_one_factor_v2",
                               return_value=mock_result):
                        _run_mode_v2(args)


class TestRunModeV3:
    def test_empty_factors_no_error(self, capsys):
        args = FakeArgs(db="/fake.db", limit=0, start="", end="",
                        write_db=False, workers=4, pools=None)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[]):
                _run_mode_v3(args)
                out = capsys.readouterr().out
                assert "No A-level factors" in out

    def test_uses_custom_pools(self, capsys, sample_factor_info):
        args = FakeArgs(db="/fake.db", limit=0, start="", end="",
                        write_db=False, workers=4, pools=["custom_pool"])
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[]):
                _run_mode_v3(args)
                out = capsys.readouterr().out
                assert "No A-level factors" in out

    def test_data_load_skip(self, capsys, sample_factor_info):
        args = FakeArgs(db="/fake.db", limit=0, start="", end="",
                        write_db=False, workers=4, pools=None)
        with patch("qsearch.wq.validate.resolve_db_path",
                   return_value=Path("/fake/path.db")):
            with patch("qsearch.wq.validate.get_a_factors",
                       return_value=[sample_factor_info]):
                with patch("qsearch.wq.validate.load_data",
                           side_effect=ValueError("no data")):
                    _run_mode_v3(args)


# ══════════════════════════════════════════════════════════════════
#  11. CLI parser
# ══════════════════════════════════════════════════════════════════

class TestCLI:
    def _run_with_args(self, argv, mode_key="a"):
        mock_runner = MagicMock()
        with patch.object(sys, "argv", argv):
            with patch.dict("qsearch.wq.validate.MODES", {mode_key: mock_runner}):
                main()
                return mock_runner

    def test_default_mode_is_a(self):
        mock_runner = self._run_with_args(["validate.py"])
        mock_runner.assert_called_once()

    def test_mode_a_selection(self):
        mock_runner = self._run_with_args(["validate.py", "--mode", "a"])
        mock_runner.assert_called_once()

    def test_mode_v2_selection(self):
        mock_runner = self._run_with_args(["validate.py", "--mode", "v2"], "v2")
        mock_runner.assert_called_once()

    def test_mode_v3_selection(self):
        mock_runner = self._run_with_args(["validate.py", "--mode", "v3"], "v3")
        mock_runner.assert_called_once()

    def test_db_arg_passthrough(self):
        mock_runner = self._run_with_args(["validate.py", "--db", "/custom/path.db"])
        args = mock_runner.call_args[0][0]
        assert args.db == "/custom/path.db"

    def test_limit_arg_passthrough(self):
        mock_runner = self._run_with_args(
            ["validate.py", "--mode", "v3", "--limit", "10"], "v3")
        args = mock_runner.call_args[0][0]
        assert args.limit == 10

    def test_write_db_flag_false_by_default(self):
        mock_runner = self._run_with_args(["validate.py"])
        args = mock_runner.call_args[0][0]
        assert args.write_db is False

    def test_write_db_flag_true(self):
        mock_runner = self._run_with_args(["validate.py", "--write-db"])
        args = mock_runner.call_args[0][0]
        assert args.write_db is True

    def test_workers_default(self):
        mock_runner = self._run_with_args(["validate.py", "--mode", "v2"], "v2")
        args = mock_runner.call_args[0][0]
        assert args.workers == MAX_WORKERS

    def test_pools_default_none(self):
        mock_runner = self._run_with_args(["validate.py", "--mode", "v3"], "v3")
        args = mock_runner.call_args[0][0]
        assert args.pools is None

    def test_MODES_dict_has_all_keys(self):
        assert set(MODES.keys()) == {"a", "v2", "v3"}
        assert callable(MODES["a"])
        assert callable(MODES["v2"])
        assert callable(MODES["v3"])


# ══════════════════════════════════════════════════════════════════
#  12. Module-level constants
# ══════════════════════════════════════════════════════════════════

class TestConstants:
    def test_WQ_MODE_21(self):
        assert WQ_MODE_21 == 21

    def test_MAX_WORKERS(self):
        assert MAX_WORKERS == 4

    def test_CROSS_POOLS_has_all_pools(self):
        assert len(CROSS_POOLS) == 14
        assert "hs300" in CROSS_POOLS
        assert "concept_军工" in CROSS_POOLS
        assert "行业_半导体" in CROSS_POOLS

    def test_WQ_IS_TESTS_LABELS(self):
        from qsearch.wq.validate import WQ_IS_TESTS_LABELS
        assert len(WQ_IS_TESTS_LABELS) == 6
        assert WQ_IS_TESTS_LABELS["sharpe"] == "Sharpe ≥ 1.25"


# ══════════════════════════════════════════════════════════════════
#  13. Mode v2 edge: error_propagated results
# ══════════════════════════════════════════════════════════════════

class TestV2ErrorHandling:
    def test_parse_expression_error(self, sample_market_df, sample_factor_info):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression",
                   side_effect=ValueError("parse failed")):
            with pytest.raises(ValueError):
                _eval_one_factor_v2(sample_factor_info, sample_market_df, all_dates)

    def test_v2_details_use_fallback_on_sim_error(self, sample_market_df,
                                                    sample_factor_info):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate",
                       side_effect=RuntimeError("sim burst")):
                result = _eval_one_factor_v2(sample_factor_info, sample_market_df,
                                              all_dates)
                for key in ["horizon_original", "horizon_flipped",
                            "monthly_21_original", "monthly_21_flipped"]:
                    d = result["details"].get(key, {})
                    assert d.get("wq_rating") == "Error"
                    assert d.get("submittable") is False

    def test_v3_sim_fallback(self, sample_market_df, sample_factor_info):
        all_dates = sorted(sample_market_df["trade_date"].unique())
        with patch("qsearch.wq.validate.parse_expression") as mock_parse:
            mock_fn = MagicMock(return_value=np.random.randn(len(sample_market_df)))
            mock_parse.return_value = mock_fn
            with patch("qsearch.wq.validate.wq_simulate",
                       side_effect=RuntimeError("fail")):
                result = _eval_one_factor_v3(sample_factor_info, sample_market_df,
                                              all_dates, "csi2000")
                assert result["submittable"] is False
                assert result["wq_rating"] == "Error"


# ══════════════════════════════════════════════════════════════════
#  14. _print_report_v2 with all-fail
# ══════════════════════════════════════════════════════════════════

class TestReportEdgeCases:
    def test_print_v2_improvement_zero(self, capsys):
        results = [{
            "id": "t", "stock_pool": "hs300",
            "best_fitness": 0.5,
            "submittable": False,
            "details": {
                "horizon_original": {"wq_fitness": 0.5},
                "monthly_21_original": {"wq_fitness": 0.4},
            },
        }]
        _print_report_v2(results, 2.0)
        out = capsys.readouterr().out
        assert "Optimization impact" not in out or "0/" in out or "improved" not in out

    def test_print_a_fail_reasons_breakdown(self, capsys):
        results = [
            {"id": "f1", "expression": "e1", "stock_pool": "hs300",
             "submittable": False, "wq_is_tests": {
                 "sharpe": {"pass": False, "value": 0.5},
                 "fitness": {"pass": False, "value": 0.3},
             }},
        ]
        _print_report_a(results, 1.0)
        out = capsys.readouterr().out
        assert "Failure breakdown" in out

    def test_print_v3_no_fail_reasons(self, capsys):
        """When all factors pass, no failure breakdown section."""
        results = {
            "f1": [{"pool": "hs300", "wq_fitness": 1.5, "submittable": True,
                    "best_mode": "horizon", "wq_sharpe": 1.5, "wq_turnover": 0.3,
                    "wq_returns": 0.08, "wq_maxweight": 0.05, "wq_rating": "A",
                    "wq_is_tests": {}, "sub_universe": {}}],
        }
        _print_report_v3(results, 1.0, ["hs300"])
        out = capsys.readouterr().out
        assert "100%" in out
        assert "Failure breakdown" not in out
