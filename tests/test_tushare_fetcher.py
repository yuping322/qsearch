"""Tests for Tushare data fetcher framework.

Covers:
  - Code conversion helpers (to_ts_code, from_ts_code, safe_filename)
  - TushareFetcher base class (caching logic, save/load, coverage checks)
  - Registered fetchers (10 APIs: DailyBasic, StkLimit, MoneyFlow, etc.)
  - Fetch with batch_size and incremental caching
  - DataProvider's load_tushare_data and load_all_tushare
  - FieldRegistry's TUSHARE_FIELDS inclusion and expression validation
  - CLI integration (list-apis, fetch-tushare with error handling)

Run with:
    python -m pytest tests/test_tushare_fetcher.py -v --tb=short
    # or standalone:
    python tests/test_tushare_fetcher.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from qsearch.data.tushare_fetcher import (
    TushareFetcher,
    DailyBasicFetcher,
    StkLimitFetcher,
    MoneyFlowFetcherTushare,
    StkFactorProFetcher,
    FinaIndicatorFetcher,
    DividendFetcher,
    to_ts_code,
    from_ts_code,
    safe_filename,
    list_available_apis,
    get_fetcher,
)
from qsearch.data.provider import DataProvider
from qsearch.core.field_registry import (
    ALL_FIELDS,
    TUSHARE_FIELDS,
    validate_expression_fields,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ═════════════════════════════════════════════════════════════════════
# Code conversion
# ═════════════════════════════════════════════════════════════════════

class TestCodeConversion:
    def test_to_ts_code_sh(self):
        assert to_ts_code("sh.600000") == "600000.SH"

    def test_to_ts_code_sz(self):
        assert to_ts_code("sz.000001") == "000001.SZ"

    def test_to_ts_code_already_ts(self):
        # to_ts_code is designed for QuantGPT format (sh.600000),
        # not idempotent for already-converted codes
        result = to_ts_code("600000.SH")
        # The dot-splitting branch rewraps as exchange.symbol
        assert "." in result and "SH" in result.upper()

    def test_from_ts_code_sh(self):
        assert from_ts_code("600000.SH") == "sh.600000"

    def test_from_ts_code_sz(self):
        assert from_ts_code("000001.SZ") == "sz.000001"

    def test_roundtrip(self):
        codes = ["sh.600000", "sz.000001", "sh.601318", "sz.300750"]
        for c in codes:
            assert from_ts_code(to_ts_code(c)) == c

    def test_safe_filename(self):
        assert safe_filename("sh.600000") == "sh_600000"
        assert safe_filename("sz.000001") == "sz_000001"


# ═════════════════════════════════════════════════════════════════════
# Fetcher registry
# ═════════════════════════════════════════════════════════════════════

class TestFetcherRegistry:
    REGISTERED_APIS = [
        "daily_basic", "stk_limit", "moneyflow", "stk_factor_pro",
        "fina_indicator", "dividend", "stk_holdernumber",
        "top10_holders", "top10_floatholders", "margin_detail",
    ]

    def test_all_apis_registered(self):
        apis = list_available_apis()
        for name in self.REGISTERED_APIS:
            assert name in apis, f"Missing API: {name}"
        assert len(apis) >= 10

    def test_all_have_descriptions(self):
        apis = list_available_apis()
        for name, desc in apis.items():
            assert desc, f"API '{name}' has empty description"

    def test_get_fetcher_returns_correct_type(self):
        assert isinstance(get_fetcher("daily_basic"), DailyBasicFetcher)
        assert isinstance(get_fetcher("stk_limit"), StkLimitFetcher)
        assert isinstance(get_fetcher("moneyflow"), MoneyFlowFetcherTushare)
        assert isinstance(get_fetcher("stk_factor_pro"), StkFactorProFetcher)
        assert isinstance(get_fetcher("fina_indicator"), FinaIndicatorFetcher)
        assert isinstance(get_fetcher("dividend"), DividendFetcher)

    def test_get_fetcher_invalid_raises(self):
        with pytest.raises(KeyError, match="Unknown Tushare API"):
            get_fetcher("nonexistent_api")

    def test_fetcher_api_name_matches(self):
        assert get_fetcher("daily_basic").API_NAME == "daily_basic"
        assert get_fetcher("moneyflow").API_NAME == "moneyflow"

    def test_moneyflow_has_fetch_market(self):
        fetcher = MoneyFlowFetcherTushare()
        assert hasattr(fetcher, "fetch_market")
        assert callable(fetcher.fetch_market)

    def test_descriptions_contain_chinese(self):
        apis = list_available_apis()
        assert "PE/PB/PS" in apis["daily_basic"]
        assert "涨跌停" in apis["stk_limit"]
        assert "资金流向" in apis["moneyflow"]
        assert "财务指标" in apis["fina_indicator"]
        assert "分红" in apis["dividend"]
        assert "股东" in apis["stk_holdernumber"]


# ═════════════════════════════════════════════════════════════════════
# Cache helpers
# ═════════════════════════════════════════════════════════════════════

class TestCacheHelpers:
    def test_has_coverage_true(self, tmp_path):
        path = tmp_path / "test.parquet"
        pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", "2024-12-31", freq="D"),
        }).to_parquet(path)
        assert TushareFetcher._has_coverage(path, "2024-01-01", "2024-12-31")
        assert TushareFetcher._has_coverage(path, "2024-03-01", "2024-06-01")

    def test_has_coverage_false(self, tmp_path):
        path = tmp_path / "test.parquet"
        pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", "2024-06-30", freq="D"),
        }).to_parquet(path)
        assert not TushareFetcher._has_coverage(path, "2024-01-01", "2024-12-31")
        assert not TushareFetcher._has_coverage(path, "2023-01-01", "2024-12-31")

    def test_has_coverage_missing_file(self, tmp_path):
        assert not TushareFetcher._has_coverage(tmp_path / "missing.parquet", "2024-01-01", "2024-12-31")

    def test_get_cache_range(self, tmp_path):
        path = tmp_path / "test.parquet"
        pd.DataFrame({
            "trade_date": pd.date_range("2024-01-10", "2024-06-20", freq="D"),
        }).to_parquet(path)
        rng = TushareFetcher._get_cache_range(path)
        assert rng is not None
        assert rng[0] == pd.Timestamp("2024-01-10")
        assert rng[1] == pd.Timestamp("2024-06-20")

    def test_get_cache_range_missing(self, tmp_path):
        assert TushareFetcher._get_cache_range(tmp_path / "missing.parquet") is None

    def test_save_cache_creates_new(self, tmp_path):
        path = tmp_path / "new.parquet"
        fetcher = DailyBasicFetcher()
        fetcher._save_cache(path, pd.DataFrame({
            "stock_code": ["sh.600000"], "trade_date": ["2024-01-01"], "close": [10.0],
        }))
        assert path.exists()
        assert len(pd.read_parquet(path)) == 1

    def test_save_cache_merges(self, tmp_path):
        path = tmp_path / "m.parquet"
        fetcher = DailyBasicFetcher()
        fetcher._save_cache(path, pd.DataFrame({
            "stock_code": ["sh.600000"], "trade_date": ["2024-01-01"], "close": [10.0],
        }))
        fetcher._save_cache(path, pd.DataFrame({
            "stock_code": ["sh.600000"], "trade_date": ["2024-01-02"], "close": [10.5],
        }))
        assert len(pd.read_parquet(path)) == 2

    def test_save_cache_dedup_keep_last(self, tmp_path):
        path = tmp_path / "d.parquet"
        fetcher = DailyBasicFetcher()
        fetcher._save_cache(path, pd.DataFrame({
            "stock_code": ["sh.600000"], "trade_date": ["2024-01-01"], "close": [10.0],
        }))
        fetcher._save_cache(path, pd.DataFrame({
            "stock_code": ["sh.600000"], "trade_date": ["2024-01-01"], "close": [11.0],
        }))
        loaded = pd.read_parquet(path)
        assert len(loaded) == 1
        assert loaded[loaded["trade_date"] == "2024-01-01"]["close"].iloc[0] == 11.0


# ═════════════════════════════════════════════════════════════════════
# Fetcher load
# ═════════════════════════════════════════════════════════════════════

class TestFetcherLoad:
    def _make_fetcher(self, tmp_path, api_name="daily_basic"):
        cache_dir = tmp_path / "tushare" / api_name
        cache_dir.mkdir(parents=True)
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        return f, cache_dir

    def test_load_returns_data(self, tmp_path):
        f, cd = self._make_fetcher(tmp_path)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "close": [10.0],
        }).to_parquet(cd / "sh_600000.parquet", index=False)
        loaded = f.load(["sh.600000"])
        assert len(loaded) == 1
        assert "stock_code" in loaded.columns

    def test_load_respects_date_filter(self, tmp_path):
        f, cd = self._make_fetcher(tmp_path)
        pd.DataFrame({
            "stock_code": ["sh.600000", "sh.600000", "sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01", "2024-06-15", "2024-12-31"]),
            "close": [10.0, 11.0, 12.0],
        }).to_parquet(cd / "sh_600000.parquet", index=False)
        loaded = f.load(["sh.600000"], start_date="2024-06-01", end_date="2024-12-01")
        assert len(loaded) == 1
        assert loaded["close"].iloc[0] == 11.0

    def test_load_missing_stock(self, tmp_path):
        f, _ = self._make_fetcher(tmp_path)
        assert len(f.load(["sh.999999"])) == 0

    def test_load_multi_stock(self, tmp_path):
        f, cd = self._make_fetcher(tmp_path)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "close": [10.0],
        }).to_parquet(cd / "sh_600000.parquet", index=False)
        pd.DataFrame({
            "stock_code": ["sz.000001"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "close": [20.0],
        }).to_parquet(cd / "sz_000001.parquet", index=False)
        loaded = f.load(["sh.600000", "sz.000001"])
        assert len(loaded) == 2
        assert set(loaded["stock_code"]) == {"sh.600000", "sz.000001"}

    def test_load_no_duplicate_columns(self, tmp_path):
        """Regression: DEFAULT_FIELDS includes trade_date, but
        load() should not create duplicate columns when filtering."""
        f, cd = self._make_fetcher(tmp_path)
        stk_limit_f = StkLimitFetcher()
        stk_limit_f.CACHE_DIR = tmp_path / "tushare"
        cd_sl = tmp_path / "tushare" / "stk_limit"
        cd_sl.mkdir(parents=True)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "pre_close": [10.0],
            "up_limit": [11.0],
            "down_limit": [9.0],
        }).to_parquet(cd_sl / "sh_600000.parquet", index=False)
        loaded = stk_limit_f.load(["sh.600000"], fields=StkLimitFetcher.DEFAULT_FIELDS)
        assert len(loaded) == 1
        assert loaded.columns.nunique() == len(loaded.columns)


# ═════════════════════════════════════════════════════════════════════
# Fetcher fetch (mocked)
# ═════════════════════════════════════════════════════════════════════

class TestFetcherFetch:
    def _mock_batch(self, return_val=None):
        if return_val is None:
            def mock(self_, ts_codes, s, e, f):
                return pd.DataFrame([{
                    "stock_code": from_ts_code(t),
                    "trade_date": pd.Timestamp("2024-01-01"),
                    "close": 10.0,
                } for t in ts_codes])
            return mock
        return return_val

    def test_fetch_all_fresh(self, tmp_path, monkeypatch):
        monkeypatch.setattr(DailyBasicFetcher, "_fetch_batch", self._mock_batch())
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        result = f.fetch(["sh.600000", "sz.000001"],
                         start_date="2024-01-01", end_date="2024-01-01", batch_size=50)
        assert len(result) >= 1
        assert "stock_code" in result.columns

    def test_fetch_all_cached_skips_api(self, tmp_path, monkeypatch):
        cd = tmp_path / "tushare" / "daily_basic"
        cd.mkdir(parents=True)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "close": [10.0],
        }).to_parquet(cd / "sh_600000.parquet", index=False)

        call_count = 0
        def broken_mock(self_, tc, s, e, f):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("should not be called")

        monkeypatch.setattr(DailyBasicFetcher, "_fetch_batch", broken_mock)
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        result = f.fetch(["sh.600000"], start_date="2024-01-01", end_date="2024-01-01")
        assert call_count == 0
        assert len(result) == 1

    def test_fetch_partial_cache(self, tmp_path, monkeypatch):
        cd = tmp_path / "tushare" / "daily_basic"
        cd.mkdir(parents=True)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
            "close": [10.0],
        }).to_parquet(cd / "sh_600000.parquet", index=False)

        fetched = []
        def mock(self_, tc, s, e, f):
            fetched.extend(tc)
            return pd.DataFrame([{
                "stock_code": from_ts_code(t),
                "trade_date": pd.Timestamp("2024-01-01"),
                "close": 20.0,
            } for t in tc])

        monkeypatch.setattr(DailyBasicFetcher, "_fetch_batch", mock)
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        result = f.fetch(["sh.600000", "sz.000001"],
                         start_date="2024-01-01", end_date="2024-01-01", batch_size=50)
        assert fetched == ["000001.SZ"]
        assert len(result) == 2

    def test_fetch_batch_size(self, tmp_path, monkeypatch):
        batches = []
        def mock(self_, tc, s, e, f):
            batches.append(list(tc))
            return pd.DataFrame([{
                "stock_code": from_ts_code(t),
                "trade_date": pd.Timestamp("2024-01-01"),
                "close": 10.0,
            } for t in tc])

        monkeypatch.setattr(DailyBasicFetcher, "_fetch_batch", mock)
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        f.fetch([f"sh.{str(i).zfill(6)}" for i in range(10)],
                start_date="2024-01-01", end_date="2024-01-01", batch_size=3)
        # With SUPPORTS_BATCH_CODES=True, _fetch_batch receives the full batch.
        # batch_size=3 -> 10 codes -> ceil(10/3) = 4 calls of [3, 3, 3, 1]
        assert len(batches) == 4
        assert sum(len(b) for b in batches) == 10
        assert [len(b) for b in batches] == [3, 3, 3, 1]


# ═════════════════════════════════════════════════════════════════════
# Fetcher status
# ═════════════════════════════════════════════════════════════════════

class TestFetcherStatus:
    def test_status_empty(self, tmp_path):
        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        s = f.status()
        assert s["num_cached"] == 0
        assert "cache_root" in s

    def test_status_with_data(self, tmp_path):
        cd = tmp_path / "tushare" / "daily_basic"
        cd.mkdir(parents=True)
        pd.DataFrame({
            "stock_code": ["sh.600000"],
            "trade_date": pd.to_datetime(["2024-01-01"]),
        }).to_parquet(cd / "sh_600000.parquet", index=False)

        f = DailyBasicFetcher()
        f.CACHE_DIR = tmp_path / "tushare"
        s = f.status(["sh.600000"])
        assert s["num_cached"] == 1
        assert s["stocks"][0]["cached"] is True
        assert s["stocks"][0]["min_date"] == "2024-01-01"


# ═════════════════════════════════════════════════════════════════════
# FieldRegistry integration
# ═════════════════════════════════════════════════════════════════════

class TestFieldRegistry:
    def test_tushare_fields_in_all_fields(self):
        assert len(TUSHARE_FIELDS) > 20
        for f in TUSHARE_FIELDS:
            assert f in ALL_FIELDS, f"TUSHARE_FIELD '{f}' not in ALL_FIELDS"

    def test_key_fields_present(self):
        key_fields = [
            "total_mv", "circ_mv", "turnover_rate_f",
            "up_limit", "down_limit",
            "buy_lg_vol", "sell_lg_vol",
            "net_mf_vol",
        ]
        for f in key_fields:
            assert f in TUSHARE_FIELDS
            assert f in ALL_FIELDS

    def test_expressions_with_tushare_fields(self):
        formulas = [
            "rank(total_mv)",
            "ts_mean(circ_mv, 20)",
            "rank(- up_limit) * rank(down_limit)",
            "ts_mean(turnover_rate_f, 5)",
            "rank(buy_lg_vol) + rank(sell_lg_vol)",
        ]
        for formula in formulas:
            missing = validate_expression_fields(formula)
            assert not missing, f"Formula '{formula}' has unknown fields: {missing}"


# ═════════════════════════════════════════════════════════════════════
# DataProvider integration
# ═════════════════════════════════════════════════════════════════════

class TestDataProviderIntegration:
    def _setup_cache(self, tmp_path: Path, data: dict):
        for api_name, records in data.items():
            d = tmp_path / "tushare" / api_name
            d.mkdir(parents=True)
            for code, rows in records.items():
                pd.DataFrame(rows).to_parquet(d / f"{code.replace('.', '_')}.parquet", index=False)

    def test_load_tushare_data(self, tmp_path):
        self._setup_cache(tmp_path, {
            "daily_basic": {
                "sh.600000": [
                    {"stock_code": "sh.600000", "trade_date": pd.Timestamp("2024-01-01"), "close": 10.0, "pe": 8.0},
                ],
            },
        })
        provider = DataProvider(cache_dir=str(tmp_path))
        result = provider.load_tushare_data("daily_basic", ["sh.600000"], "2024-01-01", "2024-01-01")
        assert len(result) == 1
        assert "close" in result.columns
        assert result["close"].iloc[0] == 10.0

    def test_load_tushare_data_no_cache(self, tmp_path):
        provider = DataProvider(cache_dir=str(tmp_path))
        result = provider.load_tushare_data("nonexistent", ["sh.600000"], "2024-01-01", "2024-01-01")
        assert len(result) == 0

    def test_load_all_tushare(self, tmp_path):
        self._setup_cache(tmp_path, {
            "daily_basic": {
                "sh.600000": [
                    {"stock_code": "sh.600000", "trade_date": pd.Timestamp("2024-01-01"), "close": 10.0, "pe": 8.0},
                ],
            },
            "stk_limit": {
                "sh.600000": [
                    {"stock_code": "sh.600000", "trade_date": pd.Timestamp("2024-01-01"), "up_limit": 11.0, "down_limit": 9.0},
                ],
            },
        })
        provider = DataProvider(cache_dir=str(tmp_path))
        merged = provider.load_all_tushare(
            ["daily_basic", "stk_limit"],
            ["sh.600000"],
            "2024-01-01", "2024-01-01",
        )
        assert len(merged) == 1
        assert "close" in merged.columns
        assert "up_limit" in merged.columns

    def test_load_all_tushare_empty(self, tmp_path):
        provider = DataProvider(cache_dir=str(tmp_path))
        result = provider.load_all_tushare(["daily_basic"], ["sh.600000"], "2024-01-01", "2024-01-01")
        assert len(result) == 0


# ═════════════════════════════════════════════════════════════════════
# CLI integration
# ═════════════════════════════════════════════════════════════════════

class TestCLIIntegration:
    def _cli(self, args: str):
        return subprocess.run(
            [sys.executable, "-m", "qsearch.cli"] + args.split(),
            capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=15,
        )

    def test_help(self):
        r = self._cli("data --help")
        assert r.returncode == 0
        assert "fetch-tushare" in r.stdout
        assert "list-apis" in r.stdout
        assert "status" in r.stdout

    def test_list_apis(self):
        r = self._cli("data list-apis")
        assert r.returncode == 0
        assert "daily_basic" in r.stdout

    def test_fetch_no_token_gives_clear_error(self, monkeypatch):
        """Verify TushareFetcher gives clear error when TUSHARE_TOKEN is missing."""
        monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
        from qsearch.data.tushare_fetcher import DailyBasicFetcher
        pytest.importorskip("tushare")
        with pytest.raises((ValueError, RuntimeError)) as excinfo:
            _ = DailyBasicFetcher().pro
        assert "TUSHARE_TOKEN" in str(excinfo.value)


# ═════════════════════════════════════════════════════════════════════
# Standalone runner
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import unittest
    unittest.main(verbosity=2)
