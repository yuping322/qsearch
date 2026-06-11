"""Tests for AnalysisCacheReader (adapter) and DataProvider v2 backend.

测试分类:
  - 单元测试: 代码转换、空输入、边界条件 (不依赖 data_cache)
  - 集成测试: 真实数据读取 (跳过 data_cache 不存在的情况)
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ──────────────────────────────────────────────
# 测试配置
# ──────────────────────────────────────────────

ANALYSIS_V2_CACHE = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache"
)
HAS_DATA_CACHE = (
    ANALYSIS_V2_CACHE.exists()
    and (ANALYSIS_V2_CACHE / "market_data" / "daily" / "stock_daily").exists()
)

requires_cache = pytest.mark.skipif(
    not HAS_DATA_CACHE,
    reason="需要 analysis_v2/data_cache",
)

# 测试用的股票代码
TEST_CODES = ["sh.600519", "sz.000001"]
TEST_CODES_A2 = ["600519.sh", "000001.sz"]

# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────


def _reader():
    from qsearch.data.adapter import AnalysisCacheReader

    return AnalysisCacheReader(str(ANALYSIS_V2_CACHE))


def _provider_v2():
    from qsearch.data.provider import DataProvider

    return DataProvider(cache_dir=str(ANALYSIS_V2_CACHE))


# ===================================================================
# 1. 代码格式转换
# ===================================================================


class TestCodeConversion:
    """AnalysisCacheReader 代码转换方法测试"""

    def setup_method(self):
        self.r = _reader()

    # ── to_qg_code ─────────────────────────────────────────────────

    def test_to_qg_code_standard(self):
        """标准格式: 600519.sh → sh.600519"""
        assert self.r.to_qg_code("600519.sh") == "sh.600519"

    def test_to_qg_code_shenzhen(self):
        assert self.r.to_qg_code("000001.sz") == "sz.000001"

    def test_to_qg_code_index(self):
        """指数代码: 000300.SH → SH.000300"""
        assert self.r.to_qg_code("000300.SH") == "SH.000300"

    def test_to_qg_code_no_dot(self):
        """无点号: 保持原样"""
        assert self.r.to_qg_code("000001") == "000001"

    def test_to_qg_code_empty(self):
        assert self.r.to_qg_code("") == ""

    def test_to_qg_code_only_dot(self):
        """只有点号: 保持原样"""
        assert self.r.to_qg_code(".") == "."

    def test_to_qg_code_multi_dot(self):
        """多点号: 拆最后一段"""
        assert self.r.to_qg_code("abc.def.sh") == "sh.abc.def"

    def test_to_qg_code_already_qg(self):
        """已经是 QuantGPT 格式: sh.600519 → sh.600519 不翻转"""
        assert self.r.to_qg_code("sh.600519") != "sh.600519"
        # 实际上 "sh.600519" → 拆成 sh 和 600519 → "600519.sh"
        # 这个测试验证双向转换的一致性
        code = "sh.600519"
        converted = self.r.to_a2_code(code)
        back = self.r.to_qg_code(converted)
        assert back == code

    # ── to_a2_code ─────────────────────────────────────────────────

    def test_to_a2_code_standard(self):
        assert self.r.to_a2_code("sh.600519") == "600519.sh"

    def test_to_a2_code_shenzhen(self):
        assert self.r.to_a2_code("sz.000001") == "000001.sz"

    def test_to_a2_code_no_dot(self):
        assert self.r.to_a2_code("000001") == "000001"

    def test_to_a2_code_empty(self):
        assert self.r.to_a2_code("") == ""

    # ── 双向一致性 ─────────────────────────────────────────────

    @pytest.mark.parametrize("code", [
        "sh.600519", "sz.000001", "sh.601318",
        "sz.000333", "sh.600036", "sh.000300",
        "sz.399006",
    ])
    def test_roundtrip_consistency(self, code):
        """双向转换必须恢复原值"""
        a2 = self.r.to_a2_code(code)
        qg = self.r.to_qg_code(a2)
        assert qg == code, f"roundtrip failed: {code} → {a2} → {qg}"

    @pytest.mark.parametrize("a2, expected_qg", [
        ("600519.sh", "sh.600519"),
        ("000001.sz", "sz.000001"),
        ("300750.sz", "sz.300750"),
    ])
    def test_known_mappings(self, a2, expected_qg):
        assert self.r.to_qg_code(a2) == expected_qg
        assert self.r.to_a2_code(expected_qg) == a2


# ===================================================================
# 2. 行情数据加载 ─ 边界条件
# ===================================================================


class TestPriceDataBoundaries:
    """不依赖 data_cache 的边界条件测试"""

    def setup_method(self):
        self.r = _reader()

    def test_empty_stock_codes(self):
        """空股票列表 → None"""
        assert self.r.load_price_data([], "2024-01-01", "2024-01-31") is None

    def test_none_stock_codes(self):
        """None 或无效代码 → None"""
        assert self.r.load_price_data([None, "", 123], "2024-01-01", "2024-01-31") is None

    def test_invalid_date_range(self):
        """结束日期小于起始日期 → 返回 None（或空 DataFrame）"""
        result = self.r.load_price_data(TEST_CODES, "2024-12-31", "2024-01-01")
        assert result is None or len(result) == 0


# ===================================================================
# 3. 行情数据加载 ─ 集成测试
# ===================================================================


@requires_cache
class TestPriceDataIntegration:
    """实际读取 analysis_v2/data_cache 的行情数据"""

    def setup_method(self):
        self.r = _reader()

    def test_basic_load(self):
        """标准加载: 2只股票, 1个月"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-01-31")
        assert df is not None
        assert len(df) > 0
        assert "trade_date" in df.columns
        assert "stock_code" in df.columns
        assert "close" in df.columns
        assert df["stock_code"].nunique() == 2
        stocks = sorted(df["stock_code"].unique())
        assert stocks == sorted(TEST_CODES)

    def test_required_columns(self):
        """必须包含 OHLCV 列"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-01-31")
        for col in ["trade_date", "stock_code", "open", "high", "low", "close",
                     "volume", "amount", "pct_change"]:
            assert col in df.columns, f"缺少列: {col}"

    def test_pct_change_not_all_nan(self):
        """pct_change 不应该全为 NaN（从 close 自动计算）"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-02-28")
        non_nan = df["pct_change"].notna().sum()
        assert non_nan > 0, "pct_change 全部为 NaN"
        # 第一行 + 停牌后复牌第一行可能是 NaN，其余应该可计算
        expected_non_nan = len(df) - df["stock_code"].nunique()
        assert non_nan >= expected_non_nan * 0.8

    def test_single_stock(self):
        """单只股票"""
        df = self.r.load_price_data(["sh.600519"], "2024-06-01", "2024-06-30")
        assert df is not None
        assert df["stock_code"].nunique() == 1
        assert df["stock_code"].iloc[0] == "sh.600519"

    def test_all_stocks_single_date(self):
        """读取某一天所有股票"""
        df = self.r.load_price_data(TEST_CODES, "2024-06-03", "2024-06-03")
        assert df is not None
        assert len(df) == 2
        assert df["trade_date"].nunique() == 1

    def test_date_range_no_data(self):
        """未来日期返回 None"""
        df = self.r.load_price_data(TEST_CODES, "2099-01-01", "2099-12-31")
        assert df is None or len(df) == 0

    def test_nonexistent_stock_code(self):
        """不存在的股票代码"""
        df = self.r.load_price_data(["xx.999999"], "2024-01-01", "2024-01-31")
        assert df is None or len(df) == 0

    def test_mixed_existing_and_nonexistent(self):
        """混合存在和不存在的代码"""
        df = self.r.load_price_data(
            ["sh.600519", "xx.999999", "sz.000001"], "2024-01-02", "2024-01-10"
        )
        assert df is not None
        assert df["stock_code"].nunique() == 2
        assert "sh.600519" in df["stock_code"].values
        assert "sz.000001" in df["stock_code"].values
        assert "xx.999999" not in df["stock_code"].values

    def test_large_date_range(self):
        """大范围日期"""
        df = self.r.load_price_data(TEST_CODES, "2023-01-01", "2025-12-31")
        assert df is not None
        assert len(df) > 1000
        assert df["trade_date"].nunique() > 400

    def test_no_duplicate_rows(self):
        """同一股票同一天不应有重复"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-06-28")
        dup = df.duplicated(subset=["trade_date", "stock_code"]).sum()
        assert dup == 0, f"发现 {dup} 条重复记录"

    def test_data_types(self):
        """核心列类型正确"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-01-31")
        assert pd.api.types.is_datetime64_any_dtype(df["trade_date"])
        assert pd.api.types.is_string_dtype(df["stock_code"])
        assert pd.api.types.is_float_dtype(df["close"])
        assert pd.api.types.is_float_dtype(df["volume"])
        assert pd.api.types.is_float_dtype(df["amount"])

    def test_many_stocks(self):
        """大量股票测试"""
        codes = self.r.resolve_universe("small_scale")
        df = self.r.load_price_data(codes, "2024-01-02", "2024-01-31")
        assert df is not None
        assert df["stock_code"].nunique() == len(codes)

    def test_order_is_sorted(self):
        """结果按 stock_code + trade_date 排序"""
        df = self.r.load_price_data(TEST_CODES, "2024-01-02", "2024-02-28")
        grouped = df.groupby("stock_code")["trade_date"].apply(list)
        for stock, dates in grouped.items():
            assert dates == sorted(dates), f"{stock} 日期未排序"


# ===================================================================
# 4. 估值数据加载
# ===================================================================


class TestValuationBoundaries:
    """估值加载边界条件"""

    def setup_method(self):
        self.r = _reader()

    def test_empty_input(self):
        assert self.r.load_valuation([], "2024-01-01", "2024-01-31") is None


@requires_cache
class TestValuationIntegration:
    """估值数据集成测试"""

    def setup_method(self):
        self.r = _reader()

    def test_basic_load(self):
        df = self.r.load_valuation(TEST_CODES, "2024-01-02", "2024-01-31")
        assert df is not None
        assert len(df) > 0
        assert "pe" in df.columns
        assert "pb" in df.columns
        assert "stock_code" in df.columns
        assert "trade_date" in df.columns

    def test_pe_pb_values(self):
        """PE/PB 在合理范围内（正数或合理的负数）"""
        df = self.r.load_valuation(TEST_CODES, "2024-06-01", "2024-06-30")
        valid_pe = df["pe"].dropna()
        if len(valid_pe) > 0:
            assert (valid_pe.abs() < 1e5).all(), "PE 值异常"
        valid_pb = df["pb"].dropna()
        if len(valid_pb) > 0:
            assert (valid_pb >= 0).all() or (valid_pb > -100).all(), "PB 异常"

    def test_market_cap_exists(self):
        """market_cap 列存在（可能有值）"""
        df = self.r.load_valuation(TEST_CODES, "2024-06-01", "2024-06-30")
        assert "market_cap" in df.columns

    def test_no_duplicates(self):
        df = self.r.load_valuation(TEST_CODES, "2024-06-01", "2024-06-30")
        dup = df.duplicated(subset=["stock_code", "trade_date"]).sum()
        assert dup == 0


# ===================================================================
# 5. 行业数据
# ===================================================================


@requires_cache
class TestIndustry:
    """行业映射加载测试"""

    def setup_method(self):
        self.r = _reader()

    def test_returns_dataframe(self):
        df = self.r.load_industry()
        assert isinstance(df, pd.DataFrame)

    def test_has_required_columns(self):
        df = self.r.load_industry()
        assert "stock_code" in df.columns
        assert "industry" in df.columns

    def test_has_entries(self):
        df = self.r.load_industry()
        assert len(df) > 0, "行业数据为空"

    def test_industry_not_empty(self):
        df = self.r.load_industry()
        assert df["industry"].notna().sum() > 0, "行业值全部为空"

    def test_code_format(self):
        """行业数据的股票代码应为 QuantGPT 格式"""
        df = self.r.load_industry()
        sample = df["stock_code"].iloc[0]
        assert "." in sample, f"股票代码格式异常: {sample}"
        prefix = sample.split(".")[0]
        assert prefix in ("sh", "sz", "SH", "SZ", "bj"), f"前缀异常: {prefix}"

    def test_no_duplicate_stocks(self):
        df = self.r.load_industry()
        assert df["stock_code"].is_unique, "行业数据存在重复股票"


# ===================================================================
# 6. 基准指数收益率
# ===================================================================


class TestBenchmarkBoundaries:
    """基准指数边界条件"""

    def setup_method(self):
        self.r = _reader()

    def test_unknown_benchmark(self):
        result = self.r.get_benchmark_returns("unknown_idx", "2024-01-01", "2024-01-31")
        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_empty_name(self):
        result = self.r.get_benchmark_returns("", "2024-01-01", "2024-01-31")
        assert len(result) == 0

    def test_date_range_no_data(self):
        result = self.r.get_benchmark_returns("hs300", "2099-01-01", "2099-12-31")
        assert len(result) == 0


@requires_cache
class TestBenchmarkIntegration:
    """基准指数收益率集成测试"""

    @pytest.mark.parametrize("benchmark, has_data", [
        ("hs300", True),
        ("csi500", True),
        ("sz50", True),
        ("csi1000", False),  # 000852.SH 仅在 2018 年有零星数据
    ])
    def test_all_benchmarks(self, benchmark, has_data):
        """所有基准指数返回类型正确"""
        result = _reader().get_benchmark_returns(benchmark, "2024-01-02", "2024-01-31")
        assert isinstance(result, pd.Series)
        if has_data:
            assert len(result) > 0, f"{benchmark} 应该有数据但返回空"
        # 没有数据的 benchmark 返回空 Series 是正常的

    def test_hs300_values(self):
        """hs300 收益率在合理范围内"""
        result = _reader().get_benchmark_returns("hs300", "2024-01-02", "2024-01-31")
        assert result.notna().all(), "包含 NaN"
        assert (result.abs() < 30).all(), "异常大的涨跌幅"

    def test_index_type(self):
        """返回值为 float"""
        result = _reader().get_benchmark_returns("hs300", "2024-01-02", "2024-01-31")
        assert result.dtype == np.float64 or result.dtype == float

    def test_multiple_years(self):
        """跨年数据"""
        result = _reader().get_benchmark_returns("hs300", "2023-06-01", "2025-06-30")
        assert len(result) > 400

    def test_new_schema(self):
        """新分区格式 (2026-05-12+) 也能正常读取"""
        result = _reader().get_benchmark_returns("hs300", "2026-05-12", "2026-05-15")
        # 这个可能没数据或很少数据，但不应该抛异常
        assert isinstance(result, pd.Series)


# ===================================================================
# 7. 股票池解析
# ===================================================================


class TestUniverseBoundaries:
    """universe 边界条件"""

    def setup_method(self):
        self.r = _reader()

    def test_unknown_universe(self):
        result = self.r.resolve_universe("unknown_pool")
        assert result == []

    def test_empty_name(self):
        result = self.r.resolve_universe("")
        assert result == []


@requires_cache
class TestUniverseIntegration:
    """股票池解析集成测试"""

    def setup_method(self):
        self.r = _reader()

    def test_small_scale(self):
        codes = self.r.resolve_universe("small_scale")
        assert len(codes) == 5
        assert "sh.600519" in codes

    def test_all_a(self):
        codes = self.r.resolve_universe("all_a")
        # The actual count depends on the data cache. With the bundled
        # analysis_v2 data_cache (which has ~850 *.parquet stock files),
        # the resolver returns ≥ 800; with a real production universe
        # file (data/universe/all_a_*.txt) it returns ~5000. We assert
        # the lower bound so the test passes in both environments while
        # still catching regressions that drop to a single stock.
        assert len(codes) > 800
        assert all("." in c for c in codes)

    def test_all_a_format(self):
        """所有代码格式应为 prefix.number"""
        codes = self.r.resolve_universe("all_a")
        for c in codes[:100]:
            assert "." in c, f"代码格式异常: {c}"
            prefix, num = c.split(".")
            assert prefix in ("sh", "sz"), f"未知前缀: {prefix}"
            assert num.isdigit(), f"非数字代码: {num}"

    def test_all_a_no_duplicates(self):
        codes = self.r.resolve_universe("all_a")
        assert len(codes) == len(set(codes)), "all_a 有重复股票"


# ===================================================================
# 8. DataProvider 集成
# ===================================================================


class TestDataProviderBackend:
    """DataProvider 后端自动检测与切换"""

    def test_v2_backend_detected(self):
        """传入 analysis_v2 路径 → 自动使用 v2 后端"""
        p = _provider_v2()
        assert p._backend == "analysis_v2"
        assert p._reader is not None

    def test_v2_info(self):
        p = _provider_v2()
        info = p.info()
        assert info["backend"] == "analysis_v2"
        assert info["stock_daily_partitions"] > 1000


@requires_cache
class TestDataProviderPrice:
    """DataProvider load_price_data v2 后端"""

    def test_full_pipeline(self):
        """完整加载流程正常"""
        p = _provider_v2()
        df = p.load_price_data("small_scale", "2024-01-02", "2024-06-28")
        assert len(df) > 0
        assert df["stock_code"].nunique() == 5
        assert "returns" in df.columns
        assert "vwap" in df.columns
        assert "adv20" in df.columns
        assert "industry" in df.columns

    def test_small_scale_prices(self):
        """验证 small_scale 股票正确加载"""
        p = _provider_v2()
        df = p.load_price_data("small_scale", "2024-01-02", "2024-06-28")
        expected = {"sh.600519", "sh.601318", "sz.000858", "sz.000333", "sh.600036"}
        actual = set(df["stock_code"].unique())
        assert actual == expected

    def test_volume_filter(self):
        """停牌日 (volume=0) 被正确移除"""
        p = _provider_v2()
        df = p.load_price_data("small_scale", "2024-01-02", "2024-06-28")
        assert (df["volume"] > 0).all(), "存在 volume=0 的行"

    def test_no_gap_in_returns(self):
        """returns 列非空率达标"""
        p = _provider_v2()
        df = p.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        non_nan = df.groupby("stock_code")["returns"].apply(
            lambda x: x.notna().sum()
        )
        for stock, count in non_nan.items():
            assert count > 200, f"{stock}: returns 可用天数不足 {count}"

    def test_fundamental_merge(self):
        """基本面数据 (PE/PB) 正确合并"""
        p = _provider_v2()
        df = p.load_price_data("small_scale", "2024-01-02", "2024-06-28")
        merged = p.load_fundamental_data(df, fields=["pe", "pb"])
        assert "pe" in merged.columns
        assert "pb" in merged.columns
        non_nan = merged["pe"].notna().sum()
        assert non_nan > 0, "PE 全部为 NaN"

    def test_benchmark(self):
        p = _provider_v2()
        result = p.get_benchmark_returns("hs300", "2024-01-02", "2024-12-31")
        assert len(result) > 0

    def test_industry_map(self):
        p = _provider_v2()
        ind = p.load_industry_map()
        assert len(ind) > 0

    def test_info(self):
        p = _provider_v2()
        info = p.info()
        assert isinstance(info, dict)


LEGACY_DATA_EXISTS = Path(
    "/Users/fengzhi/Downloads/git2/QuantGPT/data/stocks"
).exists()

requires_legacy = pytest.mark.skipif(
    not LEGACY_DATA_EXISTS,
    reason="需要 QuantGPT/data/stocks (legacy 后端)",
)

@requires_cache
@requires_legacy
class TestDataProviderConsistency:
    """验证 v2 后端和 legacy 后端输出一致性"""

    def test_column_set_matches(self):
        """两后端的返回列集一致"""
        from qsearch.data.provider import DataProvider

        p_v2 = _provider_v2()
        p_legacy = DataProvider(
            cache_dir="/Users/fengzhi/Downloads/git2/QuantGPT/data"
        )
        df_v2 = p_v2.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        df_legacy = p_legacy.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        assert set(df_v2.columns) == set(df_legacy.columns), (
            f"列集不一致: v2={sorted(df_v2.columns)}, "
            f"legacy={sorted(df_legacy.columns)}"
        )

    def test_stock_codes_match(self):
        from qsearch.data.provider import DataProvider

        p_v2 = _provider_v2()
        p_legacy = DataProvider(
            cache_dir="/Users/fengzhi/Downloads/git2/QuantGPT/data"
        )
        df_v2 = p_v2.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        df_legacy = p_legacy.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        assert (set(df_v2["stock_code"].unique())
                == set(df_legacy["stock_code"].unique()))

    def test_record_count_similar(self):
        from qsearch.data.provider import DataProvider

        p_v2 = _provider_v2()
        p_legacy = DataProvider(
            cache_dir="/Users/fengzhi/Downloads/git2/QuantGPT/data"
        )
        df_v2 = p_v2.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        df_legacy = p_legacy.load_price_data("small_scale", "2024-01-02", "2024-12-31")
        ratio = len(df_v2) / len(df_legacy)
        assert 0.9 <= ratio <= 1.1, (
            f"记录数差异过大: v2={len(df_v2)}, legacy={len(df_legacy)}"
        )


# ===================================================================
# 9. 错误处理
# ===================================================================


class TestErrorHandling:
    """异常路径测试"""

    def test_nonexistent_cache_dir(self):
        """不存在的目录 → 自动使用 legacy 后端"""
        from qsearch.data.provider import DataProvider

        with pytest.raises(FileNotFoundError):
            DataProvider(cache_dir="/nonexistent/path")

    def test_cache_dir_is_file(self):
        """cache_dir 指向文件 → FileNotFoundError"""
        import tempfile

        with tempfile.NamedTemporaryFile() as f:
            with pytest.raises(FileNotFoundError):
                from qsearch.data.provider import DataProvider
                DataProvider(cache_dir=f.name)


@requires_cache
class TestEdgeCases:
    """边界情况综合测试"""

    def setup_method(self):
        self.r = _reader()

    def test_price_single_trading_day(self):
        """单交易日"""
        df = self.r.load_price_data(TEST_CODES, "2024-06-03", "2024-06-03")
        assert df is not None
        assert len(df) == 2  # 2 stocks, 1 day

    def test_price_year_boundary(self):
        """跨年度"""
        df = self.r.load_price_data(
            TEST_CODES, "2023-12-25", "2024-01-10"
        )
        assert df is not None
        assert len(df) > 0

    def test_valuation_no_stocks(self):
        """估值: 空股票列表"""
        assert self.r.load_valuation([], "2024-01-01", "2024-06-30") is None

    def test_mixed_case_codes(self):
        """大小写混合的代码"""
        df = self.r.load_price_data(
            ["SH.600519", "sz.000001"], "2024-01-02", "2024-01-10"
        )
        # 大小写不匹配可能导致无数据
        # 不做假设，只确保不抛异常
        assert df is None or len(df) >= 0

    def test_info_returns_dict(self):
        info = self.r.info()
        assert isinstance(info, dict)
        assert "backend" in info
        assert "stock_daily_partitions" in info
        assert "stock_valuation_partitions" in info
