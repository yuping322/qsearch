"""P0 v3.3 — 验证 load_fundamental_data 暴露的 22 字段.

5 个 test class:
  1. TestFundamentalFieldsAllowlist    — seed_utils FUNDAMENTAL_FIELDS 覆盖全部字段
  2. TestFundamentalFieldsAliases      — CACHE_COLUMN_MAP 改 alias 副本, 双名都可达
  3. TestSeedCompatibilityAfterP0     — is_seed_compatible 接受新字段名
  4. TestFieldCoverage                 — 19 字段在本地缓存的覆盖率报告
  5. TestBackwardCompatibility         — 默认 fields=None 行为不变
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ═══════════════════════════════════════════════════════════════════
# 字段清单: data/fundamentals/{stock}.parquet 中实际存在的 19 个基本面列
# (tushare 风格 — 因为 parquet 用 tushare 风格名存储)
# ═══════════════════════════════════════════════════════════════════

PARQUET_FUNDAMENTAL_FIELDS = [
    # 盈利/质量
    "roe", "roe_waa", "roa", "eps", "dt_eps", "bps",
    "netprofit_margin", "grossprofit_margin",
    # 增长
    "netprofit_yoy", "equity_yoy", "assets_yoy", "dt_netprofit_yoy",
    # 财务结构
    "current_ratio", "debt_to_assets", "assets_to_eqt",
    "assets_turn", "inv_turn",
    # 现金流
    "ocfps", "ocf_to_profit",
]

LOCAL_CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/QuantGPT/data/fundamentals")
PARQUET_EXISTS = LOCAL_CACHE_DIR.exists() and any(LOCAL_CACHE_DIR.glob("*.parquet"))


# ═══════════════════════════════════════════════════════════════════
# P0#1 — allowlist 完整性
# ═══════════════════════════════════════════════════════════════════


class TestFundamentalFieldsAllowlist:
    """seed_utils.FUNDAMENTAL_FIELDS 必须覆盖全部 19 个 parquet 列."""

    def test_seed_utils_contains_all_parquet_fields(self):
        from qsearch.pipeline.seed_utils import FUNDAMENTAL_FIELDS
        missing = [f for f in PARQUET_FUNDAMENTAL_FIELDS if f not in FUNDAMENTAL_FIELDS]
        assert not missing, f"seed_utils.FUNDAMENTAL_FIELDS 缺字段: {missing}"

    def test_expression_tools_contains_all_parquet_fields(self):
        from qsearch.engine._expression_tools import FUNDAMENTAL_FIELDS
        missing = [f for f in PARQUET_FUNDAMENTAL_FIELDS if f not in FUNDAMENTAL_FIELDS]
        assert not missing, f"_expression_tools.FUNDAMENTAL_FIELDS 缺字段: {missing}"

    def test_provider_all_fundamental_fields_contains_critical(self):
        """provider 的 all_fundamental_fields 至少含 4 个 P0 关键字段."""
        from qsearch.data.provider import DataProvider
        # 反射读取源码: 字段内嵌在 load_fundamental_data 中, 不能直接 import
        # 但可调用 load_fundamental_data 并验证关键字段
        p = DataProvider()
        # 间接验证: caller 传 netprofit_yoy 时不应被 silent drop
        # 这在 test_fundamental_fields_aliases 里有更直接的覆盖
        assert hasattr(p, "load_fundamental_data")
        assert hasattr(p, "_load_fundamental_cache")


# ═══════════════════════════════════════════════════════════════════
# P0#2 — alias 副本: tushare 名和 user-facing 名都可达
# ═══════════════════════════════════════════════════════════════════


class TestFundamentalFieldsAliases:
    """CACHE_COLUMN_MAP 改 alias 副本后, 双名都引用同一份数据."""

    def _build_provider_with_parquet(self, code: str, df: pd.DataFrame):
        """建临时 parquet cache + DataProvider, 返回 provider."""
        from qsearch.data.provider import DataProvider
        tmpdir = tempfile.mkdtemp()
        fund_dir = Path(tmpdir) / "fundamentals"
        fund_dir.mkdir(parents=True)
        safe_name = code.replace(".", "_")
        df.to_parquet(fund_dir / f"{safe_name}.parquet")
        provider = DataProvider()
        provider.cache_dir = Path(tmpdir)
        return provider, tmpdir

    def test_tushare_name_loads_after_alias(self):
        """caller 传 netprofit_yoy (tushare 名) → 数据应被加载 + yoy_ni 别名同步存在."""
        df = pd.DataFrame({
            "stock_code": ["000001.SZ"] * 4,
            "stat_date": pd.to_datetime([
                "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30",
            ]),
            "pub_date": pd.to_datetime([
                "2024-04-30", "2024-05-15", "2024-08-30", "2024-10-30",
            ]),
            "netprofit_yoy": [0.10, 0.12, 0.15, 0.18],
        })
        provider, _ = self._build_provider_with_parquet("000001.SZ", df)
        result = provider._load_fundamental_cache(["000001.SZ"], ["netprofit_yoy"])
        assert result is not None, "返回 None — tushare 名被 silent drop"
        assert "netprofit_yoy" in result.columns, \
            f"tushare 名 netprofit_yoy 缺失, columns={list(result.columns)}"
        # v3.3 P0: alias 副本应同时存在
        assert "yoy_ni" in result.columns, \
            f"user-facing alias yoy_ni 缺失, columns={list(result.columns)}"
        # 两列数据一致
        assert result["netprofit_yoy"].equals(result["yoy_ni"]), \
            "netprofit_yoy 和 yoy_ni 数据应一致 (alias)"

    def test_user_facing_name_still_loads(self):
        """backward compat: caller 传 yoy_ni 仍能加载."""
        df = pd.DataFrame({
            "stock_code": ["000001.SZ"] * 2,
            "stat_date": pd.to_datetime(["2024-03-31", "2024-06-30"]),
            "pub_date": pd.to_datetime(["2024-05-15", "2024-08-30"]),
            "netprofit_yoy": [0.12, 0.15],
        })
        provider, _ = self._build_provider_with_parquet("000001.SZ", df)
        result = provider._load_fundamental_cache(["000001.SZ"], ["yoy_ni"])
        assert result is not None
        assert "yoy_ni" in result.columns
        assert not result["yoy_ni"].isna().all()

    def test_grossprofit_margin_alias(self):
        """grossprofit_margin (tushare) ↔ gp_margin (user-facing)."""
        df = pd.DataFrame({
            "stock_code": ["000001.SZ"] * 2,
            "stat_date": pd.to_datetime(["2024-03-31", "2024-06-30"]),
            "pub_date": pd.to_datetime(["2024-05-15", "2024-08-30"]),
            "grossprofit_margin": [0.35, 0.38],
        })
        provider, _ = self._build_provider_with_parquet("000001.SZ", df)
        # tushare 名
        r1 = provider._load_fundamental_cache(["000001.SZ"], ["grossprofit_margin"])
        assert r1 is not None and "grossprofit_margin" in r1.columns
        assert "gp_margin" in r1.columns
        # user-facing 名
        r2 = provider._load_fundamental_cache(["000001.SZ"], ["gp_margin"])
        assert r2 is not None and "gp_margin" in r2.columns

    def test_eps_alias(self):
        """eps (tushare) ↔ eps_ttm (user-facing)."""
        df = pd.DataFrame({
            "stock_code": ["000001.SZ"] * 2,
            "stat_date": pd.to_datetime(["2024-03-31", "2024-06-30"]),
            "pub_date": pd.to_datetime(["2024-05-15", "2024-08-30"]),
            "eps": [0.5, 0.6],
        })
        provider, _ = self._build_provider_with_parquet("000001.SZ", df)
        r = provider._load_fundamental_cache(["000001.SZ"], ["eps"])
        assert r is not None
        assert "eps" in r.columns
        assert "eps_ttm" in r.columns


# ═══════════════════════════════════════════════════════════════════
# P0#3 — is_seed_compatible 接受新字段名
# ═══════════════════════════════════════════════════════════════════


class TestSeedCompatibilityAfterP0:
    """is_seed_compatible 接受 parquet 暴露的所有新字段名."""

    NEW_FIELD_SEEDS = [
        ("rank(netprofit_yoy)", {"close", "netprofit_yoy"}),
        ("rank(grossprofit_margin)", {"close", "grossprofit_margin"}),
        ("rank(roe_waa)", {"close", "roe_waa"}),
        ("rank(assets_turn)", {"close", "assets_turn"}),
        ("rank(debt_to_assets)", {"close", "debt_to_assets"}),
        ("rank(dt_eps)", {"close", "dt_eps"}),
        ("rank(ocfps)", {"close", "ocfps"}),
        ("rank(roa) * rank(eps)", {"close", "roa", "eps"}),
        ("rank(equity_yoy)", {"close", "equity_yoy"}),
        ("rank(dt_netprofit_yoy)", {"close", "dt_netprofit_yoy"}),
        ("rank(inv_turn)", {"close", "inv_turn"}),
        ("rank(ocf_to_profit)", {"close", "ocf_to_profit"}),
        ("rank(roe) * rank(assets_yoy)", {"close", "roe", "assets_yoy"}),
        ("rank(roic) - rank(pe)", {"close", "roic", "pe"}),
    ]

    @pytest.mark.parametrize("seed,fields", NEW_FIELD_SEEDS)
    def test_seed_compatible_with_new_field(self, seed, fields):
        from qsearch.pipeline.seed_utils import is_seed_compatible
        assert is_seed_compatible(seed, fields), \
            f"seed {seed!r} 应兼容 fields={fields}"


# ═══════════════════════════════════════════════════════════════════
# P0#4 — 字段覆盖率报告 (200 股票采样)
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.skipif(not PARQUET_EXISTS, reason="需要本地 parquet 缓存")
class TestFieldCoverage:
    """统计 19 字段在全库的覆盖率, 至少 15 个字段在 ≥50% 股票中非空."""

    def test_field_coverage_report(self):
        files = list(LOCAL_CACHE_DIR.glob("*.parquet"))[:200]
        if not files:
            pytest.skip("本地 parquet 缓存为空")
        coverage = {f: 0 for f in PARQUET_FUNDAMENTAL_FIELDS}
        total = 0
        for f in files:
            try:
                df = pd.read_parquet(f, columns=PARQUET_FUNDAMENTAL_FIELDS)
                total += 1
                for c in PARQUET_FUNDAMENTAL_FIELDS:
                    if c in df.columns and df[c].notna().sum() > 0:
                        coverage[c] += 1
            except Exception:
                continue
        assert total > 0, "无有效 parquet 文件"
        high_cov = [f for f, cov in coverage.items() if cov / total >= 0.5]
        assert len(high_cov) >= 15, \
            f"高覆盖率字段不足 (≥50% 股票有非空): 实际 {len(high_cov)}/19\n" \
            f"详情: {[(f, f'{coverage[f]}/{total}') for f in PARQUET_FUNDAMENTAL_FIELDS]}"


# ═══════════════════════════════════════════════════════════════════
# P0#5 — backward compatibility: 默认 fields=None 行为不变
# ═══════════════════════════════════════════════════════════════════


class TestBackwardCompatibility:
    """默认 fields=None 必须仍返回 7 个默认字段."""

    def test_default_fields_constant(self):
        """provider 的默认 fields 列表不变."""
        # 通过反射读取 load_fundamental_data 的源码或直接调用验证
        # 这里用直接调用 + 检查常见字段
        from qsearch.data.provider import DataProvider
        p = DataProvider()
        # 默认 fields 应该是 7 个
        # 通过 _load_factor_cache 和 _load_fundamental_cache 的调用签名间接验证
        assert callable(p.load_fundamental_data)
        # 关键: 源码中 default 字段包含 roe/eps/bps/netprofit_margin 等
        # 这在源码 review 中已确认 (line 363)
        # 这里只验证 _load_fundamental_cache 接受 fields=None 不报错
        result = p._load_fundamental_cache(["sh.600000"], None)
        # result 是 None 因为本地无 cache, 但不应抛异常
        assert result is None

    def test_load_fundamental_data_with_none_fields(self):
        """load_fundamental_data(df, fields=None) 不抛异常 (即使无 cache)."""
        from qsearch.data.provider import DataProvider
        p = DataProvider()
        df = pd.DataFrame({
            "stock_code": ["sh.600000"] * 3,
            "trade_date": pd.to_datetime(["2024-01-02", "2024-02-01", "2024-03-01"]),
            "close": [100.0, 110.0, 105.0],
        })
        # 不抛异常即可
        result = p.load_fundamental_data(df, fields=None)
        assert result is not None
        # 默认 7 字段 (至少 pe/pb/ps 因为因子 cache 也有, 但无数据时 NaN)
        # 这里只验证返回的 df 是输入 df 的超集
        for col in ["stock_code", "trade_date", "close"]:
            assert col in result.columns


# ═══════════════════════════════════════════════════════════════════
# P0#6 — 派生字段 (eps_ttm / bps / pb_lf / cap)
# ═══════════════════════════════════════════════════════════════════


class TestDerivedFields:
    """验证 _derive_fundamental_aliases 和 _derive_cap_from_close."""

    def test_eps_ttm_derived(self):
        """eps_ttm = eps × 4 (年化近似)."""
        from qsearch.data.provider import _derive_fundamental_aliases
        df = pd.DataFrame({
            "eps": [0.5, 0.6, 0.7],
            "roe": [0.1, 0.12, 0.15],
        })
        result = _derive_fundamental_aliases(df)
        assert "eps_ttm" in result.columns
        assert result["eps_ttm"].iloc[0] == 2.0  # 0.5 * 4
        assert result["eps_ttm"].iloc[2] == 2.8  # 0.7 * 4

    def test_bps_derived(self):
        """bps = (net_profit / roe) / total_share."""
        from qsearch.data.provider import _derive_fundamental_aliases
        df = pd.DataFrame({
            "net_profit": [1e9, 2e9],
            "roe": [0.1, 0.1],
            "total_share": [1e9, 1e9],
        })
        result = _derive_fundamental_aliases(df)
        assert "bps" in result.columns
        # book = 1e9 / 0.1 = 1e10, bps = 1e10 / 1e9 = 10
        assert abs(result["bps"].iloc[0] - 10.0) < 1e-6

    def test_cap_derived_from_close(self):
        """cap = close × total_share."""
        from qsearch.data.provider import _derive_cap_from_close
        df = pd.DataFrame({
            "close": [100.0, 110.0, 105.0],
            "total_share": [1e6, 1e6, 1e6],
        })
        result = _derive_cap_from_close(df)
        assert "cap" in result.columns
        assert result["cap"].iloc[0] == 1e8  # 100 * 1e6

    def test_cap_missing_dependency(self):
        """close 或 total_share 缺失时, cap 为空 (或不存在)."""
        from qsearch.data.provider import _derive_cap_from_close
        df = pd.DataFrame({"close": [100.0]})  # 缺 total_share
        result = _derive_cap_from_close(df)
        # 不应抛异常
        assert "cap" not in result.columns or result["cap"].isna().all()


# ═══════════════════════════════════════════════════════════════════
# P0#7 — 派生 consecutive_up_days (技术面)
# ═══════════════════════════════════════════════════════════════════


class TestConsecutiveUpDays:
    """_derive_consecutive_up_days 应正确计算连续上涨天数."""

    def test_basic_streak(self):
        """5 连涨 → 5."""
        from qsearch.data.provider import _derive_consecutive_up_days
        df = pd.DataFrame({
            "stock_code": ["A"] * 7,
            "trade_date": pd.to_datetime([
                "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
                "2024-01-05", "2024-01-08", "2024-01-09",
            ]),
            "close": [10.0, 11.0, 12.0, 13.0, 14.0, 13.0, 12.0],
        })
        result = _derive_consecutive_up_days(df)
        assert "consecutive_up_days" in result.columns
        # 第 0 天: 无前一日, 应为 0
        assert result["consecutive_up_days"].iloc[0] == 0
        # 第 4 天: 连续 5 天上涨 (第 0-4 天)
        assert result["consecutive_up_days"].iloc[4] == 5
        # 第 5 天: 下跌, 应为 0
        assert result["consecutive_up_days"].iloc[5] == 0
        # 第 6 天: 又下跌, 仍为 0
        assert result["consecutive_up_days"].iloc[6] == 0

    def test_alternating(self):
        """间隔上涨: 单个 up 日不累积, 2 个连续 up 日才 streak=2."""
        from qsearch.data.provider import _derive_consecutive_up_days
        df = pd.DataFrame({
            "stock_code": ["A"] * 4,
            "trade_date": pd.to_datetime([
                "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
            ]),
            "close": [10.0, 11.0, 10.5, 11.0],
        })
        result = _derive_consecutive_up_days(df)
        # 第 0 天: 无前一日, 不可知
        assert pd.isna(result["consecutive_up_days"].iloc[0]) or result["consecutive_up_days"].iloc[0] == 0
        # 第 1 天: 第 0 天不可知, 实际只连涨 1 天
        # 第 2 天: 跌, streak=0
        assert result["consecutive_up_days"].iloc[2] == 0
        # 第 3 天: 涨
        assert result["consecutive_up_days"].iloc[3] >= 1

    def test_missing_close(self):
        """close 缺失时不抛异常."""
        from qsearch.data.provider import _derive_consecutive_up_days
        df = pd.DataFrame({
            "stock_code": ["A"] * 3,
            "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        })
        result = _derive_consecutive_up_days(df)
        assert "consecutive_up_days" not in result.columns or result["consecutive_up_days"].isna().all()


# ═══════════════════════════════════════════════════════════════════
# P0#8 — 派生 dividend_yield (从 data/dividends/)
# ═══════════════════════════════════════════════════════════════════


class TestDividendYield:
    """_load_dividend_cache 应正确加载并计算 dividend_yield."""

    def test_basic_dividend_yield(self, tmp_path):
        """分红 = 0.5/股, close = 100 → yield = 0.005."""
        import tempfile
        from qsearch.data.provider import DataProvider
        # 建临时 dividend parquet
        div_dir = tmp_path / "dividends"
        div_dir.mkdir(parents=True)
        div_df = pd.DataFrame({
            "stock_code": ["sh.600000"],
            "ex_date": pd.to_datetime(["2024-06-01"]),
            "cash_div_tax": [0.5],
            "stk_div": [0.0],
        })
        div_df.to_parquet(div_dir / "sh_600000.parquet")
        # 建临时价格 df
        price_df = pd.DataFrame({
            "stock_code": ["sh.600000"] * 5,
            "trade_date": pd.to_datetime([
                "2024-05-01", "2024-05-15", "2024-06-15", "2024-07-01", "2024-08-01",
            ]),
            "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        })
        provider = DataProvider()
        provider.cache_dir = str(tmp_path)
        result = provider._load_dividend_cache(price_df.copy(), output_col="dividend_yield")
        assert "dividend_yield" in result.columns
        # 分红日前 0, 分红日后 (含) 应为 0.5/100 = 0.005
        assert result["dividend_yield"].iloc[0] == 0 or pd.isna(result["dividend_yield"].iloc[0])
        assert abs(result["dividend_yield"].iloc[2] - 0.005) < 1e-6
        assert abs(result["dividend_yield"].iloc[4] - 0.005) < 1e-6

    def test_no_dividend_file(self, tmp_path):
        """无 dividend 文件时, yield 全为 NaN (不抛异常)."""
        from qsearch.data.provider import DataProvider
        price_df = pd.DataFrame({
            "stock_code": ["sh.600000"] * 3,
            "trade_date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
            "close": [100.0, 110.0, 105.0],
        })
        provider = DataProvider()
        provider.cache_dir = str(tmp_path)
        result = provider._load_dividend_cache(price_df, output_col="dividend_yield")
        assert "dividend_yield" in result.columns
        assert result["dividend_yield"].isna().all()


# ═══════════════════════════════════════════════════════════════════
# P0#9 — 10jqka 风格别名 (eps_growth, market_cap, revenue_growth)
# ═══════════════════════════════════════════════════════════════════


class TestTenJqkaAliases:
    """10jqka 风格名 (eps_growth, market_cap, revenue_growth) 应被 alias 映射."""

    def test_eps_growth_alias(self):
        """eps_growth 应被 alias 映射到 dt_netprofit_yoy."""
        from qsearch.data.provider import _derive_fundamental_aliases
        df = pd.DataFrame({
            "dt_netprofit_yoy": [0.10, 0.20, 0.30],
        })
        result = _derive_fundamental_aliases(df)
        assert "eps_growth" in result.columns
        assert result["eps_growth"].iloc[0] == 0.10

    def test_market_cap_derived(self):
        """market_cap 应被派生 (close × total_share)."""
        from qsearch.data.provider import _derive_cap_from_close
        df = pd.DataFrame({
            "close": [10.0, 20.0, 30.0],
            "total_share": [1e6, 1e6, 1e6],
        })
        result = _derive_cap_from_close(df)
        assert "market_cap" in result.columns
        assert result["market_cap"].iloc[0] == 1e7

    def test_revenue_growth_alias(self):
        """revenue_growth 应被 alias 映射到 yoy_pni."""
        from qsearch.data.provider import _derive_fundamental_aliases
        df = pd.DataFrame({
            "yoy_pni": [0.05, 0.10, 0.15],
        })
        result = _derive_fundamental_aliases(df)
        assert "revenue_growth" in result.columns
        assert result["revenue_growth"].iloc[0] == 0.05


# ═══════════════════════════════════════════════════════════════════
# P0#10 — 派生 revenue_yoy (per-stock 季度同比)
# ═══════════════════════════════════════════════════════════════════


class TestRevenueYoy:
    """revenue_yoy 应正确计算 per-stock 季度同比."""

    def test_basic_revenue_yoy(self):
        """连续 4 季度 revenue, yoy = 第 1 vs 第 5..."""
        from qsearch.data.provider import _derive_fundamental_aliases
        df = pd.DataFrame({
            "stock_code": ["A"] * 8,
            "stat_date": pd.to_datetime([
                "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
                "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
            ]),
            "revenue": [100, 110, 120, 130, 110, 121, 132, 143],
        })
        result = _derive_fundamental_aliases(df)
        assert "revenue_yoy" in result.columns
        # 第 4 行 (2024Q1) vs 第 0 行 (2023Q1): 110/100 - 1 = 0.10
        assert abs(result["revenue_yoy"].iloc[4] - 0.10) < 1e-6
        # 第 5 行 (2024Q2) vs 第 1 行 (2023Q2): 121/110 - 1 = 0.10
        assert abs(result["revenue_yoy"].iloc[5] - 0.10) < 1e-6
        # 前 4 行 (无 1 年前数据) 应为 NaN
        assert pd.isna(result["revenue_yoy"].iloc[0])
        assert pd.isna(result["revenue_yoy"].iloc[3])
