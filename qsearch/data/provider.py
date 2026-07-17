"""DataProvider — real implementation with parquet cache support.

Loads data from the local data/ directory (parquet files) and provides
unified access for the Evaluator and other pipeline stages.

Supports three data paths:
1. Price data from data/stocks/*.parquet (baostock/akshare/rqdatac source)
2. Fundamental data from data/fundamentals/*.parquet (baostock quarterly)
3. Tushare data from data/tushare/<api_name>/*.parquet (Tushare Pro)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class DataProvider:
    """数据提供者 — loads from local parquet cache.

    Args:
        cache_dir: Override the default data cache directory.
            If None, uses <project_root>/data.
    """

    def __init__(self, cache_dir: str | None = None, **kwargs):
        self.cache_root = Path(cache_dir) if cache_dir else _PROJECT_ROOT / "data"
        self.stocks_dir = self.cache_root / "stocks"
        self.fundamentals_dir = self.cache_root / "fundamentals"
        self.dividends_dir = self.cache_root / "dividends"
        self.tushare_dir = self.cache_root / "tushare"
        self.benchmark_dir = self.cache_root / "benchmark"

        logger.info(
            "[DataProvider] Initialized (cache_root=%s)",
            self.cache_root,
        )

    # ─── Price data ────────────────────────────────────────────

    def load_price_data(
        self,
        stock_codes: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        universe_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Load OHLCV price data from parquet cache.

        Args:
            stock_codes: List of stock codes. If None, loads all cached stocks.
                Can also be a universe name string (e.g. "csi1000") which is
                resolved via get_universe().
            start_date: Filter start date.
            end_date: Filter end date.
            universe_date: When stock_codes is a universe name string, use this
                date to get point-in-time constituents (avoid survivorship bias).
                If None, defaults to today (current constituents).

        Returns:
            DataFrame with columns: trade_date, stock_code, open, high, low,
            close, volume, amount, pct_change, vwap, ...
        """
        # Resolve stock_codes: if it's a string, treat as universe name
        # Accept universe=<name> as a kwarg alias for stock_codes
        if stock_codes is None and "universe" in kwargs:
            stock_codes = kwargs.pop("universe")
        if universe_date is None and "universe_date" in kwargs:
            universe_date = kwargs.pop("universe_date")
        if isinstance(stock_codes, str):
            try:
                from qsearch.data.market import get_universe
                resolved = get_universe(stock_codes, date=universe_date)
                stock_codes = resolved if resolved else None
                logger.info("[DataProvider] Resolved universe %r -> %d stocks", 
                            stock_codes if isinstance(stock_codes, str) else "N/A",
                            len(stock_codes) if isinstance(stock_codes, list) else 0)
            except Exception:
                logger.warning("[DataProvider] Could not resolve universe %r", stock_codes)
                stock_codes = None

        if not self.stocks_dir.exists():
            logger.warning("Stock cache directory does not exist: %s", self.stocks_dir)
            self._finalize_price_data(pd.DataFrame())
            return pd.DataFrame()

        parquet_files = list(self.stocks_dir.glob("*.parquet"))
        if not parquet_files:
            logger.warning("No stock parquet files found in %s", self.stocks_dir)
            return pd.DataFrame()

        parts: list[pd.DataFrame] = []
        for fpath in parquet_files:
            # sh_600000.parquet → sh.600000
            code = fpath.stem.replace("_", ".", 1) if "_" in fpath.stem else fpath.stem
            if stock_codes and code not in stock_codes:
                continue
            try:
                df = pd.read_parquet(fpath)
                if df.empty:
                    continue
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                if start_date:
                    df = df[df["trade_date"] >= pd.Timestamp(start_date)]
                if end_date:
                    df = df[df["trade_date"] <= pd.Timestamp(end_date)]
                if len(df) > 0:
                    parts.append(df)
            except Exception as e:
                logger.warning("Failed to load %s: %s", fpath.name, e)

        if not parts:
            self._finalize_price_data(pd.DataFrame())
            return pd.DataFrame()

        result = pd.concat(parts, ignore_index=True)

        # Compute VWAP
        if "amount" in result.columns and "volume" in result.columns:
            raw_vol = result["volume"].replace(0, np.nan)
            result["vwap"] = result["amount"] / raw_vol

        # Compute ADV (average daily volume over 20 days)
        if "volume" in result.columns and "stock_code" in result.columns:
            result = result.sort_values(["stock_code", "trade_date"])
            result["adv20"] = result.groupby("stock_code")["volume"].transform(
                lambda x: x.rolling(20, min_periods=1).mean()
            )

        logger.info(
            "[DataProvider] Loaded %d records for %d stocks",
            len(result), result["stock_code"].nunique() if "stock_code" in result.columns else 0,
        )

        # Track money-flow columns that are registered but not present in data
        self._finalize_price_data(result)

        # ── Merge cross-asset / derivatives data (if_basis, hv_iv_spread, etc.) ──
        # The cross_asset fetcher loads from akshare and caches to parquet.
        # Only runs when price data actually loaded (has trade_date).
        if len(result) > 0 and "trade_date" in result.columns:
            try:
                from qsearch.data.cross_asset import fetch_cross_asset_daily
                ca_start = result["trade_date"].min().strftime("%Y-%m-%d")
                ca_end = result["trade_date"].max().strftime("%Y-%m-%d")
                ca_df = fetch_cross_asset_daily(ca_start, ca_end, cache_dir=self.cache_root / "cross_asset")
                if len(ca_df) > 0:
                    n_pre = len(result.columns)
                    result = result.merge(ca_df, on="trade_date", how="left")
                    logger.info(
                        "[DataProvider] Merged cross-asset data: %d new columns (%d -> %d)",
                        len(result.columns) - n_pre, n_pre, len(result.columns),
                    )
            except Exception as e:
                logger.warning("[DataProvider] Cross-asset merge failed: %s", e)


        return result

    # ─── Money-flow column tracking ───────────────────────────

    def _finalize_price_data(self, df: pd.DataFrame):
        """Record which money-flow fields from ALL_MONEY_FLOW_NAMES are
        missing from the loaded DataFrame (no parquet data on disk yet).

        Used by the P1.6 regression test (test_unused_fields_and_new_ops.py)
        and the P5 data-loader audit.
        """
        from qsearch.data.money_flow import ALL_MONEY_FLOW_NAMES

        # Money-flow fields that are registered but not present as columns
        if df is not None and len(df) > 0:
            existing = set(df.columns)
            self._missing_money_flow_columns = sorted(
                name for name in ALL_MONEY_FLOW_NAMES if name not in existing
            )
        else:
            self._missing_money_flow_columns = sorted(ALL_MONEY_FLOW_NAMES)



    # ─── Fundamental data ──────────────────────────────────────

    def load_fundamental_data(
        self,
        df: pd.DataFrame | None = None,
        stock_codes: list[str] | None = None,
        needed_vars: set[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Load fundamental data from parquet cache and merge into price df.

        Args:
            df: Existing price DataFrame to merge into. If None, returns raw fundamentals.
            stock_codes: Stock codes to load.
            needed_vars: Fundamental variable names to load.
            start_date, end_date: Date range.

        Returns:
            DataFrame with fundamental columns merged in.
        """
        if not self.fundamentals_dir.exists():
            logger.warning("Fundamentals cache dir does not exist: %s", self.fundamentals_dir)
            return df if df is not None else pd.DataFrame()

        from qsearch.data.fundamentals import (
            FundamentalDataFetcher,
            ALL_FUNDAMENTAL_NAMES,
            DERIVED_VARIABLES,
            FUNDAMENTAL_VARIABLES,
        )

        if df is not None:
            codes = df["stock_code"].unique().tolist()
        elif stock_codes:
            codes = stock_codes
        else:
            codes = [p.stem.replace("_", ".", 1) for p in self.fundamentals_dir.glob("*.parquet")]

        raw_vars = set()
        if needed_vars:
            for v in needed_vars:
                if v in DERIVED_VARIABLES:
                    raw_vars.update(DERIVED_VARIABLES[v])
                elif v in FUNDAMENTAL_VARIABLES:
                    raw_vars.add(v)
        else:
            raw_vars = set(FUNDAMENTAL_VARIABLES.keys())

        if not raw_vars:
            return df if df is not None else pd.DataFrame()

        fetcher = FundamentalDataFetcher()
        fetcher.cache_dir = self.fundamentals_dir

        # Load from cache only (no remote fetch needed)
        all_parts = []
        for code in codes:
            cached = fetcher._load_cache(code)
            if cached is not None and len(cached) > 0:
                all_parts.append(cached)

        if not all_parts:
            logger.warning("No fundamental data found in cache")
            return df if df is not None else pd.DataFrame()

        qdf = pd.concat(all_parts, ignore_index=True)

        if df is not None:
            merged = fetcher.align_to_daily(qdf, df, raw_vars)
            return merged

        return qdf

    # ─── Industry map ──────────────────────────────────────────

    def load_industry_map(self, **kwargs) -> pd.DataFrame:
        """Load industry classification mapping.

        Returns DataFrame with stock_code and industry columns.
        Implemented via akshare if available, otherwise returns empty.
        """
        try:
            import akshare as ak

            df = ak.stock_board_industry_name_em()
            if df is not None and not df.empty:
                # akshare returns industry board info; for individual stock mapping
                # we need a different approach
                logger.info("[DataProvider] Loaded %d industry boards", len(df))
                return df
        except Exception:
            pass

        logger.warning("Industry map not available")
        return pd.DataFrame()

    # ─── Tushare data ──────────────────────────────────────────

    def load_tushare_data(
        self,
        api_name: str,
        stock_codes: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Load cached Tushare data for a given API and stocks.

        Args:
            api_name: Tushare API name (e.g. daily_basic, stk_limit).
            stock_codes: List of stock codes in QuantGPT format.
            start_date: Filter start.
            end_date: Filter end.

        Returns:
            DataFrame with cached data, or empty if no cache.
        """
        from qsearch.data.tushare_fetcher import get_fetcher

        api_dir = self.tushare_dir / api_name
        if not api_dir.exists():
            logger.info("Tushare cache dir %s does not exist", api_dir)
            return pd.DataFrame()

        fetcher = get_fetcher(api_name)
        fetcher.CACHE_DIR = self.tushare_dir
        return fetcher.load(stock_codes, start_date=start_date, end_date=end_date)

    def load_all_tushare(
        self,
        api_names: list[str] | None = None,
        stock_codes: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame | None:
        """Load and merge multiple Tushare data sources.

        Args:
            api_names: List of Tushare API names. If None, loads all registered.
            stock_codes: List of stock codes.
            start_date, end_date: Date range.

        Returns:
            Merged DataFrame with all API data joined on (stock_code, trade_date),
            or None if no data available.
        """
        from qsearch.data.tushare_fetcher import list_available_apis

        if api_names is None:
            api_names = list(list_available_apis().keys())

        parts: list[pd.DataFrame] = []
        for api_name in api_names:
            df = self.load_tushare_data(api_name, stock_codes or [], start_date, end_date)
            if df is not None and len(df) > 0:
                parts.append(df)

        if not parts:
            return None

        # Merge on stock_code + trade_date
        result = parts[0]
        for part in parts[1:]:
            merge_keys = [c for c in ("stock_code", "trade_date") if c in result.columns and c in part.columns]
            if not merge_keys:
                continue
            extra_cols = [c for c in part.columns if c not in result.columns and c not in merge_keys]
            if extra_cols:
                result = result.merge(
                    part[merge_keys + extra_cols],
                    on=merge_keys,
                    how="outer",
                )

        return result if len(result) > 0 else None

    def load_alt_cache(self, **kwargs) -> pd.DataFrame | None:
        """Load alternative data cache (not implemented in base provider)."""
        return None

    def load_benchmark_returns(
        self,
        benchmark: str = "hs300",
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.Series | None:
        """Load benchmark returns from parquet cache.

        Falls back to fetching if not cached.
        """
        from qsearch.data.market import fetch_benchmark_returns

        return fetch_benchmark_returns(
            benchmark=benchmark,
            start_date=start_date,
            end_date=end_date,
            cache_dir=str(self.benchmark_dir),
        )
