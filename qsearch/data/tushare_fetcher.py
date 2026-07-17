"""Tushare Pro data fetcher framework — qsearch edition

Provides a pluggable fetcher system for Tushare Pro APIs with per-stock
Parquet caching, incremental update, and batch download support.

Requires TUSHARE_TOKEN environment variable for online fetching.
Cache-only mode works without token.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / "data" / "tushare"
_DEFAULT_BATCH_SIZE = 100
_DEFAULT_DELAY = 0.3


# ─── Code conversion helpers ───────────────────────────────────────

def to_ts_code(bs_code: str) -> str:
    """Convert QuantGPT code (sh.600000) to Tushare code (600000.SH)."""
    if "." not in bs_code:
        if bs_code.startswith("6"):
            return f"{bs_code}.SH"
        return f"{bs_code}.SZ"
    prefix, num = bs_code.split(".")
    if prefix.lower() == "sh":
        return f"{num}.SH"
    else:
        return f"{num}.SZ"


def from_ts_code(ts_code: str) -> str:
    """Convert Tushare code (600000.SH) to QuantGPT code (sh.600000)."""
    if "." not in ts_code:
        return ts_code
    num, suffix = ts_code.split(".")
    if suffix.upper() == "SH":
        return f"sh.{num}"
    else:
        return f"sz.{num}"


def safe_filename(code: str) -> str:
    """Convert code to safe filename: sh.600000 → sh_600000"""
    return code.replace(".", "_")


# ─── Tushare API helper ───────────────────────────────────────────

def _get_ts_pro():
    """Initialize and return Tushare Pro API object.

    Raises ValueError if TUSHARE_TOKEN is not set.
    """
    import tushare as ts

    token = (
        os.environ.get("TUSHARE_TOKEN")
        or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        or os.environ.get("QUANTGPT_TUSHARE_TOKEN")
    )
    if not token:
        raise ValueError(
            "TUSHARE_TOKEN environment variable not set. "
            "Set it to your Tushare Pro token to use online fetching."
        )
    # NOTE: pass token directly to pro_api() instead of calling
    # set_token() which tries to write ~/tk.csv and fails in sandbox.
    return ts.pro_api(token=token, timeout=60)


# ─── Fetcher status helpers ───────────────────────────────────────

def _get_cache_range(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return (min_date, max_date) from a cached parquet file, or None."""
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty or "trade_date" not in df.columns:
            return None
        dates = pd.to_datetime(df["trade_date"])
        return dates.min(), dates.max()
    except Exception:
        return None


# ─── Base Fetcher ─────────────────────────────────────────────────

class TushareFetcher:
    """Base class for Tushare Pro data fetchers.

    Subclasses define API_NAME, DEFAULT_FIELDS, SUPPORTS_BATCH_CODES,
    and implement _fetch_batch().
    """

    API_NAME: str = ""
    DEFAULT_FIELDS: list[str] = []
    SUPPORTS_BATCH_CODES: bool = False
    CACHE_DIR: Path = _DEFAULT_CACHE_DIR
    delay: float = _DEFAULT_DELAY

    # ── Cache helpers ──────────────────────────────────────────

    @staticmethod
    def _has_coverage(path: Path, start_date: str, end_date: str) -> bool:
        """Check if a cached parquet file covers the full date range."""
        rng = _get_cache_range(path)
        if rng is None:
            return False
        return rng[0] <= pd.Timestamp(start_date) and rng[1] >= pd.Timestamp(end_date)

    @staticmethod
    def _get_cache_range(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Return (min_date, max_date) from a cached parquet file, or None."""
        return _get_cache_range(path)

    def _cache_filename(self, stock_code: str) -> str:
        return f"{safe_filename(stock_code)}.parquet"

    def _cache_path(self, stock_code: str) -> Path:
        return self._cache_api_dir() / self._cache_filename(stock_code)

    def _cache_api_dir(self) -> Path:
        d = self.CACHE_DIR / self.API_NAME
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _load_cache(self, stock_code: str) -> pd.DataFrame | None:
        """Load cached data for a single stock, or None."""
        path = self._cache_path(stock_code)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df
        except Exception as e:
            logger.warning(f"Cache load failed for {stock_code}: {e}")
            return None

    def _save_cache(self, path: Path, df: pd.DataFrame):
        """Save/merge DataFrame to a parquet cache file.

        Merges on trade_date if the file already exists (dedup keeps last).
        """
        if df is None or len(df) == 0:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                existing = pd.read_parquet(path)
                if "trade_date" in existing.columns:
                    existing["trade_date"] = pd.to_datetime(existing["trade_date"])
                df = pd.concat([existing, df], ignore_index=True)
                if "trade_date" in df.columns:
                    df = df.drop_duplicates(subset="trade_date", keep="last").sort_values("trade_date")
            df.to_parquet(path, index=False)
        except Exception as e:
            logger.warning(f"Cache save failed for {path.name}: {e}")

    # ── Load from cache ────────────────────────────────────────

    def load(
        self,
        stock_codes: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load cached data for the given stocks.

        Args:
            stock_codes: List of stock codes in QuantGPT format (sh.600000).
            start_date: Filter start date (inclusive).
            end_date: Filter end date (inclusive).
            fields: Subset of columns to return. If None, return all cached columns.

        Returns:
            DataFrame with stock_code, trade_date, and requested fields.
        """
        parts: list[pd.DataFrame] = []
        for code in stock_codes:
            cached = self._load_cache(code)
            if cached is None or len(cached) == 0:
                continue

            # Date filter
            if "trade_date" not in cached.columns:
                # fina_indicator etc. use pub_date/stat_date instead of trade_date
                parts.append(cached)
                continue
            filtered = cached.copy()
            if start_date:
                filtered = filtered[filtered["trade_date"] >= pd.Timestamp(start_date)]
            if end_date:
                filtered = filtered[filtered["trade_date"] <= pd.Timestamp(end_date)]
            if len(filtered) == 0:
                continue

            # Column filter
            if fields:
                keep = [c for c in fields if c in filtered.columns]
                if "stock_code" in filtered.columns and "stock_code" not in keep:
                    keep = ["stock_code"] + keep
                if "trade_date" in filtered.columns and "trade_date" not in keep:
                    keep = ["trade_date"] + keep
                filtered = filtered[keep]

            parts.append(filtered)

        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)

    # ── Fetch from API ─────────────────────────────────────────

    def _fetch_batch(
        self,
        ts_codes: list[str],
        start_date: str,
        end_date: str,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch a batch of stocks from Tushare Pro.

        Subclasses must override this to call the appropriate Tushare API.

        Args:
            ts_codes: Tushare format codes (600000.SH).
            start_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
            fields: Specific fields to fetch.

        Returns:
            DataFrame with stock_code (QuantGPT format) and trade_date columns.
        """
        raise NotImplementedError("Subclasses must implement _fetch_batch")

    def fetch(
        self,
        stock_codes: list[str],
        start_date: str = "2000-01-01",
        end_date: str = datetime.now().strftime("%Y-%m-%d"),
        fields: list[str] | None = None,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch data for the given stocks with incremental caching.

        For each stock, checks cache first. If cache covers the full date range
        and force_refresh is False, skips the API call.

        Args:
            stock_codes: List of stock codes in QuantGPT format.
            start_date: Start date.
            end_date: End date.
            fields: Specific fields to fetch (default: DEFAULT_FIELDS).
            batch_size: Number of stocks per API batch call.
            force_refresh: If True, ignore cache and re-fetch all.

        Returns:
            Combined DataFrame with all fetched/cached data.
        """
        fields = fields or self.DEFAULT_FIELDS
        ts_codes_map = {code: to_ts_code(code) for code in stock_codes}

        # Determine which stocks need fetching
        to_fetch_codes: list[str] = []
        for bs_code in stock_codes:
            if force_refresh:
                to_fetch_codes.append(bs_code)
            else:
                path = self._cache_path(bs_code)
                if not self._has_coverage(path, start_date, end_date):
                    to_fetch_codes.append(bs_code)

        # Fetch uncached stocks
        if to_fetch_codes:
            for i in range(0, len(to_fetch_codes), batch_size):
                batch_bs = to_fetch_codes[i:i + batch_size]
                batch_ts = [ts_codes_map[c] for c in batch_bs]
                try:
                    df = self._fetch_batch(batch_ts, start_date, end_date, fields)
                    if df is not None and len(df) > 0:
                        # Save per-stock cache
                        for code, group in df.groupby("stock_code"):
                            if len(group) > 0:
                                path = self._cache_path(code)
                                self._save_cache(path, group)
                except Exception as e:
                    logger.warning(f"[{self.API_NAME}] Batch {i} failed: {e}")
                # Rate limiting
                if i + batch_size < len(to_fetch_codes):
                    time.sleep(self.delay)

        # Load all requested data from cache
        result = self.load(stock_codes, start_date, end_date, fields)
        return result

    def fetch_market(
        self,
        start_date: str = "2000-01-01",
        end_date: str = datetime.now().strftime("%Y-%m-%d"),
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Market-wide date-based fetch. Only supported by some APIs (e.g. moneyflow).

        Base implementation raises NotImplementedError.
        """
        raise NotImplementedError(f"{self.API_NAME} does not support market-wide fetch")

    # ── Status ─────────────────────────────────────────────────

    def status(self, stock_codes: list[str] | None = None) -> dict:
        """Return cache status for the given stocks (or all cached stocks)."""
        api_dir = self._cache_api_dir()
        if stock_codes is None:
            parquets = list(api_dir.glob("*.parquet"))
            stock_codes = [
                p.stem.replace("_", ".", 1) if "_" in p.stem else p.stem
                for p in parquets
            ]

        stocks_info = []
        num_cached = 0
        for code in stock_codes:
            path = self._cache_path(code)
            rng = self._get_cache_range(path)
            if rng is not None:
                num_cached += 1
                stocks_info.append({
                    "stock_code": code,
                    "cached": True,
                    "min_date": str(rng[0].date()),
                    "max_date": str(rng[1].date()),
                    "num_rows": len(pd.read_parquet(path)) if path.exists() else 0,
                })
            else:
                stocks_info.append({
                    "stock_code": code,
                    "cached": False,
                })

        return {
            "api_name": self.API_NAME,
            "cache_root": str(api_dir),
            "num_cached": num_cached,
            "num_stocks": len(stock_codes),
            "stocks": stocks_info,
        }


# ═══════════════════════════════════════════════════════════════════
# Concrete Fetcher Implementations
# ═══════════════════════════════════════════════════════════════════

class DailyBasicFetcher(TushareFetcher):
    """pro.daily_basic — 每日基本面指标 (PE/PB/PS, 市值, 换手率)"""

    API_NAME = "daily_basic"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code", "close", "pe", "pe_ttm", "pb",
        "ps", "ps_ttm", "total_mv", "circ_mv",
        "turnover_rate_f", "volume_ratio",
        "dy_share", "free_share", "limit_status",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "trade_date", "close", "pe", "pe_ttm", "pb",
        "ps", "ps_ttm", "total_mv", "circ_mv",
        "turnover_rate_f", "volume_ratio",
        "dy_share", "free_share", "limit_status",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        ts_fields = self.TS_FIELDS
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.daily_basic(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"daily_basic {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result


class StkLimitFetcher(TushareFetcher):
    """pro.stk_limit — 涨跌停价格"""

    API_NAME = "stk_limit"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code", "pre_close",
        "up_limit", "down_limit",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "trade_date", "pre_close",
        "up_limit", "down_limit",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        ts_fields = self.TS_FIELDS

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.stk_limit(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"stk_limit {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result


class MoneyFlowFetcherTushare(TushareFetcher):
    """pro.moneyflow — 个股资金流向 (大单/小单)"""

    API_NAME = "moneyflow"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code",
        "buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount",
        "buy_elg_vol", "sell_elg_vol",
        "net_mf_vol", "net_mf_amount",
        "buy_sm_vol", "sell_sm_vol",
        "buy_md_vol", "sell_md_vol",
        "trade_count",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "trade_date",
        "buy_lg_vol", "sell_lg_vol", "buy_lg_amount", "sell_lg_amount",
        "buy_elg_vol", "sell_elg_vol",
        "net_mf_vol", "net_mf_amount",
        "buy_sm_vol", "sell_sm_vol",
        "buy_md_vol", "sell_md_vol",
        "trade_count",
    ]

    MARKET_FIELDS = [
        "trade_date",
        "buy_lg_vol", "sell_lg_vol",
        "buy_elg_vol", "sell_elg_vol",
        "net_mf_vol", "net_mf_amount",
        "buy_sm_vol", "sell_sm_vol",
        "buy_md_vol", "sell_md_vol",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        ts_fields = self.TS_FIELDS

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.moneyflow(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"moneyflow {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result

    def fetch_market(
        self,
        start_date: str = "2000-01-01",
        end_date: str | None = None,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Market-wide moneyflow fetch (date-based, no stock filter)."""
        pro = _get_ts_pro()
        end = end_date or datetime.now().strftime("%Y-%m-%d")
        start = start_date.replace("-", "")
        end_clean = end.replace("-", "")
        ts_fields = self.MARKET_FIELDS

        try:
            df = pro.moneyflow(
                start_date=start,
                end_date=end_clean,
                fields=",".join(ts_fields),
            )
            if df is not None and not df.empty:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                return df
        except Exception as e:
            logger.warning(f"moneyflow market-wide fetch failed: {e}")

        return pd.DataFrame()


class StkFactorProFetcher(TushareFetcher):
    """pro.stk_factor_pro — 预计算因子库"""

    API_NAME = "stk_factor_pro"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code",
        "beta_daily",
        "gross_margin_ttm",
        "kama_10d", "kama_20d",
        "macd_dif_10d_20d", "macd_dea_10d_20d", "macd_bar_10d_20d",
        "mom_1m", "mom_3m", "mom_6m", "mom_12m",
        "net_profit_ttm", "oper_profit_ttm",
        "pcf_ttm",
        "qfa_roe", "qfa_roe_yoy",
        "qfa_net_profit_yoy", "qfa_revenue_yoy", "qfa_oper_profit_yoy",
        "roa_ttm",
        "rsi_14d", "rsi_20d",
        "sma_5d", "sma_10d", "sma_20d",
        "std_adj_close_20d", "std_adj_close_60d",
        "turnover_20d", "turnover_60d",
        "volume_20d", "volume_60d",
        "vma_10d", "vma_20d",
        "wad",
        "ema_5d", "ema_10d", "ema_20d", "ema_60d", "ema_120d",
        "tr_20d", "tr_60d", "tr_120d",
        "volume_ratio_20d", "volume_ratio_60d",
        "vma_60d", "vma_120d",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "trade_date",
        "beta_daily",
        "gross_margin_ttm",
        "kama_10d", "kama_20d",
        "macd_dif_10d_20d", "macd_dea_10d_20d", "macd_bar_10d_20d",
        "mom_1m", "mom_3m", "mom_6m", "mom_12m",
        "net_profit_ttm", "oper_profit_ttm",
        "pcf_ttm",
        "qfa_roe", "qfa_roe_yoy",
        "qfa_net_profit_yoy", "qfa_revenue_yoy", "qfa_oper_profit_yoy",
        "roa_ttm",
        "rsi_14d", "rsi_20d",
        "sma_5d", "sma_10d", "sma_20d",
        "std_adj_close_20d", "std_adj_close_60d",
        "turnover_20d", "turnover_60d",
        "volume_20d", "volume_60d",
        "vma_10d", "vma_20d",
        "wad",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        ts_fields = self.TS_FIELDS

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.stk_factor_pro(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"stk_factor_pro {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result


class FinaIndicatorFetcher(TushareFetcher):
    """pro.fina_indicator — 财务指标 (季度)"""

    API_NAME = "fina_indicator"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code",
        "roe", "roe_waa", "netprofit_margin", "grossprofit_margin",
        "eps", "basic_eps", "dt_eps",
        "netprofit_yoy", "equity_yoy", "assets_yoy", "dt_netprofit_yoy",
        "current_ratio", "debt_to_assets", "assets_to_eqt",
        "assets_turn", "inv_turn",
        "roa", "bps", "ocf_to_profit", "ocfps",
        "revenue", "net_profit", "total_share", "float_share",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "ann_date", "end_date",
        "roe", "roe_waa", "netprofit_margin", "grossprofit_margin",
        "eps", "basic_eps", "dt_eps",
        "netprofit_yoy", "equity_yoy", "assets_yoy", "dt_netprofit_yoy",
        "current_ratio", "debt_to_assets", "assets_to_eqt",
        "assets_turn", "inv_turn",
        "roa", "bps", "ocf_to_profit", "ocfps",
        "revenue", "net_profit", "total_share", "float_share",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        ts_fields = self.TS_FIELDS

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.fina_indicator(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"fina_indicator {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={
            "ts_code": "stock_code",
            "ann_date": "pub_date",
            "end_date": "stat_date",
        })
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["pub_date"] = pd.to_datetime(result["pub_date"])
        result["stat_date"] = pd.to_datetime(result["stat_date"])
        return result


class DividendFetcher(TushareFetcher):
    """pro.dividend — 分红数据"""

    API_NAME = "dividend"
    DEFAULT_FIELDS = [
        "stock_code", "ex_date",
        "cash_div", "cash_div_tax",
        "stk_div", "stk_bo_rate", "stk_co_rate",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "ex_date",
        "cash_div", "cash_div_tax",
        "stk_div", "stk_bo_rate", "stk_co_rate",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        ts_fields = self.TS_FIELDS
        req_start = pd.Timestamp(start_date)
        req_end = pd.Timestamp(end_date)

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.dividend(
                    ts_code=ts_code,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    df["ex_date"] = pd.to_datetime(df["ex_date"])
                    df = df[(df["ex_date"] >= req_start) & (df["ex_date"] <= req_end)]
                    if not df.empty:
                        all_rows.append(df)
            except Exception as e:
                logger.warning(f"dividend {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        return result


class StkHoldernumberFetcher(TushareFetcher):
    """pro.stk_holdernumber — 股东人数"""

    API_NAME = "stk_holdernumber"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code",
        "holder_number", "holder_change",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "end_date",
        "holder_number", "holder_change",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.stk_holdernumber(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(self.TS_FIELDS),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"stk_holdernumber {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={
            "ts_code": "stock_code",
            "end_date": "trade_date",
        })
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result


class Top10HoldersFetcher(TushareFetcher):
    """pro.top10_holders — 前十大股东"""

    API_NAME = "top10_holders"
    DEFAULT_FIELDS = [
        "stock_code", "end_date",
        "holder_name", "hold_amount", "hold_ratio",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "end_date",
        "holder_name", "hold_amount", "hold_ratio",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.top10_holders(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(self.TS_FIELDS),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"top10_holders {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["end_date"] = pd.to_datetime(result["end_date"])
        return result


class Top10FloatholdersFetcher(TushareFetcher):
    """pro.top10_floatholders — 前十大流通股东"""

    API_NAME = "top10_floatholders"
    DEFAULT_FIELDS = [
        "stock_code", "end_date",
        "holder_name", "hold_amount", "hold_ratio",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "end_date",
        "holder_name", "hold_amount", "hold_ratio",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.top10_floatholders(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(self.TS_FIELDS),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"top10_floatholders {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["end_date"] = pd.to_datetime(result["end_date"])
        return result


class MarginDetailFetcher(TushareFetcher):
    """pro.margin_detail — 融资融券明细"""

    API_NAME = "margin_detail"
    DEFAULT_FIELDS = [
        "trade_date", "stock_code",
        "rzye", "rzmre",
    ]
    SUPPORTS_BATCH_CODES = True

    TS_FIELDS = [
        "ts_code", "trade_date",
        "rzye", "rzmre",
    ]

    def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")

        all_rows = []
        for ts_code in ts_codes:
            try:
                df = pro.margin_detail(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(self.TS_FIELDS),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"margin_detail {ts_code} failed: {e}")
            time.sleep(self.delay)

        if not all_rows:
            return pd.DataFrame()

        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "stock_code"})
        result["stock_code"] = result["stock_code"].apply(from_ts_code)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result


# ═══════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════

_FETCHER_REGISTRY: dict[str, tuple[type[TushareFetcher], str]] = {
     "daily_basic":       (DailyBasicFetcher,       "每日基本面: PE/PB/PS, 市值, 换手率"),
     "stk_limit":         (StkLimitFetcher,         "涨跌停价格: 涨停/跌停价, 前收盘"),
     "moneyflow":         (MoneyFlowFetcherTushare, "资金流向: 大单/小单买卖量, 净流向"),
     "stk_factor_pro":    (StkFactorProFetcher,     "预计算因子库: 技术/财务因子, 动量/波动"),
     "fina_indicator":    (FinaIndicatorFetcher,    "财务指标: ROE/ROA/毛利率, 同比增长率"),
     "dividend":          (DividendFetcher,         "分红: 现金分红, 送转股"),
     "stk_holdernumber":  (StkHoldernumberFetcher,  "股东人数: 户数及变化"),
     "top10_holders":     (Top10HoldersFetcher,     "前十大股东: 股东名称, 持股量, 比例"),
     "top10_floatholders":(Top10FloatholdersFetcher,"前十大流通股东: 名称, 持股量, 比例"),
     "margin_detail":     (MarginDetailFetcher,     "融资融券明细: 融资余额, 融资买入额"),
 }


def list_available_apis() -> dict[str, str]:
    """Return dict of API name -> Chinese description for all registered APIs."""
    return {name: desc for name, (_, desc) in _FETCHER_REGISTRY.items()}


def get_fetcher(api_name: str) -> TushareFetcher:
    """Return a fetcher instance for the given API name.

    Raises KeyError if the API is not registered.
    """
    if api_name not in _FETCHER_REGISTRY:
        raise KeyError(
            f"Unknown Tushare API: '{api_name}'. "
            f"Available: {', '.join(sorted(_FETCHER_REGISTRY))}"
        )
    cls, _ = _FETCHER_REGISTRY[api_name]
    return cls()


# ─── Auto-register extended fetchers ─────────────────────────────────

def _auto_register_extended():
    """Register the 28 extended Tushare fetchers from tushare_fetcher_ext.

    Called at import time so that list_available_apis() and get_fetcher()
    include both native and extended APIs.
    """
    try:
        from qsearch.data import tushare_fetcher_ext as _ext
        _ext.register_extended_fetchers()
    except ImportError:
        pass
    except Exception:
        pass


_auto_register_extended()
