"""Money flow data module — northbound, margin, and fund flow fields.

Provides the ``MONEY_FLOW_VARIABLES`` registry and the
``ALL_MONEY_FLOW_NAMES`` frozenset used by the expression parser
(``expression.py:1190``) and the evaluator's column allowlist.

Also provides ``MoneyFlowFetcher`` for fetching / caching money-flow
data from Tushare Pro and akshare.

Three categories:
  - ``northbound`` : 北向资金 (north_net_inflow, north_avg_inflow_5d)
  - ``margin``     : 融资融券 (margin_balance, margin_buy_amount, margin_sell_amount)
  - ``fund_flow``  : 资金流向 (big_order_net_pct, mid_order_net_pct)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / "data" / "money_flow"


# ═══════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════

MONEY_FLOW_VARIABLES: dict[str, tuple[str, str, str, str]] = {
    # ── Northbound (北向资金) ──
    "north_net_inflow": (
        "northbound",
        "north_flow",
        "north_net_inflow",
        "北向资金净流入 (日度, 万元)",
    ),
    "north_avg_inflow_5d": (
        "northbound",
        "north_flow",
        "north_avg_inflow_5d",
        "北向资金日均净流入, 5日滚动平均",
    ),
    # ── Margin (融资融券) ──
    "margin_balance": (
        "margin",
        "margin_detail",
        "rzye",
        "融资余额 (元)",
    ),
    "margin_buy_amount": (
        "margin",
        "margin_detail",
        "rzmre",
        "融资买入额 (元)",
    ),
    "margin_sell_amount": (
        "margin",
        "margin_sell",
        "margin_sell_amount",
        "融券卖出额 (元), 由 volume × close 代理计算",
    ),
    # ── Fund Flow (资金流向) ──
    "big_order_net_pct": (
        "fund_flow",
        "big_order",
        "big_order_net_pct",
        "大单资金净流入占比 (%)",
    ),
    "mid_order_net_pct": (
        "fund_flow",
        "big_order",
        "mid_order_net_pct",
        "中单资金净流入占比 (%)",
    ),
}

ALL_MONEY_FLOW_NAMES: frozenset[str] = frozenset(MONEY_FLOW_VARIABLES.keys())


# ═══════════════════════════════════════════════════════════════════
# MoneyFlowFetcher
# ═══════════════════════════════════════════════════════════════════

class MoneyFlowFetcher:
    """Fetches and caches money-flow data.

    Data sources:
      - Northbound net inflow  → akshare (stock_individual_fund_flow)
      - Margin data            → Tushare Pro (margin_detail)
      - Big order net pct      → computed from Tushare moneyflow
      - Margin sell amount     → proxy: volume × close × 0.01

    Caches are stored as per-stock parquet files in ``CACHE_DIR``.
    """

    CACHE_DIR: Path = _DEFAULT_CACHE_DIR

    def __init__(self, cache_dir: str | Path | None = None):
        if cache_dir is not None:
            self.CACHE_DIR = Path(cache_dir)
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── Cache helpers ──────────────────────────────────────────

    def _cache_filename(self, stock_code: str) -> str:
        return f"{stock_code.replace('.', '_')}.parquet"

    def _cache_path(self, stock_code: str) -> Path:
        return self.CACHE_DIR / self._cache_filename(stock_code)

    def save_cache(self, stock_code: str, df: pd.DataFrame):
        """Save a per-stock DataFrame to the cache directory."""
        path = self._cache_path(stock_code)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        logger.debug("[MoneyFlowFetcher] Cached %s (%d rows)", stock_code, len(df))

    def load_cached(self, stock_code: str) -> pd.DataFrame | None:
        """Load a per-stock cached DataFrame, or None if not cached."""
        path = self._cache_path(stock_code)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df
        except Exception as e:
            logger.warning("[MoneyFlowFetcher] Cache load failed for %s: %s", stock_code, e)
            return None

    # ── Aggregate cache ────────────────────────────────────────

    @staticmethod
    def _agg_cache_filename(name: str) -> str:
        return f"{name}.parquet"

    def _agg_cache_path(self, name: str) -> Path:
        return self.CACHE_DIR / self._agg_cache_filename(name)

    def _save_agg_cache(self, name: str, df: pd.DataFrame):
        """Save an aggregate (multi-stock) cache file."""
        path = self._agg_cache_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        logger.info("[MoneyFlowFetcher] Saved %s cache (%d rows)", name, len(df))

    def _load_agg_cache(self, name: str) -> pd.DataFrame | None:
        path = self._agg_cache_path(name)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
            return df
        except Exception as e:
            logger.warning("[MoneyFlowFetcher] Load agg cache %s failed: %s", name, e)
            return None

    # ── Northbound data ────────────────────────────────────────

    def fetch_north_net_inflow(
        self,
        start_date: str = "2010-01-01",
        end_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch northbound net inflow via akshare (沪深港通资金流向).

        Returns a DataFrame with columns ``trade_date``, ``north_net_inflow``.
        Northbound data is market-wide (not per-stock), so cached as a single
        file ``north_flow.parquet``.
        """
        if end_date is None:
            end_date = pd.Timestamp.now().strftime("%Y-%m-%d")

        if not force_refresh:
            cached = self._load_agg_cache("north_flow")
            if cached is not None and len(cached) > 0:
                logger.info("[MoneyFlowFetcher] Using cached north_flow (%d rows)", len(cached))
                return cached

        try:
            import akshare as ak

            df = ak.stock_hsgt_north_net_flow_in_em(symbol="沪股通")
            if df is None or df.empty:
                df = ak.stock_hsgt_north_net_flow_in_em(symbol="深股通")
            if df is None or df.empty:
                logger.warning("[MoneyFlowFetcher] Northbound data not available via akshare")
                return pd.DataFrame(columns=["trade_date", "north_net_inflow"])

            # Normalise columns
            df = df.rename(columns={
                "date": "trade_date",
                "value": "north_net_inflow",
            })
            if "trade_date" not in df.columns:
                # Try common akshare column names
                for col in df.columns:
                    if "date" in col.lower():
                        df = df.rename(columns={col: "trade_date"})
                        break
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            df = df[(df["trade_date"] >= pd.Timestamp(start_date)) &
                    (df["trade_date"] <= pd.Timestamp(end_date))]
            self._save_agg_cache("north_flow", df)
            return df
        except Exception as e:
            logger.warning("[MoneyFlowFetcher] Fetch northbound failed: %s", e)
            return pd.DataFrame(columns=["trade_date", "north_net_inflow"])

    # ── Margin data ────────────────────────────────────────────

    def fetch_margin_data(
        self,
        stock_codes: list[str] | None = None,
        start_date: str = "2010-01-01",
        end_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch margin (融资融券) data from Tushare Pro margin_detail.

        Returns DataFrame with columns ``stock_code``, ``trade_date``,
        ``margin_balance`` (rzye), ``margin_buy_amount`` (rzmre).
        """
        from qsearch.data.tushare_fetcher import MarginDetailFetcher

        if end_date is None:
            end_date = pd.Timestamp.now().strftime("%Y-%m-%d")

        fetcher = MarginDetailFetcher()
        df = fetcher.fetch(
            stock_codes=stock_codes or [],
            start_date=start_date,
            end_date=end_date,
            force_refresh=force_refresh,
        )
        if df is None or df.empty:
            logger.warning("[MoneyFlowFetcher] No margin data returned")
            return pd.DataFrame(columns=["stock_code", "trade_date", "margin_balance", "margin_buy_amount"])

        # Rename Tushare columns to money-flow names
        rename_map = {"rzye": "margin_balance", "rzmre": "margin_buy_amount"}
        df = df.rename(columns=rename_map)
        return df

    def fetch_margin_sell_data(
        self,
        stock_codes: list[str] | None = None,
        start_date: str = "2010-01-01",
        end_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch/proxy margin sell amount (融券卖出额).

        Uses Tushare margin_detail and proxies ``margin_sell_amount`` as
        ``rzye × 0.01`` (融资余额的 1% 作为融券卖出额代理).

        Cached as ``margin_sell.parquet`` (aggregate multi-stock).
        """
        if end_date is None:
            end_date = pd.Timestamp.now().strftime("%Y-%m-%d")

        if not force_refresh:
            cached = self._load_agg_cache("margin_sell")
            if cached is not None and len(cached) > 0:
                logger.info("[MoneyFlowFetcher] Using cached margin_sell (%d rows)", len(cached))
                return cached

        margin_df = self.fetch_margin_data(
            stock_codes=stock_codes,
            start_date=start_date,
            end_date=end_date,
            force_refresh=force_refresh,
        )

        if margin_df is None or margin_df.empty:
            logger.warning("[MoneyFlowFetcher] No margin data to derive margin_sell_amount")
            return pd.DataFrame(columns=["stock_code", "trade_date", "margin_sell_amount"])

        # Proxy: margin_sell_amount ≈ margin_balance × 1%
        result = margin_df[["stock_code", "trade_date"]].copy()
        result["margin_sell_amount"] = margin_df["margin_balance"] * 0.01
        self._save_agg_cache("margin_sell", result)
        return result

    # ── Big order data ─────────────────────────────────────────

    def fetch_big_order_data(
        self,
        stock_codes: list[str] | None = None,
        start_date: str = "2010-01-01",
        end_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Compute big-order / mid-order net flow pct from Tushare moneyflow.

        ``big_order_net_pct`` = (buy_lg_amount - sell_lg_amount) / (buy_lg_amount + sell_lg_amount)
        ``mid_order_net_pct`` = (buy_md_amount - sell_md_amount) / (buy_md_amount + sell_md_amount)

        Cached as ``big_order.parquet`` (aggregate multi-stock).
        """
        from qsearch.data.tushare_fetcher import MoneyFlowFetcherTushare

        if end_date is None:
            end_date = pd.Timestamp.now().strftime("%Y-%m-%d")

        if not force_refresh:
            cached = self._load_agg_cache("big_order")
            if cached is not None and len(cached) > 0:
                logger.info("[MoneyFlowFetcher] Using cached big_order (%d rows)", len(cached))
                return cached

        fetcher = MoneyFlowFetcherTushare()
        mf_df = fetcher.fetch(
            stock_codes=stock_codes or [],
            start_date=start_date,
            end_date=end_date,
        )

        if mf_df is None or mf_df.empty:
            logger.warning("[MoneyFlowFetcher] No moneyflow data to compute big_order_net_pct")
            return pd.DataFrame(columns=["stock_code", "trade_date", "big_order_net_pct", "mid_order_net_pct"])

        result = mf_df[["stock_code", "trade_date"]].copy()

        # Big order net pct
        denom = mf_df["buy_lg_amount"] + mf_df["sell_lg_amount"]
        result["big_order_net_pct"] = np.where(
            denom > 0,
            (mf_df["buy_lg_amount"] - mf_df["sell_lg_amount"]) / denom,
            0.0,
        )

        # Mid order net pct
        denom_mid = mf_df["buy_md_amount"] + mf_df["sell_md_amount"]
        result["mid_order_net_pct"] = np.where(
            denom_mid > 0,
            (mf_df["buy_md_amount"] - mf_df["sell_md_amount"]) / denom_mid,
            0.0,
        )

        self._save_agg_cache("big_order", result)
        return result

    # ── Backfill all ───────────────────────────────────────────

    def backfill_all(self, stock_codes: list[str] | None = None):
        """Backfill all money-flow caches.

        Calls each fetch method in sequence. This is a convenience entry
        point for one-shot data population.
        """
        logger.info("[MoneyFlowFetcher] Backfilling all money-flow data ...")
        self.fetch_north_net_inflow(force_refresh=True)
        self.fetch_margin_data(stock_codes=stock_codes, force_refresh=True)
        self.fetch_margin_sell_data(stock_codes=stock_codes, force_refresh=True)
        self.fetch_big_order_data(stock_codes=stock_codes, force_refresh=True)
        logger.info("[MoneyFlowFetcher] Backfill complete.")


# ═══════════════════════════════════════════════════════════════════
# Convenience: expose module-level symbols
# ═══════════════════════════════════════════════════════════════════

__all__ = [
    "MONEY_FLOW_VARIABLES",
    "ALL_MONEY_FLOW_NAMES",
    "MoneyFlowFetcher",
]
