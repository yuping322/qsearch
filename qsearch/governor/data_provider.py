"""
data_provider.py — Factor Governor 数据提供适配器

懒加载包装现有的 qsearch.data.DataProvider，提供 Factor Governor 需要的统一数据接口。
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class GovernorDataProvider:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self._provider = None
        self._price_cache: dict[tuple[str, str, str], pd.DataFrame] = {}

    def _get_provider(self):
        if self._provider is None:
            try:
                from qsearch.data.provider import DataProvider

                self._provider = DataProvider(cache_dir=self.data_dir)
            except ImportError:
                logger.warning("Cannot import qsearch.data.provider, using mock mode")
                self._provider = None
        return self._provider

    def load_price_data(
        self, universe: str = "hs300", start_date: str = "2020-01-01", end_date: str = "2026-01-01"
    ) -> pd.DataFrame:
        """加载价格数据并合并 daily_basic / fundamental 字段。

        Returns DataFrame with OHLCV + derived fields + daily_basic
        (pb/pe/ps/pe_ttm/ps_ttm/total_mv/circ_mv/turnover_rate_f/volume_ratio)
        + fundamental fields (roe_waa/eps/bps) when available.
        """
        cache_key = (universe, start_date, end_date)
        if cache_key in self._price_cache:
            return self._price_cache[cache_key]

        provider = self._get_provider()
        if provider is not None:
            df = provider.load_price_data(universe, start_date, end_date)
            if df is not None and len(df) > 0:
                # Merge daily_basic & fundamental fields needed by seeded factors
                funda_fields = [
                    "pb", "pe", "ps", "pe_ttm", "ps_ttm",
                    "total_mv", "circ_mv", "turnover_rate_f", "volume_ratio",
                    "roe_waa", "eps", "bps",
                ]
                df = provider.load_fundamental_data(df, fields=funda_fields)
            self._price_cache[cache_key] = df
            return df
        result = self._mock_price_data(start_date, end_date, 300)
        self._price_cache[cache_key] = result
        return result

    def get_available_universes(self) -> list[str]:
        return ["hs300", "csi500", "csi1000", "csi2000", "sz50", "all_a"]

    def get_market_index_returns(self, pool: str, start: str, end: str) -> pd.Series:
        provider = self._get_provider()
        if provider is not None:
            df = provider.load_price_data(pool, start, end)
            if df is not None and len(df) > 0:
                if "returns" in df.columns:
                    daily_ret = df.groupby("trade_date")["returns"].mean()
                else:
                    daily_ret = df.groupby("trade_date")["pct_change"].mean() / 100.0
                daily_ret.index = pd.to_datetime(daily_ret.index)
                return daily_ret
        return pd.Series(dtype=float)

    def _mock_price_data(self, start: str, end: str, n_stocks: int) -> pd.DataFrame:
        dates = pd.date_range(start, end, freq="B")
        records = []
        for i in range(n_stocks):
            stock_code = f"{i:06d}"
            price = 10 + i * 0.5
            for d in dates:
                price *= 1 + np.random.normal(0.0005, 0.02)
                records.append({
                    "trade_date": d,
                    "stock_code": stock_code,
                    "open": price * (1 + np.random.normal(0, 0.005)),
                    "high": price * (1 + abs(np.random.normal(0, 0.01))),
                    "low": price * (1 - abs(np.random.normal(0, 0.01))),
                    "close": price,
                    "volume": np.random.lognormal(15, 1),
                    "amount": np.random.lognormal(18, 1),
                    "pct_change": np.random.normal(0, 2),
                    "vwap": price,
                    "returns": np.random.normal(0, 0.02),
                    "adv20": np.random.lognormal(15, 0.5),
                })
        return pd.DataFrame(records)
