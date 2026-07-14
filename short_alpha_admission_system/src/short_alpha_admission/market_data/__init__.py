"""Canonical, read-only market-data access for admission runs."""

from .contracts import DataContractError, DataRequest, DatasetContract
from .local_tushare import LocalTushareProvider
from .provider import MarketDataProvider
from .runtime import local_provider_from_config

__all__ = [
    "DataContractError",
    "DataRequest",
    "DatasetContract",
    "LocalTushareProvider",
    "MarketDataProvider",
    "local_provider_from_config",
]
