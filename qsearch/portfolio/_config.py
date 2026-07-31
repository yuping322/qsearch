"""PortfolioConfig — 组合构建层配置 (已废弃 → 请使用 core/config/portfolio.py)

此文件保留向后兼容性, 新代码应该使用:
    from qsearch.core.config.portfolio import PortfolioConfig
"""
from __future__ import annotations

import logging
import warnings

from qsearch.core.config.portfolio import PortfolioConfig as _PortfolioConfig

warnings.warn(
    "qsearch.portfolio._config.PortfolioConfig 已废弃, "
    "请使用 qsearch.core.config.portfolio.PortfolioConfig. "
    "此 shim 将在未来版本中删除.",
    DeprecationWarning,
    stacklevel=2,
)

logger = logging.getLogger(__name__)

PortfolioConfig = _PortfolioConfig
