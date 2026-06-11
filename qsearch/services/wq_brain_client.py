"""Backward-compat re-export shell.

Forwards to the canonical implementation in :mod:`qsearch.wq.client`.
Older imports of ``qsearch.services.wq_brain_client`` keep working.
"""
import logging  # noqa: F401  (re-exported for backward-compat)
import os  # noqa: F401  (re-exported for backward-compat)
import time  # noqa: F401  (re-exported for backward-compat)
from typing import Callable  # noqa: F401  (re-exported for backward-compat)

import requests  # noqa: F401  (re-exported for backward-compat)
from qsearch.wq.client import (  # noqa: F401
    API_BASE,
    SUBMIT_THRESHOLDS,
    WQBrainClient,
    configured_accounts,
    get_client,
    is_configured,
    logger,
)
from requests.adapters import HTTPAdapter  # noqa: F401  (re-exported for backward-compat)
from urllib3.util.retry import Retry  # noqa: F401  (re-exported for backward-compat)

__all__ = [
    "API_BASE",
    "Callable",
    "HTTPAdapter",
    "Retry",
    "SUBMIT_THRESHOLDS",
    "WQBrainClient",
    "configured_accounts",
    "get_client",
    "is_configured",
    "logger",
    "logging",
    "os",
    "requests",
    "time",
]
