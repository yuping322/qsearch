"""Operator coverage map — DEPRECATED SHIM

This module is deprecated. The canonical implementation has moved to
``qsearch.lib._coverage`` (see ADR-0005).

New code should import from ``qsearch.lib._coverage`` directly:
    from qsearch.lib._coverage import OperatorCoverageMap, PairStats
"""

from qsearch.lib._coverage import OperatorCoverageMap, PairStats  # noqa: F401

import warnings
warnings.warn(
    "qsearch.services.online.coverage is deprecated; import from qsearch.lib._coverage instead",
    DeprecationWarning,
    stacklevel=2,
)
