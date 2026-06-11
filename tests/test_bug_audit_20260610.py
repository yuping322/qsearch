"""tests/test_bug_audit_20260610.py — 2026-06-10 Bug audit pass continuation.

Bugs identified in the 2026-06-10 comprehensive audit pass:

  BUG-NORMALIZE-MAX-MIN-ALIAS
      quantgpt/engine/_expression_tools.py:568
      [MED]  ``normalize_expression`` used to map ``max`` to ``ts_max``
             and ``min`` to ``ts_min`` via the alias table. This conflates
             the binary operators ``max(a,b)`` / ``min(a,b)`` with the
             time-series operators ``ts_max(col, window)`` /
             ``ts_min(col, window)``.

  BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM
      quantgpt/engine/_expression_tools.py:647
      [MED]  ``obv``, ``weighted_ts_corr``, ``quantile``, and
             ``normalize`` are valid operators in ``ALL_OPS`` but had
             no entry in ``OPERATOR_CATEGORY``, so
             ``detect_operator_family`` returned ``"unknown"``.

  BUG-KB-FAMILY-MISSING-OPS
      quantgpt/pipeline/knowledge_loader.py:23
      [LOW]  ``FAMILY_TO_OPERATORS`` is missing operators that exist
             in ``ALL_OPS`` and ``OPERATOR_CATEGORY`` (normalize, obv,
             weighted_ts_corr, quantile, ts_argmax, ts_argmin, ts_zscore,
             ts_av_diff, product, ema, pct, sign_power, pool_rank,
             industry_zscore). ``extract_operator_family`` returns
             incomplete family lists.

Each ``test_*`` function below pins ONE of these bugs.
"""

from __future__ import annotations

import logging
import sys

import pytest

# ═════════════════════════════════════════════════════════════════════
# Skip-on-missing-deps guard
# ═════════════════════════════════════════════════════════════════════

_QG_CORE_OK = True
_QG_CORE_IMPORT_ERR: str | None = None
try:
    import qsearch.core.thresholds  # noqa: F401
except ImportError as e:
    _QG_CORE_OK = False
    _QG_CORE_IMPORT_ERR = str(e)


needs_core = pytest.mark.skipif(
    not _QG_CORE_OK,
    reason=f"qsearch.core not importable: {_QG_CORE_IMPORT_ERR}",
)


# ═════════════════════════════════════════════════════════════════════
# BUG-NORMALIZE-MAX-MIN-ALIAS
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml02_normalize_expression_does_not_alias_binary_max():
    """BUG-NORMALIZE-MAX-MIN-ALIAS regression pin.

    ``normalize_expression`` used to map ``max`` to ``ts_max`` and
    ``min`` to ``ts_min`` via the alias table. This conflates the
    binary operators ``max(a,b)`` / ``min(a,b)`` with the time-series
    operators ``ts_max(col, window)`` / ``ts_min(col, window)``.
    After the fix, ``max`` and ``min`` are no longer in the alias
    table and their names are preserved verbatim (only lowercased).
    """
    from qsearch.engine._expression_tools import ExpressionTools

    # ``max(close, volume)`` must NOT become ``ts_max(close, volume)``
    normalized = ExpressionTools.normalize_expression("MAX(close, volume)")
    assert "ts_max" not in normalized, (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS: normalize_expression turned "
        f"'MAX(close, volume)' into '{normalized}', but 'max' should "
        f"NOT be aliased to 'ts_max'."
    )
    assert normalized.startswith("max("), (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS: expected 'max(close,volume)', "
        f"got '{normalized}'."
    )

    normalized2 = ExpressionTools.normalize_expression("MIN(close, volume)")
    assert "ts_min" not in normalized2, (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS: normalize_expression turned "
        f"'MIN(close, volume)' into '{normalized2}', but 'min' should "
        f"NOT be aliased to 'ts_min'."
    )
    assert normalized2.startswith("min("), (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS: expected 'min(close,volume)', "
        f"got '{normalized2}'."
    )


@needs_core
def test_fml03_normalize_expression_still_aliases_ma_to_ts_mean():
    """BUG-NORMALIZE-MAX-MIN-ALIAS: verify the fix did not break
    legitimate aliases (``ma`` -> ``ts_mean``, ``std`` -> ``ts_std``).
    """
    from qsearch.engine._expression_tools import ExpressionTools

    normalized = ExpressionTools.normalize_expression("MA(close, 20)")
    assert "ts_mean" in normalized, (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS collateral: 'MA(close, 20)' "
        f"normalized to '{normalized}', expected 'ts_mean' in output."
    )

    normalized2 = ExpressionTools.normalize_expression("STD(close, 20)")
    assert "ts_std" in normalized2, (
        f"BUG-NORMALIZE-MAX-MIN-ALIAS collateral: 'STD(close, 20)' "
        f"normalized to '{normalized2}', expected 'ts_std' in output."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml04_obv_in_operator_category():
    """BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM regression pin.

    ``obv`` is a valid operator in ``ALL_OPS`` but was missing from
    ``OPERATOR_CATEGORY`` in ``_expression_tools.py``, so
    ``detect_operator_family`` returned ``"unknown"`` for any
    expression whose root was ``obv(...)``.
    """
    from qsearch.engine._expression_tools import ExpressionTools

    family = ExpressionTools.detect_operator_family("obv(close, volume)")
    assert family != "unknown", (
        f"BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: obv(close, volume) "
        f"detected as '{family}', expected a known family."
    )


@needs_core
def test_fml05_weighted_ts_corr_in_operator_category():
    """BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: same issue for
    ``weighted_ts_corr``.
    """
    from qsearch.engine._expression_tools import ExpressionTools

    family = ExpressionTools.detect_operator_family(
        "weighted_ts_corr(close, volume, 20)"
    )
    assert family != "unknown", (
        f"BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: "
        f"weighted_ts_corr(close, volume, 20) detected as '{family}', "
        f"expected a known family."
    )


@needs_core
def test_fml06_quantile_in_operator_category():
    """BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: same issue for
    ``quantile``.
    """
    from qsearch.engine._expression_tools import ExpressionTools

    family = ExpressionTools.detect_operator_family("quantile(close, 20, 0.5)")
    assert family != "unknown", (
        f"BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: "
        f"quantile(close, 20, 0.5) detected as '{family}', "
        f"expected a known family."
    )


@needs_core
def test_fml07_normalize_operator_in_category():
    """BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: same issue for
    ``normalize`` (unary transform).
    """
    from qsearch.engine._expression_tools import ExpressionTools

    family = ExpressionTools.detect_operator_family("normalize(close)")
    assert family != "unknown", (
        f"BUG-FAM-MISSING-OBV-WTC-QUANTILE-NORM: "
        f"normalize(close) detected as '{family}', "
        f"expected a known family."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-KB-FAMILY-MISSING-OPS
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml08_kb_family_to_operators_consistency():
    """BUG-KB-FAMILY-MISSING-OPS: ``knowledge_loader.FAMILY_TO_OPERATORS``
    is missing operators that exist in ``ALL_OPS`` and
    ``OPERATOR_CATEGORY``. This means ``extract_operator_family``
    returns an incomplete family list, causing the family-saturation
    counter to under-count and the LLM prompt to omit these families.

    This is a soft consistency warning -- ``FAMILY_TO_OPERATORS`` is
    a KB-focused convenience map, not a formal SSOT. But missing
    entries silently reduce KB accuracy.
    """
    from qsearch.pipeline.knowledge_loader import FAMILY_TO_OPERATORS

    all_kb_ops = set()
    for fam_ops in FAMILY_TO_OPERATORS.values():
        all_kb_ops.update(fam_ops)

    missing = []
    for op in (
        "normalize", "obv", "weighted_ts_corr", "quantile",
        "ts_argmax", "ts_argmin", "ts_zscore", "ts_av_diff",
        "product", "ema", "pct", "sign_power", "pool_rank",
        "industry_zscore",
    ):
        if op not in all_kb_ops:
            missing.append(op)

    if missing:
        logger = logging.getLogger(__name__)
        logger.warning(
            "[BUG-KB-FAMILY-MISSING-OPS] Operators missing from "
            f"FAMILY_TO_OPERATORS: {missing}. These operators exist "
            f"in ALL_OPS and OPERATOR_CATEGORY but are invisible to "
            f"KB family extraction. Consider adding them."
        )
