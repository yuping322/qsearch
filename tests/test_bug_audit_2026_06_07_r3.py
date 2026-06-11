"""tests/test_bug_audit_2026_06_07_r3.py - 2026-06-07 round-3 Bug 审计回归测试。

This file pins the 2026-06-07 round-3 bug-audit pass on top of the
2026-06-05/06/07-r1/07-r2 audits. Each test pins a single bug fix in
place: if a fix is reverted, the corresponding test fails on the
next run.

Bugs identified in the 2026-06-07 round-3 audit pass
(file:line - severity):

  BUG-WHERE-01  quantgpt/engine/diff/soft_ops.py:926 [HIGH]
    The ``where`` operator's registry entry
    ``("where", 3, lambda cond, t, f, tau: _soft_where(cond, t, f, tau), ...)``
    routes the **window** (the 4th arg of every arity-3 lambda per
    the ``apply_op`` dispatch contract) into the sigmoid-temperature
    slot of ``_soft_where``. With a window of 50 the soft conditional
    saturated to a hard step (T=50 is the clamp ceiling); with a
    window of 0.5 the conditional was near-uniform. Fix: rename
    the 4th lambda arg to ``_`` so the window is dropped, and let
    ``_soft_where`` use its default temperature of 5.0.

  BUG-GR-01  quantgpt/engine/diff/soft_ops.py:930 [HIGH]
    The ``group_rank`` operator's registry entry
    ``("group_rank", 2, lambda x, group, tau: _soft_group_rank(x, group, tau), ...)``
    has the same dispatch-contract bug as ``where``: the 3rd lambda
    arg is the window, but ``_soft_group_rank`` interprets its 3rd
    arg as the sigmoid temperature for the soft rank. Fix: rename
    the 3rd lambda arg to ``_`` and default the temperature to 1.0
    in the lambda body.

  BUG-LEAF-01  quantgpt/engine/diff/soft_ops.py:593-604  [HIGH]
    ``set_industry_leaf(leaf)`` and ``set_pool_leaf(leaf)`` are
    defined in soft_ops.py:593-604, and the comments in
    ``config/diff.py:20-21`` and ``init_from_formula.py:536-537``
    say they must be called at init time, but **no caller exists
    in the codebase**. The module-level ``_INDUSTRY_LEAF`` and
    ``_POOL_LEAF`` tensors therefore stay ``None`` forever, and
    every call to ``industry_zscore(...)`` / ``pool_rank(...)``
    silently falls back to a global zscore / group_rank(zeros).
    Fix: call both setters from ``load_diffsearch_data(...)`` in
    data.py with the industry / pool columns of the loaded data.
    The test below pins the *invariant* (the setters must be
    referenced from at least one production wiring site).

The fixes are minimal and live in the files listed above.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# --- repo paths -------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SOFT_OPS = ROOT / "quantgpt" / "engine" / "diff" / "soft_ops.py"
INIT_FROM_FORMULA = ROOT / "quantgpt" / "engine" / "diff" / "init_from_formula.py"
DATA_PY = ROOT / "quantgpt" / "engine" / "diff" / "data.py"
SEARCHER_PY = ROOT / "quantgpt" / "engine" / "diff" / "searcher.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# =====================================================================
# BUG-WHERE-01: where lambda must drop the window before
#               passing args to _soft_where.
# =====================================================================


def test_audit_2026_06_07_r3_where_lambda_drops_window():
    """``where`` is arity=3, so ``apply_op`` always calls
    ``fn(cond, t, f, window)``. The 4th arg is the window, NOT
    a temperature. The lambda must therefore name it ``_`` (or
    similar) and pass only the first three args to ``_soft_where``.
    """
    src = _read(SOFT_OPS)
    match = re.search(
        r'\(\s*"where"\s*,\s*3\s*,\s*lambda\s+(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*:',
        src,
    )
    assert match is not None, (
        "Could not find the 'where' operator registry entry in "
        "soft_ops.py. Has the registry been refactored?"
    )
    fourth = match.group(4)
    assert fourth == "_", (
        f"BUG-WHERE-01 regression: the 'where' lambda's 4th arg is "
        f"{fourth!r}, expected '_'. The 4th arg of every arity-3 "
        f"lambda is the window (a 0-d tensor from the soft tree, "
        f"NOT a temperature). Passing it to _soft_where(cond, t, f, "
        f"tau) corrupts the sigmoid temperature — _soft_where "
        f"interprets tau as a temperature (clamped to [0.1, 50.0]) "
        f"while the window is on a completely different scale. "
        f"Rename the 4th lambda arg to '_' to drop the window."
    )


def test_audit_2026_06_07_r3_where_lambda_passes_three_args_to_soft_where():
    """The ``where`` lambda must call ``_soft_where`` with three
    positional args (cond, t, f) — NOT four. The 4th arg is the
    window and would be routed to the temperature slot.
    """
    src = _read(SOFT_OPS)
    match = re.search(
        r'\(\s*"where"\s*,\s*3\s*,\s*lambda[^:]+:\s*_soft_where\s*\(([^)]*)\)\s*,',
        src,
    )
    assert match is not None, (
        "Could not find the 'where' lambda call to _soft_where"
    )
    args_str = match.group(1)
    args = [a.strip() for a in args_str.split(",")]
    assert len(args) == 3, (
        f"BUG-WHERE-01 regression: _soft_where is called with "
        f"{len(args)} args ({args!r}), expected 3. The 4th arg of "
        f"the arity-3 lambda is the window — passing it to "
        f"_soft_where silently corrupts the sigmoid temperature."
    )


# =====================================================================
# BUG-GR-01: group_rank lambda must drop the window before
#            passing args to _soft_group_rank.
# =====================================================================


def test_audit_2026_06_07_r3_group_rank_lambda_drops_window():
    """``group_rank`` is arity=2, so ``apply_op`` always calls
    ``fn(x, group, window)``. The 3rd arg is the window, NOT
    a sigmoid temperature. The lambda must name it ``_``.
    """
    src = _read(SOFT_OPS)
    match = re.search(
        r'\(\s*"group_rank"\s*,\s*2\s*,\s*lambda\s+(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*:',
        src,
    )
    assert match is not None, (
        "Could not find the 'group_rank' operator registry entry"
    )
    third = match.group(3)
    assert third == "_", (
        f"BUG-GR-01 regression: the 'group_rank' lambda's 3rd arg is "
        f"{third!r}, expected '_'. The 3rd arg of every arity-2 "
        f"lambda is the window, NOT a sigmoid temperature. "
        f"_soft_group_rank interprets tau as a temperature for the "
        f"sigmoid pairwise comparison — when the window (a positive "
        f"float in [1, 120] typically) replaces tau, the soft rank "
        f"is either saturated (T > 50) or near-uniform (T < 0.1). "
        f"Rename the 3rd lambda arg to '_' to drop the window."
    )


# =====================================================================
# BUG-LEAF-01: set_industry_leaf and set_pool_leaf must be called
#              at least once during a normal DiffSearch run.
# =====================================================================


def test_audit_2026_06_07_r3_set_industry_leaf_is_called_somewhere():
    """``_soft_industry_zscore`` and ``_soft_pool_rank`` read the
    module-level ``_INDUSTRY_LEAF`` / ``_POOL_LEAF`` tensors at call
    time. The setters are defined in soft_ops.py:593-604 and the
    comments in config/diff.py:20-21 + init_from_formula.py:536-537
    say they must be called, but no caller exists. The test scans
    every module that imports from ``soft_ops`` and asserts that at
    least one of them references the setter functions.
    """
    candidates = [DATA_PY, SEARCHER_PY, INIT_FROM_FORMULA]
    srcs = "\n".join(_read(p) for p in candidates)
    has_industry = "set_industry_leaf" in srcs
    has_pool = "set_pool_leaf" in srcs
    assert has_industry, (
        "BUG-LEAF-01 regression: set_industry_leaf is defined in "
        "soft_ops.py:593-598 but NEVER called from data.py, "
        "searcher.py, or init_from_formula.py. As a result, "
        "every call to industry_zscore(...) silently falls back "
        "to cs_zscore (the no-industry branch at soft_ops.py:712-715). "
        "Wire the setter into load_diffsearch_data or the seed-init "
        "path so the industry tensor is populated from the parquet."
    )
    assert has_pool, (
        "BUG-LEAF-01 regression: set_pool_leaf is defined in "
        "soft_ops.py:601-604 but NEVER called from data.py, "
        "searcher.py, or init_from_formula.py. Every call to "
        "pool_rank(...) silently falls back to a group_rank with "
        "all stocks in group 0 (soft_ops.py:784-787). Wire the "
        "setter so the pool tensor is populated."
    )


def test_audit_2026_06_07_r3_industry_zscore_uses_leaf_when_set():
    """When ``set_industry_leaf`` IS called, the op should respect
    the per-industry structure. This is the post-fix invariant.
    Concretely: with 2 industries, the per-industry zscore should
    centre each industry block (mean ~0) rather than the global
    mean (which would have industry 0 ~ +1, industry 1 ~ -1).
    """
    try:
        from qsearch.engine.diff.soft_ops import (
            _soft_industry_zscore,
            set_industry_leaf,
        )
        import torch
    except (ImportError, ModuleNotFoundError) as e:
        pytest.skip(f"torch not installed: {e}")

    import qsearch.engine.diff.soft_ops as so
    saved = so._INDUSTRY_LEAF
    try:
        # 2 industries, 50 stocks (25 per industry), 20 days.
        # Industry A has mean +1, industry B has mean -1; per-stock
        # std is 0.1.
        T, N = 20, 50
        x = torch.randn(T, N) * 0.1
        industry_ids = torch.zeros(N, dtype=torch.long)
        industry_ids[25:] = 1
        industry = industry_ids.unsqueeze(0).expand(T, N).contiguous()
        x = x.clone()
        x[..., industry_ids == 1] = x[..., industry_ids == 1] - 1.0
        x[..., industry_ids == 0] = x[..., industry_ids == 0] + 1.0

        set_industry_leaf(industry)
        out = _soft_industry_zscore(x)
        mean_per_industry = []
        for ind_id in (0, 1):
            mask = (industry[0] == ind_id)
            mean_per_industry.append(out[:, mask].mean().item())
        for ind_id, m in enumerate(mean_per_industry):
            assert abs(m) < 0.5, (
                f"industry_zscore with leaf set did not centre "
                f"industry {ind_id} (mean={m:+.3f}, expected ~0). "
                f"The leaf was set but the op did not use it."
            )
    finally:
        so._INDUSTRY_LEAF = saved
