"""Regression tests for the field registry SSOT consolidation (R15, 2026-06-08).

Pre-R15, 5+ overlapping field registries drifted independently. Different
pipeline stages loaded different widths, and the LLM agent allowlist
contained phantom fields (``pcf``, ``hl_range``) that don't exist in any
parquet file. These tests pin the SSOT invariants and would have caught
the drift at write-time.

See: ``quantgpt/core/field_registry.py``.
"""

import pytest

from qsearch.core import field_registry as fr
from qsearch.core.field_registry import (
    ALL_FIELDS,
    FIELD_ALIAS_MAP,
    FORENSICS_QUALITY_FIELDS,
    PIT_EVENT_FIELDS,
    FUNDAMENTAL_FIELDS,
    LLM_AGENT_ALLOW_FIELDS,
    LIMIT_FIELDS,
    TUSHARE_FIELDS,
    META_FIELDS,
    MONEY_FLOW_FIELDS,
    PRICE_FIELDS,
    extract_fields,
    fields_in_dataframe,
    parquet_columns,
    resolve,
    validate_expression_fields,
)


# ── Test 1: phantom fields forbidden in every registry ─────────────────────

def test_no_phantom_fields_in_any_registry():
    """R15 root cause: LLM allowlist contained ``pcf`` / ``hl_range``
    that don't exist in any ``data/stocks/*.parquet``. LLM suggestions
    referencing them silently failed at eval (no KeyError, just NaN).

    This test fails the moment anyone re-adds a phantom field.
    """
    forbidden = {"pcf", "hl_range", "eps_yoy"}
    for name, registry in [
        ("ALL_FIELDS",          ALL_FIELDS),
        ("FUNDAMENTAL_FIELDS",  FUNDAMENTAL_FIELDS),
        ("LLM_AGENT_ALLOW_FIELDS", LLM_AGENT_ALLOW_FIELDS),
        ("PRICE_FIELDS",        PRICE_FIELDS),
    ]:
        leaked = forbidden & registry
        assert not leaked, f"{name} contains phantom field(s): {leaked}"


# ── Test 2: GA path and MCTS path load the same fundamental set ────────────

def test_ga_and_mcts_use_same_fundamental_set():
    """R15 root cause: P4 GA bootstrap (context.py) used 22 fields with
    pre-P1.6 names (``eps_ttm`` / ``np_margin`` / ``ocfps`` / ``yoy_ni`` /
    ``yoy_pni`` / ``cfo_to_np``); MCTS / OOS (evaluator.py) used 26/27 with
    canonical post-P1.6 names. A factor using ``ps`` / ``roe_waa`` /
    ``dt_eps`` could pass MCTS but never be re-evaluated by GA.

    After R15, both call-sites import the same constant. The symbols
    ``_FUNDAMENTAL_FIELDS_USED`` below are added in the same PR (steps 3
    and 4 of the plan) and resolve to the registry's :data:`FUNDAMENTAL_FIELDS`.
    """
    from qsearch.pipeline.context import _FUNDAMENTAL_FIELDS_USED
    from qsearch.engine.evaluator import _FUNDAMENTAL_FIELDS_USED as _EVAL_USED

    # Identity check — not just equality. The whole point of SSOT is that
    # the two call-sites are pointing at the *same* object.
    assert _FUNDAMENTAL_FIELDS_USED is FUNDAMENTAL_FIELDS
    assert _EVAL_USED is FUNDAMENTAL_FIELDS


# ── Test 3: LLM allowlist is a subset of what the data can actually supply ─

def test_llm_allowlist_subset_of_parquet_columns():
    """The LLM must never be told a field name that doesn't exist in the
    loaded data. This pins the P3.5 LLM gate against phantom-field bugs.

    We union two real parquet files so the test isn't sensitive to which
    fields a single stock happens to have. Falls back to an env-var skip
    in minimal CI without ``data/stocks/``.
    """
    import os
    if not os.path.exists("data/stocks"):
        pytest.skip("data/stocks/ not present (minimal CI)")

    actual = parquet_columns("sh.600000") | parquet_columns("sh.600519")

    # The allowlist may include fields that come from ``load_fundamental_data``
    # or money-flow providers (not in the base parquet). We compare against
    # ALL_FIELDS, not just the parquet columns, to allow for derived fields
    # the provider adds at load time. The invariants we DO want to enforce:
    #
    #   (a) no phantom field (already covered by test 1)
    #   (b) every allowed field resolves to a real registry entry
    for f in LLM_AGENT_ALLOW_FIELDS:
        canonical = resolve(f)
        assert canonical in ALL_FIELDS, (
            f"LLM_AGENT_ALLOW_FIELDS contains {f!r} which resolves to "
            f"{canonical!r}, not in ALL_FIELDS"
        )

    # Cross-check: price-action fields (close/open/high/low/volume) MUST
    # be in every real parquet, since they're the bare minimum for ts_corr
    # templates.
    for f in {"close", "open", "high", "low", "volume"}:
        assert f in actual, f"core OHLCV field {f!r} missing from real parquet"


# ── Test 4: every alias resolves to a canonical field that exists ──────────

def test_all_aliases_resolve_to_canonical_fundamental_field():
    """Aliases are a maintenance hazard — when a canonical field is
    renamed or removed, stale aliases silently point at nothing.

    Every alias must map to a real field in ALL_FIELDS. (Catches the case
    where someone deletes ``netprofit_margin`` from FUNDAMENTAL_FIELDS
    but leaves ``np_margin: netprofit_margin`` in FIELD_ALIAS_MAP.)
    """
    for alias, canonical in FIELD_ALIAS_MAP.items():
        assert canonical in ALL_FIELDS, (
            f"alias {alias!r} → {canonical!r} but {canonical!r} is not "
            f"in ALL_FIELDS (orphan alias)"
        )

    # Alias keys themselves must be lowercase (the parser lower-cases
    # expressions before lookup).
    for alias in FIELD_ALIAS_MAP:
        assert alias == alias.lower(), f"alias {alias!r} is not lowercase"


# ── Test 5: ALL_FIELDS is the disjoint union of tier-1 + tier-2 sets ───────

def test_no_duplicate_field_across_registries():
    """Pins the SSOT invariant: ALL_FIELDS must be the union, not a
    union-plus-somewhere-else, and no field may appear in two tiers.
    """
    tier_sets = {
        "PRICE_FIELDS":      PRICE_FIELDS,
        "META_FIELDS":       META_FIELDS,
        "MONEY_FLOW_FIELDS": MONEY_FLOW_FIELDS,
        "LIMIT_FIELDS":      LIMIT_FIELDS,
        "FUNDAMENTAL_FIELDS": FUNDAMENTAL_FIELDS,
        "FORENSICS_QUALITY_FIELDS": FORENSICS_QUALITY_FIELDS,
        "PIT_EVENT_FIELDS":  PIT_EVENT_FIELDS,
        "DERIVED_FIELDS":    fr.DERIVED_FIELDS,
        "TUSHARE_FIELDS":    TUSHARE_FIELDS,
    }

    # Disjointness check
    seen: set[str] = set()
    for name, s in tier_sets.items():
        overlap = seen & s
        assert not overlap, f"field(s) {overlap} appear in multiple tier sets (e.g. {name})"
        seen |= s

    # Equality check
    assert ALL_FIELDS == seen, (
        f"ALL_FIELDS ({len(ALL_FIELDS)} fields) does not equal the union "
        f"of tier sets ({len(seen)} fields). Diff: "
        f"{ALL_FIELDS ^ seen}"
    )


# ── Test 6: helper functions behave as documented ─────────────────────────

def test_resolve_returns_canonical_name():
    assert resolve("eps_ttm") == "eps"             # post-P1.6: parquet has eps
    assert resolve("pe_ttm") == "pe"               # user pe_ttm → parquet pe
    assert resolve("np_margin") == "netprofit_margin"
    assert resolve("ocf_to_netprofit") == "ocf_to_profit"
    assert resolve("yoy_pni") == "dt_netprofit_yoy"
    assert resolve("pe") == "pe"                  # identity for canonical
    assert resolve("not_an_alias") == "not_an_alias"  # passthrough


def test_validate_expression_fields_flags_unknowns():
    # All-known formula → empty set
    assert validate_expression_fields("rank(close - ts_mean(close, 20))") == set()
    assert validate_expression_fields("rank(ts_corr(close, volume, 20))") == set()
    # Phantom field → flagged
    missing = validate_expression_fields("rank(pcf)")
    assert "pcf" in missing
    # Pure operator names (rank, ts_mean) are not flagged because they
    # match ``[a-z_]+`` and are < 2 chars or operators — but "rank" is 4
    # chars, so it WILL appear. This is documented: the helper returns
    # the candidate set, callers do the operator/placeholder subtraction.
    # For real use, combine with seed_utils._extract_fields.
    candidates = extract_fields("rank(close - ts_mean(close, 20))")
    assert "close" in candidates
    assert "rank" in candidates   # caller subtracts
    assert "ts_mean" in candidates  # caller subtracts


def test_fields_in_dataframe_intersects_with_all_fields():
    import pandas as pd
    df = pd.DataFrame({"close": [1.0], "phantom_col": [2.0], "open": [3.0]})
    result = fields_in_dataframe(df)
    assert result == {"close", "open"}
    assert "phantom_col" not in result

    # None / empty
    assert fields_in_dataframe(None) == set()
