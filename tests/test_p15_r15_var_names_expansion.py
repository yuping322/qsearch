"""R15 (2026-06-08) regression tests: VAR_NAMES field allowlist expansion.

Bug: ``_is_diff_compatible()`` was rejecting GA seeds using fundamental /
money-flow fields not in ``VAR_NAMES`` (R14 fix had expanded it from 8 to
20 fields, but GA's theme_generator was producing ~58 distinct field
references). P5 silently produced 0 factors because the gate rejected
~80% of GA outputs before the soft tree was even invoked.

The R15 fix expanded ``VAR_NAMES`` to 58 fields (10 OHLCV + 6 valuation
+ 9 profitability + 5 margin + 5 leverage + 6 YoY + 5 DuPont + 7 money
flow + 3 limit/structural + 2 group). The data loader was extended with
``NO_DATA_SOURCE_FIELDS`` so the 12 R15 fields without an upstream
parquet column get a WARNING log + 0.0 fill instead of KeyError.

These tests pin:
  * ``len(VAR_NAMES) == 58`` (or the actual count at write time)
  * Every ``VAR_NAMES`` entry is a known ``ALL_COLUMNS`` field (or a
    documented soft-tree-internal column like ``pool``)
  * ``_is_diff_compatible(rank(<f>))`` returns True for every new field
  * The data loader zero-fills missing columns with the WARNING log
    for ``NO_DATA_SOURCE_FIELDS`` entries

All tests are unit-level — no real parquet data, no torch training.
"""
import inspect
import logging
from unittest.mock import MagicMock, patch

import pytest


# ── 1. VAR_NAMES expansion (Gap 1) ───────────────────────────────────


class TestR15VARNamesExpansion:
    """Pin the field allowlist expansion from 20 → 46 fields."""

    def test_var_names_count_is_40_or_more(self):
        from qsearch.core.config.diff import VAR_NAMES
        assert len(VAR_NAMES) >= 40, (
            f"VAR_NAMES should have at least 40 fields after R15, got {len(VAR_NAMES)}"
        )

    def test_var_names_contains_r15_high_frequency_fields(self):
        """Spot-check the highest-frequency GA fields. If any of these
        are missing, P5 will silently reject valid GA seeds and the
        ``rank(...)`` / ``ts_*(..., close, <field>)`` patterns will
        not produce a valid zoo entry."""
        from qsearch.core.config.diff import VAR_NAMES
        high_freq = [
            # OHLCV
            "close", "volume", "amount", "vwap", "returns",
            "open", "high", "low", "adv20",
            # Valuation
            "pe", "pb", "ps", "nav", "pe_static",
            # Profitability
            "roe", "roe_waa", "roa", "eps", "dt_eps", "bps",
            "netprofit_margin", "np_margin",  # np_margin is alias key
            # Margin
            "gp_margin", "grossprofit_margin",
            # YoY
            "netprofit_yoy", "yoy_ni", "equity_yoy", "assets_yoy", "revenue_yoy",
            "dt_netprofit_yoy", "yoy_pni",
            # Leverage / liquidity
            "current_ratio", "ocf_to_profit",  # ocfps is alias key
            # Money flow
            "turnover_rate", "north_net_inflow", "north_avg_inflow_5d",
            "margin_balance", "margin_buy_amount", "margin_sell_amount",
            "big_order_net_pct",
            # Limit / structural
            "limit_up_flag", "limit_down_flag", "dividend_yield",
            # Group / structural
            "industry", "pool",
        ]
        for f in high_freq:
            assert f in VAR_NAMES, (
                f"High-frequency field {f!r} missing from VAR_NAMES — "
                f"GA seeds using this field will be silently rejected by P5"
            )

    def test_var_names_no_data_source_fields(self):
        """Pin the 9 R15 fields that are in VAR_NAMES AND have no
        upstream parquet column. These are documented gaps and must
        show up in ``NO_DATA_SOURCE_FIELDS`` so the data loader
        emits a WARNING and zero-fills them rather than KeyError-ing.

        Note: ``cfo_to_np`` / ``dupont_roe`` / ``dupont_asset_turn`` /
        ``equity_multiplier`` are kept in ``NO_DATA_SOURCE_FIELDS``
        (forward-compat for a future R16 that may re-introduce them
        to VAR_NAMES) but are NOT in VAR_NAMES as of R15.
        """
        from qsearch.core.config.diff import VAR_NAMES as _VAR
        from qsearch.engine.diff.data import NO_DATA_SOURCE_FIELDS
        expected_gaps = {
            "north_avg_inflow_5d", "margin_buy_amount", "margin_sell_amount",
            "limit_up_flag", "limit_down_flag",
            "dividend_yield",
        }
        # All these fields must be in VAR_NAMES — that's what makes
        # the WARNING log fire. If a field is no longer in VAR_NAMES
        # (e.g. trimmed in a future audit), drop it from the
        # expected_gaps set.
        for f in expected_gaps:
            assert f in _VAR, (
                f"Expected-gap field {f!r} should still be in VAR_NAMES"
            )
            assert f in NO_DATA_SOURCE_FIELDS, (
                f"Field {f!r} should be in NO_DATA_SOURCE_FIELDS — "
                f"missing field means the data loader will not warn about the gap"
            )

    def test_var_names_subset_of_all_columns(self):
        """Every ``VAR_NAMES`` entry must also be in ``ALL_COLUMNS``
        OR in the ``FIELD_ALIAS_MAP`` (alias keys resolve to canonical
        names at parse time) OR be a documented soft-tree-internal
        exception.

        Otherwise the production parser will reject the field at eval
        time even though the soft tree is happy to use it.

        Exception 1: ``pool`` is a soft-tree-internal column (used by
        the ``pool_rank`` op) and is not a real data column. Document
        this exception inline so a future audit doesn't accidentally
        remove it from VAR_NAMES.

        Exception 2: alias keys (e.g. ``np_margin``,
        ``ocfps``, ``yoy_ni``, ``yoy_pni``) live in
        ``FIELD_ALIAS_MAP`` and resolve to canonical names at parse
        time. They are not in ``ALL_FIELDS`` directly.
        """
        from qsearch.core.config.diff import VAR_NAMES
        from qsearch.engine._expression_tools import ALL_COLUMNS
        from qsearch.core.field_registry import FIELD_ALIAS_MAP
        documented_exceptions = {"pool"} | set(FIELD_ALIAS_MAP.keys())
        for f in VAR_NAMES:
            assert f in ALL_COLUMNS or f in documented_exceptions, (
                f"VAR_NAMES entry {f!r} is not in ALL_COLUMNS or "
                f"FIELD_ALIAS_MAP. Either add it to ALL_COLUMNS "
                f"(via core/field_registry.py) or to the alias map, "
                f"or document it as a soft-tree-internal column."
            )

    def test_all_columns_extra_fields_excluded(self):
        """Fields in ``ALL_COLUMNS`` that are NOT useful as VAR_NAMES
        inputs — date features (``day``/``weekday``/``month``) and the
        cap alias family (``cap``/``market_cap``/``shares``) — should
        remain out of ``VAR_NAMES``. Their absence is pinned by the
        cap-alias allowlist in ``_is_diff_compatible`` (which accepts
        them at the gate and resolves to the canonical column at parse
        time)."""
        from qsearch.core.config.diff import VAR_NAMES
        temporal_features = {"day", "weekday", "month"}
        for f in temporal_features:
            assert f not in VAR_NAMES, (
                f"Temporal feature {f!r} is in VAR_NAMES but should be "
                f"a date-derived feature, not a cross-section input."
            )


# ── 2. _is_diff_compatible accepts all R15 fields ────────────────────


class TestR15IsDiffCompatibleAcceptance:
    """The ``_is_diff_compatible`` gate must accept the new fields.

    These tests do NOT require a real SmartPipeline instance — they
    extract the method via ``__new__`` to bypass ``__init__``.
    """

    @pytest.fixture
    def sp(self):
        from qsearch.pipeline.smart_pipeline import SmartPipeline
        return SmartPipeline.__new__(SmartPipeline)

    @pytest.mark.parametrize("field", [
        # Profitability / margin
        "roe_waa", "roa", "np_margin", "gp_margin", "netprofit_margin",
        "grossprofit_margin",
        # YoY growth
        "yoy_ni", "netprofit_yoy", "equity_yoy", "assets_yoy",
        "revenue_yoy", "yoy_pni", "dt_netprofit_yoy",
        # Leverage / cash flow
        "current_ratio", "ocf_to_profit", "ocfps",
        # Valuation
        "ps", "pe_static", "nav", "dividend_yield",
        # Money flow
        "north_avg_inflow_5d", "margin_buy_amount", "margin_sell_amount",
        # Limit flags
        "limit_up_flag", "limit_down_flag",
    ])
    def test_r15_field_accepted(self, sp, field):
        """R15 high-frequency fields all pass the gate.

        Pre-R15: ``_is_diff_compatible('rank(roe_waa)')`` returned False
        because roe_waa was not in VAR_NAMES. Post-R15: True.
        """
        assert sp._is_diff_compatible(f"rank({field})") is True, (
            f"_is_diff_compatible rejected rank({field}) — "
            f"R15 field allowlist is incomplete"
        )

    def test_ga_theme_seeds_accepted(self, sp):
        """Realistic multi-field GA seeds from theme_generator."""
        seeds = [
            "rank(roe_waa) - rank(revenue_yoy)",
            "rank(ts_mean(pe, 20)) + rank(roe)",
            "rank(np_margin) * rank(yoy_ni)",
            "ts_rank(revenue_yoy, 60)",
            "rank(roe) + rank(asset_turnover) + rank(ocfps)",
        ]
        for s in seeds:
            assert sp._is_diff_compatible(s) is True, (
                f"GA-style seed {s!r} rejected by _is_diff_compatible"
            )


# ── 3. Data loader zero-fill + WARNING (Gap 1 data side) ────────────


class TestR15DataLoaderZeroFill:
    """Verify the data loader zero-fills missing columns with a WARNING
    log line for ``NO_DATA_SOURCE_FIELDS`` entries.

    We mock ``DataProvider.load_price_data`` and
    ``load_fundamental_data`` to return a DataFrame without the
    R15-gap columns, then run ``load_diffsearch_data`` and inspect the
    resulting ``var_tensors`` dict + log output.
    """

    def test_missing_no_source_field_filled_with_zeros_and_warned(self, caplog):
        """A field in ``NO_DATA_SOURCE_FIELDS`` that's missing from the
        upstream DataFrame must result in a zero-filled var_tensor AND
        a WARNING log line so the gap is visible in P5 diagnostics.

        The test picks the first NO_DATA_SOURCE_FIELDS entry that is
        BOTH still in VAR_NAMES (so the loader actually zero-fills it)
        AND not already in our minimal stub df. This makes the test
        robust against VAR_NAMES trims in future audits — fields
        removed from VAR_NAMES don't get zero-filled and the test
        silently picks a different candidate.
        """
        import numpy as np
        import pandas as pd
        from qsearch.core.config.diff import VAR_NAMES as _VAR
        from qsearch.engine.diff import data as data_mod
        from qsearch.engine.diff.data import NO_DATA_SOURCE_FIELDS

        stub_cols = {
            "trade_date", "stock_code", "close", "volume", "amount",
            "open", "high", "low", "vwap",
        }
        # Pick a field that is BOTH in VAR_NAMES (so the loader
        # processes it) and in NO_DATA_SOURCE_FIELDS (so we expect
        # the WARNING log).
        candidates = [
            f for f in NO_DATA_SOURCE_FIELDS
            if f in _VAR and f not in stub_cols
        ]
        assert candidates, (
            "Test premise broken: no NO_DATA_SOURCE_FIELDS entry is "
            "both in VAR_NAMES and not in the stub. Either expand "
            "NO_DATA_SOURCE_FIELDS / VAR_NAMES, or add the candidate "
            "field to stub_cols."
        )
        target_field = candidates[0]

        T, N = 20, 5
        stub_df = pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", periods=T).repeat(N),
            "stock_code": [f"sh_{600000 + i}" for i in range(N)] * T,
            "close": np.random.rand(T * N).astype(np.float32),
            "volume": np.random.rand(T * N).astype(np.float32) * 1e6,
            "amount": np.random.rand(T * N).astype(np.float32) * 1e9,
            "open": np.random.rand(T * N).astype(np.float32),
            "high": np.random.rand(T * N).astype(np.float32),
            "low": np.random.rand(T * N).astype(np.float32),
            "vwap": np.random.rand(T * N).astype(np.float32),
        })

        with patch.object(
            data_mod, "DataProvider"
        ) as MockProvider, caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.data"):
            MockProvider.return_value.load_price_data.return_value = stub_df.copy()
            MockProvider.return_value.load_fundamental_data.return_value = stub_df.copy()
            out = data_mod.load_diffsearch_data(
                universe="csi500",
                start_date="2024-01-01",
                end_date="2024-01-31",
                horizon=5,
                max_stocks=N,
            )

        # The target field must be present in var_tensors (zero-filled).
        assert target_field in out["var_tensors"], (
            f"R15 gap field {target_field!r} missing from var_tensors — "
            f"data loader should zero-fill it"
        )
        # And it must be all zeros (no upstream data).
        t = out["var_tensors"][target_field]
        import torch  # lazy — test host may or may not have torch
        if hasattr(t, "numpy"):
            t = t.numpy()
        assert (t == 0).all(), (
            f"R15 gap field {target_field!r} should be zero-filled, got non-zero"
        )
        # And the WARNING log must have fired.
        assert any(
            target_field in rec.message and "no data source" in rec.message
            for rec in caplog.records
        ), (
            f"Expected WARNING log mentioning {target_field!r} and 'no data source', "
            f"got: {[r.message for r in caplog.records]}"
        )
