"""Tests for Phase 3: pre-qdata StagingDataProvider overlay & DynamicFieldCatalog."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsearch.core.field_registry import ALL_FIELDS
from qsearch.data import DynamicFieldCatalog, StagingDataProvider
from qsearch.engine.alt_data_screener import AltDataSourceSpec, AltFactorTransform
from qsearch.engine.ga.search import GASearch
from qsearch.lib.expression import parse_expression


def _make_base_market(n_dates: int = 40, n_stocks: int = 12, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-06", periods=n_dates)
    stocks = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    rows = []
    for s_idx, sym in enumerate(stocks):
        px = 10.0 + s_idx * 2.0
        for dt in dates:
            ret = rng.normal(0.0005, 0.015)
            px = max(1.0, px * (1.0 + ret))
            rows.append(
                {
                    "trade_date": dt,
                    "stock_code": sym,
                    "open": px * 0.999,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": 100000.0 + s_idx * 5000.0,
                    "amount": px * (100000.0 + s_idx * 5000.0),
                }
            )
    return pd.DataFrame(rows)


def test_staging_overlay_pit_aligns_without_mutating_ssot(tmp_path) -> None:
    base_df = _make_base_market(n_dates=30, n_stocks=10)
    dates = sorted(base_df["trade_date"].unique())
    syms = sorted(base_df["stock_code"].unique())

    # Include a Saturday announcement that must snap forward to Monday + after_close (+1d)
    sat = pd.Timestamp("2025-01-11")
    alt_rows = [
        {"date": sat, "symbol": syms[0], "score": 5.0},
        {"date": dates[5], "symbol": syms[1], "score": 2.5},
    ]
    alt_path = tmp_path / "alt_demo.parquet"
    pd.DataFrame(alt_rows).to_parquet(alt_path, index=False)

    orig_ssot = frozenset(ALL_FIELDS)
    spec = AltDataSourceSpec(
        name="altdemo",
        parquet_paths=(str(alt_path),),
        date_col="date",
        symbol_col="symbol",
        release_timing="t_plus_1",
        agg_rules={"score": "mean"},
        factors=(AltFactorTransform(name="alt_score_raw", value_col="score", op="raw", direction=1),),
    )

    provider = StagingDataProvider(overlay_sources=(spec,), strict=True)
    merged, catalog, report = provider.load_with_overlay(base_df=base_df)

    assert "altdemo_score" in merged.columns
    assert "altdemo_score" in catalog.staging_fields
    assert "altdemo_score" in catalog.to_prompt_text()
    assert report.statuses[0].accepted is True
    assert report.statuses[0].non_trading_day_rows_snapped_forward >= 1
    assert report.statuses[0].applied_shift_days == 1
    # Global SSOT must NEVER be mutated
    assert frozenset(ALL_FIELDS) == orig_ssot
    assert "altdemo_score" not in ALL_FIELDS

    # Saturday snaps forward to Monday (dates[5]=2025-01-13), +1d t_plus_1 shift -> dates[6]=2025-01-14
    s0 = merged[merged["stock_code"] == syms[0]].set_index("trade_date")["altdemo_score"]
    assert pd.isna(s0.loc[pd.Timestamp("2025-01-13")])
    assert s0.loc[pd.Timestamp("2025-01-14")] == pytest.approx(5.0)

    # Dynamic parsing & GA mining work end-to-end with staging column
    fn = parse_expression("rank(altdemo_score + close)", extra_fields=catalog.staging_fields)
    vals = fn(merged)
    assert len(vals) == len(merged)

    ga = GASearch(
        base_factors=["close", "altdemo_score"],
        population_size=8,
        n_generations=2,
        random_state=42,
        extra_fields=catalog.staging_fields,
    )
    res = ga.run(merged, holding_period=5, verbose=False)
    assert res.n_generations >= 1


def test_staging_overlay_rejects_available_ts_violation(tmp_path) -> None:
    base_df = _make_base_market(n_dates=25, n_stocks=8)
    dates = sorted(base_df["trade_date"].unique())
    syms = sorted(base_df["stock_code"].unique())

    bad_path = tmp_path / "alt_leaky.parquet"
    pd.DataFrame(
        [
            {"date": dates[3], "available_ts": dates[6], "symbol": syms[0], "score": 9.9},
        ]
    ).to_parquet(bad_path, index=False)

    spec = AltDataSourceSpec(
        name="leaky",
        parquet_paths=(str(bad_path),),
        date_col="date",
        symbol_col="symbol",
        available_ts_col="available_ts",
        release_timing="after_close",
        agg_rules={"score": "mean"},
    )

    strict_provider = StagingDataProvider(overlay_sources=(spec,), strict=True)
    with pytest.raises(ValueError, match="available_ts violation"):
        strict_provider.load_with_overlay(base_df=base_df)

    lenient_provider = StagingDataProvider(overlay_sources=(spec,), strict=False)
    merged, catalog, report = lenient_provider.load_with_overlay(base_df=base_df)
    assert "leaky_score" not in merged.columns
    assert "leaky_score" not in catalog.staging_fields
    assert report.rejected_datasets == ("leaky",)


def test_screen_before_mining_emits_promotion_proposal(tmp_path) -> None:
    base_df = _make_base_market(n_dates=30, n_stocks=12)
    dates = sorted(base_df["trade_date"].unique())
    syms = sorted(base_df["stock_code"].unique())
    alt_path = tmp_path / "alt_screen.parquet"
    pd.DataFrame(
        [
            {"date": dt, "symbol": sym, "sig": float(i)}
            for dt in dates
            for i, sym in enumerate(syms)
        ]
    ).to_parquet(alt_path, index=False)

    spec = AltDataSourceSpec(
        name="altscreen",
        parquet_paths=(str(alt_path),),
        date_col="date",
        symbol_col="symbol",
        release_timing="after_close",
        agg_rules={"sig": "mean"},
        factors=(AltFactorTransform(name="alt_sig_raw", value_col="sig", op="raw", direction=1),),
    )
    provider = StagingDataProvider(overlay_sources=(spec,))
    results, proposal = provider.screen_before_mining(base_df)
    assert len(results) == 1
    assert proposal["schema_version"] == "qdata_promotion_proposal/1.0"
    assert isinstance(proposal["promoted_datasets"], list)
    assert isinstance(proposal["promoted_factors"], list)
    assert isinstance(proposal["rejected_factors"], list)
    assert DynamicFieldCatalog.from_base_and_staging(["x"]).all_fields >= {"close", "x"}
