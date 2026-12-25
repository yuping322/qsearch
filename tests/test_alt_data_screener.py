"""Tests for QSearch lightweight PIT alternative-data screening engine & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qsearch.engine.alt_data_screener import (
    AltDataSourceSpec,
    AltFactorTransform,
    AltScreenConfig,
    align_alt_data_pit,
    build_default_main_pool_anchors,
    format_screen_summary_markdown,
    load_market_wide_panels,
    normalize_symbol,
    screen_alt_datasets,
)
from scripts.screen_alt_parquet import main as cli_main


def _make_synthetic_market_parquet(
    tmp_path: Path,
    *,
    n_dates: int = 120,
    n_assets: int = 60,
    seed: int = 20261225,
) -> tuple[Path, dict[str, pd.DataFrame], pd.DataFrame]:
    """Create a deterministic market daily parquet and latent orthogonal alpha signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_dates)
    symbols = [f"{i:06d}.SZ" for i in range(1, n_assets + 1)]

    # Latent persistent orthogonal alpha signal (AR(1) with phi=0.92)
    alpha = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(n_dates):
        if t == 0:
            alpha[t] = rng.normal(0.0, 1.0, n_assets)
        else:
            alpha[t] = 0.92 * alpha[t - 1] + rng.normal(0.0, 0.39, n_assets)

    # Strict causal return: alpha[t-2] drives open[t] -> open[t+1]
    daily_ret = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(2, n_dates):
        daily_ret[t] = 0.0025 * alpha[t - 2] + rng.normal(0.0, 0.016, n_assets)

    close_arr = 15.0 * np.exp(np.cumsum(daily_ret, axis=0))
    open_arr = close_arr * (1.0 + rng.normal(0.0, 0.001, size=close_arr.shape))
    vol_arr = rng.uniform(1e6, 5e6, size=close_arr.shape)
    amt_arr = close_arr * vol_arr

    rows = []
    for ti, dt in enumerate(dates):
        for si, sym in enumerate(symbols):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "open": float(open_arr[ti, si]),
                    "high": float(max(open_arr[ti, si], close_arr[ti, si]) * 1.01),
                    "low": float(min(open_arr[ti, si], close_arr[ti, si]) * 0.99),
                    "close": float(close_arr[ti, si]),
                    "volume": float(vol_arr[ti, si]),
                    "amount": float(amt_arr[ti, si]),
                }
            )
    mkt_path = tmp_path / "stock_daily.parquet"
    pd.DataFrame(rows).to_parquet(mkt_path, index=False)

    panels = load_market_wide_panels(str(mkt_path))
    alpha_wide = pd.DataFrame(alpha, index=dates, columns=symbols)
    return mkt_path, panels, alpha_wide


def test_normalize_symbol_formats() -> None:
    s = pd.Series(["000001.SZ", "sz000001", "1", "600000", "sh600000", "830799"])
    out = normalize_symbol(s).tolist()
    assert out == [
        "000001.SZ",
        "000001.SZ",
        "000001.SZ",
        "600000.SH",
        "600000.SH",
        "830799.BJ",
    ]


def test_multi_row_aggregation_and_non_trading_day_forward_snap(tmp_path: Path) -> None:
    _, panels, _ = _make_synthetic_market_parquet(tmp_path, n_dates=40, n_assets=25)
    dates = panels["close"].index
    # Pick a Saturday between dates[5] and dates[10]
    weekend_dt = next(
        d for d in pd.date_range(dates[2], dates[15], freq="D") if d.weekday() == 5
    )
    next_td = dates[dates >= weekend_dt][0]

    alt_df = pd.DataFrame(
        [
            {"date": dates[3], "symbol": "000001", "net_amount": 100.0},
            {"date": dates[3], "symbol": "000001.SZ", "net_amount": 250.0},
            {"date": weekend_dt, "symbol": "000002.SZ", "net_amount": 500.0},
        ]
    )
    alt_path = tmp_path / "alt_dup.parquet"
    alt_df.to_parquet(alt_path, index=False)

    spec = AltDataSourceSpec(
        name="dup_event",
        parquet_paths=(str(alt_path),),
        agg_rules={"net_amount": "sum"},
    )
    wide, meta = align_alt_data_pit(spec, panels)
    assert meta["duplicate_key_rows_aggregated"] == 1
    assert meta["non_trading_day_rows_snapped_forward"] == 1
    assert wide["net_amount"].loc[dates[3], "000001.SZ"] == pytest.approx(350.0)
    assert wide["net_amount"].loc[next_td, "000002.SZ"] == pytest.approx(500.0)


def test_available_ts_violation_rejected(tmp_path: Path) -> None:
    _, panels, alpha_wide = _make_synthetic_market_parquet(tmp_path, n_dates=80, n_assets=40)
    long_alt = alpha_wide.stack().rename("sig").reset_index()
    long_alt.columns = ["date", "symbol", "sig"]
    # Inject retroactive publication date (published 3 days AFTER trade_date!)
    long_alt["ann_date"] = long_alt["date"] + pd.Timedelta(days=3)
    alt_path = tmp_path / "alt_leaked_ts.parquet"
    long_alt.to_parquet(alt_path, index=False)

    spec = AltDataSourceSpec(
        name="leaked_ts",
        parquet_paths=(str(alt_path),),
        available_ts_col="ann_date",
        factors=(AltFactorTransform(name="leaked_sig", value_col="sig"),),
    )
    res = screen_alt_datasets([spec], panels, config=AltScreenConfig(horizons=(5, 10), primary_horizon=10))
    assert len(res) == 1
    assert res[0].pit_hygiene.pit_status == "VIOLATION_AVAILABLE_TS"
    assert res[0].verdict == "REJECT_PIT_VIOLATION"


def test_true_orthogonal_alpha_promotes_and_redundant_anchor_rejects(tmp_path: Path) -> None:
    _, panels, alpha_wide = _make_synthetic_market_parquet(tmp_path, n_dates=130, n_assets=60)
    anchors = build_default_main_pool_anchors(panels)

    # Dataset #1: genuine orthogonal alpha signal
    df1 = alpha_wide.stack().rename("ortho_sig").reset_index()
    df1.columns = ["date", "symbol", "ortho_sig"]
    p1 = tmp_path / "alt_ortho.parquet"
    df1.to_parquet(p1, index=False)

    # Dataset #2: cloned from existing MAIN_POOL anchor (Rev5d) -> must be rejected as redundant
    df2 = anchors["anchor_rev_5d"].stack().rename("clone_rev5").reset_index()
    df2.columns = ["date", "symbol", "clone_rev5"]
    p2 = tmp_path / "alt_redundant.parquet"
    df2.to_parquet(p2, index=False)

    specs = [
        AltDataSourceSpec(
            name="alt_ds_1",
            parquet_paths=(str(p1),),
            factors=(AltFactorTransform(name="ortho_alpha", value_col="ortho_sig"),),
        ),
        AltDataSourceSpec(
            name="alt_ds_2",
            parquet_paths=(str(p2),),
            factors=(AltFactorTransform(name="cloned_rev5", value_col="clone_rev5"),),
        ),
    ]
    cfg = AltScreenConfig(horizons=(5, 10, 20), primary_horizon=10, min_active_days=20)
    results = screen_alt_datasets(specs, panels, config=cfg)
    assert len(results) == 2

    r_good, r_dup = results
    assert r_good.pit_hygiene.pit_status == "CLEAN"
    assert r_good.verdict == "PROMOTE_TO_FE_AND_QDATA"
    assert r_good.horizon_metrics[10].mean_rank_ic is not None
    assert r_good.horizon_metrics[10].mean_rank_ic > 0.05
    assert r_good.horizon_metrics[10].monotonicity is not None
    assert r_good.horizon_metrics[10].monotonicity >= 0.7
    assert r_good.orthogonality.max_abs_corr is not None
    assert r_good.orthogonality.max_abs_corr < 0.35

    assert r_dup.verdict == "REJECT_REDUNDANT"
    assert r_dup.orthogonality.most_correlated_anchor == "anchor_rev_5d"
    assert r_dup.orthogonality.max_abs_corr is not None
    assert r_dup.orthogonality.max_abs_corr > 0.95

    md = format_screen_summary_markdown(results, primary_horizon=10)
    assert "PROMOTE_TO_FE_AND_QDATA" in md
    assert "REJECT_REDUNDANT" in md


def test_cli_multi_dataset_json_config_end_to_end(tmp_path: Path) -> None:
    mkt_path, _, alpha_wide = _make_synthetic_market_parquet(tmp_path, n_dates=90, n_assets=45)
    df1 = alpha_wide.stack().rename("v1").reset_index()
    df1.columns = ["date", "symbol", "v1"]
    p1 = tmp_path / "ds1.parquet"
    df1.to_parquet(p1, index=False)

    df2 = (-alpha_wide).stack().rename("v2").reset_index()
    df2.columns = ["date", "symbol", "v2"]
    p2 = tmp_path / "ds2.parquet"
    df2.to_parquet(p2, index=False)

    cfg_path = tmp_path / "alt_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "ds_one",
                        "parquet_paths": [str(p1)],
                        "factors": [{"name": "f_one", "value_col": "v1", "op": "raw"}],
                    },
                    {
                        "name": "ds_two",
                        "parquet_paths": [str(p2)],
                        "factors": [
                            {"name": "f_two_neg", "value_col": "v2", "op": "raw", "direction": -1}
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "--market-parquet",
            str(mkt_path),
            "--config",
            str(cfg_path),
            "--horizons",
            "5,10",
            "--primary-horizon",
            "10",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "alt_screen_report.json").read_text(encoding="utf-8"))
    assert len(report["results"]) == 2
    assert report["results"][0]["verdict"] == "PROMOTE_TO_FE_AND_QDATA"
    assert report["results"][1]["verdict"] == "PROMOTE_TO_FE_AND_QDATA"
