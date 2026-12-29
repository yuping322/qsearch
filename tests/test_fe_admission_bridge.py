"""Tests for the QSearch -> factor-evaluation -> factor-compute admission bridge."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qsearch.engine.fe_admission_bridge import (
    FEAdmissionConfig,
    audit_expression_causality,
    evaluate_qsearch_expression_wide,
    long_to_wide_panel,
    run_fe_batch_admission,
)
from qsearch.pipeline._validation_gate import ValidationGate


def _build_synthetic_long_market(
    *,
    seed: int = 2026,
    n_dates: int = 360,
    n_assets: int = 35,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic long market DataFrame + wide true-alpha / style-shell / noise signals."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"S{i:03d}" for i in range(n_assets)]

    # Persistent latent alpha signal + orthogonal market-cap style factor
    latent = np.zeros((n_dates, n_assets), dtype=np.float64)
    style = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(n_dates):
        if t == 0:
            latent[t] = rng.normal(0.0, 1.0, n_assets)
            style[t] = rng.normal(0.0, 1.0, n_assets)
        else:
            latent[t] = 0.94 * latent[t - 1] + rng.normal(0.0, 0.34, n_assets)
            style[t] = 0.98 * style[t - 1] + rng.normal(0.0, 0.15, n_assets)

    # Next-day returns driven by lagged latent (truly tradable at entry_shift=1) + style + noise
    daily_ret = np.zeros((n_dates, n_assets), dtype=np.float64)
    for t in range(2, n_dates):
        daily_ret[t] = (
            0.0022 * latent[t - 2]
            + 0.0018 * style[t - 2]
            + rng.normal(0.0, 0.014, n_assets)
        )
    close_arr = 20.0 * np.exp(np.cumsum(daily_ret, axis=0))
    open_arr = close_arr * (1.0 + rng.normal(0.0, 0.001, size=close_arr.shape))
    vol_arr = rng.uniform(1e5, 5e6, size=close_arr.shape)
    # Inject a realistic 5-day suspension on S000
    vol_arr[120:125, 0] = 0.0
    industries = [f"IND_{i % 5}" for i in range(n_assets)]

    records = []
    for t, d in enumerate(dates):
        for j, s in enumerate(assets):
            records.append(
                {
                    "trade_date": d,
                    "stock_code": s,
                    "open": float(open_arr[t, j]),
                    "close": float(close_arr[t, j]),
                    "volume": float(vol_arr[t, j]),
                    "mktcap": float(style[t, j]),
                    "industry": industries[j],
                }
            )
    long_df = pd.DataFrame(records)
    true_alpha_wide = pd.DataFrame(latent, index=dates, columns=assets)
    style_shell_wide = pd.DataFrame(style, index=dates, columns=assets)
    noise_wide = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_dates, n_assets)), index=dates, columns=assets
    )
    return long_df, true_alpha_wide, style_shell_wide, noise_wide


def test_causality_audit_catches_negative_ts_shift_and_passes_causal_expr() -> None:
    """QSearch's ts_shift(close, -1) lookahead must be caught before factor-evaluation."""
    long_df, _, _, _ = _build_synthetic_long_market(seed=11, n_dates=80, n_assets=15)

    # 1. Strictly causal rolling expression passes
    causal_res, causal_wide = audit_expression_causality(
        "causal_mom_ratio",
        lambda df: evaluate_qsearch_expression_wide("-ts_mean(close, 5) / ts_mean(close, 20)", df),
        long_df,
    )
    assert causal_res.passed is True
    assert causal_res.n_changed_cells == 0
    assert causal_wide is not None

    # 2. Look-ahead expression using ts_shift(close, -1) MUST be blocked statically as CAUSALITY_VIOLATION
    leak_res, leak_wide = audit_expression_causality(
        "leaky_future_close",
        lambda df: evaluate_qsearch_expression_wide("ts_shift(close, -1) / close - 1", df),
        long_df,
    )
    assert leak_res.passed is False
    assert leak_res.status == "CAUSALITY_VIOLATION"
    assert "CAUSALITY_VIOLATION" in leak_res.detail
    assert leak_wide is None

    # 3. With strict_causal=False, dynamic future-row perturbation MUST also catch it
    dyn_res, dyn_wide = audit_expression_causality(
        "leaky_future_close_dyn",
        lambda df: evaluate_qsearch_expression_wide(
            "ts_shift(close, -1) / close - 1", df, strict_causal=False
        ),
        long_df,
    )
    assert dyn_res.passed is False
    assert dyn_res.status == "CAUSALITY_VIOLATION"
    assert dyn_res.n_changed_cells > 0
    assert "CAUSALITY_VIOLATION" in dyn_res.detail
    assert dyn_wide is None


def test_long_to_wide_panel_alignment_and_suspension_tradable_mask() -> None:
    """long_to_wide_panel aligns axes and marks zero-volume suspended bars untradable."""
    long_df, _, _, _ = _build_synthetic_long_market(seed=17, n_dates=140, n_assets=20)
    panel = long_to_wide_panel(
        long_df,
        execution_price_col="open",
        volume_col="volume",
        style_cols=("mktcap",),
        industry_col="industry",
    )
    assert panel.close.shape == (140, 20)
    assert panel.execution_price is not None and panel.execution_price.shape == (140, 20)
    assert panel.tradable is not None
    # S000 had volume=0 on rows 120..124 -> must be untradable
    assert not bool(panel.tradable.iloc[120:125, 0].any())
    assert panel.style_controls is not None and "mktcap" in panel.style_controls
    assert panel.industry is not None


def test_end_to_end_fe_batch_admission_manifest_and_certificates(tmp_path) -> None:
    """Full batch: true alpha passes, lookahead/style-shell/duplicate/noise are all rejected."""
    long_df, true_alpha, style_shell, noise = _build_synthetic_long_market(
        seed=42, n_dates=360, n_assets=35
    )
    panel = long_to_wide_panel(
        long_df,
        execution_price_col="open",
        volume_col="volume",
        style_cols=("mktcap",),
        industry_col="industry",
    )
    # Near-duplicate of true_alpha (corr > 0.99)
    rng = np.random.default_rng(99)
    dup_alpha = true_alpha + rng.normal(0.0, 0.02, size=true_alpha.shape)

    cfg = FEAdmissionConfig(
        n_tranches=4,
        stress_cost_multiplier=2.0,
        min_stress_top_active_excess=0.0,
        min_icir=0.45,
        min_neutralized_icir=0.30,
        min_ic_retention=0.40,
        fdr_alpha=0.10,
    )

    for field, values in zip(("high", "low", "amount", "vwap"), (true_alpha, dup_alpha, style_shell, noise)):
        long_df[field] = values.to_numpy().ravel()
    report = run_fe_batch_admission(
        panel=panel,
        long_df=long_df,
        candidate_expressions={
            "true_causal_alpha": "high",
            "duplicate_alpha": "low",
            "pure_style_shell": "amount",
            "random_noise": "vwap",
            "cheater_future_shift": "ts_shift(close, -1) / close - 1",
        },
        candidate_factors={
            "true_causal_alpha": true_alpha,
            "duplicate_alpha": dup_alpha,
            "pure_style_shell": style_shell,
            "random_noise": noise,
        },
        directions={
            "true_causal_alpha": 1,
            "duplicate_alpha": 1,
            "pure_style_shell": 1,
            "random_noise": 1,
        },
        config=cfg,
    )

    # 1. Lookahead cheater quarantined at Gate 0 before FE
    assert "cheater_future_shift" in report.causality_violations
    assert report.certificates["cheater_future_shift"]["causality_passed"] is False

    # 2. Only ONE of (true_causal_alpha, duplicate_alpha) can enter MAIN_POOL (Gate 4 dedup)
    assert len(report.main_pool) == 1
    assert report.main_pool[0] in ("true_causal_alpha", "duplicate_alpha")

    # 3. Pure style-beta shell MUST fail Gate 7 neutralization and be rejected
    assert "pure_style_shell" in report.rejected
    shell_g7 = [
        g
        for g in report.certificates["pure_style_shell"]["gates"]
        if g["name"] == "gate7_style_neutralization"
    ]
    assert len(shell_g7) == 1 and shell_g7[0]["passed"] is False

    # 4. Random noise rejected
    assert "random_noise" in report.rejected

    # 5. Manifest & saved JSON report strictly pass allow_nan=False
    manifest = report.to_factor_compute_manifest()
    assert manifest["n_admitted"] == 1
    assert manifest["factors"][0]["route"] == "MAIN_POOL"
    assert manifest["factors"][0]["causality_passed"] is True
    json.dumps(manifest, allow_nan=False)

    out_file = report.save_report(tmp_path / "qsearch_fe_report.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["main_pool"] == list(report.main_pool)
    assert loaded["causality_violations"] == ["cheater_future_shift"]


def test_validation_gate_strict_fail_closed_and_validate_with_fe() -> None:
    """ValidationGate(strict=True) rejects missing OOS/HL; validate_with_fe writes oos_certificate."""
    entry_missing_hl = SimpleNamespace(
        name="missing_hl",
        expression="close",
        horizon=20,
        metrics={"ic_half_life": 0, "rank_ic": 0.05},
    )
    # Legacy default remains backward-compatible
    legacy_gate = ValidationGate()
    assert legacy_gate._test_half_life(None, entry_missing_hl).passed is True
    # Strict mode fails closed
    strict_gate = ValidationGate(strict=True)
    assert strict_gate._test_half_life(None, entry_missing_hl).passed is False

    # validate_with_fe attaches canonical oos_certificate directly to entry.metrics
    long_df, true_alpha, _, _ = _build_synthetic_long_market(seed=77, n_dates=320, n_assets=30)
    panel = long_to_wide_panel(long_df, execution_price_col="open", volume_col="volume")
    long_df["high"] = true_alpha.to_numpy().ravel()
    entry = SimpleNamespace(name="true_alpha_entry", expression="high", metrics={})
    res = strict_gate.validate_with_fe(
        entry,
        panel=panel,
        factor_wide=true_alpha,
        long_df=long_df,
        config=FEAdmissionConfig(n_tranches=2, stress_cost_multiplier=2.0),
    )
    assert res.passed is True
    assert "oos_certificate" in entry.metrics
    assert entry.metrics["fe_route"] == "MAIN_POOL"
    json.dumps(entry.metrics["oos_certificate"], allow_nan=False)


def test_round2_object_bools_int64_volume_inf_and_duplicate_rows_warning_free() -> None:
    """Object-dtype bools, int64 volume shocks, +-inf outputs, and duplicate rows must emit zero warnings."""
    rng = np.random.default_rng(202)
    dates = pd.bdate_range("2023-01-03", periods=60)
    syms = [f"S{i:02d}" for i in range(15)]
    rows = []
    for dt in dates:
        for j, sym in enumerate(syms):
            px = float(10.0 + j + rng.normal(0, 0.3))
            rows.append({
                "trade_date": dt,
                "stock_code": sym,
                "open": px * 0.998,
                "close": px,
                "high": px * 1.01,
                "low": px * 0.99,
                "volume": int(10000 + j * 50),
                "eligible": True if (j % 5 != 0) else (None if j == 0 else False),
                "tradable": True if (j % 4 != 0) else None,
            })
    long_df = pd.DataFrame(rows)
    panel = long_to_wide_panel(long_df, eligible_col="eligible", tradable_col="tradable")
    assert panel.eligible.dtypes.eq(bool).all()
    assert panel.tradable is not None and panel.tradable.dtypes.eq(bool).all()

    dup_df = pd.concat([long_df, long_df.iloc[:3]], ignore_index=True)
    wide = evaluate_qsearch_expression_wide("ts_mean(volume, 5)", dup_df)
    assert wide.shape == (60, 15)

    c_res, _ = audit_expression_causality(
        "vol_ma", lambda d: evaluate_qsearch_expression_wide("ts_mean(volume, 5)", d), long_df
    )
    assert c_res.passed and c_res.status == "PASS"

    def _inf_fn(d: pd.DataFrame) -> pd.DataFrame:
        w = evaluate_qsearch_expression_wide("ts_mean(close, 3)", d)
        w.iloc[:, 0] = np.inf
        w.iloc[:, 1] = -np.inf
        return w

    c_inf, _ = audit_expression_causality("inf_f", _inf_fn, long_df)
    assert c_inf.passed and c_inf.status == "PASS"


def test_round2_compute_error_vs_causality_violation_and_strict_config_and_parser() -> None:
    """Separate COMPUTE_ERROR from CAUSALITY_VIOLATION, validate FEAdmissionConfig, and enforce strict_causal."""
    from qsearch.lib.expression import parse_expression

    with pytest.raises(TypeError):
        FEAdmissionConfig(n_tranches=True)
    with pytest.raises(ValueError):
        FEAdmissionConfig(stress_cost_multiplier=0.5)
    with pytest.raises(ValueError):
        FEAdmissionConfig(horizons=())
    with pytest.raises(ValueError):
        FEAdmissionConfig(fdr_method="BONF")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        parse_expression("ts_shift(close, -1)", strict_causal=True)
    with pytest.raises(ValueError):
        parse_expression("delay(close, -3)", strict_causal=True)
    assert callable(parse_expression("ts_shift(close, 1)", strict_causal=True))

    rng = np.random.default_rng(203)
    dates = pd.bdate_range("2023-01-03", periods=60)
    syms = [f"S{i:02d}" for i in range(15)]
    rows = [
        {
            "trade_date": dt,
            "stock_code": sym,
            "open": float(10.0 + j + rng.normal(0, 0.2)),
            "close": float(10.0 + j + rng.normal(0, 0.2)),
            "volume": int(5000 + j * 10),
        }
        for dt in dates
        for j, sym in enumerate(syms)
    ]
    long_df = pd.DataFrame(rows)
    panel = long_to_wide_panel(long_df)
    rep = run_fe_batch_admission(
        panel=panel,
        candidate_expressions={
            "good": "ts_mean(close, 5)",
            "leak": "ts_shift(close, -3)",
            "broken": "ts_mean(no_such_col, 5)",
        },
        long_df=long_df,
        config=FEAdmissionConfig(min_cross_section=5, primary_horizon=5, horizons=(5,), n_tranches=1),
    )
    assert "leak" in rep.causality_violations and "leak" not in rep.compute_errors
    assert "broken" in rep.compute_errors and "broken" not in rep.causality_violations
    assert rep.causality_audits["broken"].status == "COMPUTE_ERROR"
    assert rep.causality_audits["leak"].status == "CAUSALITY_VIOLATION"
