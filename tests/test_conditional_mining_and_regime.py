"""Tests for Phase 2: causal 4-axis regime, conditional mining, GASearch, LLM, and manifest v1.1."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from qsearch.core.mining_mode import (
    conditional_regime_profile,
    resolve_mining_profile,
    unconditional_profile,
)
from qsearch.core.regime import (
    REGIME_LABELS,
    RegimeAxisConfig,
    build_regime_mask,
    compute_causal_regime_series,
)
from qsearch.engine.conditional_evaluator import (
    compute_daily_rank_ic_series,
    evaluate_conditional_fitness,
)
from qsearch.engine.fe_admission_bridge import (
    FEAdmissionConfig,
    export_factor_manifest_v1_1,
    run_conditional_admission,
)
from qsearch.engine.ga.search import GASearch
from qsearch.engine.llm.client import DeepSeekClient, build_mining_prompt


def _make_long_market(n_dates: int = 160, n_stocks: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    stocks = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    rows = []
    for s_idx, sym in enumerate(stocks):
        px = 10.0 + s_idx * 1.5
        for d_idx, dt in enumerate(dates):
            # Create distinct market regimes across history
            drift = 0.004 if (d_idx // 30) % 2 == 0 else -0.004
            vol = 0.035 if (d_idx // 30) % 3 == 2 else 0.012
            ret = rng.normal(drift, vol)
            px = max(1.0, px * (1.0 + ret))
            amt = float((1_000_000 + s_idx * 200_000) * (1.0 + abs(ret) * 10.0))
            rows.append(
                {
                    "trade_date": dt,
                    "stock_code": sym,
                    "open": px * 0.998,
                    "high": px * 1.015,
                    "low": px * 0.985,
                    "close": px,
                    "volume": amt / px,
                    "amount": amt,
                }
            )
    return pd.DataFrame(rows)


def test_causal_regime_series_strict_no_lookahead() -> None:
    df = _make_long_market(n_dates=160, n_stocks=20, seed=7)
    axis_cfg = RegimeAxisConfig(ma_window=10, spread_window=10, vol_short=10, vol_long=30, z_window=40, min_periods=10)

    reg_orig = compute_causal_regime_series(df, axis_config=axis_cfg)
    assert set(reg_orig["regime_label"].dropna().unique()).issubset(set(REGIME_LABELS))
    assert {"breadth_z", "size_spread_z", "concentration_z", "vol_ts_z", "regime_label"}.issubset(
        reg_orig.columns
    )

    cutoff = reg_orig.index[110]
    df_pert = df.copy()
    future_mask = pd.to_datetime(df_pert["trade_date"]) > cutoff
    df_pert.loc[future_mask, "close"] = df_pert.loc[future_mask, "close"] * 3.5 + 100.0
    df_pert.loc[future_mask, "amount"] = df_pert.loc[future_mask, "amount"] * 12.0

    reg_pert = compute_causal_regime_series(df_pert, axis_config=axis_cfg)

    hist_orig = reg_orig.loc[:cutoff]
    hist_pert = reg_pert.loc[:cutoff]
    for col in ("breadth_z", "size_spread_z", "concentration_z", "vol_ts_z", "gross_tilt", "size_tilt"):
        np.testing.assert_allclose(hist_orig[col].to_numpy(), hist_pert[col].to_numpy(), atol=0.0, rtol=0.0)
    assert list(hist_orig["regime_label"]) == list(hist_pert["regime_label"])


def test_causal_regime_series_with_market_cap_and_amount() -> None:
    df = _make_long_market(n_dates=160, n_stocks=20, seed=19)
    df["cap"] = df["amount"] * 20.0
    axis_cfg = RegimeAxisConfig(ma_window=10, spread_window=10, vol_short=10, vol_long=30, z_window=40, min_periods=10)

    reg_orig = compute_causal_regime_series(df, market_cap_col="cap", axis_config=axis_cfg)
    assert set(reg_orig["regime_label"].dropna().unique()).issubset(set(REGIME_LABELS))
    assert reg_orig["concentration_z"].notna().any()

    cutoff = reg_orig.index[110]
    df_pert = df.copy()
    future_mask = pd.to_datetime(df_pert["trade_date"]) > cutoff
    df_pert.loc[future_mask, "close"] = df_pert.loc[future_mask, "close"] * 3.5 + 100.0
    df_pert.loc[future_mask, "amount"] = df_pert.loc[future_mask, "amount"] * 12.0
    df_pert.loc[future_mask, "cap"] = df_pert.loc[future_mask, "cap"] * 5.0

    reg_pert = compute_causal_regime_series(df_pert, market_cap_col="cap", axis_config=axis_cfg)
    hist_orig = reg_orig.loc[:cutoff]
    hist_pert = reg_pert.loc[:cutoff]
    for col in ("breadth_z", "size_spread_z", "concentration_z", "vol_ts_z"):
        np.testing.assert_allclose(hist_orig[col].to_numpy(), hist_pert[col].to_numpy(), atol=0.0, rtol=0.0)
    assert list(hist_orig["regime_label"]) == list(hist_pert["regime_label"])


def test_conditional_vs_unconditional_fitness_distinguishes_specialist() -> None:
    dates = pd.bdate_range("2020-01-01", periods=320)
    labels = pd.Series(
        ["RISK_OFF" if (i // 40) % 2 == 1 else "RISK_ON" for i in range(len(dates))],
        index=dates,
    )
    rng = np.random.default_rng(12)
    noise = rng.normal(0.0, 0.02, size=len(dates))

    # Specialist: strong +0.06 IC in RISK_OFF, ~0 in RISK_ON
    specialist_ic = pd.Series(
        np.where(labels == "RISK_OFF", 0.06, 0.0) + noise,
        index=dates,
    )
    # Toxic: strong +0.06 IC in RISK_OFF, severe -0.09 IC in RISK_ON
    toxic_ic = pd.Series(
        np.where(labels == "RISK_OFF", 0.06, -0.09) + noise,
        index=dates,
    )

    m_spec = evaluate_conditional_fitness(specialist_ic, labels, ("RISK_OFF",))
    m_tox = evaluate_conditional_fitness(toxic_ic, labels, ("RISK_OFF",))
    assert m_spec.in_regime_icir > 1.0
    assert m_spec.interaction_tstat > 2.5
    assert m_spec.fitness > m_tox.fitness
    assert m_tox.off_regime_floor_ic < -0.04


def test_mining_mode_profiles_and_validation() -> None:
    u = unconditional_profile()
    assert u.target_route == "MAIN_POOL"
    assert not u.is_conditional

    c = conditional_regime_profile(["risk_off", "stress"])
    assert c.target_route == "CONDITIONAL_REGIME"
    assert c.is_conditional
    assert c.target_regimes == ("RISK_OFF", "STRESS")
    assert c.profile_id() == "conditional_regime:RISK_OFF+STRESS"

    with pytest.raises(ValueError, match="non-empty"):
        resolve_mining_profile("conditional_regime", target_regimes=())
    with pytest.raises(ValueError, match="Unknown regime"):
        conditional_regime_profile(["BULL_FOO"])


def test_ga_search_conditional_mode_runs_end_to_end() -> None:
    df = _make_long_market(n_dates=120, n_stocks=14, seed=21)
    axis_cfg = RegimeAxisConfig(ma_window=10, spread_window=10, vol_short=10, vol_long=25, z_window=30, min_periods=10)
    reg_df = compute_causal_regime_series(df, axis_config=axis_cfg)
    reg_labels = reg_df["regime_label"]
    # Pick whichever regime appears most so test always has active days
    dominant = str(reg_labels.value_counts().index[0])
    profile = conditional_regime_profile([dominant])

    ga = GASearch(
        base_factors=["close", "volume"],
        population_size=10,
        n_generations=2,
        random_state=42,
        mining_profile=profile,
        regime_series=reg_labels,
    )
    res = ga.run(df, holding_period=5, verbose=False)
    assert res.n_generations >= 1
    assert res.best.expression != ""


def test_conditional_admission_and_manifest_v1_1_roundtrip_alpha_governor(tmp_path) -> None:
    ag_contracts = pytest.importorskip("alpha_governor.contracts")
    from alpha_governor.governance.conditional_regime import ConditionalRegimeConfig

    dates = pd.bdate_range("2020-01-01", periods=620)
    syms = [f"S{i:02d}" for i in range(24)]
    rng = np.random.default_rng(123)

    # Alternating RISK_OFF / RISK_ON episodes (8 RISK_OFF episodes of ~40 days = 320 active days)
    labels = pd.Series(
        ["RISK_OFF" if (i // 40) % 2 == 1 else "RISK_ON" for i in range(len(dates))],
        index=dates,
    )
    mask_off = build_regime_mask(labels, ("RISK_OFF",)).to_numpy()

    # Build close panel from returns where factor predicts T+1->T+6 returns in RISK_OFF
    f_arr = rng.normal(0.0, 1.0, size=(len(dates), len(syms)))
    ret_arr = rng.normal(0.0, 0.015, size=(len(dates), len(syms)))
    for t in range(len(dates) - 2):
        if mask_off[t]:
            # Placed at t+2 so entry_shift=1, horizon=1 aligns with signal at t
            ret_arr[t + 2] += 0.008 * f_arr[t]
    close_arr = 10.0 * np.cumprod(1.0 + ret_arr, axis=0)
    close_df = pd.DataFrame(close_arr, index=dates, columns=syms)
    eligible_df = pd.DataFrame(True, index=dates, columns=syms)
    factor_df = pd.DataFrame(f_arr, index=dates, columns=syms)

    # Verify daily IC helper produces strong positive IC inside RISK_OFF
    ic_s = compute_daily_rank_ic_series(factor_df, close_df, horizon=1, delay=1, min_cross_section=10)
    assert ic_s[labels == "RISK_OFF"].mean() > 0.10

    from qsearch.engine.fe_admission_bridge import WidePITPanel

    panel = WidePITPanel(close=close_df, eligible=eligible_df)
    cond_cfg = ConditionalRegimeConfig(
        horizon=1,
        target_icir_min=0.50,
        interaction_tstat_min=2.0,
        min_active_days=100,
        min_distinct_episodes=3,
        loeo_min_icir=0.30,
        lag_stress_days=1,
        lag_stress_icir_min=-5.0,
        lag_stress_retention_min=0.0,
        permutation_trials=100,
        permutation_pvalue_max=0.05,
    )
    rep = run_conditional_admission(
        panel=panel,
        regime_series=labels,
        target_regimes_map={"cond_specialist": ("RISK_OFF",)},
        candidate_factors={"cond_specialist": factor_df},
        candidate_expressions={"cond_specialist": "volume"},
        long_df=factor_df.rename_axis(index="trade_date", columns="stock_code").stack().rename("volume").reset_index(),
        horizon=1,
        config=FEAdmissionConfig(primary_horizon=1, horizons=(1,), entry_shift=1, min_cross_section=10),
        conditional_config=cond_cfg,
    )
    assert "cond_specialist" in rep.conditional_regime
    assert rep.certificates["cond_specialist"]["route"] == "CONDITIONAL_REGIME"

    manifest_path = tmp_path / "factor_manifest.json"
    payload = export_factor_manifest_v1_1(
        rep,
        output_path=manifest_path,
        factor_compute_commit="a" * 40,
        factor_evaluation_commit="b" * 40,
    )
    assert payload["schema_version"] == "factor_manifest/1.1"
    metas = ag_contracts.load_factor_metas_from_manifest(manifest_path, require_gate6_pass=True)
    assert len(metas) == 1
    assert metas[0].factor_id == "cond_specialist"
    assert metas[0].route == "CONDITIONAL_REGIME"
    assert metas[0].target_regimes == frozenset({"RISK_OFF"})


def test_deepseek_mode_prompts_and_budget_cap() -> None:
    u_prof = unconditional_profile()
    c_prof = conditional_regime_profile(["RISK_OFF", "STRESS"])
    sys_u, usr_u = build_mining_prompt(u_prof, allowed_fields=["close", "volume"], n=3)
    sys_c, usr_c = build_mining_prompt(c_prof, allowed_fields=["close", "volume", "alt_sig"], n=3)
    assert "MAIN_POOL" in sys_u
    assert "RISK_OFF" in sys_c and "STRESS" in sys_c
    assert "alt_sig" in sys_c

    client = DeepSeekClient(api_key="dummy-key", max_calls=1)
    fake_json = json.dumps(
        [
            {
                "name": "rev_stress",
                "expression": "rank(-ts_delta(close, 5))",
                "hypothesis": "short-term reversal in stress regimes",
                "direction": 1,
                "target_regimes": ["RISK_OFF", "STRESS"],
                "family": "reversal",
            }
        ]
    )

    def _fake_call(sys_p, user_p, **kwargs):
        client.total_calls += 1
        return f"```json\n{fake_json}\n```"

    with patch.object(client, "_call", side_effect=_fake_call):
        cands = client.generate_candidates_for_profile(c_prof, allowed_fields=["close", "volume"], n=1)
    assert len(cands) == 1
    assert cands[0]["expression"] == "rank(-ts_delta(close, 5))"
    assert cands[0]["target_regimes"] == ["RISK_OFF", "STRESS"]

    # Second real call hits max_calls=1 guardrail before network
    with pytest.raises(RuntimeError, match="Call budget exhausted"):
        client._call(sys_c, usr_c)


def test_incomplete_market_state_is_never_a_neutral_signal():
    df = _make_long_market()
    full = compute_causal_regime_series(df)
    assert pd.isna(full["regime_label"].iloc[0])
    assert full["regime_label"].notna().any()
    missing = compute_causal_regime_series(df.drop(columns=["amount"]))
    assert missing["regime_label"].isna().all()
    assert missing["concentration_z"].isna().all()
    assert missing["gross_tilt"].isna().all()
