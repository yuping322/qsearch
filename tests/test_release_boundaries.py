"""Regression tests for production manifests and historical causality checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from factor_evaluation.admission import (
    AdmissionGateCheck,
    BatchAdmissionResult,
    FactorAdmissionResult,
    validate_factor_manifest,
)

from qsearch.engine.fe_admission_bridge import (
    FEAdmissionConfig,
    QSearchAdmissionReport,
    audit_expression_causality,
    export_factor_manifest_v1_1,
    long_to_wide_panel,
    run_fe_batch_admission,
)
from qsearch.routine.memory import ResearchMemory

PINS = {"factor_compute_commit": "a" * 40, "factor_evaluation_commit": "b" * 40}


def _market():
    return pd.DataFrame({
        "trade_date": pd.date_range("2025-02-01", periods=40), "stock_code": "a",
        "close": np.arange(1.0, 41), "suspended": [False, True] * 20, "flag": ["A", "B"] * 20,
    })


def _wide(df, column="close"):
    return df.pivot(index="trade_date", columns="stock_code", values=column)


@pytest.mark.parametrize("fn", [
    lambda df: _wide(df).shift(-1),
    lambda df: _wide(df, "suspended").astype(float).shift(-1),
    lambda df: _wide(df, "flag").eq("B").astype(float).shift(-1),
    lambda df: _wide(df).bfill(),
    lambda df: _wide(df).iloc[-1:],
    lambda df: _wide(df) * np.nan,
])
def test_gate0_future_values_and_empty_histories_are_blocked(fn):
    df = _market()
    df.loc[6, "close"] = np.nan
    result, output = audit_expression_causality("leak", fn, df)
    assert not result.passed and output is None


def test_gate0_needs_replay_and_disallows_cache_substitution():
    df = _market()
    panel = long_to_wide_panel(df)
    with pytest.raises(ValueError, match="Gate 0"):
        FEAdmissionConfig(run_causality_audit=False)
    with pytest.raises(ValueError, match="replay"):
        run_fe_batch_admission(panel=panel, candidate_factors={"bad": _wide(df)})
    with pytest.raises(ValueError, match="differs"):
        run_fe_batch_admission(
            panel=panel, long_df=df, candidate_callables={"bad": _wide},
            candidate_factors={"bad": _wide(df).shift(-1)},
        )


def _report():
    audit, _ = audit_expression_causality("filter", _wide, _market())
    assert audit.passed
    gate = AdmissionGateCheck("gate6_long_only_tradability", False, -0.02, 0.0, "failed")
    result = FactorAdmissionResult(
        factor_name="filter", route="GATE_ONLY", admitted=True, effective_direction=-1,
        non_overlapping_icir=0.8, non_overlapping_tstat=3.0, non_overlapping_pvalue=0.002,
        half_life_days=5.2, first_half_ic=0.04, second_half_ic=0.03, max_library_corr=0.2,
        top_group_cagr=0.15, top_active_excess=-0.02, bottom_active_excess=-0.05,
        long_short_spread=0.11, quantile_monotonicity=0.9, lifecycle_state="ACTIVE", gates=(gate,),
    )
    batch = BatchAdmissionResult(
        results={"filter": result}, summary=pd.DataFrame(), main_pool=(),
        gate_only=("filter",), entry_overlay=(), rejected=(),
    )
    return QSearchAdmissionReport(
        config=FEAdmissionConfig(), causality_audits={"filter": audit}, causality_violations=(),
        main_pool=(), gate_only=("filter",), entry_overlay=(), rejected=(),
        certificates={"filter": {**result.to_dict(), "causality_passed": True,
                                 "causality_audit": audit.to_dict(), "qsearch_expression": "close"}},
        expressions={"filter": "close"}, summary=pd.DataFrame(), batch_result=batch,
    )


def test_two_export_paths_agree_and_no_implicit_approval(tmp_path):
    report = _report()
    fe = report.export_factor_manifest(**PINS)
    out = tmp_path / "manifest.json"
    manifest = export_factor_manifest_v1_1(report, output_path=out, **PINS)
    assert validate_factor_manifest(manifest) == []
    entry = manifest["factors"]["filter"]
    assert {k: entry[k] for k in fe["factors"]["filter"]} == fe["factors"]["filter"]
    assert entry["gate6_pass"] is False and entry["best_horizon"] == 5
    before = out.read_bytes()
    for broken in (replace(report, certificates={}), replace(report, causality_audits={}),
                   replace(report, batch_result=None), replace(report, rejected=("filter",))):
        with pytest.raises(ValueError):
            export_factor_manifest_v1_1(broken, output_path=out, **PINS)
        assert out.read_bytes() == before
    with pytest.raises(ValueError, match="Duplicate"):
        export_factor_manifest_v1_1(report, report, **PINS)


def test_cumulative_only_uses_original_validated_releases(tmp_path):
    manifest = export_factor_manifest_v1_1(_report(), **PINS)
    memory = ResearchMemory(admitted_factors={"legacy": {"route": "MAIN_POOL"}})
    memory.record_release(manifest)
    memory.save(tmp_path / "memory.json")
    restored = ResearchMemory.load(tmp_path / "memory.json")
    path = tmp_path / "cum.json"
    matched = restored.export_cumulative_manifest(path, **PINS)
    assert matched["factors"] == manifest["factors"] and not validate_factor_manifest(matched)
    different = {**PINS, "factor_compute_commit": "c" * 40}
    assert restored.export_cumulative_manifest(path, **different)["factors"] == {}
    restored.release_manifests[0]["factors"]["filter"]["direction"] = 1
    with pytest.raises(ValueError, match="tamper"):
        restored.export_cumulative_manifest(path, **PINS)


def test_required_provenance_and_environment(monkeypatch):
    for key in PINS:
        monkeypatch.delenv("QSEARCH_" + key.upper(), raising=False)
    with pytest.raises(ValueError):
        export_factor_manifest_v1_1()
    for bad in ("unknown", "local-verify", "0" * 40, "1234567"):
        with pytest.raises(ValueError, match="factor_compute_commit"):
            export_factor_manifest_v1_1(**{**PINS, "factor_compute_commit": bad})
    with pytest.raises(ValueError, match="generated_at"):
        export_factor_manifest_v1_1(**PINS, generated_at="2026-12-28T00:00:00")
    for key, value in PINS.items():
        monkeypatch.setenv("QSEARCH_" + key.upper(), value)
    assert not validate_factor_manifest(export_factor_manifest_v1_1())


def test_production_routine_keeps_old_evidence_separate(tmp_path, monkeypatch):
    import json

    from qsearch.routine import runner
    from qsearch.routine.config import MiningRoutineConfig

    for key, value in PINS.items():
        monkeypatch.setenv("QSEARCH_" + key.upper(), value)
    memory = tmp_path / "research_memory.json"
    ResearchMemory(admitted_factors={"legacy": {"route": "MAIN_POOL"}}).save(memory)
    cfg = MiningRoutineConfig(
        output_dir=str(tmp_path), modes=("unconditional",), llm_provider="none", memory_path=str(memory),
    )
    pipeline = runner.MiningRoutine(cfg)
    def mine(choices):
        return lambda *args, **kwargs: (
            choices, 0, {"total_trials": len(choices), "profile": "filter", "submitted": choices},
        )

    monkeypatch.setattr(pipeline, "_mine_profile", mine({"filter": "close"}))
    monkeypatch.setattr(runner, "run_fe_batch_admission", lambda **kwargs: _report())
    df = runner._generate_synthetic_dry_run_market(n_dates=60, n_stocks=10)
    result = pipeline.run(market_df=df)
    assert not validate_factor_manifest(result.manifest_payload)
    assert result.summary["release_status"] == "released"
    assert result.summary["withheld_from_release"] == ["legacy"]
    assert result.summary["cumulative_released_total"] == 1
    monkeypatch.setattr(pipeline, "_mine_profile", mine({}))
    result = pipeline.run(market_df=df)
    assert result.summary["release_status"] == "no_admissions"
    cumulative = json.loads((tmp_path / "cumulative_factor_manifest.json").read_text())
    assert list(cumulative["factors"]) == ["filter"]
    assert not validate_factor_manifest(cumulative)


@pytest.mark.parametrize("field", ["gate6", "gate6_flag", "route", "certificate", "audit", "role", "horizon"])
def test_recomputed_digest_does_not_restore_missing_evidence(field):
    from factor_evaluation.admission import compute_manifest_sha256

    malformed = export_factor_manifest_v1_1(_report(), **PINS)
    assert malformed["factor_compute_role"] == "compatibility_target"
    entry = malformed["factors"]["filter"]
    if field == "gate6":
        entry["qsearch_certificate"]["gates"] = []
    elif field == "gate6_flag":
        entry["gate6_pass"] = True
    elif field == "horizon":
        entry["best_horizon"] = 20
    elif field == "route":
        entry.update(route="MAIN_POOL", gate6_pass=True)
    elif field == "certificate":
        entry.pop("qsearch_certificate")
    elif field == "audit":
        entry["qsearch_gate0"].pop("cutoff_date")
    else:
        malformed.pop("factor_compute_role")
    malformed["manifest_sha256"] = compute_manifest_sha256(malformed)
    with pytest.raises(ValueError):
        ResearchMemory().record_release(malformed)


def test_missing_gate6_rejected_by_all_qsearch_exports():
    report = _report()
    weak = replace(report.batch_result.results["filter"], gates=())
    bad = replace(
        report, batch_result=replace(report.batch_result, results={"filter": weak}),
        certificates={"filter": {**report.certificates["filter"], "gates": []}},
    )
    with pytest.raises(ValueError, match="Gate 6"):
        bad.to_factor_compute_manifest()
    with pytest.raises(ValueError, match="Gate 6"):
        bad.export_factor_manifest(**PINS)
    with pytest.raises(ValueError, match="Gate 6"):
        export_factor_manifest_v1_1(bad, **PINS)
