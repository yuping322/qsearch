"""Tests for Phase 4: DeepSeek MiningRoutine, clean CLI, and GitHub Actions workflows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from qsearch.cli.__main__ import main as cli_main
from qsearch.routine import MiningRoutine, MiningRoutineConfig


def test_mining_routine_dry_run_isolated_preview(tmp_path, monkeypatch) -> None:
    ag_contracts = pytest.importorskip("alpha_governor.contracts")
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path / "must-not-open"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused")
    assert MiningRoutine(MiningRoutineConfig(dry_run=True, llm_provider="deepseek"))._build_llm_client() is None

    cfg = MiningRoutineConfig(
        modes=("unconditional", "conditional_regime"),
        target_regimes=(("RISK_ON",), ("RISK_OFF", "STRESS")),
        llm_provider="mock",
        llm_budget_calls=4,
        llm_candidates_per_mode=2,
        ga_population=8,
        ga_generations=2,
        horizon=5,
        output_dir=str(tmp_path / "routine_out"),
        seed=17,
        dry_run=True,
    )
    res = MiningRoutine(cfg).run()

    assert res.manifest_path.exists()
    assert res.summary_path.exists()
    assert res.report_path.exists()

    payload = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "qsearch_research_preview/1.0"
    with pytest.raises(ValueError):
        ag_contracts.load_factor_metas_from_manifest(res.manifest_path)
    assert res.summary["release_status"] == "preview"

    summary = json.loads(res.summary_path.read_text(encoding="utf-8"))
    assert summary["unconditional_candidates"] >= 1
    assert summary["conditional_candidates"] >= 1
    assert summary["used_synthetic_data"] is True
    assert summary["causality_violations"] == []

    report_md = res.report_path.read_text(encoding="utf-8")
    assert "QSearch Routine Mining Report" in report_md
    assert "qsearch_research_preview/1.0" in report_md


def test_mining_routine_fails_closed_without_qdata_root(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    cfg = MiningRoutineConfig(
        llm_provider="deepseek",
        output_dir=str(tmp_path / "fail_closed"),
        dry_run=False,
    )
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY|QDATA_ROOT"):
        MiningRoutine(cfg).run()


def test_cli_doctor_and_routine_dry_run(capsys, tmp_path) -> None:
    rc_doc = cli_main(["doctor"])
    assert rc_doc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "packages" in doc_out and "env" in doc_out
    assert "DEEPSEEK_API_KEY_set" in doc_out["env"]

    rc_rt = cli_main(
        [
            "routine",
            "--mode",
            "all",
            "--target-regimes",
            "RISK_OFF,STRESS",
            "--llm",
            "mock",
            "--ga-population",
            "6",
            "--ga-generations",
            "1",
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--dry-run",
        ]
    )
    assert rc_rt == 0
    rt_out = json.loads(capsys.readouterr().out)
    assert Path(rt_out["manifest_path"]).exists()
    assert Path(rt_out["report_path"]).exists()


def test_github_workflows_parse_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for wf in (".github/workflows/ci.yml", ".github/workflows/routine-mining.yml"):
        path = repo_root / wf
        assert path.exists(), f"Missing workflow file: {wf}"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "jobs" in data


def test_trial_ledger_counts_rejected_and_holdout(tmp_path, monkeypatch):
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    from qsearch.routine.trials import record_batch

    batch = record_batch("mode", "d", ["a", "b", "b"], ["b", "c"], {"winner": "a"}, 42)
    assert batch["total_trials"] == 3 and batch["discarded"] == ["b", "c"]
    config = MiningRoutineConfig(
        modes=("unconditional",), dry_run=True, llm_provider="mock", ga_population=6,
        ga_generations=1, llm_candidates_per_mode=2, output_dir=str(tmp_path), holdout_sessions=75,
    )
    result = MiningRoutine(config).run()
    evidence = json.loads((result.run_dir / "trial_ledger.json").read_text(encoding="utf-8"))
    event = json.loads((result.run_dir / "research-events.preview.jsonl").read_text(encoding="utf-8"))
    assert not (result.run_dir / "research-events.jsonl").exists()
    assert event["attempts"] == evidence["total_trials"]
    assert event["event_id"] == evidence["batches"][0]["event_id"]
    w = evidence["windows"]
    assert w["search"]["last"] < w["evaluation"]["first"]
    assert w["gap_sessions"] == config.horizon + 1
    assert w["evaluation"]["sessions"] == 75
    assert not w["independent_lockbox_verified"]
    assert evidence["batches"][0]["fdr_trials"] == evidence["total_trials"] >= evidence["submitted"] > 0
    assert evidence["batches"][0]["status"] == "evaluated"
    with pytest.raises(ValueError, match="fresh research memory"):
        MiningRoutine(config).run()


def test_holdout_prevents_reusing_validation_feedback():
    with pytest.raises(ValueError, match="one profile"):
        MiningRoutineConfig(modes=("unconditional",), max_iterations=2, holdout_sessions=90)


def test_interchange_counts_duplicates_not_pipeline_copies(tmp_path):
    from qsearch.routine.trials import attempt_event, record_batch

    batch = record_batch("profile", "direction", ["a", "b", "b"], ["b", "c"], {"winner": "a"}, 42)
    event = attempt_event("run", 1, batch)
    assert event["attempts"] == 4
    assert event == attempt_event("run", 1, {**batch, "status": "evaluated"})
    assert "attempted" not in event and "generated" not in event
    assert attempt_event("run", 2, batch)["event_id"] != event["event_id"]
