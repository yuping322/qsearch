"""Cross-run behaviour: monitor state/skip/diff and promotion from the cumulative manifest."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from qsearch.routine import monitor_state
from qsearch.routine.factor_monitor import FactorMonitorConfig, RepresentativeFactorSpec
from qsearch.routine.lake_market import expression_supported
from qsearch.routine.monitor_state import (
    diff_tables,
    latest_lake_date,
    run_monitor_with_state,
    would_skip,
)
from qsearch.routine.promotion import load_promoted_specs


def test_expression_supported_only_for_ohlcv_fields() -> None:
    assert expression_supported("rank(close)")
    assert expression_supported("rank(-ts_delta(close, 5))")
    assert not expression_supported("rank(turnover_rate_f)")
    assert not expression_supported("rank(margin_rzye)")


def test_load_promoted_specs_from_cumulative_manifest(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("QSEARCH_FACTOR_COMPUTE_COMMIT", raising=False)
    monkeypatch.delenv("QSEARCH_FACTOR_EVALUATION_COMMIT", raising=False)
    manifest = {
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f_uncond": {"qsearch_expression": "rank(close)", "direction": -1, "best_horizon": 5},
            "f_cond": {
                "qsearch_expression": "ts_std(close, 10)",
                "direction": 1,
                "best_horizon": 20,
                "target_regimes": ["RISK_OFF", "STRESS"],
            },
            "f_unsupported": {"qsearch_expression": "rank(turnover_rate_f)", "direction": 1},
            "f_noexpr": {"direction": 1},
        },
    }
    path = tmp_path / "cum.json"
    from factor_evaluation.admission import compute_manifest_sha256

    manifest.update(factor_compute_role="compatibility_target", factor_compute_commit="1"*40, factor_evaluation_commit="2"*40,
                    generated_at="2026-12-29T00:00:00Z")
    for name, entry in manifest["factors"].items():
        entry.setdefault("best_horizon", 5)
        entry["route"] = "CONDITIONAL_REGIME" if "target_regimes" in entry else "MAIN_POOL"
        entry["gate6_pass"] = True
        entry["qsearch_gate0"] = {
            "factor_name": name, "status": "PASS", "passed": True,
            "n_checked_cells": 30, "n_changed_cells": 0, "cutoff_date": "2026-01-02",
        }
        cert = {
            "factor_name": name, "admitted": True, "causality_passed": True, "causality_audit": entry["qsearch_gate0"],
            "qsearch_expression": entry.get("qsearch_expression", ""), "route": entry["route"],
        }
        if entry["route"] == "MAIN_POOL":
            cert["effective_direction"] = entry["direction"]
            cert["gates"] = [{"name": "gate6_long_only_tradability", "passed": True}]
        else:
            entry["valid_regime"] = "+".join(entry["target_regimes"])
            cert.update(entry)
            cert["gates"] = [
                {"name": key, "passed": True} for key in (
                    "C1_target_icir_oos", "C2_hac_interaction_tstat", "C3_episodes_and_loeo",
                    "C4_off_regime_safety", "C5_lag5_stress", "C6_block_permutation_null",
                )
            ]
        entry["qsearch_certificate"] = cert
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    specs = load_promoted_specs(path)
    assert [s.name for s in specs] == ["f_uncond", "f_cond"]
    assert specs[0].role == "unconditional" and specs[0].direction == -1 and specs[0].family == "mined"
    assert specs[0].horizon == 5
    assert specs[1].role == "conditional" and specs[1].target_regimes == ("RISK_OFF", "STRESS")
    assert len(load_promoted_specs(path, max_factors=1)) == 1
    monkeypatch.setenv("QSEARCH_FACTOR_EVALUATION_COMMIT", "3"*40)
    assert load_promoted_specs(path) == ()
    monkeypatch.delenv("QSEARCH_FACTOR_EVALUATION_COMMIT")
    for field, value in (("target_regimes", ["RISK_ON"]), ("target_regimes", ["unknown"]), ("gate6_pass", False)):
        altered = json.loads(json.dumps(manifest))
        altered["factors"]["f_cond"][field] = value
        altered["manifest_sha256"] = compute_manifest_sha256(altered)
        path.write_text(json.dumps(altered), encoding="utf-8")
        assert load_promoted_specs(path) == ()
    manifest["factors"]["f_cond"]["direction"] = -1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_promoted_specs(path) == ()
    assert load_promoted_specs(None) == ()
    assert load_promoted_specs(tmp_path / "missing.json") == ()
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert load_promoted_specs(tmp_path / "bad.json") == ()

def test_latest_lake_date_and_diff_tables(tmp_path: Path) -> None:
    assert latest_lake_date(None) is None
    assert latest_lake_date(tmp_path) is None
    d = tmp_path / "daily" / "stock_daily"
    d.mkdir(parents=True)
    for name in ("2026_12_24.parquet", "2026_12_25.parquet", "2026_11_30.parquet"):
        (d / name).write_bytes(b"")
    assert latest_lake_date(tmp_path) == "2026-12-25"

    prev = {
        "a": {"row": {"health_status": "HEALTHY", "6m_ic": 0.08}},
        "b": {"row": {"health_status": "DEGRADING", "6m_ic": 0.01}},
        "gone": {"row": {"health_status": "HEALTHY", "6m_ic": 0.01}},
    }
    table = pd.DataFrame(
        [
            {"name": "a", "health_status": "BROKEN", "6m_ic": 0.01},
            {"name": "b", "health_status": "HEALTHY", "6m_ic": 0.012},
            {"name": "fresh", "health_status": "HEALTHY", "6m_ic": 0.05},
        ]
    )
    ch = diff_tables(prev, table)
    assert [x["name"] for x in ch["worsened"]] == ["a"]
    assert [x["name"] for x in ch["improved"]] == ["b"]
    assert [x["name"] for x in ch["new"]] == ["fresh"]
    assert [x["name"] for x in ch["removed"]] == ["gone"]
    assert [x["name"] for x in ch["ic_moves"]] == ["a"]


def test_monitor_skips_when_unchanged_and_evaluates_only_new_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("factor_compute")
    pytest.importorskip("factor_evaluation")
    base = (
        RepresentativeFactorSpec(name="ind_neutral_low_vol_60d", family="低波与防御"),
        RepresentativeFactorSpec(name="amount_stability_20d", family="量价微结构"),
    )
    cfg = FactorMonitorConfig(
        factors=base,
        horizon=5,
        min_observations=15,
        min_dates=10,
        output_dir=str(tmp_path / "out"),
        dry_run=True,
        seed=7,
    )
    state_dir = tmp_path / "state"

    res1, info1 = run_monitor_with_state(cfg, state_dir=state_dir)
    assert res1 is not None and info1["evaluated"] == 2 and info1["reused"] == 0
    latest = str(res1.summary["latest_market_date"])
    assert "首次运行" in res1.report_path.read_text(encoding="utf-8")

    # Lake reports the same newest day -> nothing changed -> skip entirely.
    monkeypatch.setattr(monitor_state, "latest_lake_date", lambda _root: latest)
    res2, info2 = run_monitor_with_state(cfg, state_dir=state_dir)
    assert res2 is None and info2["skipped"] is True

    # Add a promoted (expression) factor: only it is evaluated, old rows are reused.
    mined = RepresentativeFactorSpec(
        name="mined_test",
        family="mined",
        expression="rank(-ts_delta(close, 5))",
        horizon=5,
    )
    cfg3 = replace(cfg, factors=base + (mined,))
    res3, info3 = run_monitor_with_state(cfg3, state_dir=state_dir)
    assert res3 is not None
    assert info3["reused"] == 2 and info3["evaluated"] == 1
    assert set(res3.table["name"]) == {"ind_neutral_low_vol_60d", "amount_stability_20d", "mined_test"}
    assert (res3.table["status"] == "OK").all()
    md = res3.report_path.read_text(encoding="utf-8")
    assert "与上次对比" in md and "新纳入监控" in md and "mined_test" in md

    assert not would_skip(cfg, state_dir=state_dir, lake_date=latest)
    changed_release = replace(cfg3, factors=base + (replace(mined, release_digest="different"),))
    assert not would_skip(changed_release, state_dir=state_dir, lake_date=latest)
    assert not would_skip(replace(cfg3, dry_run=False), state_dir=state_dir, lake_date=latest)
    result, transition = run_monitor_with_state(cfg, state_dir=state_dir)
    assert result is not None and transition["evaluated"] == 0
    assert transition["changes"]["removed"] == [{"name": "mined_test"}]
    assert "mined_test" not in monitor_state.load_state(state_dir)["factors"]
    assert would_skip(cfg, state_dir=state_dir, lake_date=latest)

    # --force ignores state.
    res4, info4 = run_monitor_with_state(cfg3, state_dir=state_dir, force=True)
    assert res4 is not None and info4["evaluated"] == 3 and info4["reused"] == 0


def test_cli_monitor_state_flags_registered() -> None:
    from qsearch.cli.__main__ import main as cli_main

    with pytest.raises(SystemExit) as exc:
        cli_main(["monitor-factors", "--help"])
    assert exc.value.code == 0


def test_would_skip_and_cli_check_skip_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = FactorMonitorConfig(
        factors=(RepresentativeFactorSpec(name="amount_stability_20d", family="量价微结构"),),
        output_dir=str(tmp_path / "out"),
    )
    # No saved state -> never skip.
    assert would_skip(cfg, state_dir=tmp_path / "state", lake_date="2026-12-25") is False

    from qsearch.cli.__main__ import main as cli_main

    cli_main(["monitor-factors", "--check-skip", "--state-dir", str(tmp_path / "state"), "--lake-date", "2026-12-25"])
    out = capsys.readouterr().out
    assert '"skip": false' in out.lower() or '"skip":false' in out.lower()
