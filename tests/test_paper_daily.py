from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from short_alpha_admission.paper import paper_preflight, run_paper_daily


def test_daily_paper_uses_provider_and_keeps_an_isolated_book(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    project = root / "short_alpha_admission_system"
    health = paper_preflight(root, project, ["industry_heat"], "2025-02-06")
    assert not health.empty
    assert not health.status.eq("BLOCK").any()

    session = run_paper_daily(
        root=root,
        project_root=project,
        strategy_ids=["industry_heat"],
        trade_date="2025-02-06",
        history_start="2025-01-01",
        output_root=tmp_path,
        run_id="forward_paper_test",
    )
    assert session == tmp_path / "forward_paper_test" / "sessions" / "trade_date=2025-02-06"
    assert (session / "data_health.parquet").exists()
    assert (session / "strategy_status.csv").exists()
    assert (tmp_path / "forward_paper_test" / "paper_daily_pnl.parquet").exists()
    assert (tmp_path / "forward_paper_test" / "paper_rollup_summary.csv").exists()

    repeated = run_paper_daily(
        root=root,
        project_root=project,
        strategy_ids=["industry_heat"],
        trade_date="2025-02-06",
        history_start="2025-01-01",
        output_root=tmp_path,
        run_id="forward_paper_test",
    )
    assert repeated == session
    status = pd.read_csv(session / "strategy_status.csv")
    assert status.loc[0, "strategy_id"] == "industry_heat"


def test_daily_paper_settles_only_the_preceding_session_orders(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    project = root / "short_alpha_admission_system"
    first = run_paper_daily(
        root=root, project_root=project, strategy_ids=["moneyflow_repair"],
        trade_date="2025-02-06", history_start="2025-01-01",
        output_root=tmp_path, run_id="two_day_rehearsal",
    )
    assert len(pd.read_parquet(first / "planned_orders.parquet")) > 0
    assert pd.read_parquet(first / "fills.parquet").empty

    second = run_paper_daily(
        root=root, project_root=project, strategy_ids=["moneyflow_repair"],
        trade_date="2025-02-07", history_start="2025-01-01",
        output_root=tmp_path, run_id="two_day_rehearsal",
    )
    fills = pd.read_parquet(second / "fills.parquet")
    assert not fills.empty
    assert fills["signal_date"].eq(pd.Timestamp("2025-02-06")).all()
    assert fills["entry_date"].eq(pd.Timestamp("2025-02-07")).all()
    assert (second / "paper_report.html").exists()


def test_daily_paper_attaches_regime_observation_without_applying_it(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    project = root / "short_alpha_admission_system"
    regime = tmp_path / "regime"
    regime.mkdir()
    (regime / "regime_snapshot.json").write_text(json.dumps({"status": "STRESS"}), encoding="utf-8")
    (regime / "activation_candidate_plan.csv").write_text("strategy_id,recommended_action\nindustry_heat,PAUSE\n", encoding="utf-8")
    (regime / "manifest.json").write_text(json.dumps({"schema_version": "regime_check/1.0"}), encoding="utf-8")

    session = run_paper_daily(
        root=root, project_root=project, strategy_ids=["industry_heat"],
        trade_date="2025-02-06", history_start="2025-01-01",
        output_root=tmp_path, run_id="regime_attached", regime_check_dir=regime,
    )
    assert (session / "regime_snapshot.json").exists()
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["regime_check"]["application"] == "OBSERVE_ONLY"
