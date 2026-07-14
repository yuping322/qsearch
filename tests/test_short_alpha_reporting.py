from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "short_alpha_admission_system" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.reporting.builder import build_views
from short_alpha_admission.reporting.renderer import render_packet
from short_alpha_admission.reporting.source import RunSource


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_review_packet_renders_from_immutable_fixture(tmp_path: Path) -> None:
    run = tmp_path / "run"
    strategy = run / "fixture"
    strategy.mkdir(parents=True)
    daily = pd.DataFrame({
        "strategy_id": ["fixture", "fixture"],
        "strategy_version": ["v1", "v1"],
        "trade_date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
        "net_return": [0.01, -0.005],
        "nav": [1.01, 1.00495],
        "capital_usage": [0.5, 0.0],
        "active_positions": [2, 0],
        "active_tranches": [1, 0],
        "benchmark_return": [0.002, -0.001],
        "net_excess": [0.008, -0.004],
    })
    daily.to_parquet(strategy / "daily_strategy_pnl.parquet", index=False)
    signals = pd.DataFrame({
        "strategy_id": ["fixture"], "strategy_version": ["v1"],
        "signal_date": pd.to_datetime(["2025-01-02"]), "stock_code": ["sz.000001"],
        "score": [1.0], "target_weight": [1.0], "portfolio_weight": [1.0],
        "beta_tag": ["test"], "alpha_tag": ["test"], "capacity_tag": ["small"],
        "can_enter": [True], "reject_reason": [""], "fill_ratio": [1.0], "entry_price": [10.0],
    })
    signals.to_parquet(strategy / "signal_board.parquet", index=False)
    manifest = {
        "schema_version": "admission_manifest/1.0", "run_id": "fixture_run",
        "start": "2025-01-02", "end": "2025-01-03",
        "strategies": [{"strategy_id": "fixture", "strategy_version": "v1", "portfolio_weight": 1.0}],
        "artifacts": {
            "fixture/daily_strategy_pnl.parquet": _hash(strategy / "daily_strategy_pnl.parquet"),
            "fixture/signal_board.parquet": _hash(strategy / "signal_board.parquet"),
        },
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    source = RunSource.open(run)
    views = build_views(source)
    output = render_packet(views, tmp_path / "packet")
    assert output.joinpath("index.html").exists()
    assert output.joinpath("strategy/fixture.html").exists()
    assert "fixture_run" in output.joinpath("review_manifest.json").read_text(encoding="utf-8")
    assert "组合总览" in output.joinpath("index.html").read_text(encoding="utf-8")
