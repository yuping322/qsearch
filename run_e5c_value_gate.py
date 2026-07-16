#!/usr/bin/env python3
from __future__ import annotations
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "short_alpha_admission_system" / "src"))

print(f"[{time.strftime('%H:%M:%S')}] Starting e5c_value_gate backtest...", flush=True)
from short_alpha_admission.runner import run_registered

run_registered(
    root=Path("."),
    project_root=Path("short_alpha_admission_system"),
    strategy_ids=["e5c_value_gate"],
    output_root=Path("output/short_alpha_review/runs"),
    run_id="e5c_value_gate_full",
    start="2021-01-01",
    end="2026-07-10",
    config_path=Path("/tmp/e5c_value_gate_config.yaml"),
)
print(f"[{time.strftime('%H:%M:%S')}] Backtest completed!", flush=True)
