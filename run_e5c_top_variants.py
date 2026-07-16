#!/usr/bin/env python3
"""Run full-system backtests for the top E5c variant(s).

Launches background backtest processes for selected variants.
Usage: python3 run_e5c_top_variants.py [variant1 variant2 ...]
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

# ── Top-4 from signal-level comparison ──
TOP_VARIANTS = [
    "e5c_s4_value_trend",      # #1: pure alpha, no gate
    "e5c_s2_multisource",      # #2: different gate (mom_10 + high_pct_52w)
    "e5c_value_plus",          # #3: value gate + richer alpha
    "e5c_value_momentum_gate", # #4: value + momentum gate
]

# Base config template
CONFIG_TEMPLATE = """schema_version: admission_config/1.1
mode: admission

data:
  provider: local_tushare
  root: ../data
  strict: true

run:
  run_id: e5c_{variant}_full
  start: 2021-01-01
  end: 2026-07-10

strategies:
  - {{strategy_id: {sid}, version: d10_{vname}, allocation: 1.0}}

execution:
  default_entry: next_vwap
  scenarios: [next_open, next_vwap, next_close]
  one_way_costs: [0.0015]
  primary_scenario: next_vwap_15bp_2pct
  participation_rate: 0.02
  min_amount_cny: 20000000
  max_open_gap: 0.07
  stop_loss_pct: 0.05
  trailing_stop_pct: 0.05
  block_st: true
  block_suspended: true
  block_limit_locked: true
  block_b_share: true
  block_star_board: true
  renormalize_after_reject: false

portfolio:
  capital_base_cny: 10000000

outputs:
  root: output/short_alpha_review/runs
  fingerprint_inputs: false

periods:
  research: [2021-01-01, 2022-12-31]
  validation: [2023-01-01, 2024-06-30]
  lockbox: [2024-07-01, 2026-07-10]
"""

PROJECT_ROOT = Path("short_alpha_admission_system")
OUTPUT_ROOT = Path("output/short_alpha_review/runs")


def _sid_to_vname(sid: str) -> str:
    """Convert e5c_s4_value_trend → s4_value_trend."""
    return sid.replace("e5c_", "", 1)


def main():
    variants = sys.argv[1:] if len(sys.argv) > 1 else TOP_VARIANTS[:2]  # default: top 2
    print(f"Will run {len(variants)} full-system backtest(s): {variants}", flush=True)
    
    for sid in variants:
        vname = _sid_to_vname(sid)
        run_id = f"e5c_{vname}_full"
        
        # Check if already exists
        final_dir = OUTPUT_ROOT / run_id
        if final_dir.exists():
            print(f"  ⏭️  {run_id} already exists, skipping", flush=True)
            continue
        
        # Write config
        config_path = Path(f"/tmp/e5c_{vname}_config.yaml")
        config_text = CONFIG_TEMPLATE.format(variant=vname, sid=sid, vname=vname)
        config_path.write_text(config_text, encoding="utf-8")
        
        # Build command
        python_code = (
            f"from pathlib import Path; import sys; "
            f"sys.path.insert(0, 'short_alpha_admission_system/src'); "
            f"from short_alpha_admission.runner import run_registered; "
            f"run_registered(root=Path('.'), project_root=Path('short_alpha_admission_system'), "
            f"strategy_ids=['{sid}'], output_root=Path('output/short_alpha_review/runs'), "
            f"run_id='{run_id}', start='2021-01-01', end='2026-07-10', "
            f"config_path=Path('/tmp/e5c_{vname}_config.yaml'))"
        )
        
        log_path = Path(f"/tmp/e5c_{vname}_full.log")
        print(f"  🚀 Launching {run_id}... (log: {log_path})", flush=True)
        
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                ["python3", "-c", python_code],
                stdout=log, stderr=subprocess.STDOUT,
                cwd=Path(".").resolve(),
            )
        print(f"     PID={proc.pid}", flush=True)
        time.sleep(2)  # brief pause between launches
    
    print(f"\nAll backtests launched. Check logs in /tmp/e5c_*.log", flush=True)
    print("Monitor progress with: tail -f /tmp/e5c_*.log", flush=True)


if __name__ == "__main__":
    main()
