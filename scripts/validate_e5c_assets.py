"""Validate the current E5c asset bundle.

This is a lightweight guardrail script that checks the recommended
configuration and the core docs/results that describe the current
main version.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    PROJECT_ROOT / "output" / "beta_alpha_e5c_recommended_config.json",
    PROJECT_ROOT / "output" / "beta_alpha_proxy_results.json",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_decision.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_overview.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_structure_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_holding_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_cost_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_yearly_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_gate_ablation_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_scan_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_config_note.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_runbook.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_assets_manifest.md",
    PROJECT_ROOT / "docs" / "beta_alpha_e5c_quick_check.md",
]


def main() -> int:
    errors: list[str] = []
    for path in REQUIRED_FILES:
        if not path.exists():
            errors.append(f"missing: {path.relative_to(PROJECT_ROOT)}")

    cfg_path = PROJECT_ROOT / "output" / "beta_alpha_e5c_recommended_config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - guardrail output
        errors.append(f"config unreadable: {exc}")
        cfg = {}

    expected_gate = ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"]
    expected_alpha = ["factor_basis_ic_sma20"]
    if cfg.get("gate") != expected_gate:
        errors.append(f"gate mismatch: {cfg.get('gate')} != {expected_gate}")
    if cfg.get("alpha") != expected_alpha:
        errors.append(f"alpha mismatch: {cfg.get('alpha')} != {expected_alpha}")
    if cfg.get("preferred_holding_days") != 10:
        errors.append(f"preferred_holding_days mismatch: {cfg.get('preferred_holding_days')} != 10")

    if errors:
        print("E5c asset validation failed:")
        for err in errors:
            print(f"- {err}")
        return 1

    print("E5c asset validation passed.")
    print(f"files_checked: {len(REQUIRED_FILES)}")
    print(f"gate: {', '.join(cfg['gate'])}")
    print(f"alpha: {', '.join(cfg['alpha'])}")
    print(f"holding_days: {cfg['preferred_holding_days']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
