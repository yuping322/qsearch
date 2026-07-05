"""Print a concise summary of the current E5c recommended configuration."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "output" / "beta_alpha_e5c_recommended_config.json"


def main() -> int:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    print(f"name: {cfg['name']}")
    print(f"status: {cfg['status']}")
    print(f"purpose: {cfg['purpose']}")
    print(f"gate: {', '.join(cfg['gate'])}")
    print(f"alpha: {', '.join(cfg['alpha'])}")
    print(f"score_mode: {cfg['score_mode']}")
    print(f"preferred_holding_days: {cfg['preferred_holding_days']}")
    print(f"preferred_top_pct: {', '.join(map(str, cfg['preferred_top_pct']))}")
    print(f"acceptable_top_pct: {', '.join(map(str, cfg['acceptable_top_pct']))}")
    yearly = cfg.get("yearly_profile", {})
    if yearly:
        print("yearly_profile:")
        for year, profile in yearly.items():
            print(f"  {year}: {profile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
