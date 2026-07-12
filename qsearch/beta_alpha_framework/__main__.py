"""CLI for the beta + alpha framework PoC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qsearch.beta_alpha_framework.config import FrameworkConfig
from qsearch.beta_alpha_framework.pipeline import run_framework


def main() -> None:
    parser = argparse.ArgumentParser(description="Run beta + alpha framework PoC")
    parser.add_argument("--panel", default="data/panel_with_correct_returns_extended.parquet")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="output/beta_alpha_framework")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--forward-return-col", default="correct_fwd_ret_5")
    parser.add_argument("--cost-bps", type=float, default=15.0)
    parser.add_argument("--top-beta-n", type=int, default=3)
    parser.add_argument("--top-stock-n", type=int, default=30)
    parser.add_argument("--rebalance-every-n-days", type=int, default=5)
    args = parser.parse_args()

    cfg = FrameworkConfig(
        panel_path=Path(args.panel),
        data_root=Path(args.data_root),
        output_dir=Path(args.output_dir),
        start_date=args.start_date,
        end_date=args.end_date,
        forward_return_col=args.forward_return_col,
        cost_bps=args.cost_bps,
        top_beta_n=args.top_beta_n,
        top_stock_n=args.top_stock_n,
        rebalance_every_n_days=args.rebalance_every_n_days,
    )
    summary = run_framework(cfg)
    print(json.dumps(summary["performance"], ensure_ascii=False, indent=2))
    print(f"Artifacts written to: {summary['artifacts']['summary']}")


if __name__ == "__main__":
    main()
