#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.paper import paper_preflight, run_paper_daily, run_paper_session


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay registered strategies in paper-only mode")
    parser.add_argument("--strategies", default="e5c,industry_heat,lhb_overlay,moneyflow_repair")
    parser.add_argument("--weights")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--cost", type=float, default=0.0015)
    parser.add_argument("--paper-slippage-bps", type=float, default=5.0)
    parser.add_argument("--capital-base-cny", type=float, default=10_000_000.0)
    parser.add_argument("--min-amount-cny", type=float, default=20_000_000.0)
    parser.add_argument("--max-open-gap", type=float, default=0.07)
    parser.add_argument("--participation-rate", type=float, default=0.02)
    parser.add_argument("--run-id", default="paper_latest")
    parser.add_argument("--trade-date", help="run one idempotent incremental paper session")
    parser.add_argument("--check-only", action="store_true", help="validate current-day source freshness without writing a paper session")
    parser.add_argument("--history-start", default="2021-01-01")
    parser.add_argument("--output-root", default=str(ROOT / "output" / "short_alpha_review" / "paper"))
    args = parser.parse_args()
    ids = [item.strip() for item in args.strategies.split(",") if item.strip()]
    if args.check_only:
        if not args.trade_date:
            parser.error("--check-only requires --trade-date")
        health = paper_preflight(ROOT, PROJECT, ids, args.trade_date, args.weights)
        health.to_csv(sys.stdout, index=False)
        return 2 if health.status.eq("BLOCK").any() else 0
    if args.trade_date:
        run_paper_daily(
            root=ROOT, project_root=PROJECT, strategy_ids=ids, trade_date=args.trade_date,
            history_start=args.history_start, output_root=Path(args.output_root), run_id=args.run_id,
            weights_text=args.weights, cost=args.cost, paper_slippage_bps=args.paper_slippage_bps,
            capital_base_cny=args.capital_base_cny, min_amount_cny=args.min_amount_cny,
            max_open_gap=args.max_open_gap, participation_rate=args.participation_rate,
        )
    else:
        run_paper_session(
            root=ROOT, project_root=PROJECT, strategy_ids=ids,
            start=args.start, end=args.end, output_root=Path(args.output_root), run_id=args.run_id,
            weights_text=args.weights, cost=args.cost, paper_slippage_bps=args.paper_slippage_bps,
            capital_base_cny=args.capital_base_cny, min_amount_cny=args.min_amount_cny,
            max_open_gap=args.max_open_gap, participation_rate=args.participation_rate,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
