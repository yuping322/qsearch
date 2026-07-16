#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.paper import paper_preflight, run_paper_daily, run_paper_session
from short_alpha_admission.paper_report import generate_paper_book_report, generate_paper_session_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay registered strategies in paper-only mode")
    parser.add_argument("--strategies", default="e5c,industry_heat,lhb_overlay,structure_repair,moneyflow_confirm,flow_calm_flow_turn")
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
    parser.add_argument("--download-first", action="store_true", help="run incremental data update before paper session")
    parser.add_argument("--gen-html", default=True, action=argparse.BooleanOptionalAction, help="generate HTML report after paper session")
    parser.add_argument("--strategies-from-config", action="store_true", help="use all strategies from admission.yaml (skip unregistered ones)")
    args = parser.parse_args()

    # -- Step 0: Data download --
    if args.download_first:
        print("[run_paper] Downloading incremental data before paper session...")
        inc_script = ROOT / "scripts" / "incremental_update.py"
        if inc_script.exists():
            env = os.environ.copy()
            token = env.get("TUSHARE_TOKEN", "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537")
            env["TUSHARE_TOKEN"] = token
            result = subprocess.run(
                [sys.executable, "-u", str(inc_script)],
                cwd=str(ROOT), env=env, capture_output=False,
            )
            if result.returncode != 0:
                print(f"[run_paper] WARNING: data update returned code {result.returncode}")
            else:
                print("[run_paper] Data update complete", flush=True)
        else:
            print(f"[run_paper] WARNING: incremental_update.py not found at {inc_script}")

    # -- Parse strategies --
    ids = [item.strip() for item in args.strategies.split(",") if item.strip()]

    if args.strategies_from_config:
        from short_alpha_admission.config import load_config
        from short_alpha_admission.registry import build_registry
        from short_alpha_admission.cards import load_card
        config = load_config(PROJECT / "config" / "admission.yaml")
        registry = build_registry(PROJECT)
        config_ids = [a.strategy_id for a in config.allocations if a.allocation > 0 and a.enabled]
        from_config = [sid for sid in config_ids if sid in registry]
        skipped = [sid for sid in config_ids if sid not in registry]
        if skipped:
            print(f"[run_paper] Skipping strategies not in registry: {', '.join(skipped)}")
        # Also skip strategies with max_portfolio_weight <= 0 in their card
        card_filtered = []
        for sid in from_config:
            try:
                spec = registry[sid]
                card = load_card(spec.card_path)
                if card.max_portfolio_weight is not None and card.max_portfolio_weight <= 1e-9:
                    print(f"[run_paper] Skipping {sid}: max_portfolio_weight={card.max_portfolio_weight}")
                    continue
                card_filtered.append(sid)
            except Exception as exc:
                print(f"[run_paper] WARNING: cannot check card for {sid}: {exc}, including anyway")
                card_filtered.append(sid)
        ids = card_filtered
        print(f"[run_paper] Using {len(ids)} strategies from config: {', '.join(ids)}")

    if not ids:
        parser.error("no strategies to run")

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
        # -- HTML report for daily mode --
        if args.gen_html:
            out_dir = Path(args.output_root) / args.run_id
            sessions_dir = out_dir / "sessions"
            if sessions_dir.exists():
                session_dirs = sorted(sessions_dir.glob("trade_date=*"))
                if session_dirs:
                    try:
                        html_path = generate_paper_session_report(session_dirs[-1], run_id=args.run_id)
                        print(f"[run_paper] Session HTML report: {html_path}")
                    except Exception as exc:
                        print(f"[run_paper] WARNING: session HTML report failed: {exc}")
            try:
                book_html = generate_paper_book_report(out_dir, run_id=args.run_id)
                print(f"[run_paper] Book HTML report: {book_html}")
            except Exception as exc:
                print(f"[run_paper] WARNING: book HTML report failed: {exc}")
    else:
        out = run_paper_session(
            root=ROOT, project_root=PROJECT, strategy_ids=ids,
            start=args.start, end=args.end, output_root=Path(args.output_root), run_id=args.run_id,
            weights_text=args.weights, cost=args.cost, paper_slippage_bps=args.paper_slippage_bps,
            capital_base_cny=args.capital_base_cny, min_amount_cny=args.min_amount_cny,
            max_open_gap=args.max_open_gap, participation_rate=args.participation_rate,
        )
        # -- HTML report --
        if args.gen_html:
            try:
                html_path = generate_paper_book_report(out, run_id=args.run_id)
                print(f"[run_paper] HTML report generated: {html_path}")
                print(f"[run_paper] Open in browser: file://{html_path.resolve()}")
            except Exception as exc:
                print(f"[run_paper] WARNING: HTML report failed: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
