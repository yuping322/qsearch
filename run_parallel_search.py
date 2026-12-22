"""
Parallel factor search script — runs independently of the main pipeline.
Targets h=5 horizon with zt/strong/event fields that show strong signals at short horizons.

Usage:
    python run_parallel_search.py --pool csi1000 --horizon 5 --db alpha_zoo_parallel.db
    python run_parallel_search.py --pool csi2000 --horizon 5 --db alpha_zoo_parallel.db
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f'logs/parallel_search_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    ]
)
logger = logging.getLogger("parallel_search")

def main():
    parser = argparse.ArgumentParser(description="Parallel factor search")
    parser.add_argument("--pool", default="csi1000", help="Stock pool (csi1000, csi2000, hs300, csi500)")
    parser.add_argument("--horizon", type=int, default=5, help="Forward return horizon")
    parser.add_argument("--db", default="alpha_zoo_parallel.db", help="Output database path")
    parser.add_argument("--llm", default="deepseek", help="LLM provider")
    parser.add_argument("--mode", default="smart", help="Pipeline mode")
    parser.add_argument("--theme-file", default="themes_v8.json", help="Theme file")
    parser.add_argument("--budget", type=int, default=30, help="MCTS budget per theme")
    parser.add_argument(
        "--profile",
        default="default",
        choices=["default", "high_attack"],
        help="Evaluation profile (default or high_attack right-tail barbell gate)",
    )
    args = parser.parse_args()

    # Build config
    from qsearch.pipeline.context import PipelineConfig, PipelineContext
    from qsearch.pipeline.runner import run_pipeline

    config = PipelineConfig(
        mode=args.mode,
        llm_type=args.llm,
        db_path=args.db,
        smart_theme_file=args.theme_file,
        stock_pools=[args.pool],
        horizon=args.horizon,
        mcts_budget=args.budget,
        evaluation_profile=args.profile,
        # Reduce memory pressure
        mcts_workers=2,
        llm_concurrent=2,
    )

    logger.info(f"Starting parallel search: pool={args.pool}, h={args.horizon}, db={args.db}")
    logger.info(f"  Theme file: {args.theme_file}")
    logger.info(f"  MCTS budget: {args.budget}")
    if args.profile == "high_attack":
        import json
        from pathlib import Path

        from qsearch.core.high_attack_profile import FALSIFIED_DEAD_ENDS, HighAttackThresholds

        th = HighAttackThresholds()
        themes = json.loads(Path(args.theme_file).read_text(encoding="utf-8"))
        for item in themes:
            if "forbidden_dead_ends" in item:
                raise ValueError(f"Theme {item.get('name')} uses legacy key forbidden_dead_ends; use forbidden_patterns")
            if not item.get("seed_hints"):
                raise ValueError(f"Theme {item.get('name')} missing seed_hints")
        logger.info(
            "  High-Attack profile active: min_top10_cagr=%.0f%%, min_sortino=%.2f, "
            "min_payoff=%.2f, max_corr_def=%.2f, dead_ends=%d, themes=%d",
            th.min_top10_cagr * 100,
            th.min_sortino,
            th.min_payoff_ratio,
            th.max_corr_vs_defensive,
            len(FALSIFIED_DEAD_ENDS),
            len(themes),
        )

    try:
        with PipelineContext(config) as ctx:
            result = run_pipeline(config)
            logger.info(f"Pipeline complete: {result}")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
