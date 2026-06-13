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
        # Reduce memory pressure
        mcts_workers=2,
        llm_concurrent=2,
    )

    logger.info(f"Starting parallel search: pool={args.pool}, h={args.horizon}, db={args.db}")
    logger.info(f"  Theme file: {args.theme_file}")
    logger.info(f"  MCTS budget: {args.budget}")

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
