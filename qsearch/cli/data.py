#!/usr/bin/env python3
"""CLI subcommand for Tushare data management.

Usage:
    python -m qgrid.cli data fetch-tushare <api_name> [--universe all] [--start 2000-01-01] ...
    python -m qgrid.cli data list-apis
    python -m qgrid.cli data status [api_name]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Auto-load .env files
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
for env_path in [_PROJECT_ROOT / ".env", _PROJECT_ROOT / ".env.local"]:
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"\'')
                    if key not in os.environ:
                        os.environ[key] = value

from qsearch.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def _resolve_stock_codes(universe: str) -> list[str]:
    """Resolve universe name to stock code list."""
    from qsearch.data.market import get_universe
    try:
        return get_universe(universe)
    except ValueError as e:
        logger.error("Universe resolution failed: %s", e)
        sys.exit(2)


def _handle_fetch_tushare(args: argparse.Namespace):
    """Execute fetch-tushare subcommand."""
    from qsearch.data.tushare_fetcher import get_fetcher, list_available_apis

    api_name = args.api_name
    available = list_available_apis()
    if api_name not in available:
        logger.error(
            "Unknown Tushare API '%s'. Available: %s",
            api_name, ", ".join(sorted(available)),
        )
        sys.exit(2)

    stock_codes = _resolve_stock_codes(args.universe)
    if not stock_codes:
        logger.warning("Empty universe '%s' — nothing to fetch", args.universe)
        return

    logger.info(
        "Fetching Tushare API '%s' for %d stocks (%s ~ %s)",
        api_name, len(stock_codes), args.start, args.end,
    )

    fetcher = get_fetcher(api_name)
    fetcher.delay = args.delay
    fields = args.fields or None

    # Special fast path for moneyflow: date-based market-wide fetch
    if api_name == "moneyflow" and args.moneyflow_market:
        from qsearch.data.tushare_fetcher import MoneyFlowFetcherTushare
        if isinstance(fetcher, MoneyFlowFetcherTushare):
            df = fetcher.fetch_market(
                start_date=args.start,
                end_date=args.end,
                fields=fields,
            )
            logger.info(
                "Market-wide moneyflow fetch returned %d rows",
                len(df) if df is not None else 0,
            )
            return

    df = fetcher.fetch(
        stock_codes=stock_codes,
        start_date=args.start,
        end_date=args.end,
        fields=fields,
        batch_size=args.batch_size,
        force_refresh=args.force_refresh,
    )

    if df is not None and len(df) > 0:
        logger.info(
            "Fetched %d rows from %d stocks (columns: %s)",
            len(df),
            df["stock_code"].nunique() if "stock_code" in df.columns else "?",
            list(df.columns[:10]) if len(df.columns) > 0 else "?",
        )
    else:
        logger.warning("No data returned for API '%s'", api_name)


def _handle_list_apis(args: argparse.Namespace):
    """Execute list-apis subcommand."""
    from qsearch.data.tushare_fetcher import list_available_apis

    apis = list_available_apis()
    if not apis:
        print("No Tushare APIs registered.")
        return

    max_w = max(len(n) for n in apis)
    print(f"{'API Name'.ljust(max_w)}  Description")
    print("-" * (max_w + 60))
    for name, desc in sorted(apis.items()):
        print(f"{name.ljust(max_w)}  {desc}")


def _handle_status(args: argparse.Namespace):
    """Execute status subcommand — show cache coverage."""
    from qsearch.data.tushare_fetcher import list_available_apis
    import pandas as pd

    apis = list_available_apis()
    if args.api_name:
        names = [args.api_name] if args.api_name in apis else []
        if not names:
            logger.error("Unknown API '%s'", args.api_name)
            sys.exit(2)
    else:
        names = sorted(apis.keys())

    for name in names:
        cache_dir = _PROJECT_ROOT / "data" / "tushare" / name
        if not cache_dir.exists():
            print(f"  {name}: NO CACHE (directory does not exist)")
            continue

        parquet_files = list(cache_dir.glob("*.parquet"))
        if not parquet_files:
            print(f"  {name}: EMPTY (0 files)")
            continue

        min_date, max_date = None, None
        for f in parquet_files[:10]:
            try:
                df = pd.read_parquet(f)
                if "trade_date" in df.columns:
                    dates = pd.to_datetime(df["trade_date"])
                    if min_date is None or dates.min() < min_date:
                        min_date = dates.min()
                    if max_date is None or dates.max() > max_date:
                        max_date = dates.max()
            except Exception:
                pass

        date_str = ""
        if min_date is not None:
            date_str = f" ({min_date.date()} ~ {max_date.date()})"

        print(f"  {name}: {len(parquet_files)} stock files{date_str}")


# ── Subcommand registry ───────────────────────────────────────────

_SUBCOMMANDS: dict[str, tuple[argparse.ArgumentParser, callable]] = {}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QuantGPT data management CLI",
    )
    subparsers = parser.add_subparsers(
        title="subcommands", dest="subcommand", required=True,
    )

    # fetch-tushare
    p = subparsers.add_parser("fetch-tushare", help="Download data from a Tushare Pro API")
    p.add_argument("api_name", help="Tushare API name (e.g. daily_basic, stk_limit)")
    p.add_argument("--universe", default="all",
                   help="Stock universe: all, hs300, csi500, csi1000, etc. (default: all)")
    p.add_argument("--start", default="2000-01-01", help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", default="2026-12-31", help="End date (YYYY-MM-DD)")
    p.add_argument("--batch-size", type=int, default=100, help="Stocks per batch (default: 100)")
    p.add_argument("--delay", type=float, default=0.3, help="Seconds between API calls (default: 0.3)")
    p.add_argument("--fields", help="Comma-separated field list (default: API-specific fields)")
    p.add_argument("--moneyflow-market", action="store_true",
                   help="For moneyflow: use market-wide date-based fetch (faster)")
    p.add_argument("--force-refresh", action="store_true",
                   help="Ignore cache and re-fetch all data")
    p.set_defaults(func=_handle_fetch_tushare)

    # list-apis
    p = subparsers.add_parser("list-apis", help="List all registered Tushare APIs")
    p.set_defaults(func=_handle_list_apis)

    # status
    p = subparsers.add_parser("status", help="Show cache coverage for Tushare APIs")
    p.add_argument("api_name", nargs="?", help="API name (omit to show all)")
    p.set_defaults(func=_handle_status)

    return parser


def main():
    parser = _build_parser()
    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
