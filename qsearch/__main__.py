"""Entry point: ``python -m qsearch``.

Unified CLI gateway: known subcommands (backtest, factors, ...) delegate
to the new dispatcher; ``--transport`` / ``--prefetch`` run the legacy MCP
server path.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from qsearch.core.logging import setup_logging

# ── shared setup (env + logging) ──────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

setup_logging()
logger = logging.getLogger(__name__)

_UNIFIED_SUBCOMMANDS = {"backtest", "factors", "fundamentals", "market", "prewarm", "universes"}


def _run_unified_cli():
    """Forward to the unified CLI dispatcher (``qsearch.cli.__main__``)."""
    from qsearch.cli.__main__ import main as cli_main
    cli_main()


def _prefetch(universes: list[str]):
    """Pre-download market data for given universes."""
    from qsearch.data.market import MarketDataFetcher, fetch_benchmark_returns, get_universe

    fetcher = MarketDataFetcher()
    for name in universes:
        logger.info(f"Prefetching universe: {name}")
        codes = get_universe(name)
        logger.info(f"  {len(codes)} stocks, fetching data...")
        df = fetcher.fetch_stocks(codes, "2020-01-01", "2025-12-31")
        if df is not None:
            logger.info(f"  Done: {len(df):,} records cached")
        else:
            logger.warning(f"  No data fetched for {name}")

    for bm in ("hs300", "zz500"):
        logger.info(f"Prefetching benchmark: {bm}")
        fetch_benchmark_returns(bm, "2020-01-01", "2025-12-31")

    logger.info("Prefetch complete.")


def _run_server(args):
    """Legacy MCP / HTTP server entry (backward compat)."""
    if args.prefetch:
        _prefetch(args.prefetch)
        return

    if args.transport == "http":
        import uvicorn
        from qsearch.api.server import app
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        from qsearch.api.mcp_server import mcp
        if args.transport in ("sse", "streamable-http"):
            os.environ.setdefault("FASTMCP_HOST", args.host)
            os.environ.setdefault("FASTMCP_PORT", str(args.port))
        mcp.run(transport=args.transport)


_SERVER_ONLY_FLAGS = {"--transport", "--prefetch", "--host", "--port"}


def main():
    first = sys.argv[1] if len(sys.argv) >= 2 else ""

    # Known subcommand → unified CLI dispatcher
    if first in _UNIFIED_SUBCOMMANDS:
        _run_unified_cli()
        return

    # --help / -h / no args → unified CLI overview (preferred entry point)
    if not first or first in ("-h", "--help"):
        _run_unified_cli()
        return

    # Explicit server flags → legacy server (backward compat)
    if first in _SERVER_ONLY_FLAGS:
        import argparse
        parser = argparse.ArgumentParser(description="QuantGPT Server")
        parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http", "http"], default="stdio")
        parser.add_argument("--host", default="0.0.0.0")
        parser.add_argument("--port", type=int, default=8003)
        parser.add_argument("--prefetch", nargs="+", metavar="UNIVERSE",
                            help="Pre-download data: hs300 csi500 small_scale")
        args = parser.parse_args()
        _run_server(args)
        return

    # Anything else → unified CLI (including unknown subcommands —
    # the dispatcher prints a helpful error message)
    _run_unified_cli()


main()
