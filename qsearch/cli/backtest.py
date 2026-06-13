"""Unified backtest CLI — uses AShareBacktestRequest from core.schemas."""
import argparse
import json
import sys


def _build_request(args):
    """Build AShareBacktestRequest from parsed args (lazy import)."""
    from qsearch.core.schemas import AShareBacktestRequest

    return AShareBacktestRequest(
        expression=args.expression,
        universe=args.universe,
        start_date=args.start_date,
        end_date=args.end_date,
        n_groups=args.n_groups,
        holding_period=args.holding_period,
        benchmark=args.benchmark,
        neutralize_industry=args.neutralize_industry,
        neutralize_cap=args.neutralize_cap,
        cost_rate=args.cost_rate,
    )


def _run_backtest(req):
    """Run backtest via services.backtest (lazy import)."""
    from qsearch.data.market import MarketDataFetcher, fetch_benchmark_returns, get_universe
    from qsearch.services.offline.backtest import api_context, run_factor_backtest

    market_df = None
    with api_context():
        fetcher = MarketDataFetcher()
        codes = get_universe(req.universe, date=req.start_date or None)
        market_df = fetcher.fetch_stocks(codes, req.start_date, req.end_date)
        if market_df is None or len(market_df) == 0:
            return {"error": f"No market data for universe={req.universe} date={req.start_date}..{req.end_date}"}
        return run_factor_backtest(
            market_df,
            expression=req.expression,
            n_groups=req.n_groups,
            holding_period=req.holding_period,
            cost_rate=req.cost_rate,
            neutralize_industry=req.neutralize_industry,
            neutralize_cap=req.neutralize_cap,
            universe=req.universe,
        )


def main():
    parser = argparse.ArgumentParser(prog="qsearch-backtest", description="QuantGPT unified backtest CLI")
    parser.add_argument("--expression", required=True, help="FASTEXPR expression")
    parser.add_argument("--universe", default="csi500", help="股票池")
    parser.add_argument("--start-date", dest="start_date", default="", help="YYYY-MM-DD")
    parser.add_argument("--end-date", dest="end_date", default="", help="YYYY-MM-DD")
    parser.add_argument("--n-groups", dest="n_groups", type=int, default=5)
    parser.add_argument("--holding-period", "--horizon", dest="holding_period", type=int, default=5)
    parser.add_argument("--benchmark", default="hs300")
    parser.add_argument("--neutralize-industry", dest="neutralize_industry", action="store_true")
    parser.add_argument("--neutralize-cap", dest="neutralize_cap", action="store_true")
    parser.add_argument("--cost-rate", dest="cost_rate", type=float, default=0.0015)
    parser.add_argument("--output", default="json", choices=["json", "summary"])
    args = parser.parse_args()

    try:
        req = _build_request(args)
    except ImportError as e:
        print(f"ERROR: core.schemas not ready ({e}).", file=sys.stderr)
        sys.exit(2)

    result = _run_backtest(req)
    if "error" in result and not isinstance(result, dict):
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        sys.exit(1)
    if args.output == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        ls_sharpe = result.get("long_short_sharpe", "N/A")
        mono = result.get("monotonicity_score", "N/A")
        ic = result.get("ic_mean", "N/A")
        print(f"long_short_sharpe={ls_sharpe}  monotonicity={mono}  ic_mean={ic}")


if __name__ == "__main__":
    main()
