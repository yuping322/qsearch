"""
main.py — Factor Governor CLI

提供因子治理的全套命令行操作:
  atlas     — 构建/查询因子地貌图
  momentum  — 因子动量排名/生命周期/监控
  frontier  — 盲区发现/边际IC/新数据建议
  ensemble  — 自适应集成信号/回测
"""

import argparse
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("qsearch.governor")


def _build_db(config_dict: dict):
    from qsearch.governor.config import GovernorConfig
    from qsearch.governor.governor_db import GovernorDB

    db_path = config_dict.get("db_path", "governor.db")
    db = GovernorDB(db_path)
    db.init_schema()

    config = GovernorConfig(**{k: v for k, v in config_dict.items() if k in GovernorConfig.__dataclass_fields__})
    return db, config


def cmd_atlas_build(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
    from qsearch.governor.regime_atlas import AtlasBuilder

    dp = GovernorDataProvider(data_dir=args.data_dir)
    expr = None  # ExpressionUtils removed; uses qsearch.lib.expression directly

    builder = AtlasBuilder(db, dp, expr, config)

    factors = _load_factors(args)
    pools = args.pools.split(",") if args.pools else config.pools

    logger.info(f"Building atlas for {len(factors)} factors across {len(pools)} pools...")
    results = builder.build_atlas(factors, pools, args.start, args.end)

    for pool, pool_results in results.items():
        logger.info(f"  Pool {pool}: {len(pool_results)} factors mapped to regime atlas")

    permanent = builder.find_permanent_factors()
    if permanent:
        logger.info(f"Found {len(permanent)} permanent factors:")
        for pf in permanent[:10]:
            logger.info(f"  {pf.factor_expression[:60]} | pool={pf.pool} | "
                        f"regime={pf.regime_cluster} | IR={pf.ic_ir:.3f} | WR={pf.ic_win_rate:.1%}")

    logger.info("Atlas build complete.")
    return 0


def cmd_atlas_query(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.regime_atlas import AtlasQuery

    query = AtlasQuery(db)

    if args.factor:
        profile = query.factor_profile(args.factor, args.pool or "hs300")
        _print_json(profile)

    if args.regime is not None:
        factors = query.all_permanent_factors()
        _print_json(factors)

    if args.summary:
        summary = query.regime_cluster_summary(args.pool or "hs300", args.regime or 0)
        _print_json(summary)

    return 0


def cmd_momentum_rank(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
    from qsearch.governor.factor_momentum import DailyRanker
    from qsearch.governor.regime_atlas import AtlasBuilder

    dp = GovernorDataProvider(data_dir=args.data_dir)
    expr = None  # ExpressionUtils removed; uses qsearch.lib.expression directly
    builder = AtlasBuilder(db, dp, expr, config)

    ranker = DailyRanker(db, builder, config)
    pool = args.pool or "hs300"

    factors = _load_factors(args)
    for factor in factors:
        snapshot = ranker.compute_and_store(factor, pool)
        if snapshot:
            logger.info(f"  {factor[:60]:<65s} IC20={snapshot.ic_20d:+.4f} "
                        f"Vel={snapshot.ic_velocity:+.4f} Conv={snapshot.conviction_score:.2f} "
                        f"[{snapshot.status}]")

    rankings = ranker.rank_factors_for_today(pool, top_k=args.top_k)
    if rankings:
        print(f"\n{'Rank':<6} {'Factor':<60s} {'IC20d':>8s} {'Velocity':>10s} {'Conviction':>12s} {'Status':>8s}")
        print("-" * 100)
        for r in rankings:
            print(f"{r.rank:<6} {r.factor_expression[:58]:<60s} {r.ic_20d:>+8.4f} "
                  f"{r.ic_velocity:>+10.6f} {r.conviction_score:>12.4f} {r.status:>8s}")

    alerts = ranker.detect_decay_warning(pool)
    if alerts:
        print(f"\nDecay Alerts ({len(alerts)}):")
        for a in alerts:
            print(f"  [{a.severity.upper()}] {a.factor_expression[:60]} "
                  f"vel={a.ic_velocity:+.4f} cusum={a.cusum_stat:.2f}")

    return 0


def cmd_momentum_lifecycle(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.factor_momentum import LifecycleClassifier

    classifier = LifecycleClassifier(db, config)
    report = classifier.get_lifecycle_report()

    print(f"\nLifecycle Report - {report.generated_at}")
    print(f"  Total factors: {report.total_factors}")
    for stage, count in report.by_stage.items():
        print(f"  {stage:<12s}: {count}")
    print(f"  Retired: {report.retired_count}")
    print(f"  Resurrected: {report.resurrected_count}")
    return 0


def cmd_frontier_gaps(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.frontier_miner import CoverageAnalyzer

    analyzer = CoverageAnalyzer(db, config)
    gaps = analyzer.find_coverage_gaps()

    if gaps:
        print(f"\nCoverage Gaps ({len(gaps)}):")
        for g in gaps:
            print(f"  [{g.gap_type.upper()}] {g.description}")
            print(f"    Severity={g.severity:.2f}, Suggested={g.suggested_dimension}")
    else:
        print("No coverage gaps found.")
    return 0


def cmd_frontier_propose(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.frontier_miner import DataDimensionProposer

    proposer = DataDimensionProposer(db, config)
    proposals = proposer.propose_new_dimensions()
    rankings = proposer.rank_dimensions_by_roi()

    print(f"\nData Dimension Proposals ({len(proposals)}):")
    for p in proposals:
        print(f"  [{p.priority}] {p.dimension_name}")
        print(f"    IC_IR gain={p.expected_ic_ir_gain:.2f}, Difficulty={p.difficulty}")

    print("\nROI Rankings:")
    for r in rankings:
        print(f"  {r['dimension']:<30s} ROI={r['roi_score']:.3f} "
              f"Gain={r['expected_ic_ir_gain']:.2f} Diff={r['difficulty']}")
    return 0


def cmd_frontier_marginal_ic(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.frontier_miner import MCICalculator

    calculator = MCICalculator(db, config)
    pool = args.pool or "hs300"

    existing = _load_factors(args)
    candidates = existing
    if len(candidates) > 1:
        existing = candidates[: max(1, len(candidates) // 2)]
        candidates = candidates[max(1, len(candidates) // 2) :]

    for candidate in candidates:
        result = calculator.marginal_ic_contribution(candidate, existing, pool)
        print(f"  {candidate[:60]:<65s} MargIC={result.marginal_ic:+.4f} "
              f"Corr={result.correlation_with_existing:.3f} "
              f"{'POSITIVE' if result.is_positive_contribution else 'NEGATIVE'}")

    return 0


def cmd_ensemble_signal(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
    from qsearch.governor.regime_atlas import AtlasBuilder

    dp = GovernorDataProvider(data_dir=args.data_dir)
    expr = None  # ExpressionUtils removed; uses qsearch.lib.expression directly
    builder = AtlasBuilder(db, dp, expr, config)

    pool = args.pool or "hs300"
    version = args.version or 2

    ensemble = AdaptiveEnsemble(db, builder, dp, expr, config, version=version)
    signal = ensemble.generate_today_signal(pool, n_stocks=args.n_stocks, version=version)

    print(f"\nSignal: {signal.status}")
    print(f"  Pool: {signal.pool}, Date: {signal.trade_date}")
    print(f"  Conviction: {signal.conviction:.3f}")
    print(f"  Factors used: {len(signal.factors_used)}")
    for f in signal.factors_used:
        print(f"    - {f[:80]}")

    if signal.stocks:
        print(f"\n  Selected Stocks ({len(signal.stocks)}):")
        for s in signal.stocks:
            print(f"    {s['stock_code']}  Score={s['score']:.4f}  Close={s.get('close', 0):.2f}")
    else:
        print(f"  Message: {signal.message}")
    return 0


def cmd_ensemble_backtest(args):
    db, config = _build_db(vars(args))
    from qsearch.governor.adaptive_ensemble import AdaptiveEnsemble
    from qsearch.governor.data_provider import GovernorDataProvider
    from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
    from qsearch.governor.regime_atlas import AtlasBuilder

    dp = GovernorDataProvider(data_dir=args.data_dir)
    expr = None  # ExpressionUtils removed; uses qsearch.lib.expression directly
    builder = AtlasBuilder(db, dp, expr, config)

    pool = args.pool or "hs300"
    version = args.version or 2

    ensemble = AdaptiveEnsemble(db, builder, dp, expr, config, version=version)
    signal = ensemble.generate_today_signal(pool, n_stocks=args.n_stocks, version=version)
    result = ensemble.backtest_signal(signal, hold_days=args.hold_days)

    print("\nBacktest Result:")
    print(f"  Signal Status: {signal.status}")
    print(f"  Sharpe: {result['sharpe']:.3f}")
    print(f"  Return: {result['return']:+.2%}")
    print(f"  Max Drawdown: {result['max_drawdown']:+.2%}")
    print(f"  N Trades: {result['n_trades']}")
    return 0


def _load_factors(args) -> list[str]:
    if args.factors_file and os.path.exists(args.factors_file):
        with open(args.factors_file) as f:
            factors = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        return factors

    if args.factors:
        return args.factors

    return [
        "rank(close / ts_mean(close, 20))",
        "rank(ts_delta(close, 10) / ts_std(returns, 20))",
        "rank(volume / adv20 * (close - open) / close)",
        "rank(ts_mean(returns, 5) / ts_std(returns, 20))",
        "rank(roe * 0.6 + pe * 0.4)",
    ]


def _print_json(obj):
    class Encoder(json.JSONEncoder):
        def default(self, o):
            if hasattr(o, "__dict__"):
                return o.__dict__
            return str(o)

    print(json.dumps(obj, indent=2, ensure_ascii=False, cls=Encoder))

# ── tier subcommand ──

def cmd_tier_status(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pipeline.report()
    pipeline.close()
    return 0


def cmd_tier_evaluate(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    promoted = pipeline.evaluate_pending(
        pool=args.pool,
        batch_size=args.batch_size,
        fast_mode=not args.full_eval,
    )
    print(f"\nPromoted to L3: {len(promoted)} factors")
    for name in promoted:
        print(f"  + {name}")
    pipeline.close()
    return 0


def cmd_tier_promote(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pools = args.pools.split(",") if args.pools else None
    promoted = pipeline.promote_watch(pools=pools)
    print(f"\nPromoted to L2: {len(promoted)} factors")
    for name in promoted:
        print(f"  + {name}")
    pipeline.close()
    return 0


def cmd_tier_validate(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    promoted = pipeline.validate_candidate(pool=args.pool)
    print(f"\nPromoted to L1: {len(promoted)} factors")
    for name in promoted:
        print(f"  + {name}")
    pipeline.close()
    return 0


def cmd_tier_demote(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    result = pipeline.check_decay_and_demote(pool=args.pool)
    print(f"\nDemotion results:")
    for key, names in result.items():
        print(f"  {key}: {len(names)}")
        for name in names:
            print(f"  - {name}")
    pipeline.close()
    return 0


def cmd_tier_rebuild(args):
    """Rebuild all factor tiers from real momentum_entries data."""
    import os, sys
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from scripts.rebuild_tiers import rebuild
    result = rebuild(db_path=args.db_path, dry_run=args.dry_run)
    print(f"\nTier rebuild complete:")
    for tier, count in sorted(result.items()):
        print(f"  {tier}: {count}")
    print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="governor",
        description="Factor Governor — 因子治理与自适应集成框架",
    )
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")
    parser.add_argument("--zoo-path", default="alpha_zoo.db", help="AlphaZoo database path")
    parser.add_argument("--data-dir", default="data", help="Data directory")

    sub = parser.add_subparsers(dest="command")

    # ── atlas ──
    atlas = sub.add_parser("atlas", help="Factor Regime Atlas")
    atlas_sub = atlas.add_subparsers(dest="atlas_cmd")

    atlas_build = atlas_sub.add_parser("build", help="Build regime atlas")
    atlas_build.add_argument("--factors", nargs="*", help="Factor expressions")
    atlas_build.add_argument("--factors-file", help="File with factor expressions (one per line)")
    atlas_build.add_argument("--pools", default="hs300,csi500,csi1000,csi2000")
    atlas_build.add_argument("--start", default="2020-01-01")
    atlas_build.add_argument("--end", default="2026-01-01")
    atlas_build.set_defaults(func=cmd_atlas_build)

    atlas_query = atlas_sub.add_parser("query", help="Query regime atlas")
    atlas_query.add_argument("--factor", help="Factor expression to query")
    atlas_query.add_argument("--pool", default="hs300")
    atlas_query.add_argument("--regime", type=int, help="Regime cluster ID")
    atlas_query.add_argument("--summary", action="store_true", help="Show regime cluster summary")
    atlas_query.set_defaults(func=cmd_atlas_query)

    # ── momentum ──
    momentum = sub.add_parser("momentum", help="Factor Momentum Selector")
    mom_sub = momentum.add_subparsers(dest="mom_cmd")

    mom_rank = mom_sub.add_parser("rank", help="Rank factors by momentum")
    mom_rank.add_argument("--factors", nargs="*")
    mom_rank.add_argument("--factors-file")
    mom_rank.add_argument("--pool", default="hs300")
    mom_rank.add_argument("--top-k", type=int, default=20)
    mom_rank.set_defaults(func=cmd_momentum_rank)

    mom_life = mom_sub.add_parser("lifecycle", help="Show factor lifecycle report")
    mom_life.set_defaults(func=cmd_momentum_lifecycle)

    # ── frontier ──
    frontier = sub.add_parser("frontier", help="Data Frontier Mining")
    fr_sub = frontier.add_subparsers(dest="fr_cmd")

    fr_gaps = fr_sub.add_parser("gaps", help="Find coverage gaps")
    fr_gaps.set_defaults(func=cmd_frontier_gaps)

    fr_propose = fr_sub.add_parser("propose", help="Propose new data dimensions")
    fr_propose.set_defaults(func=cmd_frontier_propose)

    fr_mic = fr_sub.add_parser("marginal-ic", help="Compute marginal IC contribution")
    fr_mic.add_argument("--factors", nargs="*")
    fr_mic.add_argument("--factors-file")
    fr_mic.add_argument("--pool", default="hs300")
    fr_mic.set_defaults(func=cmd_frontier_marginal_ic)

    # ── ensemble ──
    ensemble = sub.add_parser("ensemble", help="Adaptive Factor Ensemble")
    ens_sub = ensemble.add_subparsers(dest="ens_cmd")

    ens_signal = ens_sub.add_parser("signal", help="Generate today's trading signal")
    ens_signal.add_argument("--pool", default="hs300")
    ens_signal.add_argument("--n-stocks", type=int, default=20)
    ens_signal.add_argument("--version", type=int, default=2, choices=[1, 2, 3, 4])
    ens_signal.set_defaults(func=cmd_ensemble_signal)

    ens_bt = ens_sub.add_parser("backtest", help="Backtest today's signal")
    ens_bt.add_argument("--pool", default="hs300")
    ens_bt.add_argument("--n-stocks", type=int, default=20)
    ens_bt.add_argument("--version", type=int, default=2, choices=[1, 2, 3, 4])
    ens_bt.add_argument("--hold-days", type=int, default=10)
    ens_bt.set_defaults(func=cmd_ensemble_backtest)

    # tier
    tier = sub.add_parser("tier", help="因子分层生命周期管理")
    tier_sub = tier.add_subparsers(dest="tier_cmd")

    ts = tier_sub.add_parser("status", help="查看分层状态")
    ts.set_defaults(func=cmd_tier_status)

    te = tier_sub.add_parser("evaluate", help="评估 L4 库存因子")
    te.add_argument("--pool", default="csi500")
    te.add_argument("--batch-size", type=int, default=50)
    te.add_argument("--full-eval", action="store_true")
    te.set_defaults(func=cmd_tier_evaluate)

    tp = tier_sub.add_parser("promote", help="跨池验证 L3→L2")
    tp.add_argument("--pools", default=None)
    tp.set_defaults(func=cmd_tier_promote)

    tv = tier_sub.add_parser("validate", help="Regime+时序验证 L2→L1")
    tv.add_argument("--pool", default="hs300")
    tv.set_defaults(func=cmd_tier_validate)

    td = tier_sub.add_parser("demote", help="检查衰减并自动降级")
    td.add_argument("--pool", default="hs300")
    td.set_defaults(func=cmd_tier_demote)

    tr = tier_sub.add_parser("rebuild", help="从 momentum_entries 重建因子分层")
    tr.add_argument("--dry-run", action="store_true", help="仅预览，不写入数据库")
    tr.set_defaults(func=cmd_tier_rebuild)

    return parser


def main(argv: list[str] = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    if hasattr(args, "func"):
        return args.func(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
