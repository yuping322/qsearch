"""QSearch v2 unified CLI entry point.

Subcommands:
- ``routine``         — run unattended DeepSeek + GA + FE / alpha-governor MiningRoutine
- ``monitor-factors`` — run representative factor-compute effectiveness & decay monitoring
- ``screen-alt``      — run pre-qdata PIT alternative-data screening CLI
- ``doctor``          — print environment & ecosystem integration health summary (never prints secrets)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import runpy
import sys
from dataclasses import replace
from pathlib import Path

from qsearch.engine.manifest import release_source
from qsearch.routine.config import MiningRoutineConfig
from qsearch.routine.factor_monitor import FactorMonitorConfig
from qsearch.routine.monitor_state import run_monitor_with_state, would_skip
from qsearch.routine.promotion import load_promoted_specs
from qsearch.routine.runner import MiningRoutine


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cmd_doctor(_args: argparse.Namespace) -> int:
    qdata_root = os.environ.get("QDATA_ROOT", "").strip()
    try:
        release_source()
    except ValueError:
        release_pins_valid = False
    else:
        release_pins_valid = True
    report = {
        "release_pins_valid": release_pins_valid,
        "python": sys.version.split()[0],
        "packages": {
            "quant_core": _module_available("quant_core"),
            "qdata": _module_available("qdata"),
            "factor_compute": _module_available("factor_compute"),
            "factor_evaluation": _module_available("factor_evaluation"),
            "alpha_governor": _module_available("alpha_governor"),
        },
        "env": {
            "QDATA_ROOT_set": bool(qdata_root),
            "QDATA_ROOT_exists": bool(qdata_root and Path(qdata_root).expanduser().exists()),
            "DEEPSEEK_API_KEY_set": bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_routine(args: argparse.Namespace) -> int:
    cfg = MiningRoutineConfig.from_file(args.config) if args.config else MiningRoutineConfig()

    overrides: dict[str, object] = {}
    if args.mode:
        if args.mode == "all":
            overrides["modes"] = ("unconditional", "conditional_regime")
        else:
            overrides["modes"] = (args.mode,)
    if args.target_regimes:
        buckets = tuple(
            tuple(tok.strip().upper() for tok in group.split(",") if tok.strip())
            for group in args.target_regimes.split(";")
            if group.strip()
        )
        if buckets:
            overrides["target_regimes"] = buckets
    if args.llm is not None:
        overrides["llm_provider"] = args.llm
    if args.llm_model is not None:
        overrides["llm_model"] = args.llm_model
    if args.llm_budget is not None:
        overrides["llm_budget_calls"] = args.llm_budget
    if args.holdout_sessions is not None:
        overrides["holdout_sessions"] = args.holdout_sessions
    if args.ga_generations is not None:
        overrides["ga_generations"] = args.ga_generations
    if args.ga_population is not None:
        overrides["ga_population"] = args.ga_population
    if args.qdata_root is not None:
        overrides["qdata_root"] = args.qdata_root
    if args.alt_config is not None:
        overrides["alt_overlay_config"] = args.alt_config
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.memory_path is not None:
        overrides["memory_path"] = args.memory_path
    if args.cumulative_manifest is not None:
        overrides["cumulative_manifest_path"] = args.cumulative_manifest
    if args.iterations is not None:
        overrides["max_iterations"] = args.iterations
    if args.dead_end_limit is not None:
        overrides["dead_end_zero_yield_limit"] = args.dead_end_limit
    if args.no_persist_memory:
        overrides["persist_memory"] = False
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.dry_run:
        overrides["dry_run"] = True

    if overrides:
        cfg = replace(cfg, **overrides)

    result = MiningRoutine(cfg).run()
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "run_dir": str(result.run_dir),
                "manifest_path": str(result.manifest_path),
                "release_status": result.summary["release_status"],
                "cumulative_released_total": result.summary["cumulative_released_total"],
                "withheld_from_release": result.summary["withheld_from_release"],
                "cumulative_manifest_path": result.summary.get("cumulative_manifest_path"),
                "memory_path": result.summary.get("memory_path"),
                "summary_path": str(result.summary_path),
                "report_path": str(result.report_path),
                "admitted_total": result.summary["admitted_total"],
                "cumulative_admitted_total": result.summary.get("cumulative_admitted_total"),
                "iterations_run": result.summary.get("iterations_run"),
                "directions_explored": result.summary.get("directions_explored"),
                "newly_pruned_dead_ends": result.summary.get("newly_pruned_dead_ends"),
                "llm_calls_used": result.summary["llm_calls_used"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_monitor_factors(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        # Fall back to repo-relative path when invoked outside repo root.
        repo_cfg = Path(__file__).resolve().parents[2] / args.config
        if repo_cfg.exists():
            cfg_path = repo_cfg
    cfg = FactorMonitorConfig.from_yaml(cfg_path)

    overrides: dict[str, object] = {}
    if args.data_root is not None:
        overrides["data_root"] = args.data_root
    if args.start_date is not None:
        overrides["start_date"] = args.start_date
    if args.end_date is not None:
        overrides["end_date"] = args.end_date
    if args.horizon is not None:
        overrides["horizon"] = args.horizon
    if args.entry_shift is not None:
        overrides["entry_shift"] = args.entry_shift
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.dry_run:
        overrides["dry_run"] = True
    if args.factors:
        wanted = {tok.strip() for tok in args.factors.split(",") if tok.strip()}
        overrides["factors"] = tuple(f for f in cfg.factors if f.name in wanted)

    promoted = (
        ()
        if args.factors
        else load_promoted_specs(args.promoted_file, max_factors=args.max_promoted)
    )
    if promoted:
        known = {f.name for f in cfg.factors}
        overrides["factors"] = tuple(overrides.get("factors", cfg.factors)) + tuple(
            p for p in promoted if p.name not in known
        )

    if overrides:
        cfg = replace(cfg, **overrides)

    if args.check_skip:
        skip = would_skip(cfg, state_dir=args.state_dir, lake_date=args.lake_date)
        print(json.dumps({"skip": skip, "promoted_factors": len(promoted)}))
        return 0

    result, info = run_monitor_with_state(cfg, state_dir=args.state_dir, force=args.force)
    if result is None:
        print(json.dumps({"skipped": True, **info}, ensure_ascii=False, indent=2, default=str))
        return 0
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "run_dir": str(result.run_dir),
                "report_path": str(result.report_path),
                "summary_path": str(result.summary_path),
                "table_path": str(result.table_path),
                "daily_ic_path": str(result.daily_ic_path),
                "latest_market_date": result.summary["latest_market_date"],
                "latest_settled_ic_date": result.summary["latest_settled_ic_date"],
                "latest_regime": result.summary["latest_regime"],
                "ok_factors": result.summary["ok_factors"],
                "error_factors": result.summary["error_factors"],
                "health_status_counts": result.summary["health_status_counts"],
                "reused_factors": info["reused"],
                "evaluated_factors": info["evaluated"],
                "promoted_factors": len(promoted),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_screen_alt(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parents[2] / "scripts" / "screen_alt_parquet.py"
    if not script.exists():
        print(f"screen_alt_parquet.py not found at {script}", file=sys.stderr)
        return 1
    orig_argv = list(sys.argv)
    try:
        sys.argv = [str(script), *args.rest]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = orig_argv
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qsearch", description="QSearch v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check environment & ecosystem contracts")
    p_doc.set_defaults(func=_cmd_doctor)

    p_rt = sub.add_parser("routine", help="Run automated factor mining routine")
    p_rt.add_argument("--config", default=None, help="JSON/YAML MiningRoutineConfig path")
    p_rt.add_argument(
        "--mode",
        choices=["all", "unconditional", "conditional_regime"],
        default=None,
        help="Mining mode filter",
    )
    p_rt.add_argument(
        "--target-regimes",
        default=None,
        help="Target regime buckets separated by ';' (e.g. 'RISK_ON;RISK_OFF,STRESS')",
    )
    p_rt.add_argument("--llm", choices=["deepseek", "mock", "none"], default=None)
    p_rt.add_argument("--llm-model", default=None)
    p_rt.add_argument("--llm-budget", type=int, default=None)
    p_rt.add_argument("--ga-population", type=int, default=None)
    p_rt.add_argument("--holdout-sessions", type=int, default=None)
    p_rt.add_argument("--ga-generations", type=int, default=None)
    p_rt.add_argument("--qdata-root", default=None)
    p_rt.add_argument("--alt-config", default=None, help="Pre-qdata staging alt-data JSON config")
    p_rt.add_argument("--output-dir", default=None)
    p_rt.add_argument("--memory-path", default=None, help="Persistent research_memory.json path")
    p_rt.add_argument("--cumulative-manifest", default=None, help="Cumulative factor_manifest/1.1 output path")
    p_rt.add_argument("--iterations", type=int, default=None, help="Number of iterative research cycles per run")
    p_rt.add_argument("--dead-end-limit", type=int, default=None, help="Consecutive zero-yield runs before pruning")
    p_rt.add_argument("--no-persist-memory", action="store_true", help="Do not write memory or cumulative manifest")
    p_rt.add_argument("--seed", type=int, default=None)
    p_rt.add_argument("--dry-run", action="store_true", help="Run deterministic CI smoke mode")
    p_rt.set_defaults(func=_cmd_routine)

    p_mon = sub.add_parser(
        "monitor-factors",
        help="Monitor effectiveness, decay, lifecycle, crowding, and regime fit of FC factors",
    )
    p_mon.add_argument(
        "--config",
        default="configs/fc_representative_factors.yaml",
        help="YAML/JSON FactorMonitorConfig path",
    )
    p_mon.add_argument("--data-root", default=None, help="Coarse Parquet lake or qdata root")
    p_mon.add_argument("--start-date", default=None)
    p_mon.add_argument("--end-date", default=None)
    p_mon.add_argument("--horizon", type=int, default=None)
    p_mon.add_argument("--entry-shift", type=int, default=None)
    p_mon.add_argument("--factors", default=None, help="Comma-separated subset of factor names")
    p_mon.add_argument("--output-dir", default=None)
    p_mon.add_argument("--seed", type=int, default=None)
    p_mon.add_argument(
        "--state-dir",
        default=None,
        help="Persist per-factor results here; skip unchanged work and report changes vs last run",
    )
    p_mon.add_argument("--force", action="store_true", help="Ignore saved state; recompute everything")
    p_mon.add_argument(
        "--promoted-file",
        default=None,
        help="Cumulative factor manifest (state/cumulative_factor_manifest.json); admitted factors are appended to the monitored set",
    )
    p_mon.add_argument("--max-promoted", type=int, default=40)
    p_mon.add_argument(
        "--check-skip",
        action="store_true",
        help="Only print whether a run is needed ({'skip': bool}) given --state-dir and --lake-date",
    )
    p_mon.add_argument("--lake-date", default=None, help="Newest lake trading day (YYYY-MM-DD) for --check-skip")
    p_mon.add_argument("--dry-run", action="store_true", help="Run deterministic synthetic smoke mode")
    p_mon.set_defaults(func=_cmd_monitor_factors)

    p_alt = sub.add_parser("screen-alt", help="Run pre-qdata alt-data PIT screener")
    p_alt.add_argument("rest", nargs=argparse.REMAINDER)
    p_alt.set_defaults(func=_cmd_screen_alt)

    parsed = parser.parse_args(argv)
    return int(parsed.func(parsed) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
