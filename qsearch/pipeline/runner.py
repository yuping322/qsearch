"""QuantGPT Pipeline Runner — 简化 CLI

所有高级参数通过 qsearch/core/config/pipeline.py 修改默认值。

Usage:
    python -m qsearch.pipeline.runner                  # Smart Pipeline (默认)
    python -m qsearch.pipeline.runner --mode mock      # 快速验证
    python -m qsearch.pipeline.runner --pools hs300    # 指定股票池

Mode 可选: smart, deep, all, mcts, ga, llm, mock
"""

import argparse
import contextlib
import json
import logging
import math as _math
import os
import resource
import platform
import sys
import faulthandler
import time
import warnings
from datetime import datetime
from qsearch.core.config.pipeline import MOCK_OVERRIDES, MINIMAL_SMART_OVERRIDES, DEEP_SMART_OVERRIDES

faulthandler.enable()
sys.setrecursionlimit(3000)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", category=UserWarning, module="scipy")

# 设置虚拟内存上限 (RLIMIT_AS)，尝试防止 macOS OOM 杀掉进程。
# 警告: RLIMIT_AS 在 macOS 上限制的是虚拟地址空间而非 RSS，不能完全防止 OOM kill。
# 配合 _check_memory_pressure() 预检和 per-resource fcntl 锁更可靠。
_MEM_LIMIT_DEFAULT_GB = 8  # 默认 8 GB，足够大多数运行
_mem_limit_gb = int(os.environ.get("QUANTGPT_MEM_LIMIT_GB", str(_MEM_LIMIT_DEFAULT_GB)))
try:
    limit_bytes = _mem_limit_gb * 1024 * 1024 * 1024
    # macOS 不允许降低 RLIMIT_AS 软限制, 先检查当前值
    _cur_soft, _cur_hard = resource.getrlimit(resource.RLIMIT_AS)
    if _cur_hard in (resource.RLIM_INFINITY, -1) or _cur_hard >= limit_bytes:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
except (ValueError, resource.error, PermissionError):
    pass  # logger 尚未初始化, pass 安全


# ── 内存压力预检 (macOS RLIMIT_AS 不可靠, 在加载数据前主动检查) ──


def _check_memory_pressure(min_free_gb: float = 2.0) -> None:
    """Pre-flight memory check — 系统可用内存不足时拒绝启动, 防止 OOM kill。

    在 macOS 上 RLIMIT_AS 限制的是虚拟地址空间而非 RSS, 不能阻止 OOM.
    此检查在加载数据前运行, 让用户有机会先结束竞争进程再重试。
    """
    try:
        import psutil
        mem = psutil.virtual_memory()
        free_gb = mem.available / 1073741824
        if free_gb < min_free_gb:
            logger.error(
                "System memory too low: %.1f GB available (need >= %.1f GB). "
                "Aborting to prevent OOM kill.  Kill other processes and re-run.",
                free_gb, min_free_gb,
            )
            sys.exit(4)
    except ImportError:
        # BUG-AUDIT (2026-06-06): log a warning so a psutil-free
        # host doesn't silently lose the OOM guard.
        logger.warning(
            "psutil not available — OOM guard disabled. Install "
            "psutil to enable the free-memory pre-flight check."
        )


from qsearch.core.logging import setup_logging
from qsearch.engine.zoo import AlphaZoo
from qsearch.infra.resource_lock import single_instance_lock
from qsearch.pipeline.context import PipelineConfig, PipelineContext

setup_logging()
logger = logging.getLogger(__name__)
_root_logger = logging.getLogger()

_PIPELINE_START_TS = None


# ── Mock 覆盖值 ─────────────────────────────────────────────────


# ── 文件日志 ──────────────────────────────────────────────────


def _setup_file_handler(log_dir=None):
    from qsearch.core.logging import setup_pipeline_logging
    return str(setup_pipeline_logging(log_dir))


# ── 配置构建（CLI 覆盖 + config.py 默认） ─────────────────────


def _build_config(mode: str, pools_str: str) -> PipelineConfig:
    """用 config.py 默认值构造 PipelineConfig，再叠加 CLI 覆盖。"""
    config = PipelineConfig()
    config.mode = mode

    if mode == "mock":
        for k, v in MOCK_OVERRIDES.items():
            setattr(config, k, v)
    if mode == "deep":
        for k, v in DEEP_SMART_OVERRIDES.items():
            setattr(config, k, v)

    if pools_str:
        config.stock_pools = [p.strip() for p in pools_str.split(",")]

    return config


# ── MCTS 阶段 ─────────────────────────────────────────────────


def _run_mcts_stage(ctx: PipelineContext) -> int:
    """Stage 1: MCTS + optional DiffSearch via ContinuousSearch."""
    from qsearch.engine import create_evaluator, create_llm
    from qsearch.engine._continuous_search import ContinuousSearch

    pool = ctx.cfg.stock_pools[0] if ctx.cfg.stock_pools else "hs300"
    evaluator, data_label = create_evaluator(
        universe=pool,
        start_date=ctx.cfg.effective_start_date(),
        end_date=ctx.cfg.effective_end_date(),
        holding_period=ctx.cfg.horizon,
        use_mock=ctx.cfg.llm_type == "mock",
    )
    llm = create_llm(ctx.cfg.llm_type)

    logger.info("      Data: %s", data_label)
    logger.info("      LLM:  %s", llm.__class__.__name__)

    cs = ContinuousSearch(
        zoo=ctx.zoo,
        evaluator=evaluator,
        llm=llm,
        db_path=ctx.cfg.db_path,
        target_iterations=ctx.cfg.mcts_target_iters,
        max_hours=ctx.cfg.mcts_max_hours,
        budget_per_search=ctx.cfg.mcts_budget,
        max_iter_per_search=ctx.cfg.mcts_max_iter_per_search,
        enable_diff_optimize=ctx.cfg.mcts_enable_diff_optimize,
        diff_search_iters=ctx.cfg.mcts_diff_iters,
        diff_harden_iters=ctx.cfg.mcts_diff_harden_iters,
        checkpoint_dir=ctx.cfg.checkpoint_dir,
    )

    zoo_before = len(ctx.zoo)
    zoo_before_expressions = {e.expression for e in ctx.zoo}
    cs.run()
    return len(ctx.zoo) - zoo_before





# ── LLM Connectivity Check ─────────────────────────────────────


def _check_llm_connectivity(config) -> bool:
    """Quick pre-flight LLM connectivity test before starting the pipeline.

    Creates an LLM client and sends a trivial prompt. Logs success or failure
    but does NOT abort — the pipeline warns and continues, because a later
    explicit failure is easier to diagnose than a silent early exit.

    Returns True if the check passed (or was skipped for mock mode), False if
    the LLM endpoint is unreachable.
    """
    if config.llm_type == "mock":
        import logging
        logging.getLogger(__name__).debug('[PreFlight] LLM type is mock — skipping connectivity check')
        return True

    import logging
    logger = logging.getLogger(__name__)
    logger.info('[PreFlight] Testing LLM connectivity (%s)…', config.llm_type)
    try:
        from qsearch.engine import create_llm
        llm = create_llm(config.llm_type)
        prompt = 'Reply with exactly one word: ok'
        import time as _t
        t0 = _t.time()
        resp = llm.generate(prompt, system='You are a helpful assistant.')
        elapsed = _t.time() - t0
        ok = resp and resp.strip().lower().startswith('ok')
        if ok:
            logger.info('[PreFlight] LLM (%s) responded in %.1fs — connectivity OK', config.llm_type, elapsed)
        else:
            logger.warning('[PreFlight] LLM (%s) responded (%.1fs) but reply was unexpected: %.60s', config.llm_type, elapsed, resp or '(empty)')
        return ok
    except Exception as e:
        logger.warning('[PreFlight] LLM connectivity check FAILED: %s', e, exc_info=True)
        return False


# ── 配置打印 ──────────────────────────────────────────────────



def _dump_config(config: PipelineConfig):
    logger.info("=" * 68)
    logger.info("  Pipeline Configuration")
    logger.info("  ─────────────────────")
    logger.info("  mode=%-12s db=%-20s output=%s", config.mode, config.db_path, config.output_json)
    logger.info("  llm=%-10s secondary=%-10s concurrent=%d",
                 config.llm_type, config.secondary_llm_type or "none",
                 config.llm_concurrent)
    logger.info("  pools=%s", ", ".join(config.stock_pools))
    logger.info("  dates=%s → %s horizon=%dd",
                 config.effective_start_date(), config.effective_end_date(), config.horizon)
    # Non-smart mode (mcts / ga / llm)
    logger.info("  mcts: iters=%d budget=%d max_h=%.1f diff=%s parallel=%s workers=%d",
                 getattr(config, "mcts_target_iters", 0),
                 getattr(config, "mcts_budget", 0),
                 getattr(config, "mcts_max_hours", 0.0),
                 getattr(config, "mcts_enable_diff_optimize", False),
                 getattr(config, "mcts_parallel", False),
                 getattr(config, "mcts_workers", 1))
    logger.info("  ga:   pop=%d gen=%d",
                 getattr(config, "ga_population_size", 0),
                 getattr(config, "ga_n_generations", 0))
    logger.info("  llm:  rounds=%d per_round=%d crossover=%s mutation=%s",
                 getattr(config, "llm_n_rounds", 0),
                 getattr(config, "llm_n_per_round", 0),
                 getattr(config, "llm_enable_crossover", False),
                 getattr(config, "llm_enable_mutation", False))
    logger.info("  smart: themes=%d probe=%d deep=%d rounds=%d",
                 config.smart_n_themes, config.smart_mcts_probe_iters,
                 config.smart_mcts_deep_iters, config.smart_mcts_max_rounds)
    logger.info("  smart: skip_diff=%s skip_ga=%s skip_gate=%s skip_mcts=%s",
                 getattr(config, "smart_skip_diff", False),
                 getattr(config, "smart_skip_ga", False),
                 getattr(config, "smart_skip_gate", False),
                 getattr(config, "smart_skip_mcts", False))
    logger.info("  gate: L0_ICmin=%.4f L0_IRmin=%.4f",
                 config.level_0_ic_threshold, config.level_0_ir_threshold)
    logger.info("=" * 68)


# ── 最终报告 ──────────────────────────────────────────────────


def _dump_final_report(stats: dict, zoo_before: int, zoo_after: int, elapsed_s: float):
    report_path = os.path.splitext(
        stats.get("_output_json", "pipeline_report.json")
    )[0] + "_report.json"
    report = {
        "timestamp": datetime.now().isoformat(),
        "mode": stats.get("_mode", "unknown"),
        "elapsed_total_s": round(elapsed_s, 1),
        "elapsed_total_min": round(elapsed_s / 60, 1),
        "zoo_before": zoo_before,
        "zoo_after": zoo_after,
        "zoo_added": zoo_after - zoo_before,
        "phases": {},
    }
    for key, val in stats.items():
        if key.startswith("_"):
            report[key.lstrip("_")] = val
        elif key == "smart" and isinstance(val, dict):
            report["phases"]["smart"] = val
            if "phase_times" in val:
                report["phases"]["time_breakdown"] = val["phase_times"]
        elif isinstance(val, dict) and "time_h" in val:
            report["phases"][key] = val
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info("  Report: %s", report_path)
    except Exception as e:
        logger.warning("Failed to write report JSON: %s", e)


def _log_system_info():
    logger.info("  System: Python %s %s %s",
                platform.python_version(), platform.system(), platform.machine())


# ── Research Factor 推广 ──────────────────────────────────────


def _promote_research_factor(exp, ctx, config) -> None:
    try:
        from qsearch.pipeline.runner_util import promote_research_factor
        promote_research_factor(exp, ctx, config)
    except ImportError:
        import logging
        logging.getLogger(__name__).warning(
            "qsearch.pipeline.runner_util not available; skipping research factor promotion"
        )


def _run_hypothesis_wrapper(config: PipelineConfig) -> dict:
    """用 config 中的 research_* 字段跑假设验证。"""
    import json as _json
    import math as _math
    from qsearch.core.hypothesis import Hypothesis, HypothesisZoo
    from qsearch.engine._hypothesis_evaluator import (
        FactorHypothesisEvaluator,
    )
    from qsearch.engine._evaluator_registry import EVALUATOR_REGISTRY
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType

    statement = (config.research_hypothesis or "").strip()
    htype = config.research_hypothesis_type or "factor"
    tc_raw = config.research_type_config or "{}"
    if isinstance(tc_raw, str):
        try:
            type_config = _json.loads(tc_raw)
            if not isinstance(type_config, dict):
                raise ValueError("type-config must decode to a JSON object")
        except (_json.JSONDecodeError, ValueError) as e:
            raise SystemExit(
                f"--type-config is not a valid JSON object: {e}\n"
                f"Received: {tc_raw!r}"
            ) from e
    else:
        type_config = dict(tc_raw) if tc_raw else {}

    confirm_ic = config.research_ic_threshold if config.research_ic_threshold is not None else 0.04
    confirm_ir = config.research_ir_threshold if config.research_ir_threshold is not None else 0.5

    hyp = Hypothesis(
        statement=statement,
        hypothesis_type=htype,
        type_config=type_config,
        test_conditions={
            "universe": config.research_pool or config.stock_pools[0],
            "horizon": config.horizon,
            "search_type": config.mode,
        },
        expected_metrics={"rank_ic_min": confirm_ic, "ic_ir_min": confirm_ir},
    )

    hyp_zoo = HypothesisZoo("hypothesis_zoo.db")
    try:
        hyp.id = hyp_zoo.add(hyp)
        hyp_zoo.update_status(hyp.id, "approved")
        hyp_zoo.update_status(hyp.id, "testing")
        logger.info("[hypothesis] recorded: %s → testing", hyp.id)

        try:
            stats = run_pipeline(config)
        except BaseException:
            try:
                hyp_zoo.update_status(hyp.id, "inconclusive")
            except Exception:
                logger.exception("[hypothesis] failed to mark %s inconclusive on rollback", hyp.id)
            raise

        alpha_zoo = AlphaZoo(config.db_path)
        results = []
        for e in alpha_zoo._entries.values():
            # BUG-AUDIT fix: `.get(k, 0)` does NOT coerce a stored `None`
            # (e.g. when sqlite returns NULL for rank_ic) into 0. Without
            # `or 0` the next line `float(ric)` would raise TypeError
            # ("float() argument must be a string or a real number, not
            # 'NoneType'") and the whole hypothesis run would crash for
            # any entry that came through the null-metric path.
            ric = e.metrics.get("rank_ic", 0) or 0
            try:
                ric_f = float(ric)
            except (TypeError, ValueError):
                continue
            if _math.isnan(ric_f) or _math.isinf(ric_f):
                continue
            results.append({
                "factor_id": e.id,
                "expression": e.expression,
                "rank_ic": ric_f,
                "ic_ir": float(e.metrics.get("ic_ir", 0) or 0),
                "sharpe": float(e.metrics.get("sharpe", 0) or 0),
                "turnover": float(e.metrics.get("turnover", 0) or 0),
            })
        results.sort(key=lambda r: abs(r["rank_ic"]), reverse=True)

        if htype in EVALUATOR_REGISTRY:
            evaluator_cls = EVALUATOR_REGISTRY[htype]
            evaluator = evaluator_cls()
            logger.info("[hypothesis] using evaluator %s for type=%s",
                        evaluator_cls.__name__, htype)
        else:
            logger.warning("[hypothesis] unknown type=%s, falling back to FactorHypothesisEvaluator", htype)
            evaluator = FactorHypothesisEvaluator()
        envelope = evaluator.evaluate(hyp, results)
        verdict = envelope.get("verdict", "inconclusive")
        likelihood = float(envelope.get("confidence_likelihood", 1.0))

        current = hyp_zoo.get(hyp.id)
        if current:
            import math
            prev = float(current.confidence or 0.5)
            updated = 1.0 - (1.0 - prev) * (1.0 - likelihood) if verdict == "confirmed" else prev * (1.0 - likelihood)
            hyp_zoo.update_confidence(hyp.id, round(updated, 4))
        hyp_zoo.update_status(hyp.id, verdict)
        logger.info("[hypothesis] verdict=%s confidence=%.4f (likelihood=%.4f)",
                     verdict, likelihood, likelihood)

        if verdict in ("confirmed", "likely"):
            _promote_research_factor(None, ctx=alpha_zoo, config=config)

    finally:
        hyp_zoo.close()
    return stats


# ── 管线主流程 ─────────────────────────────────────────────────


def run_pipeline(config: PipelineConfig) -> dict:
    """Run the full pipeline. 根据 config.mode 分发。"""
    global _PIPELINE_START_TS
    _setup_file_handler()

    _PIPELINE_START_TS = time.time()
    _PIPELINE_START_DT = datetime.now()
    _log_system_info()

    # Reconstruct and log the full CLI command for audit / reproducibility.
    logger.info("  Cmd: %s", " ".join(sys.argv))
    # Generate per-run output path so each run produces a unique file
    os.makedirs("results", exist_ok=True)
    ts = _PIPELINE_START_DT.strftime("%Y%m%d_%H%M%S")
    config.output_json = f"results/candidates_{ts}.json"

    _dump_config(config)

    # P0: LLM pre-flight check — warn but don't abort
    if config.mode in ("smart", "deep", "all", "mcts", "ga", "llm"):
        _connected = _check_llm_connectivity(config)
        if not _connected:
            logging.getLogger(__name__).warning('[PreFlight] LLM connectivity issue detected — continuing anyway (failure may surface later)')

    ctx = PipelineContext(config)
    stats: dict = {
        "_mode": config.mode,
        "_output_json": config.output_json,
        "_evaluation_profile": getattr(config, "evaluation_profile", "default"),
    }
    zoo_before = len(ctx.zoo)
    zoo_before_expressions = {e.expression for e in ctx.zoo}
    # ── Smart Pipeline ──
    if config.mode in ("smart", "deep", "mock"):
        from qsearch.pipeline.smart_pipeline import SmartPipeline
        logger.info("=" * 68)
        logger.info("  Mode: SMART — LLM-guided themed search")
        logger.info("=" * 68)
        t0 = time.time()
        sp = SmartPipeline(ctx)
        sp.run()
        elapsed = round((time.time() - t0) / 60, 2)

        # v4.2: Only run 3-Level Gate when new factors or P6-passed factors exist
        # (evaluating all zoo factors takes 5min+ and yields nothing when empty).
        zoo_new_count = len(ctx.zoo) - zoo_before
        has_p6 = hasattr(sp, "p6_passed_factors") and bool(sp.p6_passed_factors)
        # Safety net: always scope the post-pipeline gate to newly-created entries,
        # even when P6 passes 0 candidates (e.g. due to evaluator fallback).
        # This avoids re-gating the entire zoo (which costs 5min+ for 50+ factors).
        new_expressions = {e.expression for e in ctx.zoo if e.expression not in zoo_before_expressions}
        if (zoo_new_count > 0 or has_p6) and len(ctx.zoo) > 0:
            logger.info("=" * 68)
            logger.info("  Smart Pipeline: 3-Level Gate + JSON Export")
            logger.info("=" * 68)
            from qsearch.pipeline.io import export_candidates_json
            market_df_for_export = None
            for pool in config.stock_pools:
                try:
                    market_df_for_export = ctx.get_market_df(pool)
                    break
                except Exception as e:
                    logger.warning("Failed loading data for %s: %s", pool, e)
                    continue
            if market_df_for_export is None:
                logger.error(
                    "[ALERT] 无法加载任何 stock_pool (%s) 的市场数据 — "
                    "导出将不经过 3-level gate (raw export), 检查数据源配置。",
                    config.stock_pools,
                )
            # ── smart_skip_gate: 跳过 3-level gate 直接 raw export ──
            if getattr(config, "smart_skip_gate", False):
                logger.info(
                    "  smart_skip_gate=True — 3-level gate 被跳过, "
                    "直接导出 zoo 全部条目 (raw export)"
                )
                market_df_for_export = None
            p6_filter = new_expressions if new_expressions else None
            if has_p6 and sp.p6_passed_factors:
                # P6-passed set is a subset, but use the more precise filter
                p6_filter = {e.expression for e in sp.p6_passed_factors} if sp.p6_passed_factors else new_expressions
            factors = export_candidates_json(
                ctx.zoo, config.output_json,
                ic_threshold=config.level_0_ic_threshold,
                ic_ir_threshold=config.level_0_ir_threshold,
                market_df=market_df_for_export,
                candidates_filter=p6_filter,
                level_1_enable=(config.mode != "mock"),
                run_metadata={
                    "mode": config.mode,
                    "stock_pools": list(config.stock_pools),
                    "start_date": config.effective_start_date(),
                    "end_date": config.effective_end_date(),
                    "horizon": config.horizon,
                    "llm_type": config.llm_type,
                    "market_df_loaded": market_df_for_export is not None,
                    "evaluation_profile": getattr(config, "evaluation_profile", "default"),
                },
            )
            zoo_total = len(ctx.zoo)
            zoo_new = zoo_total - zoo_before
            logger.info(f"  Exported: {len(factors)} candidates -> {config.output_json}  (F_zoo: {zoo_total} 总 / {zoo_new} 本次新增)")
        else:
            factors = []
            logger.info("  No new factors in this run — skipped 3-Level Gate / JSON Export.")
            import json
            os.makedirs(os.path.dirname(config.output_json) or ".", exist_ok=True)
            with open(config.output_json, "w", encoding="utf-8") as f:
                json.dump({
                    "source": "quantgpt_pipeline",
                    "timestamp": datetime.now().isoformat(),
                    "mode": config.mode,
                    "zoo_before": zoo_before,
                    "zoo_after": len(ctx.zoo),
                    "new_factors": 0,
                    "exported_count": 0,
                    "factors": [],
                }, f, ensure_ascii=False, indent=2)

        smart_stats = {
            "zoo_total": len(ctx.zoo),
            "zoo_added": len(ctx.zoo) - zoo_before,
            "elapsed_min": elapsed,
            "theme_count": len(sp.themes),
            "theme_validated_count": sum(1 for v in sp.validated_themes if v.passed),
            "theme_results_count": sum(len(v) for v in sp.theme_results.values()),
            "phase_times": {k: round(v / 60, 2) for k, v in sp._phase_times.items()},
            "error_counts": dict(sp._error_counts),
        }
        stats["smart"] = smart_stats
        from qsearch.engine._time_tracker import report
        report()
        _dump_final_report(stats, zoo_before, len(ctx.zoo), time.time() - _PIPELINE_START_TS)
        ctx.close()
        return stats

    # ── MCTS ──
    if config.mode in ("all", "mcts", "mcts_ga"):
        logger.info("=" * 68)
        logger.info("  Stage 1: MCTS + DiffSearch")
        logger.info("  Zoo before: %d factors", zoo_before)
        logger.info("=" * 68)
        t0 = time.time()
        n_mcts = _run_mcts_stage(ctx)
        stats["mcts"] = {"new_factors": n_mcts, "time_h": round((time.time() - t0) / 3600, 2)}
        logger.info("  Stage 1 done: +%d factors (Zoo: %d total, %sh)",
                     n_mcts, len(ctx.zoo), stats["mcts"]["time_h"])

    # ── GA ──
    if config.mode in ("all", "mcts_ga", "ga"):
        logger.info("=" * 68)
        logger.info("  Stage 2: GA Search")
        logger.info("  Zoo: %d factors available as seeds", len(ctx.zoo))
        logger.info("=" * 68)
        t0 = time.time()
        from qsearch.pipeline.ga_adapter import run_ga_stage
        ga_stats = run_ga_stage(ctx, config.stock_pools)
        total_written = sum(s.get("written", 0) for s in ga_stats.values())
        stats["ga"] = {
            "per_pool": ga_stats,
            "total_written": total_written,
            "time_h": round((time.time() - t0) / 3600, 2),
        }
        logger.info("  Stage 2 done: +%d factors (Zoo: %d total, %sh)",
                     total_written, len(ctx.zoo), stats["ga"]["time_h"])

    # ── LLM Agent ──
    if config.mode in ("all", "llm") and config.llm_type != "mock":
        logger.info("=" * 68)
        logger.info("  Stage 3: LLM Agent Semantic Search")
        logger.info("  Zoo: %d factors available as context", len(ctx.zoo))
        logger.info("=" * 68)
        t0 = time.time()
        from qsearch.pipeline.llm_adapter import run_llm_agent_stage
        llm_stats = run_llm_agent_stage(ctx, config.stock_pools)
        total_written = sum(s.get("written", 0) for s in llm_stats.values())
        stats["llm_agent"] = {
            "per_pool": llm_stats,
            "total_written": total_written,
            "time_h": round((time.time() - t0) / 3600, 2),
        }
        logger.info("  Stage 3 done: +%d factors (Zoo: %d total, %sh)",
                     total_written, len(ctx.zoo), stats["llm_agent"]["time_h"])
    elif config.mode in ("all", "llm") and config.llm_type == "mock":
        logger.warning("Stage 3: SKIPPED — llm_type=mock. Set llm_type=deepseek/... in config.py or --llm deepseek to enable LLM agent.")

    # ── 导出 ──
    if len(ctx.zoo) > 0:
        logger.info("=" * 68)
        logger.info("  Export: 3-Level Gate + JSON")
        logger.info("=" * 68)
        from qsearch.pipeline.io import export_candidates_json
        market_df_for_export = None
        for pool in config.stock_pools:
            try:
                market_df_for_export = ctx.get_market_df(pool)
                break
            except Exception as e:
                logger.warning("Failed loading data for %s: %s", pool, e)
                continue
        if market_df_for_export is None:
            logger.error(
                "[ALERT] 无法加载任何 stock_pool (%s) 的市场数据 — "
                "导出将不经过 3-level gate (raw export), 检查数据源配置。",
                config.stock_pools,
            )
        factors = export_candidates_json(
            ctx.zoo, config.output_json,
            ic_threshold=config.level_0_ic_threshold,
            ic_ir_threshold=config.level_0_ir_threshold,
            market_df=market_df_for_export,
            level_1_enable=(config.mode != "mock"),
            run_metadata={
                "mode": config.mode,
                "stock_pools": list(config.stock_pools),
                "start_date": config.effective_start_date(),
                "end_date": config.effective_end_date(),
                "horizon": config.horizon,
                "llm_type": config.llm_type,
                "market_df_loaded": market_df_for_export is not None,
            },
        )
        logger.info(f"  Exported: {len(factors)} candidates -> {config.output_json}  (F_zoo: {len(ctx.zoo)} 总 / {len(ctx.zoo) - zoo_before} 本次新增)")

    zoo_after = len(ctx.zoo)
    elapsed_s = time.time() - _PIPELINE_START_TS

    logger.info("=" * 68)
    logger.info("  Pipeline Complete  (elapsed: %.1f min)", elapsed_s / 60)
    logger.info("  Mode: %s", config.mode)
    logger.info("  Zoo: %d -> %d (+%d)", zoo_before, zoo_after, zoo_after - zoo_before)
    for stage, s in stats.items():
        if stage.startswith("_"):
            continue
        if isinstance(s, dict):
            compact = {k: v for k, v in s.items() if k not in ("per_pool", "phase_times")}
            logger.info("  %s: %s", stage, compact)
        else:
            logger.info("  %s: %s", stage, s)
    logger.info("=" * 68)

    from qsearch.engine._time_tracker import report
    report()
    _dump_final_report(stats, zoo_before, zoo_after, elapsed_s)
    ctx.close()
    return stats


STABLE_DB = "alpha_zoo_smart_stable.db"
_STABLE_DB_FACTOR_COUNT = 1341


def _smart_memory_autoskip(config):
    """Auto-skip P4 GA when memory <4GB. Warn if --diff enabled but low memory."""
    try:
        import psutil
        mem = psutil.virtual_memory()
        free_gb = mem.available / 1073741824
    except Exception:
        return
    if free_gb >= 4.0 or config.mode not in ("smart", "deep"):
        return
    # Warn if diff is explicitly enabled with low memory
    if not config.smart_skip_diff:
        logger.warning("[MemAutoSkip] --diff enabled with %.1f GB free \xe2\x80\x94 OOM risk", free_gb)
    # Always skip GA (consistently produces 0 factors)
    config.smart_skip_ga = True
    logger.info("[MemAutoSkip] %.1f GB free (<4 GB) \xe2\x80\x94 skip P4 GA", free_gb)


def _warm_start_db(config):
    """Copy stable DB when target is new, skip cold-start GA."""
    if config.mode not in ("smart", "deep") or not os.path.exists(STABLE_DB):
        return 0
    target = config.db_path
    if os.path.exists(target) and os.path.getsize(target) > 1048576:
        return 0
    import shutil
    shutil.copy2(STABLE_DB, target)
    logger.info(
        "[WarmStart] %s -> %s (%d factors, cold-start GA skipped)",
        STABLE_DB, target, _STABLE_DB_FACTOR_COUNT,
    )
    return _STABLE_DB_FACTOR_COUNT


# ── CLI 入口 ──────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="QuantGPT Pipeline Runner — 参数默认值见 qsearch/core/config/pipeline.py"
    )
    parser.add_argument("--mode", default="mock",
                        help="Pipeline mode: smart|deep|all|mcts|ga|llm|mock (default: mock)")
    parser.add_argument("--pools", "--pool", default="",
                        help="Stock pools override (comma-separated, e.g. hs300,csi500)")
    # P1.6 (2026-06-05): explicit horizon override. DataConfig.horizon
    # defaults to 5; for the high-yield preset we want 60 or 40.
    parser.add_argument("--horizon", type=int, default=None,
                        help="Forward return horizon in days (overrides "
                             "DataConfig.horizon; default 5; for "
                             "--high-yield use 60 or 40).")
    # P1.6 (2026-06-05): high-yield preset. Overrides --pools and --horizon
    # with empirically highest-A-grade-rate settings (csi2000+csi1000,
    # horizon=60 default — pass --horizon 40 separately for the second pass).
    # Source: data/alpha_zoo.db SQL aggregation 2026-06-05.
    parser.add_argument("--high-yield", dest="high_yield", action="store_true",
                        default=False,
                        help="P1.6: use csi2000+csi1000 pools (highest A-grade ratio). "
                             "Combine with --horizon 60 (default) or 40 for second pass.")
    parser.add_argument("--llm", default="mock",
                        help="LLM provider: deepseek|openai|claude|mock (default: mock)")
    parser.add_argument("--secondary-llm", dest="secondary_llm", default="",
                        help="Secondary LLM provider for cross-review (default: empty)")
    parser.add_argument("--llm-concurrent", dest="llm_concurrent", type=int, default=None,
                        help="Max concurrent LLM calls (default: from PipelineConfig.llm_concurrent)")
    parser.add_argument("--enable-cross-review", dest="enable_cross_review",
                        action="store_true", default=False,
                        help="Enable LLM cross-review between primary and secondary (default: False)")
    parser.add_argument("--mcts-workers", dest="mcts_workers", type=int, default=None,
                        help="MCTS parallel eval workers (default: PipelineConfig.mcts_workers, reduced to avoid OOM)")
    parser.add_argument("--diff", dest="enable_diff",
                        action="store_true", default=None,
                        help="Enable DiffSearch Phase 5 (default: disabled, portable). Pass --diff to enable. Requires ~8GB+ free RAM.")
    parser.add_argument("--no-diff", dest="enable_diff",
                        action="store_false", default=None,
                        help="Explicitly disable DiffSearch Phase 5 (default).")
    parser.add_argument("--smart-research-seeds", dest="smart_research_seeds",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Enable Phase 2.5: ResearchSeed generation (default: True)")
    parser.add_argument("--smart-research-seeds-mcts-iters", type=int, default=15,
                        help="MCTS iterations per research seed cycle (default: 15)")
    parser.add_argument("--smart-strict-phase-health", dest="smart_strict_phase_health",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="P0.4: raise from P6 if critical phases (P3 MCTS / P4 GA) failed; "
                             "default True (blocks KB writeback on degraded P3/P4). "
                             "Pass --no-smart-strict-phase-health to allow degraded writeback.")
    parser.add_argument("--smart-wq-v3-cross-pool", dest="smart_wq_v3_cross_pool",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Q3: run v3 cross-pool validation (13 pools) on P6 top-20 "
                             "before LLM gate. Off by default (adds ~4-8 min to P6).")
    parser.add_argument("--smart-theme-file", dest="smart_theme_file", default="",
                        type=str,
                        help="Path to a JSON file containing pre-defined SearchTheme objects (overrides LLM-generated themes).")
    parser.add_argument("--minimal", action="store_true", default=False,
                        help="Use minimal iterations/population for a quick validation run (real LLM + real data, but tiny iterations)")
    parser.add_argument("--db", default="alpha_zoo.db",
                        help="Database file path. When omitted, a timestamped alpha_zoo_<ts>.db is auto-created per run.")
    parser.add_argument("--no-single-instance", dest="no_single_instance",
                        action="store_true", default=False,
                        help="Skip the cross-process single-instance lock (use when running isolated instances)")
    args = parser.parse_args()

    # P0.5: warn loudly if the operator is running production with the
    # mock defaults. The defaults were changed to ``mock`` in e407b19
    # (2026-06-04) so smoke tests don't accidentally hit a paid LLM, but
    # this also means a forgotten ``--mode smart`` on a prod run will
    # silently produce no LLM work. Set ``QUANTGPT_REQUIRE_NON_MOCK=1``
    # to fail-fast in that case (used by CI).
    # Check both --mode=mock and --llm=mock; either one defeats non-mock enforcement.
    bad = []
    if args.mode == "mock":
        bad.append("--mode=mock")
    if args.llm == "mock":
        bad.append("--llm=mock")
    if bad and os.environ.get("QUANTGPT_REQUIRE_NON_MOCK") == "1":
        logger.error(
            "QUANTGPT_REQUIRE_NON_MOCK=1 but %s selected. Refusing to run: "
            "pass --mode smart --llm deepseek (or unset the env var) and re-run.",
            " and ".join(bad),
        )
        sys.exit(2)
    if args.mode in ("mock",) and "--mode" not in sys.argv:
        # e407b19: --mode default is 'mock' (smoke-test friendly).
        logger.warning(
            "[runner]  --mode not specified, defaulting to 'mock' (smoke-test mode). "
            "Pass --mode smart explicitly to suppress this message. "
        )
    if args.llm in ("mock",) and "--llm" not in sys.argv:
        # e407b19: --llm default is 'mock' (smoke-test friendly).
        logger.warning(
            "[runner]  --llm not specified, defaulting to 'mock' (no real LLM). "
            "Pass --llm deepseek explicitly to suppress this message. "
        )

    # Log a strong warning if mock LLM is explicitly requested
    if args.llm in ("mock", "Mock"):
        logger.warning(
            "[runner]  --llm=mock selected - no real LLM inference. "
            "Factors will bypass LLM gate (P6) and LLM agent (P3.5). "
            "Use only for debugging. Suppress with --llm deepseek."
        )
    if args.mode in ("mock",):
        logger.warning(
            "[runner]  --mode=mock selected - quick verification only. "
            "No real factor mining, no MCTS, no GA. Use only for smoke tests."
        )

    # --minimal standalone: auto-set mode=smart when no explicit --mode
    if args.minimal and "--mode" not in sys.argv:
        args.mode = "smart"
        logger.warning(
            "--minimal implies --mode smart (override with --mode mock/deep)"
        )
    if args.minimal and "--llm" not in sys.argv:
        logger.info("--minimal: using default llm=deepseek. Pass --llm to override.")

    config = _build_config(args.mode, args.pools)
    if args.llm:
        # Only apply --llm override when explicitly passed on the CLI.
        # Without this guard, the default value ("deepseek") silently
        # overrides mode-specific llm_type (e.g. MOCK_OVERRIDES' "mock").
        if "--llm" in sys.argv:
            config.llm_type = args.llm
    if args.secondary_llm:
        config.secondary_llm_type = args.secondary_llm
    if args.llm_concurrent is not None:
        config.llm_concurrent = args.llm_concurrent
    if args.mcts_workers is not None:
        config.mcts_workers = args.mcts_workers
    if args.enable_diff is not None:
        config.smart_skip_diff = not args.enable_diff
        logger.info("  --diff=%s \u2192 smart_skip_diff=%s", args.enable_diff, config.smart_skip_diff)
    if args.enable_cross_review:
        config.enable_cross_review = True
    # Only apply when explicitly passed (guards MOCK_OVERRIDES)
    if "--smart-research-seeds" in sys.argv or "--no-smart-research-seeds" in sys.argv:
        config.smart_research_seeds = args.smart_research_seeds
    config.smart_research_seeds_mcts_iters = args.smart_research_seeds_mcts_iters
    # P0.5: Resolve smart_strict_phase_health default. The config default
    # is now True (block KB writeback on degraded P3/P4). The CLI flag
    # supports --no-smart-strict-phase-health to opt out. argparse uses
    # default=None to detect "user did not pass the flag" so we fall
    # back to the config default.
    if args.smart_strict_phase_health is not None:
        config.smart_strict_phase_health = args.smart_strict_phase_health
    # Q3: v3 跨池验证开关. 默认 off, --smart-wq-v3-cross-pool 打开.
    if args.smart_wq_v3_cross_pool is not None:
        config.smart_run_wq_v3_cross_pool = args.smart_wq_v3_cross_pool
    if args.smart_theme_file:
        config.smart_theme_file = args.smart_theme_file

    # P0: LLM runtime guard — refuse to run production mode with mock LLM.
    if config.llm_type == "mock" and config.mode not in ("mock", "smart", "mcts", "ga", "deep", "all"):
        logger.error(
            "Refusing to run mode=%s with llm_type=mock. "
            "Pass --llm deepseek (or another provider) for real LLM inference, "
            "or use --mode mock for smoke tests.",
            config.mode,
        )
        sys.exit(3)

    # Warn when minimal overrides are active so operators don't confuse it as production.
    if args.minimal:
        logger.warning("--minimal active: ~10min bulk factor run (C-grade+). NOT a production A-grade run.")
    # --minimal: 用最小参数覆盖——所有 phase 开启但迭代/种群缩到最小
    if args.minimal and config.mode in ("smart", "deep", "mock"):
        for k, v in MINIMAL_SMART_OVERRIDES.items():
            setattr(config, k, v)

    # H2: --pools 显式指定时覆盖 MINIMAL_SMART_OVERRIDES 的 stock_pools
    if args.pools:
        config.stock_pools = [p.strip() for p in args.pools.split(",")]

    # P1.6 (2026-06-05): explicit horizon override
    if args.horizon is not None:
        config.horizon = args.horizon
        logger.info("  horizon override: %d", config.horizon)

    # P1.6 (2026-06-05): --high-yield preset. Overrides --pools with
    # empirically highest-A-grade-rate pools (csi2000 + csi1000). When
    # combined with --horizon 60 (default DataConfig.horizon), this is
    # the gold-mine combination. Run twice (60 then 40) for best coverage.
    if args.high_yield:
        from qsearch.core.config.pipeline import HIGH_YIELD_POOLS
        config.stock_pools = list(HIGH_YIELD_POOLS)
        logger.info(
            "[HighYield] stock_pools=%s (highest A-grade ratio per 2026-06-05 SQL aggregation)",
            config.stock_pools,
        )

    # --db: auto-timestamp per-run; shared resources protected by per-resource fcntl locks
    # Shared resources (ger.db, checkpoints/, docs/knowledge/, hypothesis_zoo.db)
    # are protected by per-resource fcntl locks and WAL + busy_timeout.
    # Only the alpha_zoo DB is per-run — everything else shares the same files.
    if "--db" not in sys.argv:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.db_path = f"alpha_zoo_{ts}_{os.getpid()}.db"
    else:
        config.db_path = args.db
    logger.info("  db=%-20s  (shared: ger.db checkpoints/ docs/knowledge/ hypothesis_zoo.db via fcntl locks + WAL)", config.db_path)

    # Pre-flight memory check — abort early if system memory is too low to prevent OOM.
    _check_memory_pressure()
    
    # Warm-start: pre-load verified factors from stable DB (skip cold-start GA)
    _warm_start_db(config)
    
    # Memory-aware auto-skip: skip P4 GA + P5 DiffSearch when <4GB free
    _smart_memory_autoskip(config)

    if args.no_single_instance:
        logger.warning("[runner] --no-single-instance: skipping pipeline lock — ensure no concurrent runs to avoid OOM.")
        if config.research_hypothesis:
            _run_hypothesis_wrapper(config)
        else:
            run_pipeline(config)
    else:
        # Scope the pipeline lock per-DB so that:
        # - Auto-generated alpha_zoo_<ts>.db instances never conflict (each gets its own lock).
        # - Two runs with the SAME explicit --db path are serialized (correct).
        # - Two runs with DIFFERENT explicit --db paths run concurrently.
        # Shared resources (ger.db, checkpoints/, docs/knowledge/, hypothesis_zoo.db)
        # are protected by per-resource fcntl locks + WAL + busy_timeout.
        _lock_scope = config.db_path
        _lock_ctx = single_instance_lock(scope_id=_lock_scope)
        with _lock_ctx:
            if config.research_hypothesis:
                _run_hypothesis_wrapper(config)
            else:
                run_pipeline(config)


def psmart_main():
    """Backward compat: 等价于 --mode smart."""
    # Remove --mode and its value, then prepend --mode smart
    filtered = []
    skip_next = False
    for a in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if a == "--mode":
            skip_next = True
            continue
        filtered.append(a)
    sys.argv = [sys.argv[0], "--mode", "smart"] + filtered
    main()


if __name__ == "__main__":
    main()
