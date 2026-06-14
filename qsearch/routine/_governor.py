
"""qsearch.routine._governor — GovernorRoutine: Factor Governor Phase 1-4 调度器。

职责边界: 纯 Governor Phase 1-4 因子治理，不含 PortfolioBuilder / Monitor / Feedback。
与 EndToEndRoutine 形成职责分层。
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any

from qsearch.routine._base import (
    REPO_ROOT, OUTPUT_DIR, STATE_PATH, GOVERNOR_DB_PATH, ALPHA_ZOO_PATH,
    FACTORS_MASTER_PATH, DATA_DIR, DEFAULT_POOLS, POOL_TOP_K,
    THRESHOLDS, _shutdown_requested, _install_signal_handlers,
    phase_timeout, PhaseTimeoutError, load_factors, load_state, save_state,
    save_report, _print_summary, logger,
)

logger = logging.getLogger("routine.governor")


class GovernorRoutine:
    """Governor 例行调度器 — 编排 Phase 1-4 按频率运行。

    职责边界: 纯 Governor Phase 1-4 因子治理，不含 PortfolioBuilder / Monitor / Feedback。
    与 EndToEndRoutine 形成职责分层。
    """

    def __init__(
        self,
        governor_db_path: str = str(GOVERNOR_DB_PATH),
        alpha_zoo_path: str = str(ALPHA_ZOO_PATH),
        data_dir: str = str(DATA_DIR),
        pools: list[str] | None = None,
        factors: list[str] | None = None,
        factors_file: str | None = None,
    ):
        self.governor_db_path = governor_db_path
        self.alpha_zoo_path = alpha_zoo_path
        self.data_dir = data_dir
        self._data_mode = "unknown"
        self.pools = pools or DEFAULT_POOLS
        self.factors = factors
        self.factors_file = factors_file

        # Lazy-loaded modules
        self._db = None
        self._config = None
        self._dp = None
        self._expr = None
        self._atlas_builder = None

        # Global factor cache: pool -> list[str]
        self._all_factors: dict[str, list[str]] = {}
        self._factors_loaded = False

    # ── Lazy initializers ──

    def _init_db(self):
        if self._db is None:
            from qsearch.governor.governor_db import GovernorDB
            self._db = GovernorDB(self.governor_db_path)
            self._db.init_schema()
            logger.info("[GovernorRoutine] DB initialized: %s", self.governor_db_path)

    def _init_config(self):
        if self._config is None:
            from qsearch.governor.config import GovernorConfig
            self._config = GovernorConfig(
                db_path=self.governor_db_path,
                zoo_path=self.alpha_zoo_path,
                data_dir=self.data_dir,
            )

    def _init_data_provider(self):
        if self._dp is None:
            from qsearch.governor.data_provider import GovernorDataProvider
            self._dp = GovernorDataProvider(data_dir=self.data_dir)

    def _init_expression_utils(self):
        if self._expr is None:
            from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
            self._expr = None  # ExpressionUtils removed; uses qsearch.lib.expression directly

    def _init_atlas_builder(self):
        if self._atlas_builder is None:
            from qsearch.governor.regime_atlas import AtlasBuilder
            self._init_db()
            self._init_data_provider()
            self._init_expression_utils()
            self._init_config()
            self._atlas_builder = AtlasBuilder(
                self._db, self._dp, self._expr, self._config
            )

    def _get_online_manager(self):
        """获取 ActiveFactorsManager 实例（延迟初始化）。"""
        from qsearch.governor.ingestion import ActiveFactorsManager
        self._init_db()
        if not hasattr(self, '_online_manager') or self._online_manager is None:
            self._online_manager = ActiveFactorsManager(self._db)
        return self._online_manager

    def _check_data_availability(self) -> str:
        """检查数据可用性，返回运行模式: full / limited / cold"""
        try:
            self._init_data_provider()
            from datetime import datetime, timedelta
            end = datetime.now().strftime("%Y-%m-%d")
            start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
            df = self._dp.load_price_data("hs300", start, end)
            if df is not None and len(df) > 100:
                self._data_mode = "full"
                return "full"
        except Exception:
            pass

        try:
            self._init_db()
            mom = self._db.get_all_latest_momentum("hs300")
            if mom:
                self._data_mode = "limited"
                return "limited"
        except Exception:
            pass

        self._data_mode = "cold"
        return "cold"

    # ── Global factor loading (cached) ──

    def _load_factors_global(self):
        """全局加载所有 pool 的因子，按 pool 分组缓存。"""
        if self._factors_loaded:
            return

        logger.info("[FactorLoader] Global factor loading for %d pools...", len(self.pools))
        for pool in self.pools:
            top_k = POOL_TOP_K.get(pool, 200)
            self._all_factors[pool] = load_factors(
                alpha_zoo_path=self.alpha_zoo_path,
                governor_db_path=self.governor_db_path,
                factors_master_path=str(FACTORS_MASTER_PATH),
                cli_factors=self.factors,
                cli_factors_file=self.factors_file,
                pool=pool,
                top_k=top_k,
            )
            logger.info("[FactorLoader] Pool %s: %d factors loaded", pool, len(self._all_factors[pool]))

        self._factors_loaded = True

    def _get_factors_for_pool(self, pool: str) -> list[str]:
        """获取指定池子的因子列表（从全局缓存读取）。"""
        self._load_factors_global()
        return self._all_factors.get(pool, [])

    # ── Phase 2: Factor Momentum (每日) ──

    def run_daily_momentum(self, pool: str) -> dict[str, Any]:
        """运行 Phase 2: 计算并存储所有因子的动量指标。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN", "n_factors": 0}

        with phase_timeout(300, "Momentum(%s)" % pool):
            self._init_db()
            self._init_atlas_builder()
            self._init_config()

            from qsearch.governor.factor_momentum import DailyRanker

            ranker = DailyRanker(self._db, self._atlas_builder, self._config)
            factors = self._get_factors_for_pool(pool)

            if self._data_mode == "cold":
                top_k = POOL_TOP_K.get(pool, 100)
                factors = factors[:top_k]
                logger.info("[Momentum] Cold mode: limiting to %d factors", top_k)

            results = {}
            decay_alerts = []
            for factor in factors:
                if _shutdown_requested:
                    logger.warning("[Momentum] Shutdown during factor loop, stopping")
                    break
                try:
                    with phase_timeout(30, "Momentum factor(%s)" % pool):
                        snapshot = ranker.compute_and_store(factor, pool)
                        if snapshot:
                            results[factor] = {
                                "ic_20d": snapshot.ic_20d,
                                "ic_velocity": snapshot.ic_velocity,
                                "conviction_score": snapshot.conviction_score,
                                "status": snapshot.status,
                            }
                except PhaseTimeoutError:
                    logger.warning("[Momentum] Factor timeout (%s...), skipping", factor[:60])
                    continue
                except Exception as e:
                    logger.debug("[Momentum] Factor skipped (%s...): %s", factor[:60], e)

            try:
                decay_alerts_raw = ranker.detect_decay_warning(pool)
                decay_alerts = [
                    {
                        "factor": a.factor_expression[:80],
                        "severity": a.severity,
                        "ic_velocity": a.ic_velocity,
                        "cusum_stat": a.cusum_stat,
                    }
                    for a in decay_alerts_raw
                ]
            except Exception as e:
                logger.warning("[Momentum] Decay detection failed: %s", e)

            rankings = []
            try:
                rankings_raw = ranker.rank_factors_for_today(pool, top_k=self._config.top_k_factors)
                rankings = [
                    {
                        "rank": r.rank,
                        "factor": r.factor_expression[:80],
                        "ic_20d": r.ic_20d,
                        "conviction_score": r.conviction_score,
                        "status": r.status,
                    }
                    for r in rankings_raw
                ]
            except Exception as e:
                logger.warning("[Momentum] Ranking failed: %s", e)

            logger.info(
                "[Momentum] Pool=%s: %d factors, %d decay alerts, %d ranked",
                pool, len(results), len(decay_alerts), len(rankings)
            )
            return {
                "pool": pool,
                "n_factors": len(results),
                "n_decay_alerts": len(decay_alerts),
                "n_ranked": len(rankings),
                "decay_alerts": decay_alerts[:10],
                "top_rankings": rankings[:10],
            }

    # ── Phase 4: Adaptive Ensemble (每日) ──

    def run_daily_ensemble(self, pool: str) -> dict[str, Any]:
        """运行 Phase 4: 生成今日交易信号 + PoisonGuard 检查。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(300, "Ensemble(%s)" % pool):
            self._init_db()
            self._init_atlas_builder()
            self._init_data_provider()
            self._init_expression_utils()
            self._init_config()

            from qsearch.governor.adaptive_ensemble import (
                AdaptiveEnsemble, PoisonGuard, ConvictionFilter,
            )

            poison_report = {}
            try:
                poison = PoisonGuard(self._db, self._config)
                is_broken, reason = poison.is_market_broken(pool)
                recent = poison.check_recent_poison(pool)
                poison_report = {
                    "is_broken": is_broken,
                    "reason": reason,
                    "recent_poison": recent,
                }
            except Exception as e:
                logger.warning("[Ensemble] PoisonGuard failed: %s", e)
                poison_report = {"error": str(e)}

            conviction_score = 0.0
            try:
                conv = ConvictionFilter(self._db, self._config)
                conviction_score = conv.evaluate(pool)
            except Exception as e:
                logger.warning("[Ensemble] ConvictionFilter failed: %s", e)

            signal_report = {}
            try:
                ensemble = AdaptiveEnsemble(
                    self._db, self._atlas_builder, self._dp, self._expr,
                    self._config, version=2,
                )
                signal = ensemble.generate_today_signal(
                    pool, n_stocks=self._config.n_stocks_signal
                )
                signal_report = {
                    "status": signal.status,
                    "conviction": signal.conviction,
                    "n_factors_used": len(signal.factors_used),
                    "n_stocks": len(signal.stocks),
                    "message": signal.message,
                    "factors_used": signal.factors_used[:10],
                }

                factor_weights = {f: 1.0 / max(len(signal.factors_used), 1)
                                  for f in signal.factors_used}
                self._db.insert_ensemble(
                    trade_date=signal.trade_date,
                    pool=pool,
                    factor_weights=factor_weights,
                    conviction_score=signal.conviction,
                    n_factors=len(signal.factors_used),
                    status=signal.status,
                )
            except Exception as e:
                logger.warning("[Ensemble] Signal generation failed: %s", e)
                signal_report = {"error": str(e), "status": "FAILED"}

            logger.info(
                "[Ensemble] Pool=%s: signal=%s, conviction=%.3f, poison=%s",
                pool, signal_report.get("status", "N/A"),
                conviction_score, poison_report.get("is_broken", "N/A")
            )
            return {
                "pool": pool,
                "conviction_score": conviction_score,
                "poison": poison_report,
                "signal": signal_report,
            }

    # ── Phase 2: Lifecycle (每周) ──

    def run_weekly_lifecycle(self, pool: str) -> dict[str, Any]:
        """运行 Phase 2 生命周期分类器。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(120, "Lifecycle(%s)" % pool):
            self._init_db()
            self._init_config()

            from qsearch.governor.factor_momentum import LifecycleClassifier

            classifier = LifecycleClassifier(self._db, self._config)
            report = classifier.get_lifecycle_report()

            logger.info(
                "[Lifecycle] Pool=%s: %d factors, by_stage=%s",
                pool, report.total_factors, dict(report.by_stage)
            )
            return {
                "pool": pool,
                "total_factors": report.total_factors,
                "by_stage": dict(report.by_stage),
                "retired_count": report.retired_count,
                "resurrected_count": report.resurrected_count,
            }

    # ── Phase 3: Frontier Miner (每周) ──

    def run_weekly_frontier(self, pool: str) -> dict[str, Any]:
        """运行 Phase 3: 覆盖盲区分析。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        if self._data_mode == "cold":
            logger.info("[Frontier] Cold mode: skipping (no atlas data)")
            return {"pool": pool, "status": "SKIPPED", "reason": "cold start — no atlas data"}

        with phase_timeout(120, "Frontier(%s)" % pool):
            self._init_db()
            self._init_config()

            from qsearch.governor.frontier_miner import CoverageAnalyzer

            analyzer = CoverageAnalyzer(self._db, self._config)
            gaps = analyzer.find_coverage_gaps()

            gap_list = []
            for g in gaps:
                gap_list.append({
                    "type": g.gap_type,
                    "description": g.description,
                    "severity": g.severity,
                    "suggested_dimension": g.suggested_dimension,
                })

            logger.info("[Frontier] Pool=%s: %d coverage gaps", pool, len(gap_list))
            return {"pool": pool, "n_gaps": len(gap_list), "gaps": gap_list[:10]}

    # ── Phase 1: Regime Atlas (每月) ──

    def run_monthly_atlas(self, pool: str) -> dict[str, Any]:
        """运行 Phase 1: 全量重建 Regime Atlas。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        if self._data_mode in ("cold", "limited"):
            logger.info("[Atlas] %s mode: skipping (insufficient data)", self._data_mode)
            return {"pool": pool, "status": "SKIPPED", "reason": "%s start — insufficient historical data" % self._data_mode}

        with phase_timeout(600, "Atlas(%s)" % pool):
            self._init_db()
            self._init_atlas_builder()
            self._init_config()

            factors = self._get_factors_for_pool(pool)
            if not factors:
                logger.warning("[Atlas] No factors for pool=%s", pool)
                return {"pool": pool, "status": "SKIPPED", "reason": "no factors"}

            try:
                results = self._atlas_builder.build_atlas(
                    factors, [pool],
                    start="2020-01-01",
                    end=datetime.now().strftime("%Y-%m-%d"),
                )
                pool_results = results.get(pool, {})
                n_mapped = len(pool_results)

                permanent = self._atlas_builder.find_permanent_factors()
                n_permanent = len(permanent)

                logger.info(
                    "[Atlas] Pool=%s: %d factors mapped, %d permanent",
                    pool, n_mapped, n_permanent
                )
                return {
                    "pool": pool,
                    "n_factors_mapped": n_mapped,
                    "n_permanent_factors": n_permanent,
                    "permanent_samples": [
                        {
                            "factor": pf.factor_expression[:60],
                            "regime": pf.regime_cluster,
                            "ic_ir": pf.ic_ir,
                            "win_rate": pf.ic_win_rate,
                        }
                        for pf in (permanent or [])[:5]
                    ],
                }
            except Exception as e:
                logger.error("[Atlas] Build failed for %s: %s", pool, e)
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    # ── Phase 3: DataDimensionProposer (每月) ──

    def run_monthly_proposer(self, pool: str) -> dict[str, Any]:
        """运行 Phase 3: 新数据维度建议。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        if self._data_mode in ("cold", "limited"):
            logger.info("[Proposer] %s mode: skipping (no atlas data)", self._data_mode)
            return {"pool": pool, "status": "SKIPPED", "reason": "%s start — no atlas data" % self._data_mode}

        with phase_timeout(120, "Proposer(%s)" % pool):
            self._init_db()
            self._init_config()

            from qsearch.governor.frontier_miner import DataDimensionProposer

            proposer = DataDimensionProposer(self._db, self._config)
            proposals = proposer.propose_new_dimensions()
            rankings = proposer.rank_dimensions_by_roi()

            proposal_list = []
            for p in proposals:
                proposal_list.append({
                    "dimension": p.dimension_name,
                    "priority": p.priority,
                    "expected_ic_ir_gain": p.expected_ic_ir_gain,
                    "difficulty": p.difficulty,
                })

            logger.info("[Proposer] Pool=%s: %d proposals", pool, len(proposal_list))
            return {
                "pool": pool,
                "n_proposals": len(proposal_list),
                "proposals": proposal_list[:10],
                "roi_rankings": rankings[:10] if rankings else [],
            }

    # ── 单池子每日流程 ──


    # ── Tier Pipeline: 分层衰减检查（每日） ──

    def run_tier_decay_check(self, pool: str = "hs300") -> dict[str, Any]:
        """检查 L1/L2 因子衰减，触发自动降级。"""
        if _shutdown_requested:
            return {"status": "SHUTDOWN"}

        with phase_timeout(120, "TierDecay(%s)" % pool):
            try:
                from qsearch.strategy._tier_pipeline import TierPipeline
                tp = TierPipeline(db_path=self.governor_db_path)
                demotion = tp.check_decay_and_demote(pool=pool)
                tp.close()
                logger.info(
                    "[TierDecay] Pool=%s: L1->L2=%d, L2->L3=%d, DEPRECATED=%d",
                    pool,
                    len(demotion.get("demoted_l1_to_l2", [])),
                    len(demotion.get("demoted_l2_to_l3", [])),
                    len(demotion.get("demoted_to_deprecated", [])),
                )
                return {
                    "pool": pool,
                    "demotion": demotion,
                    "status": "OK",
                }
            except Exception as e:
                logger.error("[TierDecay] Pool=%s failed: %s", pool, e)
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    # ── Tier Pipeline: 分层评估（每周） ──

    def run_tier_weekly_eval(self, pool: str = "csi500", batch_size: int = 20) -> dict[str, Any]:
        """每周对一批 L4 库存因子做快速评估。"""
        if _shutdown_requested:
            return {"status": "SHUTDOWN"}

        with phase_timeout(300, "TierEval(%s)" % pool):
            try:
                from qsearch.strategy._tier_pipeline import TierPipeline
                tp = TierPipeline(db_path=self.governor_db_path)
                promoted = tp.evaluate_pending(
                    pool=pool, batch_size=batch_size, fast_mode=True,
                )
                tp.close()
                logger.info(
                    "[TierEval] Pool=%s: %d L4->L3 promoted",
                    pool, len(promoted),
                )
                return {
                    "pool": pool,
                    "n_promoted": len(promoted),
                    "promoted": promoted[:20],
                    "status": "OK",
                }
            except Exception as e:
                logger.error("[TierEval] Pool=%s failed: %s", pool, e)
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    def run_tier_cross_validate(self, pool: str = "csi500", batch_size: int = 10) -> dict[str, Any]:
        """每周跨池验证一批 L3 因子。"""
        if _shutdown_requested:
            return {"status": "SHUTDOWN"}

        with phase_timeout(600, "TierCross(%s)" % pool):
            try:
                from qsearch.strategy._tier_pipeline import TierPipeline
                tp = TierPipeline(db_path=self.governor_db_path)
                promoted = tp.promote_watch(pools=None, fast_mode=True)
                tp.close()
                logger.info(
                    "[TierCross] Pool=%s: %d L3->L2 promoted",
                    pool, len(promoted),
                )
                return {
                    "pool": pool,
                    "n_promoted": len(promoted),
                    "promoted": promoted[:20],
                    "status": "OK",
                }
            except Exception as e:
                logger.error("[TierCross] Pool=%s failed: %s", pool, e)
                return {"pool": pool, "status": "FAILED", "error": str(e)}


    def _run_pool_daily(self, pool: str) -> dict[str, Any]:
        """运行单个池子的每日流程: Phase 2 Momentum + Phase 4 Ensemble。"""
        pool_result: dict[str, Any] = {}

        if _shutdown_requested:
            logger.warning("[Pool=%s] Shutdown requested, stopping pool", pool)
            return pool_result

        # Step 1: Phase 2 Momentum
        try:
            pool_result["momentum"] = self.run_daily_momentum(pool)
        except PhaseTimeoutError:
            logger.error("[Pool=%s] Momentum timed out", pool)
            pool_result["momentum"] = {"error": "PhaseTimeoutError"}
        except Exception as e:
            logger.error("[Pool=%s] Momentum failed: %s", pool, e)
            pool_result["momentum"] = {"error": str(e)}

        if _shutdown_requested:
            return pool_result

        # Step 1.5: 在线系统因子选择 (Factor Selection)
        try:
            from qsearch.governor.selection import FactorSelector as OnlineFactorSelector, SelectionConfig
            selector = OnlineFactorSelector(
                manager=self._get_online_manager(),
                config=SelectionConfig(top_k=50),
            )
            ranked = selector.score_and_rank(pool=pool)
            if ranked:
                pool_result["factor_selection"] = {
                    "n_scored": len(ranked),
                    "top_factors": [
                        {"id": r["id"], "score": r["composite_score"], "family": r["family"]}
                        for r in ranked[:10]
                    ],
                }
                logger.info("[FactorSelection] Pool=%s: %d factors scored, top=%.4f",
                            pool, len(ranked), ranked[0]["composite_score"])
            else:
                pool_result["factor_selection"] = {"n_scored": 0}
        except Exception as e:
            logger.warning("[FactorSelection] Pool=%s failed: %s", pool, e)
            pool_result["factor_selection"] = {"error": str(e)}

        if _shutdown_requested:
            return pool_result

        # Step 2: Phase 4 Ensemble
        try:
            pool_result["ensemble"] = self.run_daily_ensemble(pool)
        except PhaseTimeoutError:
            logger.error("[Pool=%s] Ensemble timed out", pool)
            pool_result["ensemble"] = {"error": "PhaseTimeoutError"}
        except Exception as e:
            logger.error("[Pool=%s] Ensemble failed: %s", pool, e)
            pool_result["ensemble"] = {"error": str(e)}

        return pool_result

    # ── 每日完整 routine ──

    def run_daily(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每日 routine: Phase 2 + Phase 4。"""
        pools = pools or self.pools
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("GOVERNOR DAILY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[Governor] Data mode: %s", mode)

        # ── 在线系统: 扫描 YAML 候选因子 ──
        try:
            self._init_db()
            from qsearch.governor.ingestion import ActiveFactorsManager
            with self._db._get_conn() as conn:
                ActiveFactorsManager.init_schema(conn)
            manager = ActiveFactorsManager(self._db)
            new_factors = manager.scan_candidates(lookback_days=7)
            if new_factors:
                logger.info("[Online] Scanned %d new candidate factors from YAML", len(new_factors))
            else:
                logger.info("[Online] No new candidate factors found")
        except Exception as e:
            logger.warning("[Online] Candidate scan failed: %s", e)

        results: dict[str, Any] = {
            "type": "governor_daily",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "pools": {},
        }

        for pool in pools:
            logger.info("[Governor] Processing pool: %s", pool)
            results["pools"][pool] = self._run_pool_daily(pool)

            # Step 3: Tier decay check (doesn't affect pool main flow)
            try:
                results["pools"][pool]["tier_decay"] = self.run_tier_decay_check(pool=pool)
            except Exception as e:
                results["pools"][pool]["tier_decay"] = {"error": str(e)}

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        total_errors = 0
        total_ok = 0
        total_skipped = 0
        for pool, pr in results["pools"].items():
            for phase, data in pr.items():
                if isinstance(data, dict):
                    if "error" in data:
                        total_errors += 1
                    elif data.get("status") == "SKIPPED":
                        total_skipped += 1
                    else:
                        total_ok += 1

        if total_errors > 0:
            results["summary"] = {
                "status": "PARTIAL",
                "n_pools": len(pools),
                "n_ok": total_ok,
                "n_errors": total_errors,
                "n_skipped": total_skipped,
                "elapsed_seconds": round(elapsed, 1),
            }
        else:
            results["summary"] = {
                "status": "OK",
                "n_pools": len(pools),
                "n_ok": total_ok,
                "n_errors": 0,
                "n_skipped": total_skipped,
                "elapsed_seconds": round(elapsed, 1),
            }

        logger.info("=" * 60)
        logger.info("GOVERNOR DAILY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每周完整 routine ──

    def run_weekly(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每周 routine: 每日 + Lifecycle + Frontier。"""
        pools = pools or self.pools
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("GOVERNOR WEEKLY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[Governor] Data mode: %s", mode)

        results: dict[str, Any] = {
            "type": "governor_weekly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "pools": {},
        }

        for pool in pools:
            logger.info("[Governor] Processing pool: %s", pool)
            pool_result = self._run_pool_daily(pool)

            try:
                pool_result["lifecycle"] = self.run_weekly_lifecycle(pool)
            except Exception as e:
                pool_result["lifecycle"] = {"error": str(e)}

            try:
                pool_result["frontier"] = self.run_weekly_frontier(pool)
            except Exception as e:
                pool_result["frontier"] = {"error": str(e)}

            # ---- Tier Eval (weekly) ----
            try:
                pool_result["tier_eval"] = self.run_tier_weekly_eval(pool=pool)
            except Exception as e:
                pool_result["tier_eval"] = {"error": str(e)}

            try:
                pool_result["tier_cross"] = self.run_tier_cross_validate(pool=pool)
            except Exception as e:
                pool_result["tier_cross"] = {"error": str(e)}

            results["pools"][pool] = pool_result

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        total_errors = sum(
            1 for pr in results["pools"].values()
            for phase, data in pr.items()
            if isinstance(data, dict) and "error" in data
        )
        results["summary"] = {
            "status": "PARTIAL" if total_errors > 0 else "OK",
            "n_pools": len(pools),
            "n_errors": total_errors,
            "elapsed_seconds": round(elapsed, 1),
        }

        logger.info("=" * 60)
        logger.info("GOVERNOR WEEKLY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每月完整 routine ──

    def run_monthly(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每月 routine: 每周 + Regime Atlas + DataDimensionProposer。"""
        pools = pools or self.pools
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("GOVERNOR MONTHLY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[Governor] Data mode: %s", mode)

        results: dict[str, Any] = {
            "type": "governor_monthly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "pools": {},
        }

        for pool in pools:
            logger.info("[Governor] Processing pool: %s", pool)
            pool_result = self._run_pool_daily(pool)

            try:
                pool_result["lifecycle"] = self.run_weekly_lifecycle(pool)
            except Exception as e:
                pool_result["lifecycle"] = {"error": str(e)}

            try:
                pool_result["frontier"] = self.run_weekly_frontier(pool)
            except Exception as e:
                pool_result["frontier"] = {"error": str(e)}

            try:
                pool_result["atlas"] = self.run_monthly_atlas(pool)
            except Exception as e:
                pool_result["atlas"] = {"error": str(e)}

            try:
                pool_result["proposer"] = self.run_monthly_proposer(pool)
            except Exception as e:
                pool_result["proposer"] = {"error": str(e)}

            results["pools"][pool] = pool_result

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        total_errors = sum(
            1 for pr in results["pools"].values()
            for phase, data in pr.items()
            if isinstance(data, dict) and "error" in data
        )
        results["summary"] = {
            "status": "PARTIAL" if total_errors > 0 else "OK",
            "n_pools": len(pools),
            "n_errors": total_errors,
            "elapsed_seconds": round(elapsed, 1),
        }

        logger.info("=" * 60)
        logger.info("GOVERNOR MONTHLY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results
