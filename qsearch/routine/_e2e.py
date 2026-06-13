
"""qsearch.routine._e2e — EndToEndRoutine: 端到端全链路调度器。

编排 Governor Phase 1-4 + Layer 7 (PortfolioBuilder) + Layer 8 (Monitor/Feedback)。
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
    save_report, _print_summary, logger as base_logger,
)
from qsearch.routine._governor import GovernorRoutine

logger = logging.getLogger("routine.e2e")


class EndToEndRoutine(GovernorRoutine):
    """端到端例行调度器 — 编排 Governor Phase 1-4 + Layer 7-8。

    继承 GovernorRoutine 复用 Phase 1-4 方法，叠加:
      - Layer 7: PortfolioBuilder
      - Layer 8: PerformanceTracker + PnLAttribution + FeedbackLoop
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
        super().__init__(
            governor_db_path=governor_db_path,
            alpha_zoo_path=alpha_zoo_path,
            data_dir=data_dir,
            pools=pools,
            factors=factors,
            factors_file=factors_file,
        )
        self._portfolio_config = None
        self._portfolio_builder = None
        self._orchestrator = None

    def _init_portfolio(self):
        if self._portfolio_builder is None:
            from qsearch.portfolio._config import PortfolioConfig
            from qsearch.portfolio._builder import PortfolioBuilder
            self._init_data_provider()
            self._portfolio_config = PortfolioConfig()
            self._portfolio_builder = PortfolioBuilder(
                config=self._portfolio_config,
                data_provider=self._dp,
            )

    def _init_orchestrator(self):
        if self._orchestrator is None:
            from qsearch.portfolio._orchestrator import DailyOrchestrator
            self._init_db()
            self._orchestrator = DailyOrchestrator(
                governor_db=self._db,
            )

    # ── Layer 7: PortfolioBuilder ──

    def _run_portfolio(
        self, pool: str, signal_report: dict, trade_date: str
    ) -> dict[str, Any]:
        """运行 Layer 7: 组合构建。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        if signal_report.get("status") != "OK":
            return {
                "pool": pool,
                "status": "SKIPPED",
                "reason": "Signal not OK: %s" % signal_report.get("status", "N/A"),
            }

        with phase_timeout(120, "Portfolio(%s)" % pool):
            try:
                self._init_portfolio()
                self._init_data_provider()

                from qsearch.governor.adaptive_ensemble import SignalOutput
                signal = SignalOutput(
                    trade_date=trade_date,
                    pool=pool,
                    stocks=signal_report.get("stocks", []),
                    conviction=signal_report.get("conviction", 0.0),
                    factors_used=signal_report.get("factors_used", []),
                    status=signal_report.get("status", "OK"),
                    message=signal_report.get("message", ""),
                )

                result = self._portfolio_builder.build(
                    signal=signal,
                    pool=pool,
                    trade_date=trade_date,
                    force_trade=False,
                    poison_severity="none",
                )

                return {
                    "pool": pool,
                    "status": result.status,
                    "n_orders": len(result.orders),
                    "n_buys": result.n_buys,
                    "n_sells": result.n_sells,
                    "n_holds": result.n_holds,
                    "turnover_rate": result.turnover_rate,
                    "conviction": result.conviction,
                    "warnings": result.warnings[:5],
                }
            except Exception as e:
                logger.warning("[Portfolio] Build failed for %s: %s", pool, e)
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    # ── Layer 8: DailyOrchestrator (监控+反馈) ──

    def _run_close_loop(
        self, pool: str, portfolio_result: dict | None, trade_date: str
    ) -> dict[str, Any]:
        """运行 Layer 8: 监控归因 + 反馈闭环。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(120, "CloseLoop(%s)" % pool):
            self._init_orchestrator()

            report = {"pool": pool, "status": "OK"}

            try:
                from qsearch.monitor import PerformanceTracker
                tracker = PerformanceTracker()
                report["performance"] = {"note": "No real P&L data available"}
            except Exception as e:
                logger.debug("[CloseLoop] PerformanceTracker init failed: %s", e)

            try:
                if portfolio_result and portfolio_result.get("status") == "OK":
                    from qsearch.feedback import FeedbackLoop
                    loop = FeedbackLoop()
                    report["feedback"] = {"note": "Cold start — no feedback generated"}
            except Exception as e:
                logger.debug("[CloseLoop] FeedbackLoop init failed: %s", e)

            try:
                self._init_db()
                bias = {
                    "preferred_operators": [],
                    "avoid_operators": [],
                    "preferred_fields": [],
                    "avoid_fields": [],
                    "preferred_families": [],
                    "avoid_families": [],
                    "global_bias": {},
                    "run_bias": {},
                }
                self._db.save_search_bias(bias)
            except Exception as e:
                logger.debug("[CloseLoop] Search bias persist failed: %s", e)

            return report

    # ── 单池子每日流程 ──

    def _run_pool_daily(self, pool: str, trade_date: str) -> dict[str, Any]:
        """运行单个池子的每日流程: Governor + Portfolio + CloseLoop。"""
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

        # Step 2: Phase 4 Ensemble
        try:
            pool_result["ensemble"] = self.run_daily_ensemble(pool)
        except PhaseTimeoutError:
            logger.error("[Pool=%s] Ensemble timed out", pool)
            pool_result["ensemble"] = {"error": "PhaseTimeoutError"}
        except Exception as e:
            logger.error("[Pool=%s] Ensemble failed: %s", pool, e)
            pool_result["ensemble"] = {"error": str(e)}

        # Check PoisonGuard — skip portfolio if critical
        ensemble = pool_result.get("ensemble", {})
        poison = ensemble.get("poison", {})
        is_broken = poison.get("is_broken", False)

        if is_broken:
            pool_result["portfolio"] = {
                "status": "SKIPPED",
                "reason": "PoisonGuard critical: %s" % poison.get("reason", "unknown"),
            }
            pool_result["close_loop"] = {
                "status": "SKIPPED",
                "reason": "PoisonGuard critical",
            }
        else:
            # Step 3: PortfolioBuilder
            try:
                pool_result["portfolio"] = self._run_portfolio(
                    pool, ensemble.get("signal", {}), trade_date
                )
            except PhaseTimeoutError:
                logger.error("[Pool=%s] Portfolio timed out", pool)
                pool_result["portfolio"] = {"error": "PhaseTimeoutError"}
            except Exception as e:
                logger.error("[Pool=%s] Portfolio failed: %s", pool, e)
                pool_result["portfolio"] = {"error": str(e)}

            if _shutdown_requested:
                return pool_result

            # Step 4: Close loop (monitor + feedback)
            try:
                pool_result["close_loop"] = self._run_close_loop(
                    pool, pool_result.get("portfolio"), trade_date
                )
            except PhaseTimeoutError:
                logger.error("[Pool=%s] Close loop timed out", pool)
                pool_result["close_loop"] = {"error": "PhaseTimeoutError"}
            except Exception as e:
                logger.error("[Pool=%s] Close loop failed: %s", pool, e)
                pool_result["close_loop"] = {"error": str(e)}

        return pool_result

    # ── 每日完整 routine ──

    def run_daily(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每日 routine: Phase 2 + Phase 4 + Layer 7 + Layer 8。"""
        pools = pools or self.pools
        trade_date = datetime.now().strftime("%Y-%m-%d")
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("E2E DAILY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[E2E] Data mode: %s", mode)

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
            "type": "daily",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info("[E2E] Processing pool: %s", pool)
            results["pools"][pool] = self._run_pool_daily(pool, trade_date)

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
        logger.info("E2E DAILY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每周完整 routine ──

    def run_weekly(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每周 routine: 每日 + Lifecycle + Frontier。"""
        pools = pools or self.pools
        trade_date = datetime.now().strftime("%Y-%m-%d")
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("E2E WEEKLY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[E2E] Data mode: %s", mode)

        results: dict[str, Any] = {
            "type": "weekly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info("[E2E] Processing pool: %s", pool)
            pool_result = self._run_pool_daily(pool, trade_date)

            try:
                pool_result["lifecycle"] = self.run_weekly_lifecycle(pool)
            except Exception as e:
                pool_result["lifecycle"] = {"error": str(e)}

            try:
                pool_result["frontier"] = self.run_weekly_frontier(pool)
            except Exception as e:
                pool_result["frontier"] = {"error": str(e)}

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
        logger.info("E2E WEEKLY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每月完整 routine ──

    def run_monthly(self, pools: list[str] | None = None) -> dict[str, Any]:
        """运行每月 routine: 每周 + Regime Atlas + DataDimensionProposer。"""
        pools = pools or self.pools
        trade_date = datetime.now().strftime("%Y-%m-%d")
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("E2E MONTHLY ROUTINE START")
        logger.info("=" * 60)

        mode = self._check_data_availability()
        logger.info("[E2E] Data mode: %s", mode)

        results: dict[str, Any] = {
            "type": "monthly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info("[E2E] Processing pool: %s", pool)
            pool_result = self._run_pool_daily(pool, trade_date)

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
        logger.info("E2E MONTHLY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results
