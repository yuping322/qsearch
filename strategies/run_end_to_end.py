#!/usr/bin/env python3
"""
End-to-End Routine Scheduler — QSearch 端到端线上例行调度器

将 Governor Phase 1-4 + Layer 7 (PortfolioBuilder) + Layer 8 (Monitor/Feedback)
合并为统一的每日/每周/每月例行程序。

频率设计:
  每日 (market close)  Phase 2: Factor Momentum
                       Phase 4: Adaptive Ensemble + PoisonGuard + ConvictionFilter
                       Layer 7: PortfolioBuilder
                       Layer 8: PerformanceTracker + PnLAttribution + FeedbackLoop

  每周 (周末)          每日全部 +
                       Phase 2: LifecycleClassifier
                       Phase 3: Frontier Miner

  每月 (月末)          每周全部 +
                       Phase 1: Regime Atlas
                       Phase 3: DataDimensionProposer

因子来源 (按优先级):
  1. CLI --factors / --factors-file 覆盖
  2. AlphaZoo top 因子 (3 次指数退避重试)
  3. governor.db momentum 记录
  4. factors_master.yaml (排除 pending)
  5. factors_master.yaml (全部) — 冷启动

用法:
  python strategies/run_end_to_end.py daily              # 手动每日
  python strategies/run_end_to_end.py weekly             # 手动每周
  python strategies/run_end_to_end.py monthly            # 手动每月
  python strategies/run_end_to_end.py auto               # 自动检测到期任务
  python strategies/run_end_to_end.py daemon             # 持续守护模式
  python strategies/run_end_to_end.py setup-cron         # 生成 crontab 配置
  python strategies/run_end_to_end.py status             # 查看运行状态

输出:
  output/e2e_state.json           — 上次各频次运行时间
  output/e2e_daily_report.json    — 每日报告
  output/e2e_weekly_report.json   — 每周报告
  output/e2e_monthly_report.json  — 每月报告
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import shutil
import tempfile
import logging.handlers


class PhaseTimeoutError(Exception):
    """Raised when a phase exceeds its configured timeout."""
    pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("e2e_routine")

# ── Paths ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "output"
STATE_PATH = OUTPUT_DIR / "e2e_state.json"

GOVERNOR_DB_PATH = REPO_ROOT / "strategies" / "governor.db"
ALPHA_ZOO_PATH = REPO_ROOT / "strategies" / "alpha_zoo.db"
FACTORS_MASTER_PATH = REPO_ROOT / "strategies" / "factors_master.yaml"
DATA_DIR = REPO_ROOT / "data"

DEFAULT_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]

THRESHOLDS = {
    "daily": timedelta(hours=20),
    "weekly": timedelta(days=6),
    "monthly": timedelta(days=25),
}

# Pool-aware top_k — smaller pools need fewer factors
POOL_TOP_K = {
    "hs300": 100,
    "csi500": 150,
    "csi1000": 200,
    "csi2000": 300,
}

# ── Signal Handling ────────────────────────────────────────────────
_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    signame = signal.Signals(signum).name
    logger.warning("Received %s — graceful shutdown after current phase", signame)
    _shutdown_requested = True


def _install_signal_handlers():
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)




def _copy_alpha_zoo_for_read(src_path: str) -> str | None:
    """Copy alpha_zoo.db to a snapshot in OUTPUT_DIR to avoid WAL lock contention."""
    if not os.path.exists(src_path):
        logger.warning(f"[AlphaZoo] Source not found: {src_path}")
        return None
    try:
        ensure_output_dir()
        dst = OUTPUT_DIR / "alpha_zoo_snapshot.db"
        shutil.copy2(src_path, dst)
        logger.info(f"[AlphaZoo] Snapshot copied to {dst}")
        return str(dst)
    except Exception as e:
        logger.warning(f"[AlphaZoo] Snapshot copy failed: {e}")
        return None

def _timeout_handler(signum, frame):
    """SIGALRM handler -- raises PhaseTimeoutError."""
    raise PhaseTimeoutError(f"Phase timed out (signal {signum})")


@contextmanager
def phase_timeout(seconds: int, phase_name: str = ""):
    """Phase-level timeout using SIGALRM. Falls back to no timeout on non-Unix."""
    if hasattr(signal, "SIGALRM"):
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        yield





def _setup_file_logging(log_dir: str | Path, level=logging.INFO):
    """Add RotatingFileHandler for daemon mode logging."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "e2e_routine.log"
    handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10_485_760, backupCount=7,
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logging.getLogger("e2e_routine").addHandler(handler)
    logger.info(f"File logging enabled: {log_path}")
    return handler

# ═══════════════════════════════════════════════════════════════════
#  Factor Loader
# ═══════════════════════════════════════════════════════════════════

def load_factors(
    alpha_zoo_path: str = str(ALPHA_ZOO_PATH),
    governor_db_path: str = str(GOVERNOR_DB_PATH),
    factors_master_path: str = str(FACTORS_MASTER_PATH),
    cli_factors: list[str] | None = None,
    cli_factors_file: str | None = None,
    pool: str = "hs300",
    top_k: int | None = None,
) -> list[str]:
    """加载因子列表，按优先级: CLI > AlphaZoo > governor.db > factors_master.yaml。

    使用 3 次指数退避重试应对 SQLite 锁竞争。
    """
    if top_k is None:
        top_k = POOL_TOP_K.get(pool, 200)

    # Priority 0: CLI override
    if cli_factors:
        logger.info("[FactorLoader] Using CLI --factors (%d expressions)", len(cli_factors))
        return cli_factors

    if cli_factors_file and os.path.exists(cli_factors_file):
        with open(cli_factors_file) as f:
            factors = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        if factors:
            logger.info("[FactorLoader] Using --factors-file (%d expressions)", len(factors))
            return factors

    # Priority 1: AlphaZoo top factors (3 retries with exponential backoff, snapshot read)
    try:
        from qsearch.engine.zoo import AlphaZoo

        # Take one snapshot per load_factors call to avoid WAL lock contention
        # Cache the snapshot path globally so it's only copied once per process
        if not hasattr(load_factors, "_zoo_snapshot"):
            load_factors._zoo_snapshot = _copy_alpha_zoo_for_read(alpha_zoo_path)
        snapshot_path = load_factors._zoo_snapshot
        zoo_path = snapshot_path or alpha_zoo_path

        zoo: AlphaZoo | None = None
        for attempt in range(3):
            try:
                zoo = AlphaZoo(db_path=zoo_path, readonly=False)
                break
            except Exception as _e:
                if attempt < 2:
                    delay = 2 * (2 ** attempt)
                    logger.warning(
                        "[FactorLoader] AlphaZoo attempt %d/3 failed: %s, retrying in %ds...",
                        attempt + 1, _e, delay,
                    )
                    time.sleep(delay)
                else:
                    raise

        zoo_factors = zoo.get_top_expressions(
            k=top_k, min_rank_ic=0.0, stock_pool=pool, sort_by="ic_ir",
        )
        if not zoo_factors:
            zoo_factors = zoo.get_top_expressions(
                k=top_k, min_rank_ic=0.0, stock_pool=None, sort_by="ic_ir",
            )
        if zoo_factors:
            logger.info("[FactorLoader] Loaded %d factors from AlphaZoo (pool=%s)", len(zoo_factors), pool)
            return zoo_factors
    except Exception as e:
        logger.warning("[FactorLoader] AlphaZoo load failed: %s", e)

    # Priority 2: governor.db momentum-tracked factors
    try:
        from qsearch.governor.governor_db import GovernorDB

        db = GovernorDB(governor_db_path)
        db.init_schema()
        mom_factors = db.get_all_latest_momentum(pool)
        if mom_factors:
            factors = [m["factor_expression"] for m in mom_factors]
            logger.info("[FactorLoader] Loaded %d factors from governor.db momentum (pool=%s)", len(factors), pool)
            return factors
    except Exception as e:
        logger.warning("[FactorLoader] governor.db load failed: %s", e)

    # Priority 3: factors_master.yaml (exclude pending)
    try:
        import yaml

        with open(factors_master_path) as f:
            data = yaml.safe_load(f)

        factors = []
        for group in data.get("groups", []):
            for factor in group.get("factors", []):
                status = factor.get("_status", "pending")
                expr = factor.get("expr", "")
                if expr and status != "pending":
                    factors.append(expr)

        if factors:
            logger.info("[FactorLoader] Loaded %d factors from factors_master.yaml (excl. pending)", len(factors))
            return factors

        for group in data.get("groups", []):
            for factor in group.get("factors", []):
                expr = factor.get("expr", "")
                if expr:
                    factors.append(expr)
        logger.info("[FactorLoader] Loaded %d factors from factors_master.yaml (all, cold start)", len(factors))
        return factors
    except Exception as e:
        logger.warning("[FactorLoader] factors_master.yaml load failed: %s", e)

    logger.warning("[FactorLoader] No factors loaded from any source")
    return []

class EndToEndRoutine:
    """端到端例行调度器 — 编排 Governor Phase 1-4 + Layer 7-8。"""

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
        self._portfolio_config = None
        self._portfolio_builder = None
        self._orchestrator = None

    # ── Lazy initializers ──

    def _init_db(self):
        if self._db is None:
            from qsearch.governor.governor_db import GovernorDB
            self._db = GovernorDB(self.governor_db_path)
            self._db.init_schema()
            logger.info(f"[E2E] DB initialized: {self.governor_db_path}")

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

    def _init_portfolio(self):
        if self._portfolio_builder is None:
            from qsearch.portfolio._config import PortfolioConfig
            from qsearch.portfolio._builder import PortfolioBuilder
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

    def _get_factors_for_pool(self, pool: str) -> list[str]:
        return load_factors(
            alpha_zoo_path=self.alpha_zoo_path,
            governor_db_path=self.governor_db_path,
            factors_master_path=str(FACTORS_MASTER_PATH),
            cli_factors=self.factors,
            cli_factors_file=self.factors_file,
            pool=pool,
        )

    def _check_data_availability(self) -> str:
        """检查数据可用性，返回运行模式: full / limited / cold"""
        try:
            self._init_data_provider()
            # Try loading a small amount of price data
            from datetime import datetime, timedelta
            end = datetime.now().strftime("%Y-%m-%d")
            start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
            df = self._dp.load_price_data("hs300", start, end)
            if df is not None and len(df) > 100:
                self._data_mode = "full"
                return "full"
        except Exception:
            pass

        # Check if governor.db has any momentum data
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


    # ── Phase 2: Factor Momentum ──

    def _run_momentum(self, pool: str) -> dict[str, Any]:
        """运行 Phase 2: 计算并存储所有因子的动量指标。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN", "n_factors": 0}

        with phase_timeout(300, f"Momentum({pool})"):
            self._init_db()
            self._init_atlas_builder()
            self._init_config()

            from qsearch.governor.factor_momentum import DailyRanker

            ranker = DailyRanker(self._db, self._atlas_builder, self._config)
            factors = self._get_factors_for_pool(pool)

            # Cold start: limit to top-K factors, skip if no IC history
            if self._data_mode == "cold":
                top_k = POOL_TOP_K.get(pool, 100)
                factors = factors[:top_k]
                logger.info(f"[Momentum] Cold mode: limiting to {top_k} factors")

            results = {}
            decay_alerts = []
            for factor in factors:
                if _shutdown_requested:
                    logger.warning(f"[Momentum] Shutdown during factor loop, stopping")
                    break
                try:
                    with phase_timeout(30, f"Momentum factor({pool})"):
                        snapshot = ranker.compute_and_store(factor, pool)
                        if snapshot:
                            results[factor] = {
                                "ic_20d": snapshot.ic_20d,
                                "ic_velocity": snapshot.ic_velocity,
                                "conviction_score": snapshot.conviction_score,
                                "status": snapshot.status,
                            }
                except PhaseTimeoutError:
                    logger.warning(f"[Momentum] Factor timeout ({factor[:60]}), skipping")
                    continue
                except Exception as e:
                    logger.debug(f"[Momentum] Factor skipped ({factor[:60]}): {e}")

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
                logger.warning(f"[Momentum] Decay detection failed: {e}")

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
                logger.warning(f"[Momentum] Ranking failed: {e}")

            logger.info(
                f"[Momentum] Pool={pool}: {len(results)} factors, "
                f"{len(decay_alerts)} decay alerts, {len(rankings)} ranked"
            )
            return {
                "pool": pool,
                "n_factors": len(results),
                "n_decay_alerts": len(decay_alerts),
                "n_ranked": len(rankings),
                "decay_alerts": decay_alerts[:10],
                "top_rankings": rankings[:10],
            }

    # ── Phase 4: Adaptive Ensemble ──

    def _run_ensemble(self, pool: str) -> dict[str, Any]:
        """运行 Phase 4: 生成今日交易信号 + PoisonGuard 检查。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(300, f"Ensemble({pool})"):
            self._init_db()
            self._init_atlas_builder()
            self._init_data_provider()
            self._init_expression_utils()
            self._init_config()

            from qsearch.governor.adaptive_ensemble import (
                AdaptiveEnsemble, PoisonGuard, ConvictionFilter,
            )

            # Governor-level PoisonGuard (3-dimension, quick check)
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
                logger.warning(f"[Ensemble] PoisonGuard failed: {e}")
                poison_report = {"error": str(e)}

            conviction_score = 0.0
            try:
                conv = ConvictionFilter(self._db, self._config)
                conviction_score = conv.evaluate(pool)
            except Exception as e:
                logger.warning(f"[Ensemble] ConvictionFilter failed: {e}")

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
            except Exception as e:
                logger.warning(f"[Ensemble] Signal generation failed: {e}")
                signal_report = {"error": str(e), "status": "FAILED"}

            logger.info(
                f"[Ensemble] Pool={pool}: signal={signal_report.get('status', 'N/A')}, "
                f"conviction={conviction_score:.3f}, "
                f"poison={poison_report.get('is_broken', 'N/A')}"
            )
            return {
                "pool": pool,
                "conviction_score": conviction_score,
                "poison": poison_report,
                "signal": signal_report,
            }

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
                "reason": f"Signal not OK: {signal_report.get('status', 'N/A')}",
            }

        with phase_timeout(120, f"Portfolio({pool})"):
            try:
                self._init_portfolio()
                self._init_data_provider()

                # Reconstruct SignalOutput from report dict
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
                logger.warning(f"[Portfolio] Build failed for {pool}: {e}")
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    # ── Layer 8: DailyOrchestrator (监控+反馈) ──

    def _run_close_loop(
        self, pool: str, portfolio_result: dict | None, trade_date: str
    ) -> dict[str, Any]:
        """运行 Layer 8: 监控归因 + 反馈闭环。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(120, f"CloseLoop({pool})"):
            self._init_orchestrator()

            report = {"pool": pool, "status": "OK"}

            # Performance tracking (simplified — no real P&L in cold start)
            try:
                from qsearch.monitor import PerformanceTracker
                tracker = PerformanceTracker()
                report["performance"] = {"note": "No real P&L data available"}
            except Exception as e:
                logger.debug(f"[CloseLoop] PerformanceTracker init failed: {e}")

            # Feedback loop — only if we have factor performance data
            try:
                if portfolio_result and portfolio_result.get("status") == "OK":
                    from qsearch.feedback import FeedbackLoop
                    loop = FeedbackLoop()
                    report["feedback"] = {"note": "Cold start — no feedback generated"}
            except Exception as e:
                logger.debug(f"[CloseLoop] FeedbackLoop init failed: {e}")

            # Persist search bias (empty for cold start)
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
                logger.debug(f"[CloseLoop] Search bias persist failed: {e}")

            return report

    # ── Weekly: LifecycleClassifier ──

    def _run_lifecycle(self, pool: str) -> dict[str, Any]:
        """运行 Phase 2 生命周期分类器。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        with phase_timeout(120, f"Lifecycle({pool})"):
            self._init_db()
            self._init_config()

            from qsearch.governor.factor_momentum import LifecycleClassifier

            classifier = LifecycleClassifier(self._db, self._config)
            report = classifier.get_lifecycle_report()

            logger.info(
                f"[Lifecycle] Pool={pool}: {report.total_factors} factors, "
                f"by_stage={dict(report.by_stage)}"
            )
            return {
                "pool": pool,
                "total_factors": report.total_factors,
                "by_stage": dict(report.by_stage),
                "retired_count": report.retired_count,
                "resurrected_count": report.resurrected_count,
            }

    # ── Weekly: Frontier Miner ──

    def _run_frontier(self, pool: str) -> dict[str, Any]:
        """运行 Phase 3: 覆盖盲区分析。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        # Cold start: skip frontier miner (no atlas data to analyze)
        if self._data_mode == "cold":
            logger.info(f"[Frontier] Cold mode: skipping (no atlas data)")
            return {"pool": pool, "status": "SKIPPED", "reason": "cold start — no atlas data"}

        with phase_timeout(120, f"Frontier({pool})"):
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

            logger.info(f"[Frontier] Pool={pool}: {len(gap_list)} coverage gaps")
            return {"pool": pool, "n_gaps": len(gap_list), "gaps": gap_list[:10]}

    # ── Monthly: Regime Atlas ──

    def _run_atlas(self, pool: str) -> dict[str, Any]:
        """运行 Phase 1: 全量重建 Regime Atlas。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        # Cold/limited: skip atlas rebuild (insufficient historical data)
        if self._data_mode in ("cold", "limited"):
            logger.info(f"[Atlas] {self._data_mode} mode: skipping (insufficient data)")
            return {"pool": pool, "status": "SKIPPED", "reason": f"{self._data_mode} start — insufficient historical data"}

        with phase_timeout(600, f"Atlas({pool})"):
            self._init_db()
            self._init_atlas_builder()
            self._init_config()

            factors = self._get_factors_for_pool(pool)
            if not factors:
                logger.warning(f"[Atlas] No factors for pool={pool}")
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
                    f"[Atlas] Pool={pool}: {n_mapped} factors mapped, "
                    f"{n_permanent} permanent"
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
                logger.error(f"[Atlas] Build failed for {pool}: {e}")
                return {"pool": pool, "status": "FAILED", "error": str(e)}

    # ── Monthly: DataDimensionProposer ──

    def _run_proposer(self, pool: str) -> dict[str, Any]:
        """运行 Phase 3: 新数据维度建议。"""
        if _shutdown_requested:
            return {"pool": pool, "status": "SHUTDOWN"}

        # Cold/limited: skip proposer (no atlas data)
        if self._data_mode in ("cold", "limited"):
            logger.info(f"[Proposer] {self._data_mode} mode: skipping (no atlas data)")
            return {"pool": pool, "status": "SKIPPED", "reason": f"{self._data_mode} start — no atlas data"}

        with phase_timeout(120, f"Proposer({pool})"):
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

            logger.info(f"[Proposer] Pool={pool}: {len(proposal_list)} proposals")
            return {
                "pool": pool,
                "n_proposals": len(proposal_list),
                "proposals": proposal_list[:10],
                "roi_rankings": rankings[:10] if rankings else [],
            }

    # ── 单池子每日流程 ──

    def _run_pool_daily(self, pool: str, trade_date: str) -> dict[str, Any]:
        """运行单个池子的每日流程。"""
        pool_result: dict[str, Any] = {}

        if _shutdown_requested:
            logger.warning(f"[Pool={pool}] Shutdown requested, stopping pool")
            return pool_result

        # Step 1: Phase 2 Momentum
        try:
            pool_result["momentum"] = self._run_momentum(pool)
        except PhaseTimeoutError:
            logger.error(f"[Pool={pool}] Momentum timed out")
            pool_result["momentum"] = {"error": "PhaseTimeoutError"}
        except Exception as e:
            logger.error(f"[Pool={pool}] Momentum failed: {e}")
            pool_result["momentum"] = {"error": str(e)}

        if _shutdown_requested:
            return pool_result

        # Step 2-4: Phase 4 Ensemble
        try:
            pool_result["ensemble"] = self._run_ensemble(pool)
        except PhaseTimeoutError:
            logger.error(f"[Pool={pool}] Ensemble timed out")
            pool_result["ensemble"] = {"error": "PhaseTimeoutError"}
        except Exception as e:
            logger.error(f"[Pool={pool}] Ensemble failed: {e}")
            pool_result["ensemble"] = {"error": str(e)}

        # Check PoisonGuard — skip portfolio if critical
        ensemble = pool_result.get("ensemble", {})
        poison = ensemble.get("poison", {})
        is_broken = poison.get("is_broken", False)

        if is_broken:
            pool_result["portfolio"] = {
                "status": "SKIPPED",
                "reason": f"PoisonGuard critical: {poison.get('reason', 'unknown')}",
            }
            pool_result["close_loop"] = {
                "status": "SKIPPED",
                "reason": "PoisonGuard critical",
            }
        else:
            # Step 5: PortfolioBuilder
            try:
                pool_result["portfolio"] = self._run_portfolio(
                    pool, ensemble.get("signal", {}), trade_date
                )
            except PhaseTimeoutError:
                logger.error(f"[Pool={pool}] Portfolio timed out")
                pool_result["portfolio"] = {"error": "PhaseTimeoutError"}
            except Exception as e:
                logger.error(f"[Pool={pool}] Portfolio failed: {e}")
                pool_result["portfolio"] = {"error": str(e)}

            if _shutdown_requested:
                return pool_result

            # Step 6: Close loop (monitor + feedback)
            try:
                pool_result["close_loop"] = self._run_close_loop(
                    pool, pool_result.get("portfolio"), trade_date
                )
            except PhaseTimeoutError:
                logger.error(f"[Pool={pool}] Close loop timed out")
                pool_result["close_loop"] = {"error": "PhaseTimeoutError"}
            except Exception as e:
                logger.error(f"[Pool={pool}] Close loop failed: {e}")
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
        logger.info(f"[E2E] Data mode: {mode}")

        results: dict[str, Any] = {
            "type": "daily",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info(f"[E2E] Processing pool: {pool}")
            results["pools"][pool] = self._run_pool_daily(pool, trade_date)

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        # Compute summary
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
        logger.info(f"E2E DAILY ROUTINE COMPLETE ({results['summary']['status']}, {elapsed:.1f}s)")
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
        logger.info(f"[E2E] Data mode: {mode}")

        results: dict[str, Any] = {
            "type": "weekly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info(f"[E2E] Processing pool: {pool}")
            pool_result = self._run_pool_daily(pool, trade_date)

            # Weekly extras
            try:
                pool_result["lifecycle"] = self._run_lifecycle(pool)
            except Exception as e:
                logger.error(f"[Pool={pool}] Lifecycle failed: {e}")
                pool_result["lifecycle"] = {"error": str(e)}

            try:
                pool_result["frontier"] = self._run_frontier(pool)
            except Exception as e:
                logger.error(f"[Pool={pool}] Frontier failed: {e}")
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
        logger.info(f"E2E WEEKLY ROUTINE COMPLETE ({results['summary']['status']}, {elapsed:.1f}s)")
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
        logger.info(f"[E2E] Data mode: {mode}")

        results: dict[str, Any] = {
            "type": "monthly",
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "trade_date": trade_date,
            "pools": {},
        }

        for pool in pools:
            logger.info(f"[E2E] Processing pool: {pool}")
            pool_result = self._run_pool_daily(pool, trade_date)

            # Weekly extras
            try:
                pool_result["lifecycle"] = self._run_lifecycle(pool)
            except Exception as e:
                pool_result["lifecycle"] = {"error": str(e)}

            try:
                pool_result["frontier"] = self._run_frontier(pool)
            except Exception as e:
                pool_result["frontier"] = {"error": str(e)}

            # Monthly extras
            try:
                pool_result["atlas"] = self._run_atlas(pool)
            except Exception as e:
                pool_result["atlas"] = {"error": str(e)}

            try:
                pool_result["proposer"] = self._run_proposer(pool)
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
        logger.info(f"E2E MONTHLY ROUTINE COMPLETE ({results['summary']['status']}, {elapsed:.1f}s)")
        logger.info("=" * 60)
        return results


# ═══════════════════════════════════════════════════════════════════
#  State Management
# ═══════════════════════════════════════════════════════════════════

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            with open(STATE_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, Exception):
            pass
    return {
        "last_daily": "", "last_weekly": "", "last_monthly": "",
        "pool_states": {},
        "version": 2,
    }

def save_state(state: dict, pool_results: dict | None = None):
    ensure_output_dir()
    if pool_results:
        pool_states = state.setdefault("pool_states", {})
        for pool, pr in pool_results.get("pools", {}).items():
            if pool not in pool_states:
                pool_states[pool] = {}
            ps = pool_states[pool]
            ps["last_run"] = datetime.now().isoformat()
            for phase, data in pr.items():
                if isinstance(data, dict):
                    if "error" in data:
                        ps[f"{phase}_status"] = "ERROR"
                    elif data.get("status") == "SKIPPED":
                        ps[f"{phase}_status"] = "SKIPPED"
                    else:
                        ps[f"{phase}_status"] = "OK"
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)
    logger.info(f"State saved to {STATE_PATH}")



def save_report(report: dict, report_type: str):
    ensure_output_dir()
    path = OUTPUT_DIR / f"e2e_{report_type}_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Report saved to {path}")


# ═══════════════════════════════════════════════════════════════════
#  CLI Entry Points
# ═══════════════════════════════════════════════════════════════════

def cmd_daily(args):
    routine = EndToEndRoutine(
        governor_db_path=args.db_path,
        alpha_zoo_path=args.zoo_path,
        data_dir=args.data_dir,
        pools=args.pools.split(",") if args.pools else None,
        factors=args.factors,
        factors_file=args.factors_file,
    )
    results = routine.run_daily()
    save_report(results, "daily")
    state = load_state()
    state["last_daily"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_weekly(args):
    routine = EndToEndRoutine(
        governor_db_path=args.db_path,
        alpha_zoo_path=args.zoo_path,
        data_dir=args.data_dir,
        pools=args.pools.split(",") if args.pools else None,
        factors=args.factors,
        factors_file=args.factors_file,
    )
    results = routine.run_weekly()
    save_report(results, "weekly")
    state = load_state()
    state["last_weekly"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_monthly(args):
    routine = EndToEndRoutine(
        governor_db_path=args.db_path,
        alpha_zoo_path=args.zoo_path,
        data_dir=args.data_dir,
        pools=args.pools.split(",") if args.pools else None,
        factors=args.factors,
        factors_file=args.factors_file,
    )
    results = routine.run_monthly()
    save_report(results, "monthly")
    state = load_state()
    state["last_monthly"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_auto(args):
    """自动运行所有到期的任务。"""
    state = load_state()
    now = datetime.now()
    changed = False

    routine = EndToEndRoutine(
        governor_db_path=args.db_path,
        alpha_zoo_path=args.zoo_path,
        data_dir=args.data_dir,
        pools=args.pools.split(",") if args.pools else None,
        factors=args.factors,
        factors_file=args.factors_file,
    )

    daily = state.get("last_daily", "")
    if not daily or (now - datetime.fromisoformat(daily)) > THRESHOLDS["daily"]:
        logger.info("=== AUTO: Daily routine is due ===")
        results = routine.run_daily()
        save_report(results, "daily")
        state["last_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping daily (last run < 20h ago)")

    weekly = state.get("last_weekly", "")
    if not weekly or (now - datetime.fromisoformat(weekly)) > THRESHOLDS["weekly"]:
        logger.info("=== AUTO: Weekly routine is due ===")
        results = routine.run_weekly()
        save_report(results, "weekly")
        state["last_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping weekly (last run < 6 days ago)")

    monthly = state.get("last_monthly", "")
    if not monthly or (now - datetime.fromisoformat(monthly)) > THRESHOLDS["monthly"]:
        logger.info("=== AUTO: Monthly routine is due ===")
        results = routine.run_monthly()
        save_report(results, "monthly")
        state["last_monthly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping monthly (last run < 25 days ago)")

    if changed:
        save_state(state)
        logger.info("AUTO: Complete")
    else:
        logger.info("AUTO: Nothing due yet")
    return 0


def cmd_status(args):
    """查看端到端例行程序状态。"""
    sys.path.insert(0, str(REPO_ROOT))
    state = load_state()
    now = datetime.now()

    print(f"\n{'='*60}")
    print(f"  E2E Routine Status")
    print(f"  {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    for freq in ["daily", "weekly", "monthly"]:
        last = state.get(f"last_{freq}", "")
        if last:
            last_dt = datetime.fromisoformat(last)
            elapsed = now - last_dt
            due = elapsed > THRESHOLDS[freq]
            status = "DUE" if due else "OK"
            print(f"  {freq:<10s} last={last_dt.strftime('%Y-%m-%d %H:%M'):>16s}  "
                  f"elapsed={elapsed.days}d {elapsed.seconds//3600:02d}h  [{status}]")
        else:
            print(f"  {freq:<10s} never run  [DUE]")

    # Check DB
    db_exists = os.path.exists(args.db_path)
    zoo_exists = os.path.exists(args.zoo_path)
    print(f"\n  governor.db: {'EXISTS' if db_exists else 'NOT FOUND'} ({args.db_path})")
    print(f"  alpha_zoo.db: {'EXISTS' if zoo_exists else 'NOT FOUND'} ({args.zoo_path})")

    # Count governor DB tables
    if db_exists:
        try:
            from qsearch.governor.governor_db import GovernorDB
            db = GovernorDB(args.db_path)
            db.init_schema()
            conn = db._get_conn().__enter__()
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            counts = {}
            for t in tables:
                name = t["name"]
                cnt = conn.execute(f"SELECT COUNT(*) as c FROM [{name}]").fetchone()["c"]
                counts[name] = cnt
            print(f"\n  DB Tables:")
            for name, cnt in sorted(counts.items()):
                print(f"    {name:<25s} {cnt} rows")
        except Exception as e:
            print(f"\n  DB read error: {e}")

    return 0


def cmd_daemon(args):
    """持续守护模式。"""
    _setup_file_logging(OUTPUT_DIR)
    interval = args.interval
    logger.info(f"Daemon mode started (check interval: {interval}s)")

    while True:
        try:
            cmd_auto(args)
        except KeyboardInterrupt:
            logger.info("Daemon stopped by user")
            break
        except Exception as e:
            logger.error(f"Daemon error: {e}")

        logger.info(f"Next check in {interval}s...")
        time.sleep(interval)


def cmd_setup_cron(args):
    """生成 crontab 配置。"""
    scheduler_path = Path(__file__).resolve()
    python_path = sys.executable
    cron_lines = [
        f"# E2E Routine Scheduler - auto (9am daily)",
        f"0 9 * * * {python_path} {scheduler_path} auto >> {OUTPUT_DIR}/e2e_cron.log 2>&1",
    ]
    print("\nCrontab entries to add (run `crontab -e`):")
    print("-" * 50)
    print("\n".join(cron_lines))
    print("-" * 50)

    try:
        result = subprocess.run(
            ["crontab", "-l"], capture_output=True, text=True, timeout=5
        )
        existing = result.stdout
        if "E2E Routine" in existing:
            print("\n[!] Cron entries already exist (found 'E2E Routine' marker)")
        else:
            print("\n[*] No existing e2e cron found. Add the entry above.")
    except Exception:
        print("\n[*] Could not read crontab. Add the entry above manually.")
    return 0


def _print_summary(results: dict):
    """打印简洁的结果摘要。"""
    rtype = results.get("type", "unknown")
    ts = results.get("timestamp", "")[:19]
    summary = results.get("summary", {})

    print(f"\n{'='*60}")
    print(f"  E2E {rtype.upper()} Routine — {ts}")
    print(f"  Status: {summary.get('status', 'N/A')}  "
          f"({summary.get('elapsed_seconds', 0):.1f}s)")
    print(f"{'='*60}")

    for pool, pool_result in results.get("pools", {}).items():
        print(f"\n  Pool: {pool}")
        for phase, data in pool_result.items():
            if isinstance(data, dict):
                if "error" in data:
                    print(f"    {phase:<15s} ERROR: {data['error'][:60]}")
                elif data.get("status") == "SKIPPED":
                    print(f"    {phase:<15s} SKIPPED: {data.get('reason', '')[:60]}")
                elif "n_factors" in data:
                    print(f"    {phase:<15s} {data.get('n_factors', 0)} factors, "
                          f"{data.get('n_decay_alerts', 0)} alerts")
                elif "signal" in data:
                    sig = data.get("signal", {})
                    print(f"    {phase:<15s} signal={sig.get('status', 'N/A')}, "
                          f"conviction={data.get('conviction_score', 0):.3f}")
                elif "n_orders" in data:
                    print(f"    {phase:<15s} {data.get('n_orders', 0)} orders, "
                          f"turnover={data.get('turnover_rate', 0):.2%}")
                elif "total_factors" in data:
                    stages = data.get("by_stage", {})
                    print(f"    {phase:<15s} {data.get('total_factors', 0)} factors, "
                          f"stages={stages}")
                elif "n_gaps" in data:
                    print(f"    {phase:<15s} {data.get('n_gaps', 0)} coverage gaps")
                elif "n_factors_mapped" in data:
                    print(f"    {phase:<15s} {data.get('n_factors_mapped', 0)} mapped, "
                          f"{data.get('n_permanent_factors', 0)} permanent")
                elif "n_proposals" in data:
                    print(f"    {phase:<15s} {data.get('n_proposals', 0)} proposals")
                else:
                    print(f"    {phase:<15s} {json.dumps(data, default=str)[:80]}")
            else:
                print(f"    {phase:<15s} {data}")


# ═══════════════════════════════════════════════════════════════════
#  Argument Parser
# ═══════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_end_to_end",
        description="E2E Routine Scheduler — QSearch 端到端线上例行调度器",
    )
    parser.add_argument("--db-path", default=str(GOVERNOR_DB_PATH), help="Governor database path")
    parser.add_argument("--zoo-path", default=str(ALPHA_ZOO_PATH), help="AlphaZoo database path")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Data directory")
    parser.add_argument("--pools", default=None, help="Comma-separated pool list (default: hs300,csi500,csi1000,csi2000)")
    parser.add_argument("--factors", nargs="*", help="Factor expressions (overrides auto-load)")
    parser.add_argument("--factors-file", help="File with factor expressions (one per line)")

    sub = parser.add_subparsers(dest="command")

    p_daily = sub.add_parser("daily", help="Run daily routine (Phase 2 + Phase 4 + Layer 7 + Layer 8)")
    p_daily.set_defaults(func=cmd_daily)

    p_weekly = sub.add_parser("weekly", help="Run weekly routine (daily + Lifecycle + Frontier)")
    p_weekly.set_defaults(func=cmd_weekly)

    p_monthly = sub.add_parser("monthly", help="Run monthly routine (weekly + Regime Atlas + Proposer)")
    p_monthly.set_defaults(func=cmd_monthly)

    p_auto = sub.add_parser("auto", help="Auto-run all due tasks")
    p_auto.set_defaults(func=cmd_auto)

    p_status = sub.add_parser("status", help="Show routine status")
    p_status.set_defaults(func=cmd_status)

    p_daemon = sub.add_parser("daemon", help="Continuous daemon mode")
    p_daemon.add_argument("--interval", type=int, default=1800, help="Check interval in seconds (default: 1800)")
    p_daemon.set_defaults(func=cmd_daemon)

    p_cron = sub.add_parser("setup-cron", help="Generate crontab configuration")
    p_cron.set_defaults(func=cmd_setup_cron)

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
