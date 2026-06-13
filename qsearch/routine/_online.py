"""qsearch.routine._online — OnlineRoutine: 在线因子治理例行调度器。

职责:
  1. 扫描 YAML 候选因子 (来自离线系统)
  2. 综合打分排序 (FactorSelector, α/β/γ/δ 四维)
  3. 生成监控报告 (因子状态/IC/家族分布)

频率设计:
  每日: 扫描候选 + 打分排序 + 监控报告
  每周: 每日全部 + 全量因子状态快照

集成到 qsearch.routine 统一调度框架，复用 _base.py 的:
  - 路径常量
  - 信号处理
  - State 持久化
  - Report 持久化
  - 文件日志
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Any

from qsearch.routine._base import (
    REPO_ROOT, OUTPUT_DIR, STATE_PATH, GOVERNOR_DB_PATH,
    _shutdown_requested, _install_signal_handlers,
    phase_timeout, PhaseTimeoutError,
    ensure_output_dir, load_state, save_state, save_report,
    _print_summary, logger as base_logger,
)

logger = logging.getLogger("routine.online")

DEFAULT_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]


class OnlineRoutine:
    """在线系统例行调度器 — 扫描候选 → 打分排序 → 监控报告。

    与 GovernorRoutine / EndToEndRoutine 平级，聚焦在线因子治理。
    不涉及 Phase 1-4 的动量跟踪、自适应集成、组合构建等。
    """

    def __init__(
        self,
        governor_db_path: str = str(GOVERNOR_DB_PATH),
        pools: list[str] | None = None,
        inventory_only: bool = False,
    ):
        self.governor_db_path = governor_db_path
        self.pools = pools or DEFAULT_POOLS
        self.inventory_only = inventory_only
        self._db = None
        self._manager = None

    def _init_db(self):
        if self._db is None:
            from qsearch.governor.governor_db import GovernorDB
            self._db = GovernorDB(self.governor_db_path)
            self._db.init_schema()
            # 确保 online schema 也存在
            self._db.init_online_schema()
            logger.info("[OnlineRoutine] DB initialized: %s", self.governor_db_path)

    def _get_manager(self):
        if self._manager is None:
            self._init_db()
            from qsearch.governor.ingestion import ActiveFactorsManager
            self._manager = ActiveFactorsManager(self._db)
        return self._manager

    # ── Step 1: 扫描候选因子 ──

    def scan_candidates(self, lookback_days: int = 7) -> list[dict]:
        """扫描 YAML 候选因子目录，发现新因子并加入 active_factors 表。"""
        manager = self._get_manager()
        new_factors = manager.scan_candidates(lookback_days=lookback_days)
        if new_factors:
            logger.info("[Scan] %d new candidate factors added", len(new_factors))
            for f in new_factors:
                warnings = []
                if f.get("correlation_warning"):
                    warnings.append("correlated")
                if f.get("family_full_warning"):
                    warnings.append("family_full")
                wstr = f" [{', '.join(warnings)}]" if warnings else ""
                logger.info("  + ID=%s  %s%s", f.get("id", "?"), f.get("expression", "")[:60], wstr)
        else:
            logger.info("[Scan] No new candidate factors found")
        return new_factors

    # ── Step 2: 综合打分排序 ──

    def score_factors(self, pool: str | None = None) -> list[dict]:
        """对 active 因子进行综合打分排序。"""
        manager = self._get_manager()
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector, SelectionConfig

        selector = OnlineFactorSelector(
            manager=manager,
            config=SelectionConfig(top_k=500) if self.inventory_only else SelectionConfig(top_k=50),
        )
        source_theme_filter = "FACTOR_INVENTORY%" if self.inventory_only else None
        ranked = selector.score_and_rank(pool=pool, source_theme=source_theme_filter)

        if ranked:
            logger.info(
                "[Score] Pool=%s: %d factors scored, top=%.4f (%s)",
                pool or "all", len(ranked),
                ranked[0]["composite_score"], ranked[0]["family"],
            )
        else:
            logger.info("[Score] Pool=%s: no factors to score", pool or "all")

        return ranked

    # ── Step 3: 监控报告 ──

    def generate_report(
        self,
        pool: str | None = None,
        per_pool_results: dict[str, list[dict]] | None = None,
    ) -> dict:
        """生成在线系统监控报告，写入 governor.db 的 monitoring_reports 表。"""
        manager = self._get_manager()
        if self.inventory_only:
            stats = manager.stats(source_theme_like="FACTOR_INVENTORY%")
        else:
            stats = manager.stats()

        # 获取打分结果 — 优先使用传入的 per_pool_results
        if per_pool_results:
            seen_exprs: set[str] = set()
            all_top: list[dict] = []
            pool_names = list(per_pool_results.keys())
            max_rank = max(len(v) for v in per_pool_results.values())
            for rank_i in range(max_rank):
                for pname in pool_names:
                    pranked = per_pool_results[pname]
                    if rank_i < len(pranked):
                        r = pranked[rank_i]
                        expr_key = r.get("expression", "")[:80]
                        if expr_key not in seen_exprs:
                            seen_exprs.add(expr_key)
                            all_top.append(r)
            ranked = all_top[:20]
        else:
            ranked = self.score_factors(pool=pool)

        report = {
            "timestamp": datetime.now().isoformat(),
            "pool": pool or "all",
            "stats": stats,
            "top_factors": [
                {
                    "id": r["id"],
                    "expression": r["expression"][:60],
                    "family": r["family"],
                    "pool": r.get("pool", "unknown"),
                    "composite_score": r["composite_score"],
                    "alpha_score": r["alpha_score"],
                    "beta_score": r["beta_score"],
                    "tier_score": r.get("tier_score", 0),
                    "gamma_score": r["gamma_score"],
                    "delta_score": r["delta_score"],
                    "tier": r.get("tier", "L3"),
                    "reason": r["reason"],
                }
                for r in ranked[:20]
            ],
        }

        # 写入 DB monitoring_reports 表
        self._save_report_to_db(report)

        # 同时写 JSON 文件
        ensure_output_dir()
        report_path = OUTPUT_DIR / "online_daily_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("[Report] Saved to %s", report_path)

        return report

    def _save_report_to_db(self, report: dict):
        try:
            self._init_db()
            with self._db._get_conn() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS monitoring_reports (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        report_date TEXT NOT NULL,
                        report_type TEXT NOT NULL DEFAULT 'daily',
                        report_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(report_date, report_type)
                    )"""
                )
                conn.execute(
                    """INSERT OR REPLACE INTO monitoring_reports
                       (report_date, report_type, report_json, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (
                        datetime.now().strftime("%Y-%m-%d"),
                        "daily",
                        json.dumps(report, default=str),
                        datetime.now().isoformat(),
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.warning("[Report] DB write failed: %s", e)

    # ── 每日例行 ──

    def run_daily(self) -> dict:
        """运行每日在线例行: 扫描候选 → 打分排序 → 监控报告。"""
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("ONLINE DAILY ROUTINE START")
        logger.info("=" * 60)

        results: dict = {
            "type": "online_daily",
            "timestamp": datetime.now().isoformat(),
            "pools": {},
        }

        # Step 1: 扫描候选因子
        try:
            new_factors = self.scan_candidates()
            results["scan"] = {"new_factors": len(new_factors)}
        except Exception as e:
            logger.error("[Online] Scan failed: %s", e)
            results["scan"] = {"error": str(e)}

        if _shutdown_requested:
            results["summary"] = {"status": "SHUTDOWN"}
            return results

        # Step 2: 对每个池子打分
        for pool in self.pools:
            if _shutdown_requested:
                break
            try:
                ranked = self.score_factors(pool=pool)
                results["pools"][pool] = {
                    "n_scored": len(ranked),
                    "top_score": ranked[0]["composite_score"] if ranked else 0,
                    "top_family": ranked[0]["family"] if ranked else "",
                    "ranked": ranked,
                }
            except Exception as e:
                logger.error("[Online] Pool=%s score failed: %s", pool, e)
                results["pools"][pool] = {"error": str(e)}

        if _shutdown_requested:
            results["summary"] = {"status": "SHUTDOWN"}
            return results

        # Step 3: 生成监控报告（复用 per-pool 打分结果）
        try:
            per_pool = {}
            for pool in self.pools:
                pr = results.get("pools", {}).get(pool, {})
                if "error" not in pr and "ranked" in pr:
                    per_pool[pool] = pr["ranked"]
            report = self.generate_report(
                per_pool_results=per_pool if per_pool else None
            )
            results["report"] = {
                "total_factors": report["stats"]["total_factors"],
                "active_factors": report["stats"]["active_factors"],
                "top_score": report["top_factors"][0]["composite_score"]
                if report["top_factors"] else 0,
            }
        except Exception as e:
            logger.error("[Online] Report failed: %s", e)
            results["report"] = {"error": str(e)}

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        n_errors = sum(
            1 for v in results.get("pools", {}).values()
            if isinstance(v, dict) and "error" in v
        )
        results["summary"] = {
            "status": "PARTIAL" if n_errors > 0 else "OK",
            "n_pools": len(self.pools),
            "n_errors": n_errors,
            "elapsed_seconds": round(elapsed, 1),
        }

        logger.info("=" * 60)
        logger.info("ONLINE DAILY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每周例行 ──

    def run_weekly(self) -> dict:
        """运行每周在线例行: 每日全部 + 全量快照。"""
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("ONLINE WEEKLY ROUTINE START")
        logger.info("=" * 60)

        # 先跑每日流程
        results = self.run_daily()
        results["type"] = "online_weekly"

        if _shutdown_requested:
            return results

        # 额外: 全量因子状态快照
        try:
            manager = self._get_manager()
            if self.inventory_only:
                all_factors = manager.list_factors(
                    limit=5000, source_theme="FACTOR_INVENTORY%"
                )
            else:
                all_factors = manager.list_factors(limit=5000)

            snapshot = {
                "timestamp": datetime.now().isoformat(),
                "total": len(all_factors),
                "by_status": {},
                "by_family": {},
            }
            for f in all_factors:
                s = f.get("status", "unknown")
                snapshot["by_status"][s] = snapshot["by_status"].get(s, 0) + 1
                fam = f.get("family", "unknown")
                snapshot["by_family"][fam] = snapshot["by_family"].get(fam, 0) + 1

            ensure_output_dir()
            snap_path = OUTPUT_DIR / "online_weekly_snapshot.json"
            with open(snap_path, "w") as f:
                json.dump(snapshot, f, indent=2, default=str)
            results["snapshot"] = snapshot
            logger.info("[Weekly] Snapshot saved: %d factors", len(all_factors))
        except Exception as e:
            logger.error("[Weekly] Snapshot failed: %s", e)
            results["snapshot"] = {"error": str(e)}

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)
        results["summary"]["elapsed_seconds"] = round(elapsed, 1)

        logger.info("=" * 60)
        logger.info("ONLINE WEEKLY ROUTINE COMPLETE (%.1fs)", elapsed)
        logger.info("=" * 60)
        return results
