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
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import compute_factor_values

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

        # Step 4: Compute factor exposures
        if not _shutdown_requested:
            try:
                exposure_results = self.compute_exposures()
                results["exposures"] = exposure_results
            except Exception as e:
                logger.error("[Online] compute_exposures failed: %s", e)
                results["exposures"] = {"error": str(e)}

        if _shutdown_requested:
            results["summary"] = {"status": "SHUTDOWN"}
            return results

        # Step 5: Daily stock selection
        if not _shutdown_requested:
            try:
                selection_results = self.daily_selection()
                results["selections"] = selection_results
            except Exception as e:
                logger.error("[Online] daily_selection failed: %s", e)
                results["selections"] = {"error": str(e)}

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

    # ── Step 4: 计算因子暴露 ──

    def compute_exposures(self, lookback_days: int = 252) -> dict:
        """Compute factor exposures for L1 factors.

        For each pool:
          1. Load 252+ days of price data via DataProvider
          2. For each active L1 factor: evaluate expression, extract latest cross-section
          3. Save exposure BLOB to factor_exposures table

        Returns per-pool statistics.
        """
        manager = self._get_manager()
        provider = DataProvider()

        today = datetime.now()
        trade_date = today.strftime("%Y-%m-%d")
        start_date = (today - timedelta(days=lookback_days + 30)).strftime("%Y-%m-%d")

        results = {}

        for pool in self.pools:
            pool_start = time.time()
            logger.info("[Exposure] Pool=%s: starting (lookback=%d)", pool, lookback_days)

            # 1. Load price data
            try:
                df = provider.load_price_data(pool, start_date, trade_date)
            except Exception as e:
                logger.error("[Exposure] Pool=%s: load_price_data failed: %s", pool, e)
                results[pool] = {"error": str(e)}
                continue

            if df.empty:
                logger.warning("[Exposure] Pool=%s: empty price data", pool)
                results[pool] = {"error": "empty_price_data"}
                continue

            # 2. Get L1 factors for this pool
            factors = manager.list_factors(
                status="active",
                pool=pool,
                tier="L1",
                limit=5000,
            )

            if not factors:
                logger.info("[Exposure] Pool=%s: no L1 factors", pool)
                results[pool] = {"n_factors": 0, "n_ok": 0, "n_err": 0, "elapsed_seconds": 0}
                continue

            # 3. Save pool universe
            stock_codes = df["stock_code"].unique().tolist()
            latest_date = df["trade_date"].max()
            latest_df = df[df["trade_date"] == latest_date].sort_values("stock_code")
            ordered_codes = latest_df["stock_code"].tolist()
            try:
                self._init_db()
                with self._db._get_conn() as conn:
                    conn.execute(
                        """INSERT OR REPLACE INTO pool_universe
                           (pool, trade_date, stock_codes, n_stocks, computed_at)
                           VALUES (?, ?, ?, ?, ?)""",
                        (pool, str(latest_date),
                         json.dumps(ordered_codes),
                         len(ordered_codes),
                         datetime.now().isoformat()),
                    )
                    conn.commit()
            except Exception as e:
                logger.debug("[Exposure] Pool=%s: pool_universe save failed: %s", pool, e)

            # 4. Compute exposure for each factor
            n_ok = 0
            n_err = 0

            # Load fundamental fields needed by L1 factors
            fund_fields = [
                "margin_buy_amount", "amount", "current_ratio", "bps",
                "roe", "netprofit_yoy", "total_share",
                # 资金流
                "net_mf_vol", "sell_lg_vol",
                # 量价基础
                "volume_ratio", "turnover_rate_f",
                # 财务补充
                "ocfps", "dt_eps",
            ]
            try:
                df = provider.load_fundamental_data(df, fund_fields)
            except Exception:
                pass
            for factor in factors:
                if _shutdown_requested:
                    break

                fid = factor["id"]
                expr = factor["expression"]

                try:
                    values = compute_factor_values(expr, df)
                    if values is None:
                        logger.debug("[Exposure] Pool=%s factor=%d: compute returned None", pool, fid)
                        n_err += 1
                        continue

                    # Extract latest day's cross-section
                    mask = df["trade_date"] == latest_date
                    latest_values = values[mask]
                    arr = latest_values.dropna().values.astype(np.float32)

                    if len(arr) == 0:
                        logger.debug("[Exposure] Pool=%s factor=%d: all NaN", pool, fid)
                        n_err += 1
                        continue

                    manager.save_exposure(
                        factor_id=fid,
                        trade_date=str(latest_date),
                        exposure=arr,
                        n_stocks=len(arr),
                        n_days=lookback_days,
                    )
                    n_ok += 1

                except Exception as e:
                    logger.debug("[Exposure] Pool=%s factor %d (%s): %s", pool, fid, expr[:40], e)
                    n_err += 1
                    continue

            elapsed = time.time() - pool_start
            results[pool] = {
                "n_factors": len(factors),
                "n_ok": n_ok,
                "n_err": n_err,
                "latest_date": str(latest_date),
                "universe_size": len(ordered_codes),
                "elapsed_seconds": round(elapsed, 1),
            }
            logger.info(
                "[Exposure] Pool=%s: %d/%d OK, %d errors (%.1fs)",
                pool, n_ok, len(factors), n_err, elapsed,
            )

        return results

    # ── Step 5: 每日选股 ──

    def daily_selection(self) -> dict:
        """每日选股: IC 加权 rank 归一化组合评分 -> 选前 10% -> DB + JSON."""
        manager = self._get_manager()
        today = datetime.now().strftime("%Y-%m-%d")

        results = {}

        for pool in self.pools:
            pool_start = time.time()
            logger.info("[Selection] Pool=%s: starting", pool)

            # 1. Load L1 factors with their IC weights
            factors = manager.list_factors(
                status="active",
                pool=pool,
                tier="L1",
                limit=5000,
            )

            if not factors:
                logger.info("[Selection] Pool=%s: no L1 factors", pool)
                results[pool] = {"error": "no_factors"}
                continue

            # 2. Load latest exposure for each factor
            exposure_map = {}
            stock_count = None

            for factor in factors:
                fid = factor["id"]
                ic = factor.get("offline_rank_ic", 0.035) or 0.035

                exposure = manager.get_exposure(fid)
                if exposure is None or len(exposure) == 0:
                    continue

                if stock_count is None:
                    stock_count = len(exposure)
                    exposure_map[fid] = (exposure, ic)
                elif stock_count != len(exposure):
                    logger.debug("[Selection] Pool=%s: skip factor %d: exposure length mismatch", pool, fid, stock_count, len(exposure))
                    continue
                else:
                    exposure_map[fid] = (exposure, ic)

            if not exposure_map:
                logger.warning("[Selection] Pool=%s: no exposures available", pool)
                results[pool] = {"error": "no_exposures", "n_factors": len(factors)}
                continue

            if stock_count is None or stock_count == 0:
                results[pool] = {"error": "empty_exposures"}
                continue

            # 3. Rank-normalize each factor, compute composite score
            n_stocks = stock_count
            scores = np.zeros(n_stocks, dtype=np.float64)
            total_abs_ic = 0.0

            for fid, (raw, ic) in exposure_map.items():
                if len(raw) != n_stocks:
                    continue

                nan_mask = np.isnan(raw)
                valid = raw[~nan_mask]
                if len(valid) == 0:
                    continue

                order = np.argsort(valid, kind="stable")
                ranks = np.empty_like(valid)
                ranks[order] = np.arange(1, len(valid) + 1)

                score_full = np.zeros(n_stocks, dtype=np.float64)
                score_full[~nan_mask] = ranks / len(valid)

                scores += score_full * abs(ic)
                total_abs_ic += abs(ic)

            if total_abs_ic <= 0:
                logger.warning("[Selection] Pool=%s: total_abs_ic=0", pool)
                results[pool] = {"error": "zero_ic"}
                continue

            scores /= total_abs_ic

            # 4. Select top 10%
            n_selected = max(1, int(n_stocks * 0.1))
            top_indices = np.argsort(scores)[-n_selected:][::-1]

            # 5. Map positions back to stock codes
            stock_codes = []
            try:
                self._init_db()
                with self._db._get_conn() as conn:
                    row = conn.execute(
                        "SELECT stock_codes FROM pool_universe WHERE pool = ? ORDER BY computed_at DESC LIMIT 1",
                        (pool,),
                    ).fetchone()
                if row:
                    stock_codes = json.loads(row["stock_codes"])
            except Exception as e:
                logger.warning("[Selection] Pool=%s: failed to load pool_universe: %s", pool, e)

            selected_stocks = []
            selected_scores = {}
            if stock_codes and len(stock_codes) == n_stocks:
                for idx in top_indices:
                    code = stock_codes[idx]
                    selected_stocks.append(code)
                    selected_scores[code] = round(float(scores[idx]), 6)
            else:
                selected_stocks = [str(int(idx)) for idx in top_indices]
                selected_scores = {str(int(idx)): round(float(scores[idx]), 6) for idx in top_indices}

            selection_data = {
                "pool": pool,
                "trade_date": today,
                "method": "ic_weighted_rank",
                "n_total": n_stocks,
                "n_selected": n_selected,
                "selected_stocks": selected_stocks,
                "top_scores": dict(list(selected_scores.items())[:20]),
            }

            # 6. Save to DB
            try:
                self._init_db()
                with self._db._get_conn() as conn:
                    conn.execute(
                        """INSERT OR REPLACE INTO stock_selections
                           (pool, trade_date, selected_stocks, n_selected, n_total, scores_json, method, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (pool, today, json.dumps(selected_stocks), n_selected,
                         n_stocks if stock_codes and len(stock_codes) == n_stocks else n_stocks,
                         json.dumps(selected_scores), "ic_weighted_rank",
                         datetime.now().isoformat()),
                    )
                    conn.commit()
            except Exception as e:
                logger.error("[Selection] Pool=%s: DB write failed: %s", pool, e)

            # 7. Save JSON
            try:
                ensure_output_dir()
                json_path = OUTPUT_DIR / f"online_selection_{today}.json"
                existing = {}
                if json_path.exists():
                    try:
                        with open(json_path) as f:
                            existing = json.load(f)
                    except Exception:
                        pass
                existing[pool] = selection_data
                with open(json_path, "w") as f:
                    json.dump(existing, f, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.error("[Selection] Pool=%s: JSON write failed: %s", pool, e)

            elapsed = time.time() - pool_start
            results[pool] = {
                "n_factors_used": len(exposure_map),
                "n_total": n_stocks,
                "n_selected": n_selected,
                "top_score": round(float(scores[top_indices[0]]), 6),
                "elapsed_seconds": round(elapsed, 1),
            }
            logger.info(
                "[Selection] Pool=%s: %d/%d selected from %d factors (%.1fs)",
                pool, n_selected, n_stocks, len(exposure_map), elapsed,
            )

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
