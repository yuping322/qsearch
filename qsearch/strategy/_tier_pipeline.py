"""TierPipeline — 四层因子分层评估管线。

核心职责:
  1. evaluate_pending(): L4→L3 单 pool 快速评估
  2. promote_watch(): L3→L2 跨池验证
  3. validate_candidate(): L2→L1 regime + 时序验证
  4. 自动更新 factor_tier 表

用法:
    from qsearch.strategy._tier_pipeline import TierPipeline

    pipeline = TierPipeline()
    pipeline.evaluate_pending(batch_size=20)
    pipeline.promote_watch()
    pipeline.validate_candidate()
    pipeline.report()
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ── 晋升/降级阈值 ──
THRESHOLDS = {
    "L4_to_L3": {"min_sharpe": 0.3, "min_abs_ic": 0.02},
    "L3_to_L2": {"min_sharpe": 0.5, "max_sharpe_std": 0.3, "max_turnover": 0.5, "min_pools": 3},
    "L2_to_L1": {"min_ic_half_life": 20, "min_conviction": 0.6, "min_regimes": 3},
    "L1_to_L2": {"decay_days": 20, "max_conviction": 0.3},
    "L2_to_L3": {"min_sharpe": 0.3, "max_turnover": 0.7},
    "L3_to_L4": {"silent_days": 60},
    "to_deprecated": {"min_sharpe": -0.3},
}


class TierPipeline:
    """四层因子分层评估管线。

    依赖 governor.db 的 factor_definitions + factor_tier 表。
    """

    DEFAULT_POOLS = ["csi500", "hs300", "csi1000"]
    DEFAULT_HORIZONS = [5, 20]

    def __init__(self, db_path: str = "governor.db"):
        from qsearch.governor.governor_db import GovernorDB
        self.db = GovernorDB(db_path)
        self.db.init_schema()
        self._stats = {"evaluated": 0, "promoted": 0, "demoted": 0, "deprecated": 0}

    # ── 查询方法 ──

    def get_factors_by_tier(self, tier: str) -> list[dict]:
        """查询指定层级的所有因子。"""
        with self.db._get_conn() as conn:
            rows = conn.execute(
                """SELECT fd.*, ft.tier, ft.reason, ft.promoted_at,
                          ft.n_pools_evaluated, ft.best_sharpe, ft.best_ic,
                          ft.cross_pool_sharpe_mean, ft.cross_pool_sharpe_std,
                          ft.avg_turnover, ft.ic_half_life, ft.last_evaluated_at
                   FROM factor_definitions fd
                   JOIN factor_tier ft ON ft.factor_id = fd.id
                   WHERE ft.tier = ?
                   ORDER BY fd.name""",
                (tier,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_tier_summary(self) -> dict[str, int]:
        """各层级因子数量。"""
        with self.db._get_conn() as conn:
            rows = conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM factor_tier GROUP BY tier"
            ).fetchall()
        return {r["tier"]: r["cnt"] for r in rows}

    # ── L4→L3: 单 pool 快速评估 ──

    def evaluate_pending(self, pool: str = "csi500", horizon: int = 5,
                         batch_size: int = 50, fast_mode: bool = True) -> list[dict]:
        """对 L4 库存因子做单 pool 快速评估，满足条件者晋升 L3。

        流程:
          1. 从 factor_tier 取 L4 因子
          2. 用 MultiPoolPipeline 做单 pool 评估
          3. Sharpe >= 0.3 或 |IC| >= 0.02 → 晋升 L3
          4. 更新 factor_tier 表
        """
        l4_factors = self.get_factors_by_tier("L4")
        if not l4_factors:
            logger.info("  [TierPipeline] No L4 factors to evaluate")
            return []

        # 按 batch 处理
        batch = l4_factors[:batch_size]
        logger.info(f"  [TierPipeline] Evaluating {len(batch)} L4 factors on {pool}h{horizon}...")

        # 构建 FactorSpec 列表
        from qsearch.strategy._config import FactorSpec
        specs = [FactorSpec(name=f["name"], expression=f["expression"])
                 for f in batch]

        # 运行评估
        from qsearch.strategy._runner import run_mining
        from qsearch.strategy._config import MiningConfig

        config = MiningConfig(
            name=f"tier_eval_{pool}h{horizon}",
            pool=pool, horizon=horizon,
            fast_mode=fast_mode, force_oos=True,
            write_to_zoo=False, verbose=False,
        )
        results = run_mining(specs, config=config)

        # 评估晋升条件
        promoted = []
        now = datetime.now().isoformat()
        for r in results:
            if r.error:
                continue
            sharpe = r.sharpe
            abs_ic = abs(r.rank_ic)
            tier_reason = f"L4→L3: sharpe={sharpe:.3f}, ic={r.rank_ic:.5f}"

            if sharpe >= THRESHOLDS["L4_to_L3"]["min_sharpe"] or abs_ic >= THRESHOLDS["L4_to_L3"]["min_abs_ic"]:
                new_tier = "L3"
                reason = f"Promoted: {tier_reason}"
                self._stats["promoted"] += 1
                promoted.append(r.name)
            else:
                new_tier = "L4"
                reason = f"Not meeting L4→L3 threshold: {tier_reason}"

            # 更新 factor_tier
            with self.db._get_conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO factor_tier
                       (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                        best_sharpe, best_ic, avg_turnover, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (f["id"], new_tier, reason,
                     now if new_tier == "L3" else None,
                     1, sharpe, r.rank_ic, r.turnover, now),
                )
                conn.commit()

        self._stats["evaluated"] += len(batch)
        logger.info(f"  [TierPipeline] Evaluated {len(batch)} L4 factors, {len(promoted)} promoted to L3")
        return promoted

    # ── L3→L2: 跨池验证 ──

    def promote_watch(self, pools: list[str] | None = None,
                      horizons: list[int] | None = None,
                      fast_mode: bool = True) -> list[dict]:
        """对 L3 观察因子做跨池验证，满足条件者晋升 L2。

        条件:
          - 3+ pool 验证
          - 各 pool Sharpe >= 0.5
          - 跨池 Sharpe std < 0.3
          - avg turnover < 0.5
        """
        pools = pools or self.DEFAULT_POOLS
        horizons = horizons or self.DEFAULT_HORIZONS
        l3_factors = self.get_factors_by_tier("L3")
        if not l3_factors:
            logger.info("  [TierPipeline] No L3 factors to evaluate")
            return []

        logger.info(f"  [TierPipeline] Cross-pool validating {len(l3_factors)} L3 factors across {len(pools)} pools...")

        from qsearch.strategy._config import FactorSpec, MiningConfig
        from qsearch.strategy._runner import run_mining

        promoted = []
        now = datetime.now().isoformat()

        for factor in l3_factors:
            spec = FactorSpec(name=factor["name"], expression=factor["expression"])
            pool_results = {}

            for pool in pools:
                for horizon in horizons:
                    config = MiningConfig(
                        name=f"tier_cross_{pool}h{horizon}",
                        pool=pool, horizon=horizon,
                        fast_mode=fast_mode, force_oos=True,
                        write_to_zoo=False, verbose=False,
                    )
                    results = run_mining([spec], config=config)
                    for r in results:
                        if not r.error:
                            pool_results.setdefault(pool, []).append(r)

            # 聚合跨池指标
            sharpes = []
            ics = []
            turnovers = []
            n_pools_with_data = 0

            for pool, res_list in pool_results.items():
                if res_list:
                    n_pools_with_data += 1
                    for r in res_list:
                        sharpes.append(r.sharpe)
                        ics.append(r.rank_ic)
                        turnovers.append(r.turnover)

            if n_pools_with_data < THRESHOLDS["L3_to_L2"]["min_pools"]:
                continue

            mean_sharpe = statistics.mean(sharpes) if sharpes else 0.0
            std_sharpe = statistics.stdev(sharpes) if len(sharpes) >= 2 else 1.0
            mean_ic = statistics.mean(ics) if ics else 0.0
            mean_to = statistics.mean(turnovers) if turnovers else 1.0

            # 检查晋升条件
            if (mean_sharpe >= THRESHOLDS["L3_to_L2"]["min_sharpe"] and
                std_sharpe < THRESHOLDS["L3_to_L2"]["max_sharpe_std"] and
                mean_to < THRESHOLDS["L3_to_L2"]["max_turnover"]):

                new_tier = "L2"
                reason = (f"Promoted L3→L2: mean_sharpe={mean_sharpe:.3f}, "
                         f"std={std_sharpe:.3f}, pools={n_pools_with_data}, TO={mean_to:.3f}")
                self._stats["promoted"] += 1
                promoted.append(factor["name"])
            else:
                new_tier = "L3"
                reason = (f"Not meeting L3→L2: mean_sharpe={mean_sharpe:.3f}, "
                         f"std={std_sharpe:.3f}, TO={mean_to:.3f}")

            # 更新 factor_tier
            with self.db._get_conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO factor_tier
                       (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                        best_sharpe, best_ic, cross_pool_sharpe_mean,
                        cross_pool_sharpe_std, avg_turnover, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (factor["id"], new_tier, reason,
                     now if new_tier == "L2" else None,
                     n_pools_with_data, mean_sharpe, mean_ic,
                     mean_sharpe, std_sharpe, mean_to, now),
                )
                conn.commit()

        logger.info(f"  [TierPipeline] Cross-pool validated {len(l3_factors)} L3 factors, {len(promoted)} promoted to L2")
        return promoted

    # ── L2→L1: regime + 时序验证 ──

    def validate_candidate(self, pool: str = "hs300") -> list[dict]:
        """对 L2 候选因子做 regime atlas + 时序验证，满足条件者晋升 L1。

        条件:
          - IC half-life > 20 天
          - 在 3+ regime 下有效
          - conviction > 0.6
        """
        l2_factors = self.get_factors_by_tier("L2")
        if not l2_factors:
            logger.info("  [TierPipeline] No L2 factors to validate")
            return []

        logger.info(f"  [TierPipeline] Validating {len(l2_factors)} L2 factors for L1 promotion...")

        # 尝试用 governor 的 momentum 和 atlas 数据
        promoted = []
        now = datetime.now().isoformat()

        for factor in l2_factors:
            expr = factor["expression"]
            half_life = factor.get("ic_half_life", 0) or 0

            # 从 momentum_entries 获取 conviction
            conviction = 0.0
            with self.db._get_conn() as conn:
                row = conn.execute(
                    """SELECT conviction_score FROM momentum_entries
                       WHERE factor_expression = ? AND pool = ?
                       ORDER BY trade_date DESC LIMIT 1""",
                    (expr, pool),
                ).fetchone()
                if row:
                    conviction = row["conviction_score"] or 0.0

            # 从 atlas_entries 获取 regime 覆盖数
            with self.db._get_conn() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT regime_cluster FROM atlas_entries WHERE factor_expression = ? AND pool = ?",
                    (expr, pool),
                ).fetchall()
            n_regimes = len(rows)

            # 检查晋升条件
            meets_half_life = half_life >= THRESHOLDS["L2_to_L1"]["min_ic_half_life"] if half_life > 0 else False
            meets_conviction = conviction >= THRESHOLDS["L2_to_L1"]["min_conviction"]
            meets_regimes = n_regimes >= THRESHOLDS["L2_to_L1"]["min_regimes"]

            if meets_half_life and meets_conviction and meets_regimes:
                new_tier = "L1"
                reason = (f"Promoted L2→L1: half_life={half_life:.1f}d, "
                         f"conviction={conviction:.3f}, regimes={n_regimes}")
                self._stats["promoted"] += 1
                promoted.append(factor["name"])
            else:
                new_tier = "L2"
                reason = (f"Not meeting L2→L1: half_life={half_life:.1f}d, "
                         f"conviction={conviction:.3f}, regimes={n_regimes}")

            with self.db._get_conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO factor_tier
                       (factor_id, tier, reason, promoted_at, ic_half_life, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (factor["id"], new_tier, reason,
                     now if new_tier == "L1" else None,
                     half_life, now),
                )
                conn.commit()

        logger.info(f"  [TierPipeline] Validated {len(l2_factors)} L2 factors, {len(promoted)} promoted to L1")
        return promoted

    # ── 衰减监控与自动降级 ──

    def check_decay_and_demote(self, pool: str = "hs300") -> dict[str, list[str]]:
        """检查 L1/L2 因子的衰减趋势，触发自动降级。

        返回: {"demoted_l1_to_l2": [...], "demoted_l2_to_l3": [...], "demoted_to_deprecated": [...]}
        """
        result: dict[str, list[str]] = {
            "demoted_l1_to_l2": [],
            "demoted_l2_to_l3": [],
            "demoted_to_deprecated": [],
        }
        now = datetime.now().isoformat()

        # 检查 L1 因子
        l1_factors = self.get_factors_by_tier("L1")
        for factor in l1_factors:
            expr = factor["expression"]
            # 获取最新 momentum
            with self.db._get_conn() as conn:
                row = conn.execute(
                    """SELECT conviction_score, ic_20d, ic_velocity
                       FROM momentum_entries
                       WHERE factor_expression = ? AND pool = ?
                       ORDER BY trade_date DESC LIMIT 20""",
                    (expr, pool),
                ).fetchall()

            if len(row) < 5:
                continue

            # 检查连续衰减
            convictions = [r["conviction_score"] or 0.0 for r in row]
            recent_conviction = convictions[0] if convictions else 0.0
            decay_days = sum(1 for i in range(1, len(convictions))
                           if convictions[i] < convictions[i-1])

            if (decay_days >= THRESHOLDS["L1_to_L2"]["decay_days"] or
                recent_conviction < THRESHOLDS["L1_to_L2"]["max_conviction"]):

                new_tier = "L2"
                reason = (f"Demoted L1→L2: conviction={recent_conviction:.3f}, "
                         f"decay_days={decay_days}")
                with self.db._get_conn() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO factor_tier (factor_id, tier, reason, demoted_at, last_evaluated_at) VALUES (?, ?, ?, ?, ?)",
                        (factor["id"], new_tier, reason, now, now),
                    )
                    conn.commit()
                result["demoted_l1_to_l2"].append(factor["name"])
                self._stats["demoted"] += 1

        # 检查 L2 因子 → L3
        l2_factors = self.get_factors_by_tier("L2")
        for factor in l2_factors:
            # 检查跨池 Sharpe 是否已降至 0.3 以下
            mean_sharpe = factor.get("cross_pool_sharpe_mean", 0) or 0
            avg_to = factor.get("avg_turnover", 1) or 1

            if mean_sharpe < THRESHOLDS["L2_to_L3"]["min_sharpe"] or avg_to > THRESHOLDS["L2_to_L3"]["max_turnover"]:
                new_tier = "L3"
                reason = f"Demoted L2→L3: sharpe={mean_sharpe:.3f}, TO={avg_to:.3f}"
                with self.db._get_conn() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO factor_tier (factor_id, tier, reason, demoted_at, last_evaluated_at) VALUES (?, ?, ?, ?, ?)",
                        (factor["id"], new_tier, reason, now, now),
                    )
                    conn.commit()
                result["demoted_l2_to_l3"].append(factor["name"])
                self._stats["demoted"] += 1

        # 检查有害因子 → DEPRECATED
        for tier in ["L3", "L4"]:
            factors = self.get_factors_by_tier(tier)
            for factor in factors:
                sharpe = factor.get("best_sharpe", 0) or 0
                if sharpe < THRESHOLDS["to_deprecated"]["min_sharpe"]:
                    new_tier = "DEPRECATED"
                    reason = f"Deprecated: sharpe={sharpe:.3f} < -0.3"
                    with self.db._get_conn() as conn:
                        conn.execute(
                            "INSERT OR REPLACE INTO factor_tier (factor_id, tier, reason, demoted_at, last_evaluated_at) VALUES (?, ?, ?, ?, ?)",
                            (factor["id"], new_tier, reason, now, now),
                        )
                        conn.commit()
                    result["demoted_to_deprecated"].append(factor["name"])
                    self._stats["deprecated"] += 1

        return result

    # ── 报告 ──

    def report(self) -> dict[str, Any]:
        """打印分层报告。"""
        summary = self.get_tier_summary()
        total = sum(summary.values())

        sep = "=" * 70
        print()
        print(sep)
        print("  TierPipeline — 因子分层报告")
        print(f"  {datetime.now().isoformat()}")
        print(sep)

        tier_labels = {"L1": "生产", "L2": "候选", "L3": "观察", "L4": "库存", "DEPRECATED": "失效"}
        tier_order = ["L1", "L2", "L3", "L4", "DEPRECATED"]

        for tier in tier_order:
            cnt = summary.get(tier, 0)
            pct = cnt / max(total, 1) * 100
            bar = "█" * max(1, cnt // 10) if cnt > 0 else "-"
            print(f"  {tier} {tier_labels.get(tier, ''):<8s}: {cnt:>5} ({pct:5.1f}%) {bar}")

        print()
        print("  本轮操作:")
        print(f"    评估: {self._stats['evaluated']}")
        print(f"    晋升: {self._stats['promoted']}")
        print(f"    降级: {self._stats['demoted']}")
        print(f"    废弃: {self._stats['deprecated']}")

        # 显示 L1 因子
        l1 = self.get_factors_by_tier("L1")
        if l1:
            print(f"  ▸ L1 生产因子 ({len(l1)}):")
            for f in l1[:20]:
                sharpe = f.get("best_sharpe", 0) or 0
                print(f"    {f['name']:<30s} sharpe={sharpe:+.3f}")

        print(sep)

        return {"summary": summary, "stats": self._stats}

    def close(self):
        self.db.close()
