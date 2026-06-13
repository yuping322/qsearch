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
    "L2_to_L1": {"min_ic_half_life": 20, "min_conviction": 0.2, "min_regimes": 3},
    "L1_to_L2": {"decay_days": 20, "max_conviction": 0.3},
    "L2_to_L3": {"min_sharpe": 0.3, "max_turnover": 0.7},
    "L3_to_L4": {"silent_days": 60},
    "to_deprecated": {"min_sharpe": -0.3},
}

# ── Pool sizes for IC threshold adjustment ──
POOL_SIZES = {"csi1000": 1000, "csi500": 500, "csi2000": 2000, "hs300": 300, "sz50": 50}
REF_POOL = "csi500"
REF_SIZE = POOL_SIZES[REF_POOL]


def adjusted_ir_threshold(pool: str, base_threshold: float = 0.02) -> float:
    """Pool-size-adjusted IC threshold.
    
    Smaller pools have higher IC variance due to fewer stocks,
    so their IC threshold should be higher.
    Uses sqrt(N) scaling based on CLT for Spearman correlation SE.
    
    Reference: csi500 (500 stocks) -> base_threshold=0.02
    For csi2000 (2000 stocks): 0.02 * sqrt(500/2000) ≈ 0.01
    For sz50   (50 stocks):   0.02 * sqrt(500/50)   ≈ 0.063
    """
    n = POOL_SIZES.get(pool, REF_SIZE)
    return base_threshold * (REF_SIZE / n) ** 0.5


class TierPipeline:
    """四层因子分层评估管线。

    依赖 governor.db 的 factor_definitions + factor_tier 表。
    """

    DEFAULT_POOLS = ["csi500", "hs300", "csi1000", "csi2000", "sz50"]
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
        specs = [FactorSpec(name=f["name"], expr=f["expression"])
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
        # Build name→id map from batch factors
        name_to_id = {f["name"]: f["id"] for f in batch}
        for r in results:
            if r.error:
                continue
            sharpe = r.sharpe
            abs_ic = abs(r.rank_ic)
            tier_reason = f"L4→L3: sharpe={sharpe:.3f}, ic={r.rank_ic:.5f}"
            factor_id = name_to_id.get(r.name)

            if sharpe >= THRESHOLDS["L4_to_L3"]["min_sharpe"] or abs_ic >= THRESHOLDS["L4_to_L3"]["min_abs_ic"]:
                new_tier = "L3"
                reason = f"Promoted: {tier_reason}"
                self._stats["promoted"] += 1
                promoted.append(r.name)
            else:
                new_tier = "L4"
                reason = f"Not meeting L4→L3 threshold: {tier_reason}"

            if factor_id is not None:
                with self.db._get_conn() as conn:
                    conn.execute(
                        "DELETE FROM factor_tier WHERE factor_id = ?",
                        (factor_id,),
                    )
                    conn.execute(
                        """INSERT INTO factor_tier
                           (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                            best_sharpe, best_ic, avg_turnover, last_evaluated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (factor_id, new_tier, reason,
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
                      fast_mode: bool = True,
                      factor_ids: list[int] | None = None) -> list[dict]:
        """对 L3 观察因子做跨池验证，满足条件者晋升 L2。
        
        factor_ids: 如果提供，只验证这些 ID 的 L3 因子（用于分批处理）。
        """
        pools = pools or self.DEFAULT_POOLS
        horizons = horizons or self.DEFAULT_HORIZONS
        l3_factors = self.get_factors_by_tier("L3")
        if not l3_factors:
            logger.info("  [TierPipeline] No L3 factors to promote")
            return []

        # 如果提供了 factor_ids，过滤到只包含这些因子
        if factor_ids is not None:
            id_set = set(factor_ids)
            l3_factors = [f for f in l3_factors if f["id"] in id_set]


        logger.info(
            f"  [TierPipeline] Cross-pool validating {len(l3_factors)} L3 factors "
            f"across {len(pools)} pools x {len(horizons)} horizons"
        )

        from qsearch.strategy._config import FactorSpec, MiningConfig
        from qsearch.strategy._runner import run_mining

        # Phase 1: batch evaluate all factors per (pool, horizon)
        specs = [FactorSpec(name=f["name"], expr=f["expression"]) for f in l3_factors]
        name_to_id = {f["name"]: f["id"] for f in l3_factors}
        all_results: dict[str, dict[str, list]] = {f["name"]: {} for f in l3_factors}

        for pool in pools:
            for horizon in horizons:
                logger.info(
                    f"  [TierPipeline] Batch eval {pool}h{horizon} ({len(specs)} factors)"
                )
                config = MiningConfig(
                    name=f"tier_cross_{pool}h{horizon}",
                    pool=pool, horizon=horizon,
                    fast_mode=fast_mode, force_oos=True,
                    write_to_zoo=False, verbose=False,
                    checkpoint=False,
                    output_dir=None,
                )
                batch_results = run_mining(specs, config=config)
                for r in batch_results:
                    if not r.error and r.name in all_results:
                        all_results[r.name].setdefault(pool, []).append(r)

        # Phase 2: aggregate cross-pool metrics, apply promotion rules
        promoted = []
        now = datetime.now().isoformat()

        for factor in l3_factors:
            sharpes = []
            turnovers = []
            n_pools_with_data = 0
            pool_results = all_results.get(factor["name"], {})

            for pool, res_list in pool_results.items():
                if res_list:
                    n_pools_with_data += 1
                    for r in res_list:
                        sharpes.append(r.sharpe)
                        turnovers.append(r.turnover)

            if n_pools_with_data < THRESHOLDS["L3_to_L2"]["min_pools"]:
                self._update_tier_row(
                    factor["id"], "L3",
                    f"Insufficient pools: {n_pools_with_data}/3",
                    now,
                )
                continue

            mean_sharpe = statistics.mean(sharpes) if sharpes else 0.0
            std_sharpe = statistics.stdev(sharpes) if len(sharpes) >= 2 else 1.0
            mean_to = statistics.mean(turnovers) if turnovers else 1.0
            best_ic = max(
                (r.rank_ic for res_list in pool_results.values() for r in res_list),
                default=0.0,
            )

            # 如果所有 turnover 都是 0（fast_mode mock 数据），跳过换手率过滤
            has_real_turnover = any(t > 0 for t in turnovers)
            meets_turnover = True
            if has_real_turnover:
                meets_turnover = mean_to < THRESHOLDS["L3_to_L2"]["max_turnover"]

            if (mean_sharpe >= THRESHOLDS["L3_to_L2"]["min_sharpe"] and
                    std_sharpe < THRESHOLDS["L3_to_L2"]["max_sharpe_std"] and
                    meets_turnover):
                reason = (f"Promoted L3->L2: shp={mean_sharpe:.3f}+-{std_sharpe:.3f}, "
                          f"pools={n_pools_with_data}, TO={mean_to:.3f}")
                self._update_tier_row(
                    factor["id"], "L2", reason, now,
                    n_pools=n_pools_with_data, sharpe=mean_sharpe, ic=best_ic,
                    sharpe_mean=mean_sharpe, sharpe_std=std_sharpe, to=mean_to,
                )
                self._stats["promoted"] += 1
                promoted.append(factor["name"])
            else:
                reason = (f"Not L3->L2: shp={mean_sharpe:.3f}+-{std_sharpe:.3f}, "
                          f"TO={mean_to:.3f}")
                self._update_tier_row(
                    factor["id"], "L3", reason, now,
                    n_pools=n_pools_with_data, sharpe=mean_sharpe, ic=best_ic,
                    sharpe_mean=mean_sharpe, sharpe_std=std_sharpe, to=mean_to,
                )

        logger.info(
            f"  [TierPipeline] Cross-pool validated {len(l3_factors)} L3 factors, "
            f"{len(promoted)} promoted to L2"
        )
        return promoted

    def _update_tier_row(self, factor_id: int, tier: str, reason: str,
                          now: str, n_pools: int = 0, sharpe: float = 0.0,
                          ic: float = 0.0, sharpe_mean: float = 0.0,
                          sharpe_std: float = 0.0, to: float = 0.0):
        """Upsert a factor_tier row."""
        with self.db._get_conn() as conn:
            conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (factor_id,))
            conn.execute(
                """INSERT INTO factor_tier
                   (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                    best_sharpe, best_ic, cross_pool_sharpe_mean,
                    cross_pool_sharpe_std, avg_turnover, last_evaluated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (factor_id, tier, reason,
                 now if tier in ("L1", "L2") else None,
                 n_pools, sharpe, ic,
                 sharpe_mean, sharpe_std, to, now),
            )
            conn.commit()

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
            # Fallback: if not set in factor_tier, try momentum_entries
            if half_life <= 0:
                with self.db._get_conn() as conn:
                    hl_row = conn.execute(
                        """SELECT MAX(half_life_recent) as max_hl
                           FROM momentum_entries
                           WHERE factor_expression = ? AND half_life_recent IS NOT NULL
                           AND half_life_recent > 0""",
                        (expr,),
                    ).fetchone()
                    if hl_row and hl_row["max_hl"]:
                        half_life = hl_row["max_hl"]

            # 从 momentum_entries 获取 conviction
            conviction = 0.0
            with self.db._get_conn() as conn:
                row = conn.execute(
                    """SELECT MAX(conviction_score) as max_conv
                       FROM momentum_entries
                       WHERE factor_expression = ? AND conviction_score IS NOT NULL""",
                    (expr,),
                ).fetchone()
                if row:
                    conviction = row["max_conv"] or 0.0

            # 从 atlas_entries 获取 regime 覆盖数（仅实测数据，不回退）
            with self.db._get_conn() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT regime_cluster FROM atlas_entries WHERE factor_expression = ?",
                    (expr,),
                ).fetchall()
            n_regimes = len(rows) if rows else 0
            # 严格要求：只认 atlas_entries 实测数据，不做 regime_entries 回退。
            # 历史教训：回退机制曾让"空壳"因子跳过验证被错误晋升 L1。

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
                    "DELETE FROM factor_tier WHERE factor_id = ?",
                    (factor["id"],),
                )
                conn.execute(
                    """INSERT INTO factor_tier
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
                self._update_tier_row(
                    factor["id"], new_tier, reason, now,
                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                    sharpe=factor.get("best_sharpe", 0) or 0,
                    ic=factor.get("best_ic", 0) or 0,
                    sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                    sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                    to=factor.get("avg_turnover", 0) or 0,
                )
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
                to_str = f"{avg_to:.3f}" if avg_to not in (0.0, 1.0) else "N/A"
                reason = f"Demoted L2→L3: sharpe={mean_sharpe:.3f}, TO={to_str}"
                self._update_tier_row(
                    factor["id"], new_tier, reason, now,
                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                    sharpe=factor.get("best_sharpe", 0) or 0,
                    ic=factor.get("best_ic", 0) or 0,
                    sharpe_mean=mean_sharpe,
                    sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                    to=avg_to,
                )
                result["demoted_l2_to_l3"].append(factor["name"])
                self._stats["demoted"] += 1

        # 检查 L3→L4：沉默 60 天无 positive 信号
        l3_factors = self.get_factors_by_tier("L3")
        for factor in l3_factors:
            has_positive_signal = False
            with self.db._get_conn() as conn:
                row = conn.execute(
                    """SELECT conviction_score, ic_20d, trade_date FROM momentum_entries
                       WHERE factor_expression = ? AND pool = ?
                       ORDER BY trade_date DESC LIMIT 1""",
                    (factor["expression"], pool),
                ).fetchone()
                if row:
                    has_positive_signal = (row["conviction_score"] or 0) > 0.3 or (row["ic_20d"] or 0) > 0
            if not has_positive_signal:
                # 检查最后一次 momentum 距今是否超过 60 天
                with self.db._get_conn() as conn:
                    last_row = conn.execute(
                        """SELECT MAX(trade_date) as last_date FROM momentum_entries
                           WHERE factor_expression = ?""",
                        (factor["expression"],),
                    ).fetchone()
                    if last_row and last_row["last_date"]:
                        from datetime import datetime, timedelta
                        try:
                            last_dt = datetime.strptime(last_row["last_date"], "%Y-%m-%d")
                            if (datetime.now() - last_dt).days >= THRESHOLDS["L3_to_L4"]["silent_days"]:
                                new_tier = "L4"
                                reason = f"Demoted L3→L4: no positive signal for {(datetime.now() - last_dt).days} days"
                                self._update_tier_row(
                                    factor["id"], new_tier, reason, now,
                                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                                    sharpe=factor.get("best_sharpe", 0) or 0,
                                    ic=factor.get("best_ic", 0) or 0,
                                    sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                                    sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                                    to=factor.get("avg_turnover", 0) or 0,
                                )
                                result.setdefault("demoted_l3_to_l4", []).append(factor["name"])
                                self._stats["demoted"] += 1
                        except ValueError:
                            pass

        # 检查有害因子 → DEPRECATED
        for tier in ["L3", "L4"]:
            factors = self.get_factors_by_tier(tier)
            for factor in factors:
                sharpe = factor.get("best_sharpe", 0) or 0
                if sharpe < THRESHOLDS["to_deprecated"]["min_sharpe"]:
                    new_tier = "DEPRECATED"
                    reason = f"Deprecated: sharpe={sharpe:.3f} < -0.3"
                    self._update_tier_row(
                        factor["id"], new_tier, reason, now,
                        n_pools=factor.get("n_pools_evaluated", 0) or 0,
                        sharpe=sharpe,
                        ic=factor.get("best_ic", 0) or 0,
                        sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                        sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                        to=factor.get("avg_turnover", 0) or 0,
                    )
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

    def get_non_degenerate_factors(self, min_days: int = 30) -> list[dict]:
        """查询有足够 IC 数据的非退化因子。"""
        with self.db._get_conn() as conn:
            rows = conn.execute("""
                SELECT fd.*, COUNT(me.id) as ic_days,
                       ROUND(AVG(me.ic_20d), 6) as avg_ic,
                       ROUND(AVG(me.ic_sharpe_60d), 4) as avg_ic_ir
                FROM factor_definitions fd
                JOIN momentum_entries me ON me.factor_expression = fd.expression
                GROUP BY fd.id
                HAVING ic_days >= ?
                ORDER BY ic_days DESC
            """, (min_days,)).fetchall()
        return [dict(r) for r in rows]

    def clean_degenerate_factors(self, min_ic_days: int = 30) -> int:
        """清理退化因子（没有有效 IC 数据的因子）。
        
        将退化因子标记为 DEPRECATED，并从 tier 表中清理。
        Returns: 清理的因子数量
        """
        removed = 0
        with self.db._get_conn() as conn:
            bad = conn.execute("""
                SELECT fd.id, fd.name, fd.expression
                FROM factor_definitions fd
                WHERE NOT EXISTS (
                    SELECT 1 FROM momentum_entries me
                    WHERE me.factor_expression = fd.expression
                    GROUP BY me.factor_expression
                    HAVING COUNT(*) >= ?
                )
            """, (min_ic_days,)).fetchall()
            
            for row in bad:
                fid = row["id"]
                conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
                conn.execute(
                    "INSERT OR REPLACE INTO factor_tier (factor_id, tier, reason) VALUES (?, 'DEPRECATED', 'Degenerate: no valid IC data')",
                    (fid,),
                )
                removed += 1
            conn.commit()
        
        logger.info(f"  [TierPipeline] Cleaned {removed} degenerate factors")
        return removed

    def evaluate_pending_with_adjusted_threshold(self, pool: str = "csi500", horizon: int = 5,
                                                  batch_size: int = 50, fast_mode: bool = True) -> list[dict]:
        """使用池子自适应阈值的 L4->L3 评估。"""
        ic_threshold = adjusted_ir_threshold(pool)
        logger.info(f"  [TierPipeline] Using adjusted IC threshold: {ic_threshold:.4f} for pool={pool}")
        orig = THRESHOLDS["L4_to_L3"]["min_abs_ic"]
        THRESHOLDS["L4_to_L3"]["min_abs_ic"] = ic_threshold
        try:
            return self.evaluate_pending(pool, horizon, batch_size, fast_mode)
        finally:
            THRESHOLDS["L4_to_L3"]["min_abs_ic"] = orig

    def get_tier_summary_with_stats(self) -> dict:
        """分层摘要，含 IC 统计。"""
        summary = self.get_tier_summary()
        with self.db._get_conn() as conn:
            for tier in ['L1', 'L2', 'L3', 'L4', 'DEPRECATED']:
                cnt = summary.get(tier, 0)
                row = conn.execute("""
                    SELECT COUNT(me.id) as ic_entries, 
                           ROUND(AVG(me.ic_20d), 6) as mean_ic,
                           ROUND(AVG(ABS(me.ic_20d)), 6) as mean_abs_ic
                    FROM factor_tier ft
                    JOIN factor_definitions fd ON fd.id = ft.factor_id
                    JOIN momentum_entries me ON me.factor_expression = fd.expression
                    WHERE ft.tier = ?
                """, (tier,)).fetchone()
                if row:
                    summary[f"{tier}_ic_entries"] = row["ic_entries"] or 0
                    summary[f"{tier}_mean_ic"] = row["mean_ic"] or 0.0
                    summary[f"{tier}_mean_abs_ic"] = row["mean_abs_ic"] or 0.0
        return summary

    def save_report(self, path: str) -> None:
        """Save tier pipeline report to JSON file."""
        report = self.report()
        with open(path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("Tier report saved to %s", path)

    def close(self):
        self.db.close()
