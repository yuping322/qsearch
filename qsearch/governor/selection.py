"""selection.py — 综合因子打分排序模块（原 qsearch.online.factor_selection）

根据 α (收益) / β (稳定性) / γ (分散度) / δ (市场动态) 五个维度
对 active_factors 进行加权打分，输出排序后的推荐列表。

配置:
  SelectionConfig 可配置各维度权重和阈值。
  权重通过 normalize 保证总和为 1.0。

用法:
  selector = FactorSelector(manager, config)
  ranked = selector.score_and_rank(pool="hs300")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SelectionConfig:
    """因子选择配置。

    Attributes:
        alpha_weight: 收益权重 (IC / RankIC)
        beta_weight: 稳定性权重 (IC_IR, Sharpe, IC 半衰期)
        gamma_weight: 分散度权重 (家族多样性, 相关性惩罚)
        delta_weight: 市场动态权重 (当前 regime 下因子表现)
        ic_half_life_days: IC 半衰期计算窗口 (天)
        tier_weight: 层级权重 (L1/L3/L4/DEPRECATED 优先级)
        min_ic: 最低 IC 阈值
        min_ic_ir: 最低 IC_IR 阈值
        diversity_penalty: 同家族因子相关性惩罚系数
        top_k: 最终保留的因子数量
        regime_lookback_days: 市场 regime 匹配回溯天数
    """
    alpha_weight: float = 0.35
    beta_weight: float = 0.30
    gamma_weight: float = 0.20
    delta_weight: float = 0.15

    tier_weight: float = 0.10
    min_ic: float = 0.0
    min_ic_ir: float = 0.0
    ic_half_life_days: int = 60
    diversity_penalty: float = 0.15
    top_k: int = 50
    regime_lookback_days: int = 60
    tier_boost: dict[str, float] = field(default_factory=lambda: {
        "L1": 1.5,
        "L2": 1.2,
        "L3": 1.0,
        "L4": 0.5,
        "DEPRECATED": 0.0,
    })

    def __post_init__(self):
        # Normalize α/β/γ/δ weights to sum to (1 - tier_weight)
        main_total = self.alpha_weight + self.beta_weight + self.gamma_weight + self.delta_weight
        if main_total > 0:
            scale = (1.0 - self.tier_weight) / main_total
            self.alpha_weight *= scale
            self.beta_weight *= scale
            self.gamma_weight *= scale
            self.delta_weight *= scale
        # Also verify total is ~1.0
        total = self.alpha_weight + self.beta_weight + self.gamma_weight + self.delta_weight + self.tier_weight
        if abs(total - 1.0) > 0.01:
            # Normalize to sum 1.0
            inv = 1.0 / total
            self.alpha_weight *= inv
            self.beta_weight *= inv
            self.gamma_weight *= inv
            self.delta_weight *= inv
            self.tier_weight *= inv


class FactorSelector:
    """综合因子打分排序器。

    使用 α/β/γ/δ 四维加权对 active_factors 打分，
    输出排序后的推荐列表，附带每项得分明细。
    """

    def __init__(
        self,
        manager,  # ActiveFactorsManager
        config: SelectionConfig | None = None,
    ):
        self.manager = manager
        self.config = config or SelectionConfig()
        # Track which factor IDs we have scored this session to avoid redundant writes
        self._scored_this_session: set[int] = set()

    def score_and_rank(
        self,
        pool: str | None = None,
        regime_data: dict | None = None,
        momentum_data: list[dict] | None = None,
        top_k: int | None = None,
        source_theme: str | None = None,
    ) -> list[dict]:
        """对 active 因子进行综合打分排序。

        Args:
            pool: 股票池过滤 (None = 全部)
            regime_data: 当前市场 regime 数据 (来自 governor.db regime_entries)
            momentum_data: 因子动量数据 (来自 governor.db momentum_entries)
            top_k: 返回数量，覆盖 config.top_k
            source_theme: 按 source_theme 过滤 (如 'FACTOR_INVENTORY_L1')

        Returns:
            按综合得分降序排列的因子列表，每项包含:
              - id, expression, family, pool
              - alpha_score, beta_score, gamma_score, delta_score
              - composite_score
              - reason: 简短说明
        """
        factors = self.manager.list_factors(status="active", pool=pool, source_theme=source_theme, limit=5000)
        if not factors:
            logger.info("No active factors to score")
            return []

        top_k = top_k or self.config.top_k

        # 预加载动量数据
        momentum_map = self._build_momentum_map(momentum_data)

        # 预加载暴露数据用于相关性计算
        exposure_map = self._load_exposure_map(factors)

        # 计算过滤后的家族计数（从已加载的 factors 列表，而非全量 DB）
        fam_counts: dict[str, int] = {}
        for f in factors:
            fam_counts[f.get("family", "unknown")] = fam_counts.get(f.get("family", "unknown"), 0) + 1

        scored: list[dict] = []
        for factor in factors:
            try:
                result = self._score_single(factor, momentum_map, exposure_map, regime_data, fam_counts)
                scored.append(result)
            except Exception as e:
                logger.debug("Score skip factor %d: %s", factor.get("id"), e)
                continue

        # 排序
        scored.sort(key=lambda x: x["composite_score"], reverse=True)

        # 去重：同家族保留最高分
        deduped = self._dedup_by_family(scored)

        # 截断
        final = deduped[:top_k]

        # 持久化评分到 DB
        if final:
            self._persist_scores(final)

        logger.info(
            "FactorSelection: %d scored -> %d after dedup -> %d final (pool=%s, top_k=%d)",
            len(scored), len(deduped), len(final), pool or "all", top_k,
        )
        return final

    def _score_single(
        self,
        factor: dict,
        momentum_map: dict[int, dict],
        exposure_map: dict[int, np.ndarray],
        regime_data: dict | None,
        family_counts: dict[str, int] | None = None,
    ) -> dict:
        """对单个因子计算五维得分（α/β/γ/δ + tier）。"""
        fid = factor["id"]
        mom = momentum_map.get(fid, {})

        # α: 收益维度
        alpha_score = self._score_alpha(factor, mom)

        # β: 稳定性维度
        beta_score = self._score_beta(factor, mom)

        # γ: 分散度维度
        gamma_score = self._score_gamma(factor, exposure_map, family_counts)

        # ε: 层级维度 (tier boost)
        tier_score = self._score_tier(factor)

        # δ: 市场动态维度
        delta_score = self._score_delta(factor, mom, regime_data)

        # 综合得分
        cfg = self.config
        composite = (
            cfg.alpha_weight * alpha_score
            + cfg.beta_weight * beta_score
            + cfg.tier_weight * tier_score
            + cfg.gamma_weight * gamma_score
            + cfg.delta_weight * delta_score
        )

        # 构建 reason
        parts = []
        if alpha_score > 0.7:
            parts.append("strong_ic")
        elif alpha_score < 0.3:
            parts.append("weak_ic")
        tier = factor.get("tier", "L3")
        if tier == "L1":
            parts.append("production")
        elif tier == "L3":
            parts.append("observation")
        parts.append(f"tier_{tier}")
        if beta_score > 0.7:
            parts.append("stable")
        elif beta_score < 0.3:
            parts.append("unstable")
        if gamma_score > 0.7:
            parts.append("diverse")
        if delta_score > 0.7:
            parts.append("regime_fit")
        elif delta_score < 0.3:
            parts.append("regime_mismatch")
        reason = ", ".join(parts) if parts else "neutral"

        return {
            "id": fid,
            "expression": factor.get("expression", "")[:80],
            "family": factor.get("family", "unknown"),
            "pool": factor.get("pool", "unknown"),
            "alpha_score": round(alpha_score, 4),
            "beta_score": round(beta_score, 4),
            "tier_score": round(tier_score, 4),
            "gamma_score": round(gamma_score, 4),
            "delta_score": round(delta_score, 4),
            "composite_score": round(composite, 4),
            "reason": reason,
            "offline_rank_ic": factor.get("offline_rank_ic", 0),
            "offline_ic_ir": factor.get("offline_ic_ir", 0),
            "tier": factor.get("tier", "L3"),
        }

    def _score_alpha(self, factor: dict, momentum: dict) -> float:
        """α 收益维度得分。

        使用:
          - offline_rank_ic (离线挖掘的 IC)
          - ic_20d (近期 IC)
          - conviction_score (动量置信度)
        """
        scores = []

        # 离线 IC
        offline_ic = abs(factor.get("offline_rank_ic", 0) or 0)
        scores.append(self._sigmoid(offline_ic * 40 - 0.5))  # 0.025 -> ~0.5

        # 近期 IC
        ic_20d = abs(momentum.get("ic_20d", 0) or 0)
        scores.append(self._sigmoid(ic_20d * 40 - 0.5))

        # 置信度
        conviction = momentum.get("conviction_score", 0) or 0
        scores.append(max(0.0, min(1.0, conviction)))

        return float(np.mean(scores)) if scores else 0.5

    def _score_tier(self, factor: dict) -> float:
        """ε 层级维度得分。

        根据因子 tier 层级应用 boost 系数：
          L1 → 1.5 (生产级，最高优先级)
          L3 → 1.0 (观察级，基准)
          L4 → 0.5 (库存，低优先级)
          DEPRECATED → 0.0 (已废弃)
        """
        tier = factor.get("tier", "L3")
        return float(self.config.tier_boost.get(tier, 1.0))

    def _score_beta(self, factor: dict, momentum: dict) -> float:
        """β 稳定性维度得分。

        使用:
          - offline_ic_ir (IC_IR)
          - ic_velocity (动量变化率, 负值表示衰减)
          - ic_sharpe_60d (60 天 IC Sharpe)
        """
        scores = []

        # IC_IR
        ic_ir = abs(factor.get("offline_ic_ir", 0) or 0)
        scores.append(self._sigmoid(ic_ir * 5 - 0.5))  # 0.3 -> ~0.5

        # IC velocity (负值表示衰减)
        velocity = momentum.get("ic_velocity", 0) or 0
        # velocity 通常在 [-0.1, 0.1] 范围
        vel_score = self._sigmoid(velocity * 30)
        scores.append(vel_score)

        # IC Sharpe 60d (clamped to [-100, 100] to prevent extreme values)
        ic_sharpe = momentum.get("ic_sharpe_60d", 0) or 0
        ic_sharpe_clamped = max(-100.0, min(100.0, ic_sharpe))
        scores.append(self._sigmoid(ic_sharpe_clamped * 5 - 0.5))

        return float(np.mean(scores)) if scores else 0.5

    def _score_gamma(
        self,
        factor: dict,
        exposure_map: dict[int, np.ndarray],
        family_counts: dict[str, int] | None = None,
    ) -> float:
        """γ 分散度维度得分。

        同家族因子越多，得分越低（鼓励分散）。
        与现有因子相关性越高，得分越低。

        family_counts: 当前评分范围内的家族计数（如仅 inventory 因子）。
                       为 None 时回退到全量 DB 查询。
        """
        fid = factor["id"]
        family = factor.get("family", "unknown")

        # 家族规模惩罚 — 使用相对比例而非绝对上限
        # 计算当前评分范围内该家族占比，占比越高得分越低
        if family_counts is not None:
            total_in_scope = sum(family_counts.values())
            family_count = family_counts.get(family, 0)
        else:
            total_in_scope = self.manager._count_active_by_family(family)  # fallback, inaccurate
            family_count = self.manager._count_active_by_family(family)

        if total_in_scope > 0:
            ratio = family_count / total_in_scope
            # 当占比超过 20% 时开始线性惩罚，占比 100% 时得分为 0
            if ratio <= 0.20:
                family_score = 1.0
            else:
                family_score = 1.0 - (ratio - 0.20) / 0.80
        else:
            family_score = 1.0

        # 相关性惩罚
        corr_penalty = 0.0
        my_exposure = exposure_map.get(fid)
        if my_exposure is not None and len(exposure_map) > 1:
            n_high_corr = 0
            n_total = 0
            for other_id, other_exposure in exposure_map.items():
                if other_id == fid:
                    continue
                if len(other_exposure) != len(my_exposure):
                    continue
                try:
                    corr = float(np.corrcoef(my_exposure, other_exposure)[0, 1])
                    if abs(corr) > self.manager.correlation_threshold:
                        n_high_corr += 1
                    n_total += 1
                except Exception:
                    continue
            if n_total > 0:
                corr_penalty = n_high_corr / n_total

        gamma = family_score * (1.0 - corr_penalty * self.config.diversity_penalty)
        return float(max(0.0, min(1.0, gamma)))

    def _persist_scores(self, scored: list[dict]) -> None:
        """将评分结果写回 active_factors.last_score。

        使用批量 UPDATE 减少 DB 交互次数。每个 factor_id 每 session 只写一次。
        """
        today = date.today().isoformat()
        updates = []
        for item in scored:
            fid = item.get("id")
            if fid is None or fid in self._scored_this_session:
                continue
            updates.append((item["composite_score"], today, fid))
            self._scored_this_session.add(fid)

        if not updates:
            return

        try:
            with self.manager.db._get_conn() as conn:
                conn.executemany(
                    "UPDATE active_factors SET last_score = ?, last_scored_at = ? WHERE id = ?",
                    updates,
                )
                conn.commit()
            logger.debug("Persisted %d scores to active_factors", len(updates))
        except Exception as e:
            logger.warning("Failed to persist scores: %s", e)

    def _score_delta(
        self,
        factor: dict,
        momentum: dict,
        regime_data: dict | None,
    ) -> float:
        """δ 市场动态维度得分。

        如果提供了 regime_data，检查因子在当前 regime 下的历史表现。
        否则使用 regime_alignment 作为代理。
        """
        if regime_data:
            # 检查因子在当前 regime 下的 atlas 表现
            regime_alignment = regime_data.get("regime_alignment", 0) or 0
            return float(self._sigmoid(regime_alignment * 5 - 0.5))

        # 使用 momentum 中的 regime_alignment
        alignment = momentum.get("regime_alignment", 0) or 0
        return float(self._sigmoid(alignment * 5 - 0.5))

    def _dedup_by_family(self, scored: list[dict]) -> list[dict]:
        """同家族去重：每个家族最多保留 config.top_k // 10 个最高分因子。"""
        max_per_family = max(1, self.config.top_k // 10)
        family_counts: dict[str, int] = {}
        result: list[dict] = []
        for item in scored:
            fam = item.get("family", "unknown")
            if family_counts.get(fam, 0) >= max_per_family:
                continue
            family_counts[fam] = family_counts.get(fam, 0) + 1
            result.append(item)
        return result

    # ── 辅助方法 ──

    @staticmethod
    def _sigmoid(x: float) -> float:
        """Sigmoid 函数，将任意实数映射到 (0, 1)。"""
        return 1.0 / (1.0 + np.exp(-x))

    def _build_momentum_map(self, momentum_data: list[dict] | None) -> dict[int, dict]:
        """将动量数据按 factor_id 索引。
        
        优先使用传入的 momentum_data，否则从 governor.db 加载。
        """
        if momentum_data is not None:
            return {r["factor_id"]: dict(r) for r in momentum_data}
        # 从 governor.db momentum_entries 加载
        try:
            from qsearch.governor.governor_db import GovernorDB
            db = self.manager.db
            if hasattr(db, '_get_conn'):
                with db._get_conn() as conn:
                    rows = conn.execute(
                        """SELECT m.*, af.id as factor_id
                           FROM momentum_entries m
                           JOIN active_factors af ON af.expression = m.factor_expression
                           WHERE m.trade_date = (
                               SELECT MAX(trade_date) FROM momentum_entries
                               WHERE factor_expression = m.factor_expression
                           )"""
                    ).fetchall()
                return {r["factor_id"]: dict(r) for r in rows}
        except Exception as e:
            logger.debug("Momentum map build failed: %s", e)
        return {}

    def _load_exposure_map(self, factors: list[dict]) -> dict[int, np.ndarray]:
        """加载所有因子的最新暴露数据。"""
        exposure_map: dict[int, np.ndarray] = {}
        for factor in factors:
            fid = factor["id"]
            try:
                exp = self.manager.get_exposure(fid)
                if exp is not None:
                    exposure_map[fid] = exp
            except Exception:
                continue
        return exposure_map
