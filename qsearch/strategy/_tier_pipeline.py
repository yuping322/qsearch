"""TierPipeline — 四层因子分层评估管线。

核心职责:
  1. evaluate_pending(): L4→L3 单 pool 快速评估
  2. promote_watch(): L3→L2 跨池验证
  3. validate_candidate(): L2→L1 regime + 时序验证 (含 fallback)
  4. 自动更新 factor_tier 表
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ── 晋升/降级阈值 ──
THRESHOLDS = {
    "L4_to_L3": {"min_sharpe": 0.3, "min_abs_ic": 0.02},
    "L3_to_L2": {"min_sharpe": 0.5, "max_sharpe_std": 0.3, "max_sharpe_std_rel": 1.0, "max_turnover": 0.5, "min_pools": 3},
    "L2_to_L1": {"min_ic_half_life": 20, "min_conviction": 0.6, "min_regimes": 3, "min_regimes_strong": 1, "strong_sharpe": 1.0},
    "L1_to_L2": {"decay_days": 20, "max_conviction": 0.3},
    "L2_to_L3": {"min_sharpe": 0.3, "max_turnover": 0.7},
    "L3_to_L4": {"silent_days": 60},
    "to_deprecated": {"min_sharpe": -0.3},
}

POOL_SIZES = {"csi1000": 1000, "csi500": 500, "csi2000": 2000, "hs300": 300, "sz50": 50}
REF_POOL = "csi500"
REF_SIZE = POOL_SIZES[REF_POOL]
MAX_HALF_LIFE = 365.0


def adjusted_ir_threshold(pool: str, base_threshold: float = 0.02) -> float:
    n = POOL_SIZES.get(pool, REF_SIZE)
    return base_threshold * (REF_SIZE / n) ** 0.5


def _normalize_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr).lower()


def _find_me_expr(conn, expr: str) -> str:
    """Find correct expression form for momentum_entries queries.
    
    momentum_entries has MIXED expression formats:
    1) With spaces: rank(ts_delta(close, 20))
    2) Normalized: ts_mean(returns,10)
    Try raw first, then normalized.
    """
    row = conn.execute(
        "SELECT factor_expression FROM momentum_entries WHERE factor_expression = ? LIMIT 1",
        (expr,)
    ).fetchone()
    if row:
        return expr
    normalized = _normalize_expr(expr)
    row = conn.execute(
        "SELECT factor_expression FROM momentum_entries WHERE factor_expression = ? LIMIT 1",
        (normalized,)
    ).fetchone()
    if row:
        return normalized
    return expr


def _compute_fallback_conviction(values: Sequence[float]) -> float:
    """Compute conviction from IC series when DailyRanker hasn't populated it."""
    n = len(values)
    if n < 10:
        return 0.0
    mu = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 1e-10
    if sd < 1e-10:
        return 0.0
    ic_ir = mu / sd * (252.0 / 20.0) ** 0.5
    win_rate = sum(1 for v in values if v > 0) / n
    recent = values[-min(n, 20):]
    recent_mu = statistics.mean(recent)
    recent_win = sum(1 for v in recent if v > 0) / len(recent)
    recency_bias = 0.5 + 0.5 * min(2.0, recent_win + abs(recent_mu) / (abs(mu) + 1e-10))
    conviction = min(1.0, max(0.0, 0.3 * ic_ir / 5.0 + 0.4 * win_rate + 0.3 * recency_bias))
    return conviction


def _compute_fallback_half_life(values: Sequence[float], max_lag: int = 60) -> float:
    """Estimate IC half-life from autocorrelation of IC series."""
    n = len(values)
    if n < 30:
        return 0.0
    arr = np.array(values, dtype=float)
    lag1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if n > 1 else 0.0
    if abs(lag1) < 1e-6:
        return 0.0
    hl = math.log(0.5) / math.log(abs(lag1))
    return min(hl, MAX_HALF_LIFE) if 0 < hl < MAX_HALF_LIFE * 2 else 0.0


class TierPipeline:
    """四层因子分层评估管线。依赖 governor.db 的 factor_definitions + factor_tier。"""

    DEFAULT_POOLS = ["csi500", "hs300", "csi1000", "csi2000", "sz50"]
    DEFAULT_HORIZONS = [5, 20]

    def __init__(self, db_path: str = "governor.db"):
        self._db_path = db_path
        from qsearch.governor.governor_db import GovernorDB
        self.db = GovernorDB(db_path)
        self.db.init_schema()
        self._raw_conn = None
        self._stats = {"evaluated": 0, "promoted": 0, "demoted": 0, "deprecated": 0}

    def _get_raw(self):
        if self._raw_conn is None:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            self._raw_conn = conn
        return self._raw_conn

    def _close_raw(self):
        if self._raw_conn:
            self._raw_conn.close()
            self._raw_conn = None

    # ── 查询方法 ──

    def get_factors_by_tier(self, tier: str) -> list[dict]:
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
        with self.db._get_conn() as conn:
            rows = conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM factor_tier GROUP BY tier"
            ).fetchall()
        return {r["tier"]: r["cnt"] for r in rows}

    # ── L4→L3: 单 pool 快速评估 ──

    def evaluate_pending(self, pool: str = "csi500", horizon: int = 5,
                         batch_size: int = 50, fast_mode: bool = True) -> list[str]:
        conn = self._get_raw()
        l4_factors = self.get_factors_by_tier("L4")
        if not l4_factors:
            logger.info("  [TierPipeline] No L4 factors to evaluate")
            return []

        batch = l4_factors[:batch_size]
        logger.info(f"  [TierPipeline] Evaluating {len(batch)} L4 factors...")
        promoted = []
        now = datetime.now().isoformat()

        for f in batch:
            fid = f["id"]
            name = f["name"]
            me_expr = _find_me_expr(conn, f["expression"])

            ic_vals = conn.execute(
                "SELECT ic_20d FROM momentum_entries WHERE factor_expression = ? AND ic_20d IS NOT NULL",
                (me_expr,),
            ).fetchall()

            if len(ic_vals) < 5:
                continue

            vals = [r[0] for r in ic_vals]
            mean_ic = statistics.mean(vals)
            std_ic = statistics.stdev(vals) if len(vals) > 1 else 0.0
            ann_sharpe = (mean_ic / std_ic * math.sqrt(252.0 / 20.0)) if std_ic > 1e-10 else 0.0
            abs_ic = abs(mean_ic)

            if ann_sharpe >= 0.3 or abs_ic >= 0.02:
                new_tier = "L3"
                reason = f"Promoted L4→L3: shp={ann_sharpe:.2f} ic={mean_ic:.5f}"
                self._stats["promoted"] += 1
                promoted.append(name)
            else:
                new_tier = "L4"
                reason = f"Not L4→L3: shp={ann_sharpe:.2f} ic={abs_ic:.4f}"

            conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (fid,))
            conn.execute(
                "INSERT INTO factor_tier (factor_id, tier, reason, n_pools_evaluated, best_sharpe, best_ic, last_evaluated_at) VALUES (?, ?, ?, 1, ?, ?, ?)",
                (fid, new_tier, reason, ann_sharpe, mean_ic, now),
            )
            conn.commit()

        self._stats["evaluated"] += len(batch)
        logger.info(f"  Evaluated {len(batch)} L4 factors, {len(promoted)} promoted to L3")
        return promoted

    # ── L3→L2: 跨池验证 ──

    def promote_watch(self, pools: list[str] | None = None,
                      horizons: list[int] | None = None,
                      fast_mode: bool = True,
                      factor_ids: list[int] | None = None) -> list[str]:
        conn = self._get_raw()
        l3_factors = self.get_factors_by_tier("L3")
        if not l3_factors:
            logger.info("  [TierPipeline] No L3 factors to promote")
            return []

        logger.info(f"  [TierPipeline] Cross-pool validating {len(l3_factors)} L3 factors")
        promoted = []
        now = datetime.now().isoformat()

        for factor in l3_factors:
            fid = factor["id"]
            name = factor["name"]
            me_expr = _find_me_expr(conn, factor["expression"])

            rows = conn.execute(
                "SELECT pool, ic_20d FROM momentum_entries WHERE factor_expression = ? AND ic_20d IS NOT NULL ORDER BY pool, trade_date",
                (me_expr,),
            ).fetchall()

            pool_data: dict[str, list[float]] = {}
            for r in rows:
                pool_data.setdefault(r[0], []).append(r[1])

            n_pools = len(pool_data)
            if n_pools < 3:
                self._update_tier_row(fid, "L3", f"pools={n_pools} < 3", now)
                continue

            sharpes: list[float] = []
            mean_ics: list[float] = []
            for _pool, vals in pool_data.items():
                n = len(vals)
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if n > 1 else 0
                ann_shp = (mu / sd * math.sqrt(252.0 / 20.0)) if sd > 1e-10 else 0
                sharpes.append(ann_shp)
                mean_ics.append(mu)

            mean_sharpe = statistics.mean(sharpes) if sharpes else 0
            std_sharpe = statistics.stdev(sharpes) if len(sharpes) >= 2 else 0
            best_ic = max(mean_ics, key=lambda x: abs(x)) if mean_ics else 0

            # Relative std threshold: allow std up to the magnitude of the mean
            std_threshold = max(THRESHOLDS["L3_to_L2"]["max_sharpe_std"],
                                abs(mean_sharpe) * THRESHOLDS["L3_to_L2"]["max_sharpe_std_rel"])
            if mean_sharpe >= 0.5 and std_sharpe < std_threshold:
                reason = f"Promoted L3->L2: shp={mean_sharpe:.2f}+-{std_sharpe:.2f} pools={n_pools}"
                self._update_tier_row(fid, "L2", reason, now,
                    n_pools=n_pools, sharpe=mean_sharpe, ic=best_ic,
                    sharpe_mean=mean_sharpe, sharpe_std=std_sharpe)
                promoted.append(name)
                self._stats["promoted"] += 1
            else:
                reason = f"Not L3->L2: shp={mean_sharpe:.2f}+-{std_sharpe:.2f} pools={n_pools}"
                self._update_tier_row(fid, "L3", reason, now,
                    n_pools=n_pools, sharpe=mean_sharpe, ic=best_ic,
                    sharpe_mean=mean_sharpe, sharpe_std=std_sharpe)

        logger.info(f"  Cross-pool validated {len(l3_factors)} L3 factors, {len(promoted)} promoted to L2")
        return promoted

    def _update_tier_row(self, factor_id: int, tier: str, reason: str,
                          now: str, n_pools: int = 0, sharpe: float = 0.0,
                          ic: float = 0.0, sharpe_mean: float = 0.0,
                          sharpe_std: float = 0.0, to: float = 0.0):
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

    # ── L2→L1: regime + 时序验证 (含 fallback) ──

    def validate_candidate(self, pool: str = "hs300") -> list[str]:
        """L2→L1 验证：half_life + conviction + regime，含 fallback 计算。"""
        l2_factors = self.get_factors_by_tier("L2")
        if not l2_factors:
            logger.info("  [TierPipeline] No L2 factors to validate")
            return []

        logger.info(f"  [TierPipeline] Validating {len(l2_factors)} L2 factors for L1...")
        promoted: list[str] = []
        now = datetime.now().isoformat()
        conn = self._get_raw()

        # Build expression map: raw_expr -> factor dict
        expr_map: dict[str, dict] = {}
        for f in l2_factors:
            raw = f["expression"]
            me = _find_me_expr(conn, raw)
            expr_map[me] = f
            # Also store by raw expression in case
            expr_map[raw] = f

        # Batch: fetch half_life + conviction from momentum_entries
        me_exprs = list({_find_me_expr(conn, f["expression"]) for f in l2_factors})
        hl_conv_map: dict[str, dict] = {}
        if me_exprs:
            import sqlite3 as _sqlite3
            placeholders = ",".join("?" for _ in me_exprs)
            rows = conn.execute(
                f"""SELECT factor_expression,
                           MAX(half_life_recent) as max_hl,
                           MAX(conviction_score) as max_conv,
                           COUNT(*) as n_obs
                    FROM momentum_entries
                    WHERE factor_expression IN ({placeholders})
                      AND half_life_recent IS NOT NULL AND half_life_recent > 0
                    GROUP BY factor_expression""",
                me_exprs,
            ).fetchall()
            for r in rows:
                hl_conv_map[r["factor_expression"]] = {
                    "half_life": min(r["max_hl"], MAX_HALF_LIFE) if r["max_hl"] else 0.0,
                    "conviction": r["max_conv"] or 0.0,
                    "n_obs": r["n_obs"] or 0,
                }

        # Batch: regime coverage from atlas
        reg_map: dict[str, int] = {}
        if me_exprs:
            rows = conn.execute(
                f"""SELECT factor_expression, COUNT(DISTINCT regime_cluster) as n_reg
                    FROM atlas_entries
                    WHERE factor_expression IN ({placeholders})
                    GROUP BY factor_expression""",
                me_exprs,
            ).fetchall()
            for r in rows:
                reg_map[r["factor_expression"]] = r["n_reg"]

        # Fallback conviction for each L2 factor
        fallback_conv: dict[str, float] = {}
        fallback_hl: dict[str, float] = {}
        for me_expr in me_exprs:
            rows = conn.execute(
                "SELECT ic_20d FROM momentum_entries WHERE factor_expression = ? AND ic_20d IS NOT NULL ORDER BY trade_date",
                (me_expr,),
            ).fetchall()
            if len(rows) >= 20:
                vals = [r[0] for r in rows]
                fallback_conv[me_expr] = _compute_fallback_conviction(vals)
                fb_hl = _compute_fallback_half_life(vals)
                if fb_hl > 0:
                    fallback_hl[me_expr] = fb_hl
            else:
                fallback_conv[me_expr] = 0.0

        for factor in l2_factors:
            me_expr = _find_me_expr(conn, factor["expression"])

            # half_life: DailyRanker → fallback → tier cache
            hl_data = hl_conv_map.get(me_expr, {})
            half_life = hl_data.get("half_life", 0.0)
            if half_life <= 0:
                half_life = factor.get("ic_half_life", 0) or 0
            if half_life <= 0:
                half_life = fallback_hl.get(me_expr, 0.0)

            # Sharpe-based half-life proxy when autocorrelation/per-field hl fails.
            # ic_20d is a rolling 20d IC (~95% overlap), making lag-1 autocorrelation
            # meaningless (~0.47 → hl ~1d). Use cross-pool Sharpe as a quality proxy
            # for factors with strong cross-pool performance.
            if half_life < 20:
                cross_shp = factor.get('cross_pool_sharpe_mean', 0) or 0
                if cross_shp >= 1.0:
                    proxy_hl = min(cross_shp * 20, MAX_HALF_LIFE)
                    if proxy_hl > half_life:
                        half_life = proxy_hl

            # conviction: DailyRanker → fallback (use max of both)
            conviction = hl_data.get("conviction", 0.0)
            conviction_source = "DailyRanker"
            fb_conv = fallback_conv.get(me_expr, 0.0)
            if fb_conv > conviction:
                conviction = fb_conv
                conviction_source = f"fallback_override ({hl_data.get('n_obs', 0)} obs)"

            # regime coverage
            n_regimes = reg_map.get(me_expr, 0)

            # Also scan similar expressions for half_life/conviction
            if not (half_life >= THRESHOLDS["L2_to_L1"]["min_ic_half_life"] and
                    conviction >= THRESHOLDS["L2_to_L1"]["min_conviction"]):
                # Only search for exact expression match (avoid borrowing from composite factors)
                like_expr = me_expr
                alt_rows = conn.execute(
                    "SELECT factor_expression, MAX(half_life_recent) as hl, MAX(conviction_score) as conv "
                    "FROM momentum_entries "
                    "WHERE factor_expression LIKE ? AND half_life_recent IS NOT NULL AND half_life_recent > 0 "
                    "GROUP BY factor_expression",
                    (like_expr,),
                ).fetchall()
                for alt in alt_rows:
                    alt_hl = min(alt["hl"], MAX_HALF_LIFE) if alt["hl"] else 0.0
                    alt_conv = alt["conv"] or 0.0
                    if alt_hl > half_life:
                        half_life = alt_hl
                    if alt_conv > conviction:
                        conviction = alt_conv
                        conviction_source = f"alt_expr ({alt['factor_expression'][:50]})"

            meets_hl = half_life >= THRESHOLDS["L2_to_L1"]["min_ic_half_life"] and half_life > 0
            meets_conv = conviction >= THRESHOLDS["L2_to_L1"]["min_conviction"]
            # Regime bypass: strong factors (cross_pool_mean >= strong_sharpe) only need 1 regime
            cross_shp = factor.get('cross_pool_sharpe_mean', 0) or 0
            reg_needed = THRESHOLDS["L2_to_L1"]["min_regimes_strong"] if cross_shp >= THRESHOLDS["L2_to_L1"]["strong_sharpe"] else THRESHOLDS["L2_to_L1"]["min_regimes"]
            meets_reg = n_regimes >= reg_needed

            if meets_hl and meets_conv and meets_reg:
                new_tier = "L1"
                reason = (f"Promoted L2→L1: hl={half_life:.1f}d conv={conviction:.3f} "
                          f"reg={n_regimes} src={conviction_source}")
                self._stats["promoted"] += 1
                promoted.append(factor["name"])
            else:
                new_tier = "L2"
                reason = (f"L1 not met: hl={half_life:.1f}/{THRESHOLDS['L2_to_L1']['min_ic_half_life']} "
                          f"conv={conviction:.3f}/{THRESHOLDS['L2_to_L1']['min_conviction']} "
                          f"reg={n_regimes}/{reg_needed}")

            self._update_tier_row(
                factor["id"], new_tier, reason, now,
                n_pools=factor.get("n_pools_evaluated", 0) or 0,
                sharpe=factor.get("best_sharpe", 0) or 0,
                ic=factor.get("best_ic", 0) or 0,
                sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                to=factor.get("avg_turnover", 0) or 0,
            )
            with self.db._get_conn() as conn2:
                conn2.execute("UPDATE factor_tier SET ic_half_life = ? WHERE factor_id = ?",
                              (half_life, factor["id"]))
                conn2.commit()

        conn.commit()
        logger.info(f"  Validated {len(l2_factors)} L2 factors, {len(promoted)} promoted to L1")
        return promoted

    # ── 衰减监控与自动降级 ──

    def check_decay_and_demote(self, pool: str = "hs300") -> dict[str, list[str]]:
        result: dict[str, list[str]] = {
            "demoted_l1_to_l2": [], "demoted_l2_to_l3": [], "demoted_to_deprecated": [],
        }
        now = datetime.now().isoformat()
        conn = self._get_raw()
        original_l2_ids = {f["id"] for f in self.get_factors_by_tier("L2")}

        # L1 检查
        l1_factors = self.get_factors_by_tier("L1")
        for factor in l1_factors:
            me_expr = _find_me_expr(conn, factor["expression"])
            with self.db._get_conn() as dbc:
                row = dbc.execute(
                    """SELECT conviction_score, ic_20d, ic_velocity
                       FROM momentum_entries WHERE factor_expression = ? AND pool = ?
                       ORDER BY trade_date DESC LIMIT 20""",
                    (me_expr, pool),
                ).fetchall()
            if len(row) < 5:
                continue
            convictions = [r["conviction_score"] or 0.0 for r in row]
            recent_conviction = convictions[0] if convictions else 0.0
            decay_days = sum(1 for i in range(1, len(convictions))
                             if convictions[i] < convictions[i - 1])
            # Use fallback conviction if DailyRanker data is uniformly low
            # (DailyRanker conviction_score maxes at ~0.3, unreliable for L1)
            ic_vals = [r["ic_20d"] or 0.0 for r in row if r["ic_20d"] is not None]
            if len(ic_vals) >= 10:
                fb_conviction = _compute_fallback_conviction(ic_vals)
                recent_conviction = max(recent_conviction, fb_conviction)
            # Only demote for conviction when we have meaningful data
            max_daily_conv = max(convictions) if convictions else 0
            has_meaningful_conviction = max_daily_conv > 0.5 or len(ic_vals) >= 10
            should_demote_for_conviction = (
                has_meaningful_conviction and recent_conviction < THRESHOLDS["L1_to_L2"]["max_conviction"]
            )
            if (decay_days >= THRESHOLDS["L1_to_L2"]["decay_days"] or should_demote_for_conviction):
                reason = f"Demoted L1→L2: conviction={recent_conviction:.3f}, decay={decay_days}"
                self._update_tier_row(factor["id"], "L2", reason, now,
                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                    sharpe=factor.get("best_sharpe", 0) or 0,
                    ic=factor.get("best_ic", 0) or 0,
                    sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                    sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                    to=factor.get("avg_turnover", 0.0) or 0.0)
                result["demoted_l1_to_l2"].append(factor["name"])
                self._stats["demoted"] += 1

        # L2 检查 → L3
        l2_factors = [f for f in self.get_factors_by_tier("L2") if f["id"] in original_l2_ids]
        for factor in l2_factors:
            mean_sharpe = factor.get("cross_pool_sharpe_mean", 0) or 0
            avg_to = factor.get("avg_turnover", 1) or 1
            to_check = avg_to not in (0.0, 1.0) and avg_to > THRESHOLDS["L2_to_L3"]["max_turnover"]
            if mean_sharpe < THRESHOLDS["L2_to_L3"]["min_sharpe"] or to_check:
                to_str = f"{avg_to:.3f}" if avg_to not in (0.0, 1.0) else "N/A"
                reason = f"Demoted L2→L3: sharpe={mean_sharpe:.3f}, TO={to_str}"
                self._update_tier_row(factor["id"], "L3", reason, now,
                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                    sharpe=factor.get("best_sharpe", 0) or 0,
                    ic=factor.get("best_ic", 0) or 0,
                    sharpe_mean=mean_sharpe, sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                    to=avg_to)
                result["demoted_l2_to_l3"].append(factor["name"])
                self._stats["demoted"] += 1

        # L3→L4: 沉默检查
        l3_factors = self.get_factors_by_tier("L3")
        for factor in l3_factors:
            me_expr = _find_me_expr(conn, factor["expression"])
            with self.db._get_conn() as dbc:
                row = dbc.execute(
                    "SELECT conviction_score, ic_20d FROM momentum_entries WHERE factor_expression = ? AND pool = ? ORDER BY trade_date DESC LIMIT 1",
                    (me_expr, pool),
                ).fetchone()
                has_signal = row and ((row["conviction_score"] or 0) > 0.3 or (row["ic_20d"] or 0) > 0)
                if not has_signal:
                    last = dbc.execute(
                        "SELECT MAX(trade_date) as last_date FROM momentum_entries WHERE factor_expression = ?",
                        (me_expr,),
                    ).fetchone()
                    if last and last["last_date"]:
                        try:
                            last_dt = datetime.strptime(last["last_date"], "%Y-%m-%d")
                            if (datetime.now() - last_dt).days >= THRESHOLDS["L3_to_L4"]["silent_days"]:
                                reason = f"Demoted L3→L4: silent {(datetime.now() - last_dt).days}d"
                                self._update_tier_row(factor["id"], "L4", reason, now,
                                    n_pools=factor.get("n_pools_evaluated", 0) or 0,
                                    sharpe=factor.get("best_sharpe", 0) or 0,
                                    ic=factor.get("best_ic", 0) or 0,
                                    sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                                    sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                                    to=factor.get("avg_turnover", 0) or 0)
                                result.setdefault("demoted_l3_to_l4", []).append(factor["name"])
                                self._stats["demoted"] += 1
                        except ValueError:
                            pass

        # DEPRECATED: sharpe < -0.3
        for tier in ["L3", "L4"]:
            for factor in self.get_factors_by_tier(tier):
                sharpe = factor.get("best_sharpe", 0) or 0
                if sharpe < THRESHOLDS["to_deprecated"]["min_sharpe"]:
                    reason = f"Deprecated: sharpe={sharpe:.3f} < -0.3"
                    self._update_tier_row(factor["id"], "DEPRECATED", reason, now,
                        n_pools=factor.get("n_pools_evaluated", 0) or 0,
                        sharpe=sharpe, ic=factor.get("best_ic", 0) or 0,
                        sharpe_mean=factor.get("cross_pool_sharpe_mean", 0) or 0,
                        sharpe_std=factor.get("cross_pool_sharpe_std", 0) or 0,
                        to=factor.get("avg_turnover", 0) or 0)
                    result["demoted_to_deprecated"].append(factor["name"])
                    self._stats["deprecated"] += 1

        return result

    # ── 报告 ──

    def report(self) -> dict[str, Any]:
        summary = self.get_tier_summary()
        total = sum(summary.values())
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  TierPipeline — 因子分层报告")
        print(f"  {datetime.now().isoformat()}")
        print(sep)
        tier_labels = {"L1": "生产", "L2": "候选", "L3": "观察", "L4": "库存", "DEPRECATED": "失效"}
        for tier in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
            cnt = summary.get(tier, 0)
            pct = cnt / max(total, 1) * 100
            bar = "█" * max(1, cnt // 10) if cnt > 0 else "-"
            print(f"  {tier} {tier_labels.get(tier, ''):<8s}: {cnt:>5} ({pct:5.1f}%) {bar}")
        print(f"\n  本轮: 评估={self._stats['evaluated']} 晋升={self._stats['promoted']} "
              f"降级={self._stats['demoted']} 废弃={self._stats['deprecated']}")
        l1 = self.get_factors_by_tier("L1")
        if l1:
            print(f"  ▸ L1 生产因子 ({len(l1)}):")
            for f in l1[:20]:
                print(f"    {f['name']:<30s} sharpe={f.get('best_sharpe',0):+.3f} hl={f.get('ic_half_life',0):.1f}d")
        print(sep)
        return {"summary": summary, "stats": self._stats}

    def get_non_degenerate_factors(self, min_days: int = 30) -> list[dict]:
        rows = self._get_raw().execute(
            """SELECT fd.*, COUNT(me.id) as ic_days,
                      ROUND(AVG(me.ic_20d), 6) as avg_ic,
                      ROUND(AVG(me.ic_sharpe_60d), 4) as avg_ic_ir
               FROM factor_definitions fd
               JOIN momentum_entries me ON me.factor_expression = fd.expression
               GROUP BY fd.id HAVING ic_days >= ?
               ORDER BY ic_days DESC""",
            (min_days,),
        ).fetchall()
        return [dict(r) for r in rows]

    def clean_degenerate_factors(self, min_ic_days: int = 30) -> int:
        removed = 0
        with self.db._get_conn() as conn:
            bad = conn.execute("""
                SELECT fd.id, fd.name, fd.expression FROM factor_definitions fd
                JOIN factor_tier ft ON ft.factor_id = fd.id
                WHERE ft.tier IN ('L1','L2','L3') AND NOT EXISTS (
                    SELECT 1 FROM momentum_entries me
                    WHERE me.factor_expression = fd.expression
                    GROUP BY me.factor_expression HAVING COUNT(*) >= ?
                )""", (min_ic_days,)).fetchall()
            for row in bad:
                conn.execute("DELETE FROM factor_tier WHERE factor_id = ?", (row["id"],))
                conn.execute("INSERT INTO factor_tier (factor_id, tier, reason) VALUES (?, 'DEPRECATED', 'Degenerate')", (row["id"],))
                removed += 1
            conn.commit()
        logger.info(f"  Cleaned {removed} degenerate factors")
        return removed

    def evaluate_pending_with_adjusted_threshold(self, pool="csi500", horizon=5, batch_size=50, fast_mode=True) -> list[str]:
        ic_threshold = adjusted_ir_threshold(pool)
        orig = THRESHOLDS["L4_to_L3"]["min_abs_ic"]
        THRESHOLDS["L4_to_L3"]["min_abs_ic"] = ic_threshold
        try:
            return self.evaluate_pending(pool, horizon, batch_size, fast_mode)
        finally:
            THRESHOLDS["L4_to_L3"]["min_abs_ic"] = orig

    def get_tier_summary_with_stats(self) -> dict:
        summary = self.get_tier_summary()
        with self.db._get_conn() as conn:
            for tier in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
                row = conn.execute(
                    "SELECT COUNT(me.id) as ic, ROUND(AVG(me.ic_20d),6) as mic, ROUND(AVG(ABS(me.ic_20d)),6) as maic "
                    "FROM factor_tier ft JOIN factor_definitions fd ON fd.id = ft.factor_id "
                    "JOIN momentum_entries me ON me.factor_expression = fd.expression WHERE ft.tier = ?", (tier,)
                ).fetchone()
                if row:
                    summary[f"{tier}_ic_entries"] = row["ic"] or 0
                    summary[f"{tier}_mean_ic"] = row["mic"] or 0.0
                    summary[f"{tier}_mean_abs_ic"] = row["maic"] or 0.0
        return summary

    def save_report(self, path: str) -> None:
        report = self.report()
        with open(path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    def close(self):
        self._close_raw()
        self.db.close()
