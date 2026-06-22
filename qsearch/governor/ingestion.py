"""ActiveFactorsManager — 因子接入管理（原 qsearch.online.active_factors）

负责扫描离线产出的 YAML 候选因子，写入 governor.db 的 active_factors 表。

职责:
  1. 扫描 output/candidates/ 下的 YAML 文件，发现新因子
  2. 写入 governor.db 的 active_factors 表
  3. 新因子加入时做相关性检查和家族多样性检查
  4. 提供 CLI 查询和状态更新接口
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

CANDIDATES_DIR = Path("output") / "candidates"

FAMILIES = [
    "momentum", "reversal", "value", "growth", "quality",
    "volatility", "liquidity", "size", "seasonality",
    "cross_sectional", "ts_corr", "ts_delta", "ts_decay_linear",
    "smoothing",
    "ts_volatility", "arithmetic", "fundamental", "technical",
    "sentiment", "flow", "unknown",
]

DEFAULT_FAMILY_CAPS: dict[str, int] = {fam: 5 for fam in FAMILIES}
DEFAULT_FAMILY_CAPS["momentum"] = 8
DEFAULT_FAMILY_CAPS["cross_sectional"] = 8
DEFAULT_FAMILY_CAPS["ts_corr"] = 6

DEFAULT_CORRELATION_THRESHOLD = 0.85
SCAN_LOOKBACK_DAYS = 7


class ActiveFactorsManager:
    """管理 governor.db 中的 active_factors 表。

    提供:
      - scan_candidates(): 扫描 YAML 目录发现新因子
      - add_factor(): 加入新因子（含相关性+家族检查）
      - list_factors(): 查询 active_factors
      - update_status(): 更新因子状态
      - compute_correlation(): 计算因子间相关性
    """

    def __init__(
        self,
        governor_db,
        candidates_dir: str | Path | None = None,
        family_caps: dict[str, int] | None = None,
        correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    ):
        self.db = governor_db
        self.candidates_dir = Path(candidates_dir) if candidates_dir else CANDIDATES_DIR
        self.family_caps = family_caps or dict(DEFAULT_FAMILY_CAPS)
        self.correlation_threshold = correlation_threshold

    @staticmethod
    def init_schema(conn):
        """在 governor.db 连接上创建 active_factors 和 factor_exposures 表。"""
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS active_factors_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expression TEXT NOT NULL,
                normalized_expr TEXT NOT NULL,
                family TEXT NOT NULL DEFAULT 'unknown',
                operators TEXT NOT NULL DEFAULT '[]',
                fields TEXT NOT NULL DEFAULT '[]',
                pool TEXT NOT NULL DEFAULT 'hs300',
                horizon INTEGER NOT NULL DEFAULT 5,
                source_file TEXT,
                source_theme TEXT,
                source_group TEXT DEFAULT '',
                added_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                tier TEXT DEFAULT 'L3',
                reviewed_by TEXT,
                reviewed_at TEXT,
                human_notes TEXT,
                offline_rank_ic REAL,
                offline_ic_ir REAL,
                offline_sharpe REAL,
                offline_turnover REAL,
                correlation_warning TEXT,
                family_full_warning INTEGER DEFAULT 0,
                last_score REAL,
                last_scored_at TEXT,
                UNIQUE(expression, pool, horizon)
            );

            -- Create active_factors table (idempotent)
            CREATE TABLE IF NOT EXISTS active_factors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expression TEXT NOT NULL,
                normalized_expr TEXT NOT NULL,
                family TEXT NOT NULL DEFAULT 'unknown',
                operators TEXT NOT NULL DEFAULT '[]',
                fields TEXT NOT NULL DEFAULT '[]',
                pool TEXT NOT NULL DEFAULT 'hs300',
                horizon INTEGER NOT NULL DEFAULT 5,
                source_file TEXT,
                source_theme TEXT,
                source_group TEXT DEFAULT '',
                added_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                tier TEXT DEFAULT 'L3',
                reviewed_by TEXT,
                reviewed_at TEXT,
                human_notes TEXT,
                offline_rank_ic REAL,
                offline_ic_ir REAL,
                offline_sharpe REAL,
                offline_turnover REAL,
                correlation_warning TEXT,
                family_full_warning INTEGER DEFAULT 0,
                last_score REAL,
                last_scored_at TEXT,
                UNIQUE(expression, pool, horizon)
            );

            CREATE TABLE IF NOT EXISTS factor_exposures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                factor_id INTEGER NOT NULL REFERENCES active_factors(id),
                trade_date TEXT NOT NULL,
                exposure BLOB NOT NULL,
                n_stocks INTEGER NOT NULL,
                n_days INTEGER NOT NULL,
                computed_at TEXT NOT NULL,
                UNIQUE(factor_id, trade_date)
            );

            CREATE TABLE IF NOT EXISTS stock_selections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pool TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                selected_stocks TEXT NOT NULL,
                n_selected INTEGER NOT NULL,
                n_total INTEGER NOT NULL,
                scores_json TEXT,
                method TEXT NOT NULL DEFAULT 'ic_weighted_rank',
                created_at TEXT NOT NULL,
                UNIQUE(pool, trade_date)
            );

            CREATE TABLE IF NOT EXISTS pool_universe (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pool TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                stock_codes TEXT NOT NULL,
                n_stocks INTEGER NOT NULL,
                computed_at TEXT NOT NULL,
                UNIQUE(pool, trade_date)
            );

            CREATE INDEX IF NOT EXISTS idx_active_status ON active_factors(status);
            CREATE INDEX IF NOT EXISTS idx_active_family ON active_factors(family);
            CREATE INDEX IF NOT EXISTS idx_active_pool ON active_factors(pool);
            CREATE INDEX IF NOT EXISTS idx_active_tier ON active_factors(tier);
            CREATE INDEX IF NOT EXISTS idx_active_expr_pool ON active_factors(expression, pool, horizon);
            CREATE INDEX IF NOT EXISTS idx_exposure_factor ON factor_exposures(factor_id);
            CREATE INDEX IF NOT EXISTS idx_exposure_date ON factor_exposures(trade_date);
        """)

    # ── YAML 扫描 ──

    def scan_candidates(self, lookback_days: int = SCAN_LOOKBACK_DAYS) -> list[dict]:
        """扫描 candidates 目录，发现新因子并加入 active_factors。

        扫描最近 lookback_days 天的 YAML 文件，和现有 active_factors
        做表达式去重。新因子自动加入，status=active。

        返回新加入的因子列表。
        """
        today = datetime.now()
        new_factors = []

        for i in range(lookback_days):
            date_str = (today - timedelta(days=i)).strftime("%Y-%m-%d")
            day_dir = self.candidates_dir / date_str
            if not day_dir.is_dir():
                continue

            for yaml_file in sorted(day_dir.glob("*.yaml")):
                try:
                    with open(yaml_file) as fh:
                        data = yaml.safe_load(fh)
                except Exception as e:
                    logger.warning("Failed to parse %s: %s", yaml_file, e)
                    continue

                factors = self._extract_factors_from_yaml(data, yaml_file)
                for factor in factors:
                    try:
                        result = self.add_factor(factor)
                        if result:
                            new_factors.append(result)
                    except Exception as e:
                        logger.debug("Skip factor %s: %s", factor.get("expression", "")[:60], e)

        if new_factors:
            logger.info(
                "Scanned candidates: %d new factors added from %d days",
                len(new_factors), lookback_days,
            )
        return new_factors

    def _extract_factors_from_yaml(self, data: Any, yaml_path: Path) -> list[dict]:
        """从 YAML 内容中提取因子列表。

        支持两种格式:
          1. 顶层列表: [{expression: ..., ...}, ...]
          2. groups 格式: {groups: [{name: ..., factors: [{expr: ..., ...}]}]}
        """
        factors = []
        source_file = str(yaml_path)

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("expression"):
                    factors.append(self._normalize_yaml_factor(item, source_file))

        elif isinstance(data, dict):
            for group in data.get("groups", []):
                for factor in group.get("factors", []):
                    if isinstance(factor, dict) and factor.get("expr"):
                        f_item = self._normalize_yaml_factor(factor, source_file)
                        f_item.setdefault("source_theme", group.get("name", ""))
                        factors.append(f_item)
            if data.get("expression"):
                factors.append(self._normalize_yaml_factor(data, source_file))

        return factors

    def _normalize_yaml_factor(self, factor: dict, source_file: str) -> dict:
        """统一 YAML 因子字段名。"""
        expr = factor.get("expression") or factor.get("expr", "")
        return {
            "expression": str(expr),
            "normalized_expr": self._normalize_expr(expr),
            "family": str(factor.get("family", "unknown")),
            "operators": json.dumps(factor.get("operators", [])),
            "fields": json.dumps(factor.get("fields", [])),
            "pool": str(factor.get("pool", "hs300")),
            "horizon": int(factor.get("horizon", 5)),
            "source_file": source_file,
            "source_theme": str(factor.get("source_theme", "")),
            "source_group": str(factor.get("source_group", "")),
            "tier": str(factor.get("tier", "L3")),
            "offline_rank_ic": float(factor.get("rank_ic", 0) or 0),
            "offline_ic_ir": float(factor.get("ic_ir", 0) or 0),
            "offline_sharpe": float(factor.get("sharpe", 0) or 0),
            "offline_turnover": float(factor.get("turnover", 0) or 0),
        }

    @staticmethod
    def _normalize_expr(expression: str) -> str:
        if not expression:
            return ""
        return re.sub(r"\s+", "", expression).lower()

    # ── 添加因子 ──

    def add_factor(self, factor: dict) -> dict | None:
        """添加一个新因子到 active_factors。

        流程:
          1. OOS 证书检查 (Fix P1.2): 无证书或证书未通过 → status='unvalidated'
          2. 去重检查（归一化表达式）
          3. 家族硬上限检查
          4. 相关性检查（和现有 active 因子）
          5. 写入 DB

        返回写入的因子 dict，如果已存在则返回 None。
        """
        expr = factor.get("expression", "")
        normalized = factor.get("normalized_expr") or self._normalize_expr(expr)
        if not expr or not normalized:
            return None

        # 0. OOS 证书检查 (Fix P1.2)
        oos_cert = factor.get("oos_certificate", {})
        has_valid_oos = (
            bool(oos_cert)
            and not oos_cert.get("oos_data_insufficient", False)
            and oos_cert.get("pass_gate", False)
        )
        initial_status = "active" if has_valid_oos else "unvalidated"
        if not has_valid_oos:
            logger.info(
                "[P1.2] 因子 %s 无有效 OOS 证书, 添加为 status='unvalidated'",
                expr[:60],
            )

        # 1. 去重 (按 expression + pool + horizon)
        existing = self._find_by_normalized(normalized, factor.get("pool", "hs300"), factor.get("horizon", 5))
        if existing:
            logger.debug("Factor already exists (normalized): %s", expr[:60])
            return None

        # 2. 家族硬上限
        family = factor.get("family", "unknown")
        family_count = self._count_active_by_family(family)
        cap = self.family_caps.get(family, 5)
        family_full = family_count >= cap

        # 3. 相关性检查
        correlation_warnings = []
        if not family_full:
            try:
                correlation_warnings = self._check_correlation(expr, factor.get("pool", "hs300"))
            except Exception as e:
                logger.debug("Correlation check skipped: %s", e)

        # 4. 写入 DB
        now = datetime.now().isoformat()
        with self.db._get_conn() as conn:
            conn.execute(
                """INSERT INTO active_factors
                   (expression, normalized_expr, family, operators, fields,
                    pool, horizon, source_file, source_theme, source_group, added_at, status, tier,
                    offline_rank_ic, offline_ic_ir, offline_sharpe, offline_turnover,
                    correlation_warning, family_full_warning)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                           ?, ?, ?, ?, ?, ?)""",
                (
                    expr, normalized, family,
                    json.dumps(factor.get("operators", "[]"), ensure_ascii=False) if isinstance(factor.get("operators", "[]"), list) else factor.get("operators", "[]"),
                    json.dumps(factor.get("fields", "[]"), ensure_ascii=False) if isinstance(factor.get("fields", "[]"), list) else factor.get("fields", "[]"),
                    factor.get("pool", "hs300"),
                    factor.get("horizon", 5),
                    factor.get("source_file", ""),
                    factor.get("source_theme", ""),
                    factor.get("source_group", ""),
                    now,
                    initial_status,
                    factor.get("tier", "L3"),
                    factor.get("offline_rank_ic", 0),
                    factor.get("offline_ic_ir", 0),
                    factor.get("offline_sharpe", 0),
                    factor.get("offline_turnover", 0),
                    json.dumps(correlation_warnings, ensure_ascii=False) if correlation_warnings else None,
                    1 if family_full else 0,
                ),
            )
            conn.commit()

            row = conn.execute(
                "SELECT id, expression, family, status FROM active_factors WHERE normalized_expr = ?",
                (normalized,),
            ).fetchone()

        result = dict(row) if row else {"expression": expr, "family": family, "status": "active"}
        if correlation_warnings:
            result["correlation_warning"] = correlation_warnings
        if family_full:
            result["family_full_warning"] = True

        logger.info(
            "Added factor: %s (family=%s, pool=%s) %s%s",
            expr[:60], family, factor.get("pool", "hs300"),
            "[correlated]" if correlation_warnings else "",
            "[family_full]" if family_full else "",
        )
        return result

    def _find_by_normalized(self, normalized: str, pool: str = "hs300", horizon: int = 5) -> dict | None:
        with self.db._get_conn() as conn:
            row = conn.execute(
                "SELECT id, expression, status FROM active_factors WHERE normalized_expr = ? AND pool = ? AND horizon = ?",
                (normalized, pool, horizon),
            ).fetchone()
        return dict(row) if row else None

    def _count_active_by_family(self, family: str) -> int:
        with self.db._get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM active_factors WHERE family = ? AND status = 'active'",
                (family,),
            ).fetchone()
        return row["cnt"] if row else 0


    # ── 相关性检查 ──

    def _check_correlation(
        self,
        expression: str,
        pool: str,
        threshold: float | None = None,
    ) -> list[dict]:
        """检查新因子与现有 active 因子的相关性。

        读取 factor_exposures 表中的最新暴露数据（BLOB），
        用 numpy 计算 Pearson 相关系数。

        返回超过 threshold 的相关因子列表。
        """
        threshold = threshold if threshold is not None else self.correlation_threshold
        warnings = []

        # 获取新因子的暴露数据
        new_exposure = self._get_latest_exposure_for_expr(expression, pool)
        if new_exposure is None:
            return warnings  # 无暴露数据，跳过相关性检查

        # 获取所有 active 因子的暴露数据
        with self.db._get_conn() as conn:
            rows = conn.execute(
                """SELECT af.id, af.expression, af.family, fe.exposure
                   FROM active_factors af
                   JOIN factor_exposures fe ON fe.factor_id = af.id
                   WHERE af.status = 'active'
                     AND af.pool = ?
                     AND af.expression != ?
                     AND fe.trade_date = (
                         SELECT MAX(trade_date) FROM factor_exposures
                         WHERE factor_id = af.id
                     )
                   ORDER BY af.id""",
                (pool, expression),
            ).fetchall()

        for row in rows:
            try:
                existing_exposure = np.frombuffer(row["exposure"], dtype=np.float32)
                if len(existing_exposure) != len(new_exposure):
                    continue
                corr = float(np.corrcoef(new_exposure, existing_exposure)[0, 1])
                if abs(corr) > threshold:
                    warnings.append({
                        "factor_id": row["id"],
                        "expression": row["expression"][:80],
                        "family": row["family"],
                        "correlation": round(corr, 4),
                    })
            except Exception:
                continue

        return warnings

    def _get_latest_exposure_for_expr(self, expression: str, pool: str) -> np.ndarray | None:
        """获取某个因子表达式最新的暴露数据。"""
        with self.db._get_conn() as conn:
            row = conn.execute(
                """SELECT fe.exposure
                   FROM factor_exposures fe
                   JOIN active_factors af ON af.id = fe.factor_id
                   WHERE af.expression = ? AND af.pool = ?
                   ORDER BY fe.trade_date DESC
                   LIMIT 1""",
                (expression, pool),
            ).fetchone()
        if row is None:
            return None
        return np.frombuffer(row["exposure"], dtype=np.float32)

    # ── 查询接口 ──

    def list_factors(
        self,
        status: str | None = None,
        tier: str | None = None,
        family: str | list[str] | None = None,
        pool: str | None = None,
        source_theme: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict]:
        """列出 active_factors 表中的因子。

        支持按 status / family / pool / source_theme 过滤。
        返回包含所有字段的 dict 列表。
        """
        where_clauses = []
        params: list[Any] = []

        if status:
            where_clauses.append("af.status = ?")
            params.append(status)
        if tier:
            where_clauses.append("af.tier = ?")
            params.append(tier)
        if isinstance(family, list):
            placeholders = ",".join("?" for _ in family)
            where_clauses.append(f"af.family IN ({placeholders})")
            params.extend(family)
        elif family:
            where_clauses.append("af.family = ?")
            params.append(family)
        if pool:
            where_clauses.append("af.pool = ?")
            params.append(pool)
        if source_theme:
            if source_theme.endswith("%"):
                where_clauses.append("af.source_theme LIKE ?")
                params.append(source_theme)
            else:
                where_clauses.append("af.source_theme = ?")
                params.append(source_theme)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        sql = f"""SELECT af.*,
                         (SELECT COUNT(*) FROM factor_exposures fe
                          WHERE fe.factor_id = af.id) as n_exposure_days
                  FROM active_factors af
                  {where_sql}
                  ORDER BY af.added_at DESC
                  LIMIT ? OFFSET ?"""
        params.extend([limit, offset])

        with self.db._get_conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_factor(
        self,
        factor_id: int | None = None,
        expression: str | None = None,
    ) -> dict | None:
        """按 ID 或 expression 查询单个因子。"""
        if factor_id is not None:
            with self.db._get_conn() as conn:
                row = conn.execute(
                    "SELECT * FROM active_factors WHERE id = ?",
                    (factor_id,),
                ).fetchone()
            return dict(row) if row else None

        if expression:
            normalized = self._normalize_expr(expression)
            with self.db._get_conn() as conn:
                row = conn.execute(
                    "SELECT * FROM active_factors WHERE normalized_expr = ?",
                    (normalized,),
                ).fetchone()
            return dict(row) if row else None

        return None

    # ── 状态更新 ──

    def update_status(
        self,
        factor_id: int,
        new_status: str,
        reviewed_by: str = "cli",
        human_notes: str | None = None,
    ) -> dict | None:
        """更新因子状态。

        有效状态: active, inactive, paused, archived, rejected。
        返回更新后的因子 dict。
        """
        valid_statuses = {"active", "inactive", "paused", "archived", "rejected"}
        if new_status not in valid_statuses:
            raise ValueError(
                f"Invalid status '{new_status}'. "
                f"Must be one of: {', '.join(sorted(valid_statuses))}"
            )

        now = datetime.now().isoformat()
        with self.db._get_conn() as conn:
            conn.execute(
                """UPDATE active_factors
                   SET status = ?, reviewed_by = ?, reviewed_at = ?,
                       human_notes = COALESCE(?, human_notes)
                   WHERE id = ?""",
                (new_status, reviewed_by, now, human_notes, factor_id),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM active_factors WHERE id = ?",
                (factor_id,),
            ).fetchone()

        result = dict(row) if row else None
        if result:
            logger.info(
                "Updated factor %d status: %s -> %s (by %s)",
                factor_id, result.get("status"), new_status, reviewed_by,
            )
        return result

    # ── 暴露数据读写 ──

    def save_exposure(
        self,
        factor_id: int,
        trade_date: str,
        exposure: np.ndarray,
        n_stocks: int | None = None,
        n_days: int | None = None,
    ) -> bool:
        """写入因子暴露数据（BLOB）。

        由 Governor Phase 2 在计算完因子动量后调用。
        exposure 是 float32 numpy 数组，序列化为 BLOB。
        """
        if n_stocks is None:
            n_stocks = len(exposure)
        if n_days is None:
            n_days = 1

        blob = exposure.astype(np.float32).tobytes()
        now = datetime.now().isoformat()

        with self.db._get_conn() as conn:
            try:
                conn.execute(
                    """INSERT OR REPLACE INTO factor_exposures
                       (factor_id, trade_date, exposure, n_stocks, n_days, computed_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (factor_id, trade_date, blob, n_stocks, n_days, now),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError as e:
                logger.warning(
                    "save_exposure failed for factor %d on %s: %s",
                    factor_id, trade_date, e,
                )
                return False

    def get_exposure(
        self,
        factor_id: int,
        trade_date: str | None = None,
    ) -> np.ndarray | None:
        """读取因子暴露数据。

        如果 trade_date 为 None，返回最新一天的暴露数据。
        """
        with self.db._get_conn() as conn:
            if trade_date:
                row = conn.execute(
                    "SELECT exposure FROM factor_exposures WHERE factor_id = ? AND trade_date = ?",
                    (factor_id, trade_date),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT exposure FROM factor_exposures WHERE factor_id = ? ORDER BY trade_date DESC LIMIT 1",
                    (factor_id,),
                ).fetchone()

        if row is None:
            return None
        return np.frombuffer(row["exposure"], dtype=np.float32)

    # ── 统计 ──

    def stats(self, source_theme_like: str | None = None) -> dict:
        """返回因子库的统计摘要。

        Args:
            source_theme_like: 可选，按 source_theme LIKE 过滤 (如 'FACTOR_INVENTORY%')
        """
        where = ""
        params: list[str] = []
        if source_theme_like:
            where = " WHERE source_theme LIKE ?"
            params.append(source_theme_like)

        with self.db._get_conn() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) as cnt FROM active_factors{where}", params
            ).fetchone()["cnt"]
            by_status = conn.execute(
                f"SELECT status, COUNT(*) as cnt FROM active_factors{where} GROUP BY status", params
            ).fetchall()
            by_family = conn.execute(
                f"SELECT family, COUNT(*) as cnt FROM active_factors{where} GROUP BY family ORDER BY cnt DESC", params
            ).fetchall()
            by_pool = conn.execute(
                f"SELECT pool, COUNT(*) as cnt FROM active_factors{where} GROUP BY pool ORDER BY cnt DESC", params
            ).fetchall()
            active_where = "WHERE status = 'active'"
            active_params = list(params)
            if source_theme_like:
                active_where += " AND source_theme LIKE ?"
            active_count = conn.execute(
                f"SELECT COUNT(*) as cnt FROM active_factors {active_where}", active_params
            ).fetchone()["cnt"]
            exposure_days = conn.execute(
                "SELECT COUNT(DISTINCT trade_date) as cnt FROM factor_exposures"
            ).fetchone()["cnt"]
            total_exposures = conn.execute(
                "SELECT COUNT(*) as cnt FROM factor_exposures"
            ).fetchone()["cnt"]

        return {
            "total_factors": total,
            "active_factors": active_count,
            "by_status": {r["status"]: r["cnt"] for r in by_status},
            "by_family": {r["family"]: r["cnt"] for r in by_family},
            "by_pool": {r["pool"]: r["cnt"] for r in by_pool},
            "exposure_days": exposure_days,
            "total_exposures": total_exposures,
        }

    # ── 便利方法 ──

    def get_active_ids(self) -> list[int]:
        """返回所有 active 因子的 ID 列表。"""
        with self.db._get_conn() as conn:
            rows = conn.execute(
                "SELECT id FROM active_factors WHERE status = 'active' ORDER BY id"
            ).fetchall()
        return [r["id"] for r in rows]

    def get_active_expressions(self, pool: str | None = None) -> list[str]:
        """返回所有 active 因子的表达式列表。"""
        with self.db._get_conn() as conn:
            if pool:
                rows = conn.execute(
                    "SELECT expression FROM active_factors WHERE status = 'active' AND pool = ? ORDER BY id",
                    (pool,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT expression FROM active_factors WHERE status = 'active' ORDER BY id"
                ).fetchall()
        return [r["expression"] for r in rows]
