"""
governor_db.py — Factor Governor 自有 SQLite 数据库

存储 Phase 1-4 的所有结果：regime、atlas、momentum、lifecycle、capacity、ensemble、poison
"""

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS regime_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    pool TEXT NOT NULL,
    trend REAL,
    volatility REAL,
    liquidity REAL,
    style REAL,
    size REAL,
    dispersion REAL,
    regime_cluster INTEGER,
    UNIQUE(trade_date, pool)
);

CREATE TABLE IF NOT EXISTS atlas_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_expression TEXT NOT NULL,
    pool TEXT NOT NULL,
    regime_cluster INTEGER NOT NULL,
    ic_mean REAL,
    ic_ir REAL,
    ic_win_rate REAL,
    ls_sharpe REAL,
    ls_return REAL,
    turnover REAL,
    n_observations INTEGER,
    ic_stability REAL,
    updated_at TEXT,
    UNIQUE(factor_expression, pool, regime_cluster)
);

CREATE TABLE IF NOT EXISTS momentum_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_expression TEXT NOT NULL,
    pool TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    ic_20d REAL,
    ic_velocity REAL,
    ic_acceleration REAL,
    ic_sharpe_60d REAL,
    ic_win_trend REAL,
    regime_alignment REAL,
    cusum_stat REAL,
    decay_slope REAL,
    half_life_recent REAL,
    conviction_score REAL,
    UNIQUE(factor_expression, pool, trade_date)
);

CREATE TABLE IF NOT EXISTS lifecycle_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_expression TEXT NOT NULL,
    pool TEXT NOT NULL,
    stage TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    UNIQUE(factor_expression, pool, started_at)
);

CREATE TABLE IF NOT EXISTS capacity_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_expression TEXT NOT NULL,
    pool TEXT NOT NULL,
    max_aum REAL,
    expected_slippage REAL,
    liquidity_score REAL,
    updated_at TEXT,
    UNIQUE(factor_expression, pool)
);

CREATE TABLE IF NOT EXISTS ensemble_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    pool TEXT NOT NULL,
    factor_weights TEXT,
    conviction_score REAL,
    n_factors INTEGER,
    status TEXT,
    UNIQUE(trade_date, pool)
);

CREATE TABLE IF NOT EXISTS poison_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    pool TEXT NOT NULL,
    detected BOOLEAN,
    reason TEXT,
    all_factor_ic REAL,
    all_factor_corr REAL,
    all_factor_ic_vol REAL,
    UNIQUE(trade_date, pool)
);

CREATE INDEX IF NOT EXISTS idx_regime_date ON regime_entries(trade_date);
CREATE INDEX IF NOT EXISTS idx_regime_pool ON regime_entries(pool);
CREATE INDEX IF NOT EXISTS idx_atlas_factor ON atlas_entries(factor_expression);
CREATE INDEX IF NOT EXISTS idx_atlas_regime ON atlas_entries(regime_cluster);
CREATE INDEX IF NOT EXISTS idx_momentum_date ON momentum_entries(trade_date);
CREATE INDEX IF NOT EXISTS idx_momentum_factor ON momentum_entries(factor_expression);
CREATE INDEX IF NOT EXISTS idx_lifecycle_factor ON lifecycle_entries(factor_expression);
CREATE INDEX IF NOT EXISTS idx_ensemble_date ON ensemble_entries(trade_date);
CREATE TABLE IF NOT EXISTS search_bias (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    updated_at TEXT NOT NULL,
    bias_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_poison_date ON poison_logs(trade_date);
"""


def _numpy_encoder(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, datetime):
        return obj.isoformat()
    if obj is None:
        return None
    if isinstance(obj, (int, float, str, bool)):
        return obj
    return str(obj)


class GovernorDB:
    def __init__(self, db_path: str = "governor.db"):
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @contextmanager
    def _get_conn(self):
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise

    def init_schema(self):
        with self._get_conn() as conn:
            conn.executescript(CREATE_TABLES_SQL)
            conn.commit()
        logger.info(f"[GovernorDB] Schema initialized at {self.db_path}")

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    def insert_regime(self, trade_date, pool, trend, volatility, liquidity,
                      style, size, dispersion, regime_cluster=None):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO regime_entries
                (trade_date, pool, trend, volatility, liquidity, style, size, dispersion, regime_cluster)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (str(trade_date), pool, trend, volatility, liquidity, style, size, dispersion, regime_cluster))
            conn.commit()

    def insert_regime_batch(self, rows: list[dict]):
        with self._get_conn() as conn:
            conn.executemany("""
                INSERT OR REPLACE INTO regime_entries
                (trade_date, pool, trend, volatility, liquidity, style, size, dispersion, regime_cluster)
                VALUES (:trade_date, :pool, :trend, :volatility, :liquidity, :style, :size, :dispersion, :regime_cluster)
            """, rows)
            conn.commit()

    def get_regimes(self, pool: str, start: str = None, end: str = None) -> list[dict]:
        query = "SELECT * FROM regime_entries WHERE pool = ?"
        params = [pool]
        if start:
            query += " AND trade_date >= ?"
            params.append(start)
        if end:
            query += " AND trade_date <= ?"
            params.append(end)
        query += " ORDER BY trade_date"
        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # ── Search Bias persistence (feedback loop → SmartPipeline) ──

    def save_search_bias(self, bias: dict) -> None:
        """Persist the latest search bias from the feedback loop.

        Called by DailyOrchestrator after FeedbackLoop.process_performance().
        SmartPipeline loads this at startup to apply operator/field preferences.
        """
        import json
        from datetime import datetime
        with self._get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO search_bias (updated_at, bias_json) VALUES (?, ?)",
                (datetime.now().isoformat(), json.dumps(bias, default=_numpy_encoder)),
            )
            conn.commit()

    def load_latest_search_bias(self) -> dict | None:
        """Load the most recently persisted search bias.

        Returns None if no bias has been saved yet.
        """
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT bias_json FROM search_bias ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        import json
        try:
            return json.loads(row["bias_json"])
        except (json.JSONDecodeError, TypeError):
            return None

    def clear_search_bias(self) -> None:
        """Wipe all persisted search bias entries."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM search_bias")
            conn.commit()

    def get_regime_vectors(self, pool: str, start: str = None, end: str = None) -> np.ndarray:
        rows = self.get_regimes(pool, start, end)
        if not rows:
            return np.empty((0, 6))
        cols = ["trend", "volatility", "liquidity", "style", "size", "dispersion"]
        return np.array([[r[c] for c in cols] for r in rows])

    def get_regime_dates(self, pool: str, start: str = None, end: str = None) -> list[str]:
        rows = self.get_regimes(pool, start, end)
        return [str(r["trade_date"]) for r in rows]

    def update_regime_clusters(self, pool: str, labels: np.ndarray):
        dates = self.get_regime_dates(pool)
        if len(dates) != len(labels):
            raise ValueError(f"Date count {len(dates)} != label count {len(labels)}")
        with self._get_conn() as conn:
            for date, label in zip(dates, labels):
                conn.execute(
                    "UPDATE regime_entries SET regime_cluster = ? WHERE trade_date = ? AND pool = ?",
                    (int(label), date, pool),
                )
            conn.commit()

    def insert_atlas_entry(self, factor_expr, pool, regime_cluster, ic_mean, ic_ir,
                           ic_win_rate, ls_sharpe=0.0, ls_return=0.0, turnover=0.0,
                           n_observations=0, ic_stability=0.0):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO atlas_entries
                (factor_expression, pool, regime_cluster, ic_mean, ic_ir, ic_win_rate,
                 ls_sharpe, ls_return, turnover, n_observations, ic_stability, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (factor_expr, pool, regime_cluster, ic_mean, ic_ir, ic_win_rate,
                  ls_sharpe, ls_return, turnover, n_observations, ic_stability,
                  datetime.now().isoformat()))

    def get_atlas_for_factor(self, factor_expr: str, pool: str) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM atlas_entries WHERE factor_expression = ? AND pool = ? ORDER BY regime_cluster",
                (factor_expr, pool),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_atlas_for_regime(self, regime_cluster: int, pool: str, min_ic_ir: float = 0.0) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM atlas_entries WHERE regime_cluster = ? AND pool = ? AND ic_ir >= ? ORDER BY ic_ir DESC",
                (regime_cluster, pool, min_ic_ir),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_permanent_factors(self, min_ic_ir: float = 0.5, min_win_rate: float = 0.6) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM atlas_entries WHERE ic_ir >= ? AND ic_win_rate >= ? ORDER BY ic_ir DESC",
                (min_ic_ir, min_win_rate),
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_momentum(self, factor_expr, pool, trade_date, ic_20d, ic_velocity,
                        ic_acceleration, ic_sharpe_60d, ic_win_trend, regime_alignment,
                        cusum_stat, decay_slope, half_life_recent, conviction_score):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO momentum_entries
                (factor_expression, pool, trade_date, ic_20d, ic_velocity, ic_acceleration,
                 ic_sharpe_60d, ic_win_trend, regime_alignment, cusum_stat, decay_slope,
                 half_life_recent, conviction_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (factor_expr, pool, str(trade_date), ic_20d, ic_velocity,
                  ic_acceleration, ic_sharpe_60d, ic_win_trend, regime_alignment,
                  cusum_stat, decay_slope, half_life_recent, conviction_score))

    def get_momentum(self, factor_expr: str, pool: str, lookback: int = 120) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM momentum_entries WHERE factor_expression = ? AND pool = ? ORDER BY trade_date DESC LIMIT ?",
                (factor_expr, pool, lookback),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_latest_momentum(self, factor_expr: str, pool: str) -> dict | None:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM momentum_entries WHERE factor_expression = ? AND pool = ? ORDER BY trade_date DESC LIMIT 1",
                (factor_expr, pool),
            ).fetchone()
        return dict(row) if row else None

    def get_all_latest_momentum(self, pool: str) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute("""
                SELECT m.* FROM momentum_entries m
                INNER JOIN (
                    SELECT factor_expression, MAX(trade_date) as max_date
                    FROM momentum_entries WHERE pool = ? GROUP BY factor_expression
                ) latest ON m.factor_expression = latest.factor_expression
                AND m.trade_date = latest.max_date AND m.pool = ?
                ORDER BY m.conviction_score DESC
            """, (pool, pool)).fetchall()
        return [dict(r) for r in rows]

    def insert_lifecycle(self, factor_expr, pool, stage, started_at=None, ended_at=None):
        if started_at is None:
            started_at = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute("""
                INSERT INTO lifecycle_entries
                (factor_expression, pool, stage, started_at, ended_at)
                VALUES (?, ?, ?, ?, ?)
            """, (factor_expr, pool, stage, started_at, ended_at))

    def get_lifecycle(self, factor_expr: str, pool: str) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM lifecycle_entries WHERE factor_expression = ? AND pool = ? ORDER BY started_at DESC",
                (factor_expr, pool),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_current_lifecycle(self, factor_expr: str, pool: str) -> str | None:
        rows = self.get_lifecycle(factor_expr, pool)
        if rows and rows[0].get("ended_at") is None:
            return rows[0].get("stage")
        return "discovery"

    def insert_capacity(self, factor_expr, pool, max_aum, expected_slippage, liquidity_score):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO capacity_entries
                (factor_expression, pool, max_aum, expected_slippage, liquidity_score, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (factor_expr, pool, max_aum, expected_slippage, liquidity_score,
                  datetime.now().isoformat()))

    def insert_ensemble(self, trade_date, pool, factor_weights: dict, conviction_score,
                        n_factors: int, status: str):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO ensemble_entries
                (trade_date, pool, factor_weights, conviction_score, n_factors, status)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (str(trade_date), pool, json.dumps(factor_weights, default=_numpy_encoder),
                  conviction_score, n_factors, status))

    def get_ensemble(self, pool: str, start: str = None, end: str = None) -> list[dict]:
        query = "SELECT * FROM ensemble_entries WHERE pool = ?"
        params = [pool]
        if start:
            query += " AND trade_date >= ?"
            params.append(start)
        if end:
            query += " AND trade_date <= ?"
            params.append(end)
        query += " ORDER BY trade_date"
        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def insert_poison_log(self, trade_date, pool, detected, reason="",
                          all_factor_ic=0.0, all_factor_corr=0.0, all_factor_ic_vol=0.0):
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO poison_logs
                (trade_date, pool, detected, reason, all_factor_ic, all_factor_corr, all_factor_ic_vol)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (str(trade_date), pool, detected, reason, all_factor_ic, all_factor_corr, all_factor_ic_vol))

    def get_recent_poison_logs(self, pool: str, days: int = 20) -> list[dict]:
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM poison_logs WHERE pool = ? ORDER BY trade_date DESC LIMIT ?",
                (pool, days),
            ).fetchall()
        return [dict(r) for r in rows]

    