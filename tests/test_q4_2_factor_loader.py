"""P-R-Q4.2 — Tests for qgrid.engine.factor_loader.

Covers query_factors / load_pool_factors with an in-memory SQLite DB
so no real alpha_zoo.db is required.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


@pytest.fixture
def tmp_db(tmp_path: Path) -> str:
    """Create a temporary alpha_zoo DB with a few rows."""
    db_path = tmp_path / "alpha_zoo.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE alpha_zoo (
            expression TEXT,
            normalized_expr TEXT,
            sharpe REAL,
            rank_ic REAL,
            ic_ir REAL,
            turnover REAL,
            fields TEXT,
            operator_family TEXT,
            stock_pool TEXT,
            metric_path TEXT,
            n_dates_evaluated INTEGER,
            source TEXT,
            max_drawdown REAL,
            annual_return REAL,
            oos_rank_ic REAL,
            oos_ic_ir REAL,
            calibrated_ic REAL,
            calibrated_ir REAL,
            cross_pool_ic TEXT,
            cross_pool_score REAL,
            wq_sharpe REAL,
            wq_fitness REAL
        )
        """
    )
    rows = [
        ("close", "close", 1.5, 0.05, 0.4, 0.3, '["close"]', "price", "csi500", "full", 200, "mcts", -0.1, 0.2, 0.04, 0.35, 0.06, 0.45, None, 0.8, 1.2, 0.9),
        ("volume", "volume", 0.9, 0.01, 0.1, 0.8, '["volume"]', "volume", "csi500", "final", 150, "ga", -0.2, 0.1, None, None, None, None, None, None, None, None),
        ("roe", "roe", 2.0, 0.08, 0.6, 0.2, '["roe"]', "quality", "csi1000", "full", 250, "llm", -0.05, 0.3, 0.07, 0.5, 0.08, 0.55, None, 0.9, 1.5, 1.1),
        ("close", "close", 1.2, 0.03, 0.2, 0.5, '["close"]', "price", "csi500", "mock", 100, "mcts", None, None, None, None, None, None, None, None, None, None),
    ]
    conn.executemany(
        "INSERT INTO alpha_zoo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
    )
    conn.commit()
    conn.close()
    return str(db_path)


# ── query_factors ───────────────────────────────────────────────────


def test_query_factors_basic(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500")
    assert len(recs) == 2  # csi500 has close (full) + volume (final), mock excluded
    expressions = {r.expression for r in recs}
    assert expressions == {"close", "volume"}


def test_query_factors_min_rank_ic(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500", min_rank_ic=0.04)
    assert len(recs) == 1
    assert recs[0].expression == "close"
    assert abs(recs[0].rank_ic - 0.05) < 1e-6


def test_query_factors_min_sharpe(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500", min_sharpe=1.3)
    assert len(recs) == 1
    assert recs[0].expression == "close"
    assert recs[0].sharpe == 1.5


def test_query_factors_sort_by_sharpe(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500", sort_by="sharpe")
    assert len(recs) == 2
    assert recs[0].sharpe >= recs[1].sharpe


def test_query_factors_metric_paths(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500", metric_paths=("mock",))
    assert len(recs) == 1
    assert recs[0].metric_path == "mock"


def test_query_factors_operator_family(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, operator_family="quality")
    assert len(recs) == 1
    assert recs[0].expression == "roe"


def test_query_factors_max_results(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, max_results=1)
    assert len(recs) == 1


def test_query_factors_dedup_normalized_expr(tmp_db: str):
    """Duplicate normalized_expr should be deduped (keep first)."""
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500")
    norm_exprs = [r.normalized_expr for r in recs]
    assert len(norm_exprs) == len(set(norm_exprs))


def test_query_factors_fields_parsing(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500")
    assert all(isinstance(r.fields, set) for r in recs)
    assert recs[0].fields == {"close"}


def test_query_factors_families_classified(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, operator_family="quality")
    assert recs[0].families == {"quality"}


def test_query_factors_missing_db_raises():
    from qsearch.engine import query_factors

    with pytest.raises(FileNotFoundError):
        query_factors(db_path="/nonexistent/alpha_zoo.db")


def test_query_factors_optional_fields_none(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, stock_pool="csi500")
    rec = next(r for r in recs if r.expression == "close")
    assert rec.max_drawdown is not None
    # volume row has None max_drawdown but it is filtered out by stock_pool


def test_query_factors_to_dict(tmp_db: str):
    from qsearch.engine import query_factors

    recs = query_factors(db_path=tmp_db, max_results=1)
    d = recs[0].to_dict()
    assert "expression" in d
    assert "sharpe" in d
    assert isinstance(d["fields"], list)
    assert isinstance(d["families"], list)


# ── load_pool_factors ───────────────────────────────────────────────


def test_load_pool_factors_basic(tmp_db: str):
    from qsearch.engine import load_pool_factors

    recs = load_pool_factors("csi500", db_path=tmp_db)
    assert len(recs) <= 20  # default max_count
    for r in recs:
        assert r.stock_pool == "csi500"
        assert abs(r.rank_ic) >= 0.02
        assert abs(r.sharpe) >= 0.8
        assert r.n_dates_evaluated >= 100


def test_load_pool_factors_max_count(tmp_db: str):
    from qsearch.engine import load_pool_factors

    recs = load_pool_factors("csi500", db_path=tmp_db, max_count=1)
    assert len(recs) <= 1


def test_load_pool_factors_turnover_filter(tmp_db: str):
    from qsearch.engine import load_pool_factors

    recs = load_pool_factors("csi500", db_path=tmp_db, max_turnover=0.25)
    assert all(r.turnover <= 0.25 for r in recs)


def test_load_pool_factors_no_match(tmp_db: str):
    from qsearch.engine import load_pool_factors

    recs = load_pool_factors("sz50", db_path=tmp_db)
    assert recs == []


def test_load_pool_factors_require_fields_false(tmp_db: str):
    from qsearch.engine import load_pool_factors

    # Insert a row with empty fields
    conn = sqlite3.connect(tmp_db)
    conn.execute(
        "INSERT INTO alpha_zoo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("empty", "empty", 1.0, 0.05, 0.5, 0.1, "[]", "other", "csi500", "full", 200, "mcts", None, None, None, None, None, None, None, None, None, None),
    )
    conn.commit()
    conn.close()

    recs = load_pool_factors("csi500", db_path=tmp_db, require_fields=False)
    assert any(r.expression == "empty" for r in recs)


def test_load_pool_factors_require_fields_true_skips_empty(tmp_db: str):
    from qsearch.engine import load_pool_factors

    conn = sqlite3.connect(tmp_db)
    conn.execute(
        "INSERT INTO alpha_zoo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("empty2", "empty2", 1.0, 0.05, 0.5, 0.1, "[]", "other", "csi500", "full", 200, "mcts", None, None, None, None, None, None, None, None, None, None),
    )
    conn.commit()
    conn.close()

    recs = load_pool_factors("csi500", db_path=tmp_db, require_fields=True)
    assert not any(r.expression == "empty2" for r in recs)
