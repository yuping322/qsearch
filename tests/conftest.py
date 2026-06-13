"""Shared fixtures for QuantGPT tests."""

import os
import uuid

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

os.environ["QUANTGPT_TASK_BACKEND"] = "thread"
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite://")
os.environ["QUANTGPT_DEV_AUTH"] = "1"
# Disable the cross-run persistent eval cache for tests. The SQLite-backed
# cache (alpha_zoo.db) leaks results between tests because each test
# creates a new Evaluator but the DB still has the prior formula's
# cached entry.  Disabling the cache forces every test through the actual
# compute path, so heartbeat assertions and metric_path checks are
# reliable.
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

from qsearch.services.offline.backtest import api_context
from qsearch.infra.models import Base, User


@pytest.fixture(autouse=True)
def _enable_api_context():
    with api_context():
        yield


@pytest.fixture(autouse=True)
def _clear_eval_cache():
    """Reset both in-process and persistent evaluation caches between tests.

    The cross-run SQLite cache (alpha_zoo.db) leaks results across tests
    when the same formula is evaluated with the same (pool, horizon) tuple
    in a single pytest run, so a "fresh" evaluator can still return the
    cached ``metric_path='full'`` result.  Wiping the cache up-front keeps
    tests focused on the code path under test.
    """
    try:
        from qsearch.engine.evaluator import eval_cache_clear
        eval_cache_clear()
    except Exception:
        pass
    try:
        from qsearch.infra.evaluation_cache import EvaluationCache
        EvaluationCache.reset_shared()
    except Exception:
        pass
    yield
    # Also clear after, so a test's writes do not leak into siblings
    try:
        from qsearch.engine.evaluator import eval_cache_clear
        eval_cache_clear()
    except Exception:
        pass
    try:
        from qsearch.infra.evaluation_cache import EvaluationCache
        EvaluationCache.reset_shared()
    except Exception:
        pass


@pytest_asyncio.fixture
async def engine():
    eng = create_async_engine("sqlite+aiosqlite://", echo=False)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture
async def db_session(engine):
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session


@pytest_asyncio.fixture
async def client(engine):
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    from qsearch.api.server import app
    from qsearch.infra.db import get_db

    async def _override_get_db():
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def test_user(db_session: AsyncSession) -> User:
    user = User(
        id=uuid.uuid4(),
        email="test@example.com",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Content-Type": "application/json"}


@pytest.fixture
def sample_search_theme():
    """Real SearchTheme instance for tests that previously used MagicMock(spec=SearchTheme)."""
    from qsearch.pipeline.theme_generator import SearchTheme
    return SearchTheme(
        name="test_theme",
        hypothesis="dummy hypothesis for tests",
        target_operators=["rank"],
        seed_hints=["rank(close / open - 1)"],
        target_dimensions=["price"],
        forbidden_patterns=[],
    )


@pytest.fixture
def sample_validated_theme(sample_search_theme):
    """Real ValidatedTheme instance (passed=True) for tests."""
    from qsearch.pipeline.theme_validator import ValidatedTheme
    return ValidatedTheme(
        theme=sample_search_theme,
        passed=True,
        operators_available=True,
        seed_validity=[0.8],
        conflicts_with_kb=[],
    )


# ════════════════════════════════════════════════════════════════
# Factor Governor fixtures (restored 2026-06-08)
# Used by tests/test_governor_*.py. All governor imports are lazy so
# the subpackage is only paid for when a test actually uses it.
# ════════════════════════════════════════════════════════════════


@pytest.fixture
def temp_db():
    """NamedTemporaryFile-backed SQLite path; cleaned up after test."""
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    path = tmp.name
    tmp.close()
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def config():
    from qsearch.governor.config import GovernorConfig
    return GovernorConfig()


@pytest.fixture
def governor_db(temp_db):
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()
    return db


@pytest.fixture
def empty_db(temp_db):
    """Alias for ``governor_db`` — the deleted suite used both names."""
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()
    return db


@pytest.fixture
def mock_provider():
    from qsearch.governor.data_provider import GovernorDataProvider
    return GovernorDataProvider(data_dir="data")


@pytest.fixture
def mock_expr_utils():
    from qsearch.lib.expression import parse_expression, normalize_expression, extract_components as _extract_components
    return None  # ExpressionUtils removed


@pytest.fixture
def populated_momentum_db(temp_db):
    """DB with 8 factors each having 120 days of momentum data."""
    from datetime import datetime, timedelta
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()

    base_date = datetime(2024, 1, 1)
    for i in range(8):
        for d in range(120):
            date = (base_date + timedelta(days=d)).strftime("%Y-%m-%d")
            db.insert_momentum(
                f"factor_{i}", "hs300", date,
                ic_20d=0.02 + i * 0.01 + np.random.normal(0, 0.005),
                ic_velocity=0.001 * (4 - i) + np.random.normal(0, 0.0005),
                ic_acceleration=np.random.normal(0, 0.0001),
                ic_sharpe_60d=0.5 + i * 0.06 + np.random.normal(0, 0.02),
                ic_win_trend=0.55 + i * 0.03 + np.random.normal(0, 0.01),
                regime_alignment=0.5 + i * 0.06,
                cusum_stat=1.0 + i * 0.3 + np.random.normal(0, 0.1),
                decay_slope=-0.0005 * i + np.random.normal(0, 0.0002),
                half_life_recent=20.0 + i * 2 + np.random.normal(0, 1),
                conviction_score=0.4 + i * 0.06 + np.random.normal(0, 0.02),
            )
    return db


@pytest.fixture
def populated_atlas_db(temp_db):
    """DB with atlas entries across multiple regime clusters (60+ per factor)."""
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()

    for i in range(10):
        for cluster in range(60):
            db.insert_atlas_entry(
                f"factor_{i}", "hs300", cluster,
                ic_mean=0.01 + i * 0.004 + cluster * 0.001,
                ic_ir=0.2 + i * 0.05 + cluster * 0.01,
                ic_win_rate=0.50 + i * 0.015 + cluster * 0.005,
                n_observations=50 + i * 5,
                ic_stability=0.03 + cluster * 0.002,
            )

    for i in range(3):
        db.insert_regime("2024-06-01", "hs300",
                         trend=0.5, volatility=0.3, liquidity=0.7,
                         style=0.1, size=-0.2, dispersion=0.4,
                         regime_cluster=2)

    return db


@pytest.fixture
def mock_price_df():
    """Standard mock price DataFrame with 50 stocks over 252 days."""
    import pandas as pd
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    records = []
    for i in range(50):
        stock_code = f"{600000 + i:06d}"
        price = 10.0 + i * 0.3
        for d in dates:
            price *= 1 + np.random.normal(0.0003, 0.018)
            records.append({
                "trade_date": d,
                "stock_code": stock_code,
                "open": price * (1 + np.random.normal(0, 0.005)),
                "high": price * (1 + abs(np.random.normal(0, 0.01))),
                "low": price * (1 - abs(np.random.normal(0, 0.01))),
                "close": price,
                "volume": int(np.random.lognormal(15, 0.5)),
                "amount": np.random.lognormal(18, 0.5),
                "pct_change": np.random.normal(0, 1.5),
                "vwap": price,
                "returns": np.random.normal(0, 0.015),
                "adv20": np.random.lognormal(15, 0.3),
            })

    df = pd.DataFrame(records)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    return df
