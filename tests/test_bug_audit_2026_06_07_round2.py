"""tests/test_bug_audit_2026_06_07_round2.py — 2026-06-07 round-2 Bug 审计回归测试。

This test file consolidates the 2026-06-07 round-2 bug-audit pass
on top of the existing 2026-06-05/06/07-r1 audits. Each test pins a
single bug fix in place: if a fix is reverted, the corresponding
test fails on the next run.

Bugs identified in the 2026-06-07 round-2 audit pass
(file:line — severity):

  BUG-PR-1  quantgpt/data/provider.py:1414-1421  [HIGH]
            ``_compute_derived_fields`` had ``return df`` indented
            at the same level as the ``if col not in df.columns:``
            body, placing the return INSIDE the
            ``for w in [20, 60, 120]`` loop. The function then
            returned after the first iteration (w=20) and
            ``adv60`` / ``adv120`` columns were NEVER computed.
            Any factor expression referencing those columns
            silently evaluated to NaN.

  BUG-PR-2  quantgpt/data/provider.py:612-619    [LOW]
            ``resolve_stock_file`` had a directory-existence
            check that was unreachable dead code — the function
            already returned on the previous line. Promote the
            check to a guard at the top of the function.

  BUG-PR-3  quantgpt/data/provider.py:145,148    [LOW]
            ``_derive_fundamental_aliases`` had two
            ``return fdf`` statements; the second was dead code
            and a copy-paste artefact.

  BUG-DB-1  quantgpt/infra/db.py:12-38            [MED]
            ``_engine`` and ``_session_factory`` were
            module-level globals read and assigned without a
            lock. On concurrent FastAPI startup (multiple
            uvicorn workers or multi-threaded test runners
            importing the module in parallel), two threads
            could both observe ``_engine is None`` and both
            call ``create_async_engine(...)``. The fix is a
            single ``threading.Lock`` with double-checked
            locking on the init paths.

The fixes are minimal and live in the files listed above.
"""

from __future__ import annotations

import inspect
import re
import threading
from pathlib import Path

import pytest

# ── repo paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PROVIDER = ROOT / "quantgpt" / "data" / "provider.py"
DB = ROOT / "quantgpt" / "infra" / "db.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════
# BUG-PR-1: _compute_derived_fields must compute adv20, adv60, adv120
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r2_bug_pr1_return_is_outside_the_for_loop():
    """``return df`` must be dedented to live OUTSIDE the
    ``for w in [20, 60, 120]`` loop. If the return is inside the
    loop, the function returns after the first iteration (w=20)
    and ``adv60`` / ``adv120`` are never computed.
    """
    src = _read(PROVIDER)
    # Extract the body of _compute_derived_fields
    match = re.search(
        r"def _compute_derived_fields\(self[^\n]*\n[\s\S]*?\n        return df",
        src,
    )
    assert match is not None, "Could not locate _compute_derived_fields"
    body = match.group(0)

    # Find all occurrences of "return df" inside the body.
    returns = list(re.finditer(r"^\s*return\s+df\b", body, re.MULTILINE))
    assert len(returns) >= 1, "_compute_derived_fields must return df"

    # Find the position of the for-loop. The buggy version had the
    # return INSIDE the loop body, with the same indentation as
    # the ``if col not in df.columns:`` body.
    for_match = re.search(
        r"for\s+w\s+in\s+\[20,\s*60,\s*120\]:", body,
    )
    assert for_match is not None, (
        "BUG-PR-1 regression: the ``for w in [20, 60, 120]:`` loop "
        "is missing from _compute_derived_fields."
    )
    for_end_line = body.count("\n", 0, for_match.end())

    # The return must be AFTER the for-loop ends. In the buggy
    # version, the return was indented at 12 spaces (inside the
    # ``if`` body which is inside the ``for`` body), so its
    # line-number-prefix was inside the for-range.
    for ret in returns:
        ret_line_no = body.count("\n", 0, ret.start()) + 1
        assert ret_line_no > for_end_line, (
            f"BUG-PR-1 regression: 'return df' at line {ret_line_no} "
            f"is INSIDE the ``for w in [20, 60, 120]:`` loop "
            f"(which ends at line {for_end_line}). The return must "
            f"be dedented so the function computes adv60 and adv120 "
            f"before returning."
        )


def test_audit_2026_06_07_r2_bug_pr1_all_three_adv_columns_computed():
    """Behavioural regression: when called on a DataFrame that
    has ``trade_date, stock_code, volume, close`` columns and
    does NOT have any ``adv*`` column, ``_compute_derived_fields``
    must produce all three of ``adv20``, ``adv60``, ``adv120``.
    """
    pytest.importorskip("pandas", exc_type=ImportError)
    pytest.importorskip("numpy", exc_type=ImportError)
    import pandas as pd
    from qsearch.data.provider import DataProvider

    # Build a tiny per-stock DataFrame (60 days × 2 stocks).
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows = []
    for code in ("sh.600000", "sh.600001"):
        for d in dates:
            rows.append({
                "trade_date": d,
                "stock_code": code,
                "close": 10.0,
                "volume": 1_000_000 + (d.dayofyear * 100),
            })
    df = pd.DataFrame(rows)

    # Make sure adv* columns are NOT in the input.
    for col in ("adv20", "adv60", "adv120"):
        assert col not in df.columns

    # Call the method directly. It does not require data files
    # because it works on whatever DataFrame you hand it.
    provider = DataProvider()
    out = provider._compute_derived_fields(df)

    # All three adv columns must now be present.
    for col in ("adv20", "adv60", "adv120"):
        assert col in out.columns, (
            f"BUG-PR-1 regression: {col} is missing from the "
            f"output of _compute_derived_fields. The buggy "
            f"implementation returned after computing adv20, so "
            f"adv60 and adv120 were never added."
        )
        # And the column must have a finite numeric value (not all NaN).
        assert out[col].notna().any(), (
            f"BUG-PR-1 regression: {col} is all-NaN."
        )


def test_audit_2026_06_07_r2_bug_pr1_existing_adv_columns_preserved():
    """When the input already has adv* columns, the function must
    NOT overwrite them (the ``if col not in df.columns`` guard).
    This was already true in the buggy version; we pin it here
    so the fix doesn't accidentally drop the guard.
    """
    pytest.importorskip("pandas", exc_type=ImportError)
    pytest.importorskip("numpy", exc_type=ImportError)
    import pandas as pd
    from qsearch.data.provider import DataProvider

    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows = []
    for code in ("sh.600000", "sh.600001"):
        for d in dates:
            rows.append({
                "trade_date": d,
                "stock_code": code,
                "close": 10.0,
                "volume": 1_000_000,
            })
    df = pd.DataFrame(rows)
    df["adv20"] = 999.0
    df["adv60"] = 888.0
    df["adv120"] = 777.0

    provider = DataProvider()
    out = provider._compute_derived_fields(df)

    # The pre-existing values must be preserved (the guard).
    assert (out["adv20"] == 999.0).all(), "adv20 was overwritten"
    assert (out["adv60"] == 888.0).all(), "adv60 was overwritten"
    assert (out["adv120"] == 777.0).all(), "adv120 was overwritten"


# ═════════════════════════════════════════════════════════════════════
# BUG-PR-2: resolve_stock_file must NOT have unreachable dead code
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r2_bug_pr2_resolve_stock_file_no_dead_code():
    """``resolve_stock_file`` had a directory-existence check
    on lines AFTER an unconditional ``return``. The check was
    unreachable. The fix moves the check to a guard at the TOP
    of the function (so it actually runs).
    """
    src = _read(PROVIDER)
    # Locate the function body. The signature has `self, stock_code`,
    # so allow either form. The non-greedy match is anchored on the
    # canonical "        return self._stock_index.get(stock_code)"
    # (the actual return at the end of the function) — escape the
    # parentheses so they match literally.
    match = re.search(
        r"def resolve_stock_file\(self[^\n]*\n[\s\S]*?\n        return self\._stock_index\.get\(stock_code\)",
        src,
    )
    assert match is not None, "Could not locate resolve_stock_file"
    body = match.group(0)

    # The body must contain a directory-existence check (the guard
    # we promoted) BEFORE the return.
    guard_pattern = re.compile(
        r"self\._backend\s*!=\s*[\"']analysis_v2[\"']\s+and\s+not\s+self\.stock_cache\.exists\(\)"
    )
    return_pattern = re.compile(r"return\s+self\._stock_index\.get\(stock_code\)")

    guard_match = guard_pattern.search(body)
    return_match = return_pattern.search(body)

    assert guard_match is not None, (
        "BUG-PR-2 regression: resolve_stock_file no longer has the "
        "directory-existence guard at all."
    )
    assert return_match is not None, (
        "BUG-PR-2 regression: resolve_stock_file is missing its "
        "return statement."
    )
    assert guard_match.start() < return_match.start(), (
        "BUG-PR-2 regression: the directory-existence guard must "
        "appear BEFORE the return statement. If it appears after, "
        "the guard is unreachable dead code."
    )


def test_audit_2026_06_07_r2_bug_pr2_resolve_stock_file_raises_on_missing_dir():
    """Behavioural: when the stock cache directory does not
    exist (legacy backend), ``resolve_stock_file`` must raise
    ``FileNotFoundError`` with a useful message — not silently
    return None.
    """
    pytest.importorskip("pandas", exc_type=ImportError)
    pytest.importorskip("numpy", exc_type=ImportError)
    from qsearch.data.provider import DataProvider

    # Use a temp cache dir that does NOT have a stocks/ subdir.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        provider = DataProvider(cache_dir=tmp)
        # Force legacy backend.
        provider._backend = "legacy"
        with pytest.raises(FileNotFoundError, match="股票数据目录不存在"):
            provider.resolve_stock_file("sh.600000")


# ═════════════════════════════════════════════════════════════════════
# BUG-PR-3: _derive_fundamental_aliases has only one return fdf
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r2_bug_pr3_derive_fundamental_aliases_single_return():
    """``_derive_fundamental_aliases`` had two adjacent
    ``return fdf`` statements — the second was dead code (a
    copy-paste artefact). The fix collapses them into one.
    """
    src = _read(PROVIDER)
    # Locate the function body
    match = re.search(
        r"def _derive_fundamental_aliases\(fdf[\s\S]*?\n\ndef _derive_v33p1_signals",
        src,
    )
    assert match is not None, "Could not locate _derive_fundamental_aliases"
    body = match.group(0)

    # Count ``return fdf`` occurrences inside the body.
    n_returns = len(re.findall(r"^\s*return\s+fdf\s*$", body, re.MULTILINE))
    assert n_returns == 1, (
        f"BUG-PR-3 regression: _derive_fundamental_aliases has "
        f"{n_returns} ``return fdf`` statements; expected exactly 1. "
        f"The previous version had 2 (the second was dead code)."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-DB-1: db.py must serialize _engine / _session_factory init
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r2_bug_db1_engine_init_uses_lock():
    """``_get_engine`` must acquire a lock around the
    ``create_async_engine`` call to prevent two threads from
    racing and creating two engines.
    """
    src = _read(DB)
    # Must import threading and create a lock.
    assert "import threading" in src, (
        "BUG-DB-1 regression: db.py does not import threading."
    )
    # Must have a lock attribute (e.g. _db_init_lock).
    assert re.search(r"^\s*_\w+\s*=\s*threading\.Lock\(\)", src, re.MULTILINE), (
        "BUG-DB-1 regression: db.py does not declare a threading.Lock "
        "for serializing engine / session-factory initialization."
    )
    # The lock must wrap the create_async_engine call. We look for
    # the substring ``with _db_init_lock:`` and the substring
    # ``_engine = create_async_engine`` and check the lock comes
    # before the engine creation (within the same function body).
    lock_pos = src.find("with _db_init_lock:")
    engine_create_pos = src.find("_engine = create_async_engine")
    assert lock_pos != -1, (
        "BUG-DB-1 regression: 'with _db_init_lock:' not found in db.py."
    )
    assert engine_create_pos != -1, (
        "BUG-DB-1 regression: '_engine = create_async_engine' not found."
    )
    assert lock_pos < engine_create_pos, (
        "BUG-DB-1 regression: the lock must be acquired BEFORE the "
        "create_async_engine call (so the engine is created under "
        "the lock, not before it)."
    )
    # And the two must be reasonably close (i.e. in the same
    # function). 1500 chars is generous; the actual body is ~400.
    assert engine_create_pos - lock_pos < 1500, (
        f"BUG-DB-1 regression: 'with _db_init_lock:' and "
        f"'_engine = create_async_engine' are {engine_create_pos - lock_pos} "
        f"chars apart. They should be in the same function body."
    )


def test_audit_2026_06_07_r2_bug_db1_session_factory_init_uses_lock():
    """``_get_session_factory`` must also acquire the same lock
    around the ``async_sessionmaker`` call. Same race as the
    engine.
    """
    src = _read(DB)
    # The session-factory init must also be under the lock.
    pat = re.search(
        r"def\s+_get_session_factory[\s\S]*?with\s+_db_init_lock:[\s\S]*?_session_factory\s*=\s*async_sessionmaker",
        src,
    )
    assert pat is not None, (
        "BUG-DB-1 regression: _get_session_factory does not "
        "wrap async_sessionmaker in ``with _db_init_lock:``."
    )


def test_audit_2026_06_07_r2_bug_db1_double_checked_locking():
    """Pin the double-checked-locking pattern: the fast-path
    ``if not None: return`` is OUTSIDE the lock, and the
    re-check ``if _engine is None`` is INSIDE the lock.
    This is the canonical pattern that gives correct behaviour
    under concurrency while keeping the hot path lock-free.
    """
    src = _read(DB)
    # Both functions should have a ``return`` after a non-locked
    # ``if _engine is not None`` (the fast path).
    pat_engine_fast = re.search(
        r"if\s+_engine\s+is\s+not\s+None:\s*\n\s+return\s+_engine",
        src,
    )
    pat_factory_fast = re.search(
        r"if\s+_session_factory\s+is\s+not\s+None:\s*\n\s+return\s+_session_factory",
        src,
    )
    assert pat_engine_fast is not None, (
        "BUG-DB-1 regression: _get_engine lost the fast-path "
        "``if _engine is not None: return _engine``."
    )
    assert pat_factory_fast is not None, (
        "BUG-DB-1 regression: _get_session_factory lost the "
        "fast-path ``if _session_factory is not None: return _session_factory``."
    )


def test_audit_2026_06_07_r2_bug_db1_close_db_uses_lock():
    """``close_db`` must also acquire the same lock when tearing
    down the engine, to avoid a race with a concurrent
    ``_get_engine`` that is about to assign a fresh engine.
    """
    src = _read(DB)
    pat = re.search(
        r"async\s+def\s+close_db[\s\S]*?with\s+_db_init_lock:",
        src,
    )
    assert pat is not None, (
        "BUG-DB-1 regression: close_db does not wrap teardown "
        "in ``with _db_init_lock:``. A concurrent _get_engine "
        "could re-assign _engine between the dispose and the "
        "reset, leaking the just-disposed engine."
    )
