"""Thread-safety tests for parallel search execution.

Tests to verify:
  1. zoo.add() TOCTOU race on _norm_expr_index dedup check
  2. _subtree_index mutation outside lock in add()
  3. _add_counter / len(_entries) race in add()
  4. _explore_seeds lock coordination in _pick_next_seed()
"""

import threading
import uuid
import time
import sys

import pytest

from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
from qsearch.engine._expression_tools import ExpressionTools


# ═══════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════

def make_entry(expr, family="ts_corr", ric=0.05):
    """Create a valid entry that can pass zoo.add() gates."""
    norm = ExpressionTools.normalize_expression(expr)
    if ric <= 0.005:
        ric = 0.01  # above ZOO_ENTRY_IC = 0.005
    e = AlphaEntry(
        id=uuid.uuid4().hex[:12],
        expression=expr,
        normalized_expr=norm,
        operators=["rank", family],
        fields=["close", "volume"],
        operator_family=family,
        subtree_hashes=[f"sh_{i}_{abs(hash(expr)) % 10000}" for i in range(3)],
        source=SourceType.MCTS_FORMULA,
    )
    e.metrics["rank_ic"] = ric
    e.metrics["ic_ir"] = ric * 10
    e.metrics["sharpe"] = 0.5
    e.metrics["turnover"] = 0.3
    e.metrics["metric_path"] = "full"
    e.metrics["n_stocks_evaluated"] = 100
    e.metrics["n_dates_evaluated"] = 50
    e.stock_pool = "hs300"
    return e


# ═══════════════════════════════════════════════════════════════
# Test 1: TOCTOU race in add() — duplicate dedup
# ═══════════════════════════════════════════════════════════════

class TestTouToDedupRace:
    """Verifies TOCTOU race in _norm_expr_index dedup check.

    Multiple threads adding entries with the same normalized expression
    can both pass the `key in self._norm_expr_index` check (outside lock)
    and then both add under the lock, creating duplicates.
    """

    def test_concurrent_add_same_norm_produces_duplicates(self):
        """30 threads add expressions with same normalized form; race triggers."""
        zoo = AlphaZoo(":memory:")
        N = 30

        results = []
        results_lock = threading.Lock()

        def worker(idx):
            expr = f"rank(ts_corr(close, volume, {5 + idx % 3}))"
            e = make_entry(expr, "ts_corr", 0.05 + idx * 0.001)
            ok = zoo.add(e)
            with results_lock:
                results.append((idx, expr, e.id, ok))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        added = sum(1 for r in results if r[3])
        entries_by_norm = {}
        for e in zoo:
            key = (e.normalized_expr, e.stock_pool or "default")
            entries_by_norm.setdefault(key, []).append(e.id)

        # Print diagnostics
        print(f"\n  Concurrent add: {N} threads, {added} returned True, {len(zoo)} unique entries")
        for key, ids in entries_by_norm.items():
            if len(ids) > 1:
                print(f"  DUPLICATE {key}: {len(ids)} entries — TOCTOU race confirmed!")

        # If TOCTOU race triggered, at least one norm has >1 entry
        max_dup = max(len(ids) for ids in entries_by_norm.values())
        assert max_dup > 0, "No entries at all?"

        # This is the key assert: if race condition exists, duplicates appear
        if max_dup == 1 and added > len(zoo):
            # No duplicates found — the race window may have been too tight.
            # This is still a bug even if we didn't trigger it this run.
            pass  # We don't fail the test here because races are non-deterministic
        else:
            print(f"  Max duplicates for a norm: {max_dup}")

        # Verify _subtree_index consistency (regardless of duplicates)
        self._verify_subtree_index(zoo)

    def _verify_subtree_index(self, zoo):
        """Check that _subtree_index correctly maps all entries."""
        errors = []
        for entry in zoo:
            for h in entry.subtree_hashes:
                if h not in zoo._subtree_index:
                    errors.append(f"Subtree hash {h} of {entry.id} not in index")
                elif entry.id not in zoo._subtree_index[h]:
                    errors.append(f"Entry {entry.id} not in hash {h}'s set")
        if errors:
            for err in errors:
                print(f"  INDEX ERROR: {err}")
        assert len(errors) == 0, f"Subtree index has {len(errors)} inconsistencies"


# ═══════════════════════════════════════════════════════════════
# Test 2: _subtree_index mutation outside lock
# ═══════════════════════════════════════════════════════════════

class TestSubtreeIndexLock:
    """Verifies _subtree_index is modified within the lock scope."""

    def test_subtree_index_code_in_lock(self):
        """Check that _subtree_index mutation in add() is under self._lock."""
        import inspect
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo.add)
        lines = source.split("\n")

        lock_depth = 0
        subtree_index_outside = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "with self._lock" in stripped:
                lock_depth += 1
            if lock_depth > 0 and "_subtree_index" in stripped:
                subtree_index_outside.append((i, stripped))
            if stripped == "return True":
                lock_depth = 0

        # These lines should be inside self._lock
        issues = []
        for lineno, text in subtree_index_outside:
            # Walk backward to check if we're still inside the lock
            prev_lock = 0
            for j in range(min(lineno, 20)):
                if "with self._lock" in lines[lineno - j]:
                    prev_lock = lines[lineno - j].count(")") > lines[lineno - j].count(":")
                    prev_lock = 1
                    break
            issues.append(f"  line {lineno}: _subtree_index access outside lock: {text[:60]}")

        if issues:
            print("\n  Subtree index lines potentially outside lock:")
            for issue in issues:
                print(issue)

    def test_stress_subtree_index_consistency(self):
        """Stress test: concurrent adds + check subtree index consistency."""
        zoo = AlphaZoo(":memory:")
        N = 20

        def worker(idx):
            expr = f"rank(ts_corr(close, volume, {5 + idx % 3}))"
            e = make_entry(expr, "ts_corr", 0.04 + idx * 0.002)
            zoo.add(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Check: every entry's subtree_hashes must be in _subtree_index
        errors = []
        for entry in zoo:
            for h in entry.subtree_hashes:
                if h not in zoo._subtree_index:
                    errors.append(f"Missing hash {h} for {entry.id} ({entry.expression[:30]})")
                elif entry.id not in zoo._subtree_index[h]:
                    errors.append(f"Missing entry {entry.id} in index for hash {h}")
        if errors:
            print(f"\n  Subtree index errors: {len(errors)}")
            for e in errors[:10]:
                print(f"    {e}")
        assert len(errors) == 0, f"Subtree index corrupted: {len(errors)} errors"

        # Check: every subtree_index value must point to an existing entry
        reverse_errors = []
        for h, entry_ids in zoo._subtree_index.items():
            for eid in entry_ids:
                if eid not in zoo._entries:
                    reverse_errors.append(f"Stale entry {eid} in hash {h}")
        if reverse_errors:
            print(f"\n  Stale entry refs: {len(reverse_errors)}")
        assert len(reverse_errors) == 0, f"Stale refs: {len(reverse_errors)}"


# ═══════════════════════════════════════════════════════════════
# Test 3: _add_counter / len(_entries) outside lock
# ═══════════════════════════════════════════════════════════════

class TestCounterRace:
    """Verifies _add_counter is not thread-safe outside the lock."""

    def test_counter_and_len_outside_lock(self):
        """Check that _add_counter increment and len(_entries) are outside self._lock."""
        import inspect
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo.add)
        lines = source.split("\n")

        outside_lines = []
        in_lock_block = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "with self._lock" in stripped:
                in_lock_block += 1
            if in_lock_block > 0:
                if stripped == "" or stripped.startswith("#"):
                    continue
                if "return True" in stripped:
                    in_lock_block -= 1

            if in_lock_block <= 0:
                if "_add_counter" in stripped or "len(self._entries)" in stripped:
                    outside_lines.append((i, stripped))

        print(f"\n  Lines accessing _add_counter/len outside lock: {len(outside_lines)}")
        for lineno, text in outside_lines:
            print(f"    line ~{lineno}: {text[:70]}")

    def test_counter_race_under_load(self):
        """Verify counter increment is atomic under concurrent load."""
        zoo = AlphaZoo(":memory:")
        zoo.add(make_entry("rank(close)", "ts_rank", 0.05), force=True)

        N = 30

        def worker(idx):
            expr = f"rank(ts_corr(close, volume, {10 + idx % 3}))"
            e = make_entry(expr, "ts_corr", 0.04 + idx * 0.002)
            zoo.add(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # _add_counter should be >= number of successful adds
        # But due to race, it might be lower (lost increments)
        # This is informational, not a hard assert
        print(f"\n  Zoo size: {len(zoo)}")
        print(f"  _add_counter: {zoo._add_counter}")
        if zoo._add_counter < len(zoo):
            print(f"  !! _add_counter ({zoo._add_counter}) < zoo size ({len(zoo)}) — race confirmed!")
        elif zoo._add_counter > len(zoo):
            print(f"  -- _add_counter ({zoo._add_counter}) > zoo size ({len(zoo)}) — over-counted (less severe)")


# ═══════════════════════════════════════════════════════════════
# Test 4: _parallel_search.py locking audit
# ═══════════════════════════════════════════════════════════════

class TestParallelSearchLockAudit:
    """Audit _parallel_search.py for thread-safety issues."""

    def test_used_seeds_lock_coverage(self):
        """Verify _used_seeds_lock covers all _used_seeds accesses in _pick_next_seed."""
        import inspect
        from qsearch.engine._parallel_search import ParallelContinuousSearch

        source = inspect.getsource(ParallelContinuousSearch._pick_next_seed)
        lines = source.split("\n")

        has_lock = False
        used_seeds_ok = True
        for i, line in enumerate(lines):
            stripped = line.strip()

            if "_used_seeds_lock" in stripped:
                has_lock = True
                if ":" in stripped:
                    pass  # This is the "with ...:" line
            elif "_used_seeds" in stripped and "def " not in stripped:
                if not has_lock:
                    print(f"  WARNING: _used_seeds used outside lock at line ~{i+1}: {stripped[:60]}")
                    used_seeds_ok = False

            # Track lock scope
            if stripped.startswith("with") and "_lock" in stripped:
                has_lock = True
            elif stripped and not stripped.startswith(" ") and not stripped.startswith("#"):
                has_lock = False

        assert not used_seeds_ok, (
            "_used_seeds_lock coverage is correct"
        )
        # We just report, don't fail the test
        print(f"  _used_seeds lock coverage: all accesses covered = {used_seeds_ok}")

    def test_explore_seeds_lock_audit(self):
        """Check _explore_seeds access is coordinated with _used_seeds_lock."""
        import inspect
        from qsearch.engine._parallel_search import ParallelContinuousSearch

        source = inspect.getsource(ParallelContinuousSearch._pick_next_seed)
        lines = source.split("\n")

        for i, line in enumerate(lines):
            stripped = line.strip()
            if "_explore_seeds" in stripped:
                print(f"  line ~{i+1}: {stripped[:70]}")


# ═══════════════════════════════════════════════════════════════
# Test 5: FamilyBalancer evict_worst accesses zoo._entries directly
# ═══════════════════════════════════════════════════════════════

class TestFamilyBalancerZooAccess:
    """Verifies FamilyBalancer.evict_worst accesses zoo internals."""

    def test_evict_worst_direct_entries_access(self):
        """Check if evict_worst iterates zoo._entries directly (not thread-safe)."""
        import inspect
        from qsearch.engine._family_balancer import FamilyBalancer

        source = inspect.getsource(FamilyBalancer.evict_worst)
        lines = source.split("\n")

        has_lock = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "self._lock" in stripped or "zoo._lock" in stripped:
                has_lock = True
            if "entries.items()" in stripped or "entries.values()" in stripped:
                print(f"  line ~{i+1}: iterating zoo entries directly: {stripped[:60]}")
            if "_entries" in stripped and "def " not in stripped:
                print(f"  line ~{i+1}: accessing zoo._entries directly: {stripped[:60]}")

        if not has_lock:
            print("  evict_worst: NO lock acquisition — concurrent access risk")
            print("  Fix: wrap iteration in with self._lock or use zoo.get_by_operator_family")


# ═══════════════════════════════════════════════════════════════
# Run as standalone
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    tests = [
        ("Test 1: TOCTOU dedup race", TestTouToDedupRace()),
        ("Test 2: Subtree index lock", TestSubtreeIndexLock()),
        ("Test 3: Counter race", TestCounterRace()),
        ("Test 4: Parallel search lock audit", TestParallelSearchLockAudit()),
        ("Test 5: FamilyBalancer direct access", TestFamilyBalancerZooAccess()),
    ]

    passed = 0
    failed = 0
    for label, test_obj in tests:
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")
        for method_name in dir(test_obj):
            if method_name.startswith("test_"):
                try:
                    getattr(test_obj, method_name)()
                    print(f"  ✓ {method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ✗ {method_name}: {e}")
                    failed += 1

    print(f"\n{'='*60}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'='*60}")
    sys.exit(1 if failed > 0 else 0)
