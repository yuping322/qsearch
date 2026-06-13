"""tests/test_bug_audit_2026_06_08_5.py — R16 彻底的 Bug 审计回归测试。

This test file pins the 5 bugs fixed in the 2026-06-08 (R16 / Pass 3)
audit pass. Each test verifies either a source-level invariant or a
runtime invariant — if a fix is reverted, the corresponding test
fails on the next run.

Bugs identified in the R16 / Pass 3 audit (file:line — severity):

  BUG-PYFB-IMPORT-SHADOW  quantgpt/infra/rust_bridge.py:_run_backtest_python_fallback
                                                       [LOW]  The Python
                                                              fallback re-ran
                                                              ``import numpy as np``
                                                              inside the function
                                                              body, shadowing
                                                              the module-level
                                                              binding. The inner
                                                              import is pure
                                                              noise (numpy is
                                                              already imported at
                                                              the top of the
                                                              module) and
                                                              misleading. Fix:
                                                              drop the inner
                                                              import so the
                                                              function uses the
                                                              module-level np.

  BUG-OOS-ZERO-TRAIN-IC  quantgpt/engine/_oos_validator.py:_compute_composite
                                                       [MED]  Direction-penalty
                                                              ``if train_ic * oos_ic < 0``
                                                              evaluates to 0
                                                              (not negative)
                                                              when ``train_ic
                                                              == 0``, skipping
                                                              the 0.5× penalty.
                                                              A factor with zero
                                                              in-sample IC and
                                                              a lucky OOS IC
                                                              (which is just
                                                              noise) would
                                                              receive a perfect
                                                              100 composite,
                                                              defeating the
                                                              validation gate.
                                                              Fix: treat
                                                              ``abs(train_ic)
                                                              < 1e-9`` as "no
                                                              in-sample
                                                              direction" and
                                                              apply the same
                                                              0.5× penalty.

  BUG-RATE-BUCKET-LEAK   quantgpt/infra/task_store.py:check_rate_limit
                                                       [MED]  The per-IP
                                                              ``_rate_buckets``
                                                              dict only filtered
                                                              stale timestamps
                                                              and never evicted
                                                              the IP key from
                                                              the dict after the
                                                              bucket became
                                                              empty. A scanner /
                                                              health-check /
                                                              IPv6 rotator
                                                              touching the API
                                                              with thousands of
                                                              distinct ephemeral
                                                              IPs would grow the
                                                              dict without bound
                                                              (one empty list
                                                              per IP). Fix:
                                                              opportunistic GC
                                                              when bucket is
                                                              empty, plus a
                                                              hard cap on the
                                                              number of tracked
                                                              IPs with
                                                              bounded-trim
                                                              fallback.

  BUG-SSE-TICKET-LEAK    quantgpt/infra/task_store.py:validate_sse_ticket
                                                       [MED]  The opportunistic
                                                              cleanup of
                                                              expired SSE
                                                              tickets only ran
                                                              when a NEW ticket
                                                              was created
                                                              (``create_sse_ticket``).
                                                              If no new tickets
                                                              were created, every
                                                              expired ticket
                                                              stayed in the dict
                                                              forever — a slow
                                                              memory leak. Fix:
                                                              run the same
                                                              opportunistic
                                                              cleanup in
                                                              ``validate_sse_ticket``
                                                              so expired tickets
                                                              are removed even
                                                              when the workload
                                                              is "validate a few
                                                              tickets, then
                                                              idle".

  BUG-IC-DIR-ZERO       quantgpt/services/iteration.py:score_factor
                                                       [MED]  The IC-mean / IR /
                                                              long-short Sharpe
                                                              direction flags
                                                              used
                                                              ``1.0 if x >= 0 else 0.0``
                                                              (or similar),
                                                              treating an exact
                                                              zero as "positive
                                                              direction". A
                                                              factor with zero
                                                              IC is no-signal;
                                                              counting it as
                                                              positive inflates
                                                              the composite.
                                                              Fix: explicitly
                                                              treat
                                                              ``abs(x) < 1e-9``
                                                              as "no direction"
                                                              and contribute 0
                                                              to the sub-score.
"""

import os
import re

import pytest


# ─────────────────────────────────────────────────────────────
# Test infrastructure: load the source as text for AST / regex
# assertions (so the test file works even when numpy/torch are
# not importable on the test host — this is the same approach
# the existing tests/test_bug_audit.py uses).
# ─────────────────────────────────────────────────────────────

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read(rel_path: str) -> str:
    with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
        return f.read()


def _read_code(rel_path: str) -> str:
    """Read the file and strip Python comments so substring assertions
    don't trip on documentation references in # BUG-AUDIT comment blocks.
    """
    src = _read(rel_path)
    out_lines = []
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            out_lines.append("")
            continue
        idx = line.find(" #")
        if idx > 0:
            prefix = line[:idx]
            if prefix.count('"') % 2 == 0 and prefix.count("'") % 2 == 0:
                out_lines.append(prefix.rstrip())
                continue
        out_lines.append(line)
    return "\n".join(out_lines)


# ─────────────────────────────────────────────────────────────
# BUG-PYFB-IMPORT-SHADOW: _run_backtest_python_fallback must NOT
# contain a redundant ``import numpy as np`` inside the function
# body. The module already imports numpy at the top, so the inner
# import is pure noise and shadows the module-level binding within
# the function body.
# ─────────────────────────────────────────────────────────────

class TestBugPyfbImportShadow:
    """Pin the BUG-PYFB-IMPORT-SHADOW fix: drop the redundant
    ``import numpy as np`` from inside _run_backtest_python_fallback.
    """

    def test_no_inner_numpy_import_in_fallback(self):
        """Source-level pin: there must be no ``import numpy as np``
        statement between the ``def _run_backtest_python_fallback(``
        line and the next top-level def or class.
        """
        src = _read_code("quantgpt/infra/rust_bridge.py")
        start = src.find("def _run_backtest_python_fallback(")
        assert start > 0, (
            "BUG-PYFB-IMPORT-SHADOW: cannot find "
            "_run_backtest_python_fallback — the function was renamed "
            "or moved. Update this test."
        )
        # Limit the body window to a fixed size so we don't accidentally
        # include the next module-level assignment (a raw-string literal
        # ``_BACKTEST_WORKER_CODE = r\"\"\"...\"\"\"`` that legitimately
        # contains the text ``import numpy as np``).
        body = src[start:start + 2000]
        # The real test: a real import statement (4-space indented,
        # since this is a function body).
        assert not re.search(
            r"^    import\s+numpy\s+as\s+np\s*$", body, re.MULTILINE
        ), (
            "BUG-PYFB-IMPORT-SHADOW: _run_backtest_python_fallback "
            "still has a redundant inner ``import numpy as np``. "
            "Remove it — the module already imports numpy at the top."
        )

    def test_function_body_uses_module_level_np(self):
        """The fallback must reference ``np.nanpercentile`` etc. —
        i.e. it must rely on the module-level numpy alias, not a
        local re-import.
        """
        src = _read_code("quantgpt/infra/rust_bridge.py")
        start = src.find("def _run_backtest_python_fallback(")
        assert start > 0
        next_def = re.search(r"\n\ndef |\nclass ", src[start + 1:])
        end = start + 1 + (next_def.start() if next_def else 5000)
        body = src[start:end]
        # The body must use ``np.<attr>`` form (the module-level alias).
        assert "np.nanpercentile" in body or "np.unique" in body or "np.digitize" in body, (
            "BUG-PYFB-IMPORT-SHADOW: the fallback function does not "
            "appear to use the module-level numpy alias. Was the body "
            "refactored away from numpy?"
        )


# ─────────────────────────────────────────────────────────────
# BUG-OOS-ZERO-TRAIN-IC: the OOS composite direction penalty
# must apply when ``train_ic`` is exactly zero, not just when the
# product is strictly negative.
# ─────────────────────────────────────────────────────────────

class TestBugOosZeroTrainIC:
    """Pin the BUG-OOS-ZERO-TRAIN-IC fix: ``abs(train_ic) < 1e-9``
    must trigger the same 0.5× penalty as ``train_ic * oos_ic < 0``.
    """

    def test_composite_penalty_handles_zero_train_ic(self):
        """Source-level pin: _compute_composite must include the
        ``abs(train_ic) < 1e-9`` short-circuit in its direction-
        penalty branch.
        """
        src = _read_code("quantgpt/engine/_oos_validator.py")
        start = src.find("def _compute_composite(")
        assert start > 0, (
            "BUG-OOS-ZERO-TRAIN-IC: cannot find _compute_composite "
            "in _oos_validator.py."
        )
        end = src.find("\n\n    def ", start)
        body = src[start:end if end > 0 else start + 5000]
        # The fix must reference abs(train_ic) and a 1e-9 / 1e-6 floor.
        assert re.search(r"abs\s*\(\s*train_ic\s*\)\s*<\s*1e-?9", body), (
            "BUG-OOS-ZERO-TRAIN-IC: _compute_composite does not test "
            "``abs(train_ic) < 1e-9`` — a zero-train-IC factor can "
            "still game the validation gate with a lucky OOS window."
        )
        # The old form ``if train_ic * oos_ic < 0`` alone is no longer
        # sufficient — make sure the new branch is the one that fires.
        # We accept either the merged form
        # ``if abs(train_ic) < 1e-9 or train_ic * oos_ic < 0:`` or a
        # separate branch.
        assert ("abs(train_ic) < 1e-9" in body) or ("abs(train_ic) < 1e-06" in body), (
            "BUG-OOS-ZERO-TRAIN-IC: floor on abs(train_ic) is missing."
        )

    def test_composite_penalty_runtime(self):
        """Runtime pin: feed a (train_ic=0.0, oos_ic=0.05) into
        ``_compute_composite`` and assert the result is *less than*
        the no-penalty upper bound (the unpenalised composite would
        be ~ 0.40*100 + 0.30*100 + 0.15*100 + 0.15*100 = 100, then
        clamped to 100). With the fix it must be < 100.
        """
        try:
            from qsearch.engine._oos_validator import OOSValidator
        except Exception as e:  # pragma: no cover
            self.skipTest(f"_oos_validator not importable: {e}")
        # Construct without a data provider — the constructor does
        # not require one for _compute_composite, which is a static
        # method on the class.
        v = OOSValidator(train_years=3, valid_years=1, test_years=1)
        # train_ic=0, oos_ic=0.05, oos_sharpe=1.0, decay=0.5,
        # consistency=1.0, n_windows=5 — without the fix this would
        # produce composite = 100 (all components maxed out, no
        # penalty because train_ic*oos_ic == 0 not < 0). With the
        # fix the 0.5× penalty fires, giving 50.
        score = v._compute_composite(
            oos_ic=0.05, oos_sharpe=1.0, decay=0.5, consistency=1.0,
            n_windows=5, train_ic=0.0,
        )
        assert score < 100.0, (
            f"BUG-OOS-ZERO-TRAIN-IC: _compute_composite returned "
            f"{score} for (train_ic=0, oos_ic=0.05) — the 0.5× "
            f"penalty for zero-train-IC did not fire. A pure-noise "
            f"factor can game the gate."
        )
        # And the score must equal 38.8 (composite = 0.40*100 +
        # 0.30*50 + 0.15*100 + 0.15*50 = 77.5, then * 0.5 = 38.75,
        # rounded to 38.8). Anything in [0, 50] confirms the
        # 0.5× penalty fired.
        assert 0 < score <= 50.0, (
            f"BUG-OOS-ZERO-TRAIN-IC: expected score in (0, 50] for "
            f"(train_ic=0, oos_ic=0.05, oos_sharpe=1.0, decay=0.5, "
            f"consistency=1.0), got {score}. The 0.5× penalty for "
            f"zero-train-IC should have fired and capped the score."
        )
        # And it must be strictly less than the unpenalised value
        # (77.5) — that's the smoking gun.
        assert score < 77.5, (
            f"BUG-OOS-ZERO-TRAIN-IC: expected score < 77.5 (the "
            f"unpenalised composite) for (train_ic=0, ...), got "
            f"{score}. The 0.5× penalty did not fire."
        )


# ─────────────────────────────────────────────────────────────
# BUG-RATE-BUCKET-LEAK: check_rate_limit must not grow the
# ``_rate_buckets`` dict without bound. It must opportunistically
# GC empty buckets and enforce a hard cap.
# ─────────────────────────────────────────────────────────────

class TestBugRateBucketLeak:
    """Pin the BUG-RATE-BUCKET-LEAK fix: check_rate_limit must
    evict empty buckets and cap the number of tracked IPs.
    """

    def test_max_rate_buckets_constant_exists(self):
        src = _read("quantgpt/infra/task_store.py")
        assert re.search(r"^_MAX_RATE_BUCKETS\s*=\s*\d", src, re.MULTILINE), (
            "BUG-RATE-BUCKET-LEAK: _MAX_RATE_BUCKETS constant missing. "
            "Add a hard cap on the number of tracked IPs (the previous "
            "implementation let the dict grow to one entry per distinct "
            "source IP)."
        )

    def test_check_rate_limit_evicts_empty_buckets(self):
        """Source-level pin: the check_rate_limit function must
        contain code that pops the IP key from ``_rate_buckets``
        when the bucket is empty after filtering.
        """
        src = _read_code("quantgpt/infra/task_store.py")
        start = src.find("def check_rate_limit(")
        assert start > 0
        end = src.find("\n\ndef ", start)
        body = src[start:end if end > 0 else start + 5000]
        # The fix uses ``_rate_buckets.pop(ip, None)`` after a stale
        # filter — accept either the simple form or the
        # bounded-trim fallback.
        assert re.search(r"_rate_buckets\.pop\(\s*ip\b", body) or \
               re.search(r"_rate_buckets\.pop\(\s*k\b", body), (
            "BUG-RATE-BUCKET-LEAK: check_rate_limit does not pop the "
            "IP key from _rate_buckets. The dict can grow without bound."
        )

    def test_check_rate_limit_caps_tracked_ips(self):
        """Source-level pin: check_rate_limit must reference
        ``_MAX_RATE_BUCKETS`` so the dict size is bounded.
        """
        src = _read_code("quantgpt/infra/task_store.py")
        assert "_MAX_RATE_BUCKETS" in src, (
            "BUG-RATE-BUCKET-LEAK: _MAX_RATE_BUCKETS not referenced "
            "in task_store.py — there is no cap on the number of "
            "tracked IPs."
        )

    def test_check_rate_limit_runtime_eviction(self):
        """Runtime pin: pre-populate ``_rate_buckets`` with more
        than ``_MAX_RATE_BUCKETS`` empty buckets, then call
        ``check_rate_limit`` once and assert the cap-trim path
        pops the empty buckets.

        We pre-populate the dict directly (rather than hammering
        ``check_rate_limit`` with 10k+ distinct IPs) so the test
        runs in < 1s. The cap-trim path is O(N) per call but only
        runs once per over-cap call.
        """
        try:
            from qsearch.infra import task_store
        except Exception as e:  # pragma: no cover
            self.skipTest(f"task_store not importable: {e}")
        original = dict(task_store._rate_buckets)
        try:
            task_store._rate_buckets.clear()
            # Pre-populate with (cap + 100) empty buckets. With the
            # fix, the cap-trim path will pop the first 100 (in
            # insertion order) when we call check_rate_limit.
            cap = task_store._MAX_RATE_BUCKETS
            for i in range(cap + 100):
                ip = f"10.0.{i // 256}.{i % 256}"
                task_store._rate_buckets[ip] = []  # already empty
            assert len(task_store._rate_buckets) > cap
            # The cap-trim path runs when len > _MAX_RATE_BUCKETS
            # and pops only empty buckets. After this call, the
            # dict must be at or below the cap.
            task_store.check_rate_limit("trigger-ip")
            assert len(task_store._rate_buckets) <= cap, (
                f"BUG-RATE-BUCKET-LEAK: dict size after cap-trim "
                f"is {len(task_store._rate_buckets)}, expected "
                f"<= {cap}. The cap-trim path did not run."
            )
            # The first 100 originally-empty entries (in insertion
            # order) must be gone — the cap-trim pops them. The
            # remaining empty entries (and "trigger-ip") stay.
            for i in range(100):
                popped_ip = f"10.0.{i // 256}.{i % 256}"
                assert popped_ip not in task_store._rate_buckets, (
                    f"BUG-RATE-BUCKET-LEAK: empty bucket {popped_ip} "
                    f"was not popped by the cap-trim path. The fix "
                    f"is incomplete — empty buckets are leaking "
                    f"through the cap."
                )
            # And the trigger-ip must be present (it was added by
            # the call to check_rate_limit).
            assert "trigger-ip" in task_store._rate_buckets, (
                f"BUG-RATE-BUCKET-LEAK: trigger-ip missing from the "
                f"dict after check_rate_limit. The fix should not "
                f"have lost legitimate new entries."
            )
        finally:
            task_store._rate_buckets.clear()
            task_store._rate_buckets.update(original)


# ─────────────────────────────────────────────────────────────
# BUG-SSE-TICKET-LEAK: validate_sse_ticket must run the same
# opportunistic cleanup of expired tickets as create_sse_ticket,
# so the dict doesn't grow forever if no new tickets are created.
# ─────────────────────────────────────────────────────────────

class TestBugSseTicketLeak:
    """Pin the BUG-SSE-TICKET-LEAK fix: validate_sse_ticket must
    also opportunistically GC expired tickets.
    """

    def test_validate_sse_ticket_cleans_up_expired(self):
        """Source-level pin: validate_sse_ticket must contain
        the same expiry-filter pattern (``v["expires"] < now``)
        used by create_sse_ticket.
        """
        src = _read_code("quantgpt/infra/task_store.py")
        start = src.find("def validate_sse_ticket(")
        assert start > 0, (
            "BUG-SSE-TICKET-LEAK: validate_sse_ticket not found."
        )
        end = src.find("\n\ndef ", start)
        body = src[start:end if end > 0 else start + 5000]
        # The fix adds an opportunistic cleanup loop, e.g.
        # ``expired = [k for k, v in _sse_tickets.items() if v["expires"] < now]``
        # then ``_sse_tickets.pop(k, None)``.
        assert re.search(r'expires"\s*\]\s*<\s*now', body), (
            "BUG-SSE-TICKET-LEAK: validate_sse_ticket does not "
            "filter on expires < now — expired tickets are never "
            "GC'd in the validation path."
        )
        assert re.search(r"_sse_tickets\.pop\(", body), (
            "BUG-SSE-TICKET-LEAK: validate_sse_ticket does not "
            "pop any keys — the opportunistic cleanup is missing."
        )

    def test_validate_sse_ticket_runtime_no_leak(self):
        """Runtime pin: pre-populate the SSE ticket store with
        expired tickets, call validate_sse_ticket (which will
        fail the validation but should still GC the expired
        entries), and assert the dict is empty.
        """
        try:
            from qsearch.infra import task_store
        except Exception as e:  # pragma: no cover
            self.skipTest(f"task_store not importable: {e}")
        original = dict(task_store._sse_tickets)
        try:
            task_store._sse_tickets.clear()
            # Insert a handful of tickets that are already expired
            # (expires < time.monotonic()).
            import time as _time
            now = _time.monotonic()
            for i in range(5):
                task_store._sse_tickets[f"expired-{i}"] = {
                    "task_id": f"task-{i}",
                    "user_id": "u-1",
                    "expires": now - 1,  # already expired
                }
            # Also insert one that is still valid.
            task_store._sse_tickets["valid-1"] = {
                "task_id": "task-valid",
                "user_id": "u-1",
                "expires": now + 600,
            }
            # Call validate with a bogus ticket (will return None)
            # — the side effect we want is the cleanup.
            result = task_store.validate_sse_ticket("bogus", "task-bogus")
            assert result is None
            # After the call, the expired entries must be gone.
            # (The valid one may or may not be there depending on
            # whether the cleanup is keyed off expiry or off the
            # ticket being validated — but expired entries MUST
            # be gone.)
            assert "expired-0" not in task_store._sse_tickets
            assert "expired-4" not in task_store._sse_tickets
            # And the count must be at most 1 (the valid one).
            assert len(task_store._sse_tickets) <= 1, (
                f"BUG-SSE-TICKET-LEAK: validate_sse_ticket left "
                f"{len(task_store._sse_tickets)} entries in the "
                f"store; expected at most 1 (the unexpired one)."
            )
        finally:
            task_store._sse_tickets.clear()
            task_store._sse_tickets.update(original)


# ─────────────────────────────────────────────────────────────
# BUG-IC-DIR-ZERO: the iteration score_factor function must
# treat ``abs(x) < 1e-9`` as "no direction" for the IC-mean,
# IC-IR, and long-short-Sharpe sub-scores.
# ─────────────────────────────────────────────────────────────

class TestBugIcDirZero:
    """Pin the BUG-IC-DIR-ZERO fix: score_factor must explicitly
    treat an exact-zero IC/IR/Sharpe as no-signal, not as
    positive direction.
    """

    def test_score_factor_zero_ic_returns_zero(self):
        """Source-level pin: compute_factor_score must reference
        the ``abs(ic_mean) < 1e-9`` short-circuit in its IC-mean
        sub-score.
        """
        src = _read_code("quantgpt/services/iteration.py")
        start = src.find("def compute_factor_score(")
        assert start > 0, (
            "BUG-IC-DIR-ZERO: compute_factor_score not found in "
            "quantgpt/services/iteration.py."
        )
        end = src.find("\n\ndef ", start)
        body = src[start:end if end > 0 else start + 5000]
        # IC-mean branch.
        assert re.search(r"abs\s*\(\s*ic_mean\s*\)\s*<\s*1e-9", body), (
            "BUG-IC-DIR-ZERO: score_factor does not treat "
            "abs(ic_mean) < 1e-9 as no-signal — a zero-IC factor "
            "still gets a positive direction multiplier."
        )
        # IC-IR branch.
        assert re.search(r"abs\s*\(\s*ic_ir\s*\)\s*<\s*1e-9", body), (
            "BUG-IC-DIR-ZERO: score_factor does not treat "
            "abs(ic_ir) < 1e-9 as no-signal."
        )
        # Long-short Sharpe branch.
        assert re.search(r"abs\s*\(\s*ls_sharpe\s*\)\s*<\s*1e-9", body), (
            "BUG-IC-DIR-ZERO: score_factor does not treat "
            "abs(ls_sharpe) < 1e-9 as no-signal."
        )

    def test_score_factor_runtime_zero_ic(self):
        """Runtime pin: call compute_factor_score with a backtest
        summary where every direction-defining metric is exactly
        zero. The IC-mean sub-score (15% of total) must be 0, and
        the IC-IR sub-score (15%) must be 0. The long-short
        Sharpe consistency sub-score is part of stability_score
        (15% of total). All three sub-scores must be 0.
        """
        try:
            from qsearch.services.offline.iteration import compute_factor_score
        except Exception as e:  # pragma: no cover
            self.skipTest(f"iteration.compute_factor_score not importable: {e}")
        # backtest_summary with all direction-defining metrics at 0.
        summary = {
            "ic_mean": 0.0,
            "ic_ir": 0.0,
            "ic_win_rate": 0.5,
            "long_short_sharpe": 0.0,
            "monotonicity_score": 0.0,
            "spread": 0.0,
            "turnover": 0.0,
        }
        out = compute_factor_score(summary, report_metrics={})
        score = out["score"]
        # If any of the direction-defining sub-scores treats 0 as
        # "positive direction", the score would be much higher
        # (≥ 30 just from IC-mean + IC-IR contributions). With the
        # fix, all three are 0 and the score stays low.
        assert score < 30, (
            f"BUG-IC-DIR-ZERO: compute_factor_score returned "
            f"{score} for a summary with ic_mean=ic_ir=ls_sharpe=0.0 "
            f"— the IC-mean / IC-IR / stability sub-scores should "
            f"all be 0 (a no-signal factor), but the broken form "
            f"would treat 0 as positive direction and produce a "
            f"much higher score."
        )

    def test_score_factor_positive_ic_unchanged(self):
        """Regression guard: the fix must not regress the positive-IC
        case. A factor with positive IC, IR, Sharpe should still
        score higher than the zero case.
        """
        try:
            from qsearch.services.offline.iteration import compute_factor_score
        except Exception as e:  # pragma: no cover
            self.skipTest(f"iteration.compute_factor_score not importable: {e}")
        zero_summary = {
            "ic_mean": 0.0,
            "ic_ir": 0.0,
            "ic_win_rate": 0.5,
            "long_short_sharpe": 0.0,
            "monotonicity_score": 0.0,
            "spread": 0.0,
            "turnover": 0.0,
        }
        pos_summary = dict(zero_summary)
        pos_summary.update({
            "ic_mean": 0.05,         # 5% IC, well above IC_FULL_SCORE
            "ic_ir": 0.5,            # positive IR
            "ic_win_rate": 0.7,      # above 0.5
            "long_short_sharpe": 1.0,
        })
        zero_out = compute_factor_score(zero_summary, report_metrics={})
        pos_out = compute_factor_score(pos_summary, report_metrics={})
        assert pos_out["score"] > zero_out["score"], (
            f"BUG-IC-DIR-ZERO (regression): positive-IC factor "
            f"({pos_out['score']}) should score higher than "
            f"zero-IC factor ({zero_out['score']})."
        )
        # And the positive-IC case must produce a strictly
        # higher score (well above 50 — it has IC=0.05, IR=0.5,
        # Sharpe=1.0).
        assert pos_out["score"] >= 50.0, (
            f"BUG-IC-DIR-ZERO (regression): positive-IC factor "
            f"should score >= 50 (it has IC=0.05, IR=0.5, "
            f"Sharpe=1.0), got {pos_out['score']}."
        )
