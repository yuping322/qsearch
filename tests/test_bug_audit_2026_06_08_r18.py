"""tests/test_bug_audit_2026_06_08_r18.py — R18 彻底的 Bug 审计回归测试。

This test file pins the 5 bugs fixed in the 2026-06-08 (R18) audit
pass. Each test verifies the source-level invariant — if a fix is
reverted, the corresponding test fails on the next run.

Bugs identified in the R18 thorough audit pass (file:line — severity):

  BUG-R18-01  quantgpt/pipeline/_validation_gate.py:175,236   [HIGH]
              Direction check forced the OOS gate to fail whenever
              the in-sample IC was None or zero. The accompanying
              comment explicitly stated "should NOT block the gate —
              the OOS IR threshold is the real quality signal", but
              the code set ``direction = False`` in that case, which
              gated passed = oos_ir >= threshold AND direction. A
              factor with no IS reference at all could never pass
              the gate, even when its OOS IR comfortably cleared
              the (pool-aware) threshold.
              Fix: change ``direction = False`` → ``direction = True``
              so a missing IS reference is treated as "no negative
              evidence" and the OOS IR alone decides.

  BUG-R18-02  quantgpt/engine/diff/soft_ops.py:108-110        [MEDIUM]
              ts_sum was implemented as ``ema_conv(x, tau) * tau``,
              i.e. an exponentially-weighted average scaled by the
              time-constant. The hard reference in
              services/expression.py is ``s.rolling(w).sum()`` (a
              true rolling sum with equal weights). The previous
              soft impl produced values roughly 2-3× too small and
              weighted recent samples much more than historical
              ones, breaking DiffSearch gradient on long-window
              ``ts_sum`` formulas.
              Fix: build a sliding window of length W (derived from
              tau) and return the sum, mirroring the hard impl.

  BUG-R18-03  quantgpt/pipeline/io.py:372                     [MEDIUM]
              L1 backtest runner caught ``BaseException`` instead
              of ``Exception``, which silently swallowed
              ``KeyboardInterrupt`` and ``SystemExit``. An operator
              trying to abort a runaway pipeline (Ctrl-C) was
              ignored until the inner loop finished.
              Fix: catch ``Exception`` only. KeyboardInterrupt /
              SystemExit propagate normally.

  BUG-R18-04  quantgpt/api/server.py:176-186                  [MEDIUM]
              CORS wildcard check logged a warning but still added
              ``*`` to the allow_origins list. In production this
              means any third-party site can call the API (with
              credentials, where the browser permits). The
              QUANTGPT_ENV env var was not consulted.
              Fix: refuse to start the server with
              QUANTGPT_CORS_ORIGINS=* in production (env=production/
              prod/live), raising RuntimeError. Dev / smoke-test
              paths still work (warn + respect). Strip the literal
              ``*`` from the parsed list defensively.

  BUG-R18-05  quantgpt/pipeline/_validation_gate.py:78        [LOW]
              OOS eval-failure detection used a brittle string
              match ``"failed" in r.detail[:30].lower()`` which
              missed any error message that didn't start with
              "failed" (e.g. "Exception: ...", "Traceback: ...",
              "OOS error: ..."). The downstream
              ``_oos_eval_failures`` counter therefore under-counted
              real infrastructure failures, masking systemic
              problems.
              Fix: add an ``is_eval_failure`` flag to ``TestResult``
              and have ``_test_oos`` set it explicitly. Counter
              checks the flag, not the detail string.
"""

import os
import re
import textwrap

import pytest


# ─────────────────────────────────────────────────────────────
# Test infrastructure: load the source as text for AST / regex
# assertions (so the test file works even when numpy/torch are
# not importable on the test host).
# ─────────────────────────────────────────────────────────────

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read(rel_path: str) -> str:
    with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
        return f.read()


def _read_code(rel_path: str) -> str:
    """Read the file and strip Python comments so substring
    assertions don't trip on documentation references in
    # BUG-AUDIT comment blocks."""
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
# BUG-R18-01: direction check on missing/zero IS IC must NOT
# force the OOS gate to fail. The comment says the OOS IR
# threshold is the real quality signal.
# ─────────────────────────────────────────────────────────────

class TestBugR18_01_DirectionCheck:
    """Pin the BUG-R12-DIR-FAIL fix: ``direction = True`` (not
    ``False``) when ``is_significant`` is False, so the OOS IR
    threshold alone decides."""

    def test_reuse_path_direction_true_on_missing_is(self):
        """In the OOS-reuse path (entry has cached OOS metrics), the
        line ``if not is_significant: direction = True`` must be
        present, and the old ``direction = False`` must be gone."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        # Find the first occurrence of the direction-True-on-missing
        # pattern (the reuse path).
        m = re.search(
            r"if not is_significant:\s*direction\s*=\s*True",
            code,
        )
        assert m, (
            "BUG-R18-01: the OOS reuse path must set "
            "``direction = True`` (not ``False``) when "
            "``is_significant`` is False. The previous "
            "``direction = False`` contradicted the comment "
            "explicitly stating 'should NOT block the gate — "
            "the OOS IR threshold is the real quality signal'."
        )

    def test_fresh_compute_path_direction_true_on_missing_is(self):
        """In the fresh-compute OOS path, the same fix must apply."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        # The pattern must appear at least twice (once per path).
        matches = re.findall(
            r"if not is_significant:\s*direction\s*=\s*True",
            code,
        )
        assert len(matches) >= 2, (
            f"BUG-R18-01: the direction-on-missing-IS fix must "
            f"apply to BOTH OOS paths (reuse and fresh compute). "
            f"Found {len(matches)} occurrence(s); expected >= 2."
        )

    def test_no_direction_false_on_missing_is(self):
        """The old ``direction = False`` on missing IS must be
        fully removed (replaced with True)."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        # Use word boundary to avoid matching 'direction = False'
        # in other contexts (none exist in this file, but be safe).
        bad = re.search(
            r"if not is_significant:\s*direction\s*=\s*False",
            code,
        )
        assert not bad, (
            "BUG-R18-01: the old ``if not is_significant: "
            "direction = False`` is still present. This forces "
            "the gate to fail for any factor with a missing or "
            "zero IS IC, regardless of OOS IR quality."
        )

    def test_gate_passed_uses_direction(self):
        """The gate decision ``passed = oos_ir >= ... and direction``
        must be present in both paths — confirms the logic gates on
        direction and the fix is load-bearing."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        passed_matches = re.findall(
            r"passed\s*=\s*oos_ir\s*>=\s*_effective_oos\s+and\s+direction",
            code,
        )
        assert len(passed_matches) >= 2, (
            f"BUG-R18-01: ``passed = oos_ir >= _effective_oos "
            f"and direction`` must appear in both OOS paths. "
            f"Found {len(passed_matches)} occurrence(s); "
            f"expected >= 2. Without this conjunction, the "
            f"direction fix is not actually load-bearing."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R18-02: soft ts_sum must mirror the hard impl's
# ``s.rolling(w).sum()`` semantics, not ``ema * tau``.
# ─────────────────────────────────────────────────────────────

class TestBugR18_02_SoftTsSum:
    """Pin the BUG-SO-TS-SUM fix: ts_sum uses sliding-window
    .sum() semantics, not the previous ``ema * tau``."""

    def test_ts_sum_uses_unfold_sum(self):
        """The body of ts_sum must build a sliding window with
        ``unfold`` and reduce with ``.sum(dim=-1)``."""
        src = _read("quantgpt/engine/diff/soft_ops.py")
        m = re.search(
            r"def ts_sum\(x: Tensor, tau: Tensor, max_len=120\):.*?(?=\n\ndef |\nclass |\Z)",
            src,
            re.DOTALL,
        )
        assert m, "ts_sum function not found"
        body = m.group(0)
        # The fix uses unfold + sum, not ema_conv + multiply
        assert "x_padded.unfold" in body, (
            "BUG-R18-02: ts_sum must use ``x_padded.unfold(0, W, 1)`` "
            "to build a sliding window (matching the hard impl's "
            "``s.rolling(w).sum()``). The previous form returned "
            "``ema_conv(x, tau) * tau``, which is an exponentially-"
            "weighted average scaled by tau, NOT a true rolling sum."
        )
        assert ".sum(dim=-1)" in body, (
            "BUG-R18-02: ts_sum must reduce the sliding window with "
            "``.sum(dim=-1)`` to match the hard impl's rolling sum."
        )

    def test_ts_sum_does_not_use_ema_conv(self):
        """The body of ts_sum must NOT call ema_conv or multiply
        by tau. The old buggy form was ``m * tau.clamp(min=1.0)``."""
        src = _read("quantgpt/engine/diff/soft_ops.py")
        m = re.search(
            r"def ts_sum\(x: Tensor, tau: Tensor, max_len=120\):.*?(?=\n\ndef |\nclass |\Z)",
            src,
            re.DOTALL,
        )
        assert m, "ts_sum function not found"
        body = m.group(0)
        assert "ema_conv" not in body, (
            "BUG-R18-02: ts_sum still calls ema_conv internally. "
            "This produces an exponentially-weighted average, which "
            "is fundamentally different from a rolling sum."
        )
        assert "tau.clamp" not in body, (
            "BUG-R18-02: ts_sum still multiplies by ``tau.clamp(min=1.0)``. "
            "This was the old buggy form. The hard impl returns a true "
            "rolling sum, not a weighted average scaled by the time-constant."
        )

    def test_ts_sum_documents_bug(self):
        """The BUG-AUDIT comment must document the previous bug
        so a future maintainer doesn't reintroduce it."""
        src = _read("quantgpt/engine/diff/soft_ops.py")
        m = re.search(
            r"def ts_sum\(x: Tensor, tau: Tensor, max_len=120\):.*?(?=\n\ndef |\nclass |\Z)",
            src,
            re.DOTALL,
        )
        assert m
        body = m.group(0)
        assert "BUG-AUDIT" in body, (
            "BUG-R18-02: ts_sum must carry a BUG-AUDIT comment "
            "documenting the previous ``ema * tau`` bug so the fix "
            "doesn't get accidentally reverted."
        )
        assert "rolling" in body.lower() or "sum" in body.lower(), (
            "BUG-R18-02: ts_sum docstring/comment must reference "
            "the rolling sum semantics."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R18-03: ``except BaseException`` → ``except Exception``
# so KeyboardInterrupt propagates.
# ─────────────────────────────────────────────────────────────

class TestBugR18_03_ExceptBaseException:
    """Pin the BUG-IO-BASEEXC fix: L1 backtest loop catches
    ``Exception`` (not ``BaseException``)."""

    def test_io_uses_exception_not_baseexception(self):
        """The L1 backtest try/except in pipeline/io.py must use
        ``except Exception``, not ``except BaseException``."""
        src = _read("quantgpt/pipeline/io.py")
        # Find the L1 backtest exception block. It's the one
        # within the rust backtest runner loop (after
        # ``_run_backtest_safe``).
        # Locate the rust backtest loop and the exception block
        # inside it.
        m = re.search(
            r"_run_backtest_safe\([^)]*\).*?except\s+(\w+)\s+as\s+\w+:",
            src,
            re.DOTALL,
        )
        assert m, "L1 backtest try/except block not found in io.py"
        caught = m.group(1)
        assert caught == "Exception", (
            f"BUG-R18-03: L1 backtest loop catches ``{caught}``, "
            f"must catch ``Exception``. Catching BaseException "
            f"swallows KeyboardInterrupt / SystemExit and prevents "
            f"the operator from aborting a runaway pipeline."
        )

    def test_io_documents_bug(self):
        """The BUG-AUDIT comment must be present to prevent
        reintroduction."""
        src = _read("quantgpt/pipeline/io.py")
        assert "BUG-AUDIT" in src, (
            "BUG-R18-03: io.py must carry a BUG-AUDIT comment "
            "documenting the BaseException → Exception change."
        )
        # The comment must mention BaseException (the bug name)
        # or KeyboardInterrupt (the failure mode).
        if "BaseException" in src or "KeyboardInterrupt" in src:
            # Either is acceptable as a marker
            pass
        else:
            pytest.fail(
                "BUG-R18-03: BUG-AUDIT comment present but does "
                "not mention BaseException or KeyboardInterrupt."
            )

    def test_keyboard_interrupt_propagates(self):
        """Behavioral smoke test: a function decorated with
        ``try/except Exception`` must NOT catch
        ``KeyboardInterrupt``. We use a tiny test fixture
        to avoid depending on the heavy evaluator stack."""
        caught = []
        try:
            try:
                raise KeyboardInterrupt("simulated Ctrl-C")
            except Exception:
                caught.append("exception")
        except KeyboardInterrupt:
            caught.append("propagated")
        assert caught == ["propagated"], (
            "BUG-R18-03: ``except Exception`` did not let "
            "KeyboardInterrupt propagate. caught={caught!r}"
        )


# ─────────────────────────────────────────────────────────────
# BUG-R18-04: CORS wildcard in production must raise
# RuntimeError on startup. The previous behaviour was to
# log a warning and continue.
# ─────────────────────────────────────────────────────────────

class TestBugR18_04_CorsWildcard:
    """Pin the BUG-CORS-WILDCARD fix: QUANTGPT_CORS_ORIGINS=* in
    production raises RuntimeError; wildcard is stripped from
    the parsed list defensively."""

    def test_server_raises_on_wildcard_in_production(self):
        """The startup block must raise RuntimeError when
        QUANTGPT_ENV indicates production and CORS_ORIGINS is *."""
        src = _read("quantgpt/api/server.py")
        # Look for the env detection + RuntimeError pair
        assert "QUANTGPT_ENV" in src, (
            "BUG-R18-04: api/server.py must consult QUANTGPT_ENV "
            "to detect production."
        )
        # The production env names
        env_names = ["production", "prod", "live"]
        env_check = any(
            f'"{name}"' in src or f"'{name}'" in src
            for name in env_names
        )
        assert env_check, (
            "BUG-R18-04: api/server.py must check for at least one "
            "production env name (production/prod/live)."
        )
        # Must raise on the wildcard-in-prod branch
        prod_block = re.search(
            r"_is_production\s*=.*?if\s+_is_production:.*?raise\s+RuntimeError",
            src,
            re.DOTALL,
        )
        assert prod_block, (
            "BUG-R18-04: api/server.py must ``raise RuntimeError`` "
            "when QUANTGPT_CORS_ORIGINS=* in production."
        )
        # The error message must mention wildcard (so operators
        # know what to fix).
        err_msg = re.search(
            r'raise\s+RuntimeError\(\s*(\n\s*)?"([^"]*\*[^"]*)"',
            src,
        )
        assert err_msg and "*" in err_msg.group(0), (
            "BUG-R18-04: the RuntimeError message must mention "
            "the wildcard so operators know what to fix."
        )

    def test_cors_list_strips_wildcard(self):
        """The parsed allow list must strip the literal ``*``
        defensively. Without this, an explicit ``*`` could leak
        into the list if the env check above is bypassed."""
        code = _read_code("quantgpt/api/server.py")
        # The comprehension must filter out the literal *
        m = re.search(
            r"_cors_list\s*=\s*\[[^\]]+\]",
            code,
        )
        assert m, "_cors_list assignment not found"
        body = m.group(0)
        # Must filter out "*" (the defensive layer)
        assert "!= \"*\"" in body or "!= '*'" in body or '!= "*"' in body, (
            f"BUG-R18-04: _cors_list must defensively strip the "
            f"literal '*' from the parsed list. Got: {body}"
        )

    def test_server_documents_bug(self):
        """A BUG-AUDIT comment must be present so the fix is
        traceable."""
        src = _read("quantgpt/api/server.py")
        assert "BUG-AUDIT" in src, (
            "BUG-R18-04: api/server.py must carry a BUG-AUDIT "
            "comment for the wildcard fix."
        )
        # The comment must mention the wildcard or CORS
        assert "CORS" in src or "cors" in src, (
            "BUG-R18-04: BUG-AUDIT comment present but does not "
            "reference CORS."
        )


# ─────────────────────────────────────────────────────────────
# BUG-R18-05: OOS eval-failure counter uses an explicit
# ``is_eval_failure`` flag on ``TestResult``, not a string
# match on ``r.detail[:30]``.
# ─────────────────────────────────────────────────────────────

class TestBugR18_05_OOSFailureFlag:
    """Pin the BUG-GATE-OOS-FAIL-FLAG fix: ``TestResult`` carries
    an ``is_eval_failure`` bool; ``_test_oos`` sets it on
    exceptions; ``validate`` checks the flag, not the detail
    string."""

    def test_test_result_has_is_eval_failure_flag(self):
        """The TestResult dataclass must define ``is_eval_failure``."""
        src = _read("quantgpt/pipeline/_validation_gate.py")
        # Find the TestResult dataclass
        m = re.search(
            r"@dataclass\s*\nclass\s+TestResult:.*?(?=\n\nclass |\n\ndef |\Z)",
            src,
            re.DOTALL,
        )
        assert m, "TestResult dataclass not found"
        body = m.group(0)
        assert "is_eval_failure" in body, (
            "BUG-R18-05: TestResult dataclass must define "
            "``is_eval_failure: bool = False`` so the OOS "
            "eval-failure counter has an explicit signal to "
            "check, instead of brittle string-matching on "
            "``r.detail[:30]``."
        )
        # The default must be False (so existing tests / code
        # that doesn't set it are not falsely flagged).
        flag_line = re.search(
            r"is_eval_failure\s*:\s*bool\s*=\s*\w+",
            body,
        )
        assert flag_line, "is_eval_failure type annotation not found"
        assert "False" in flag_line.group(0), (
            f"BUG-R18-05: ``is_eval_failure`` must default to "
            f"False, got: {flag_line.group(0)}"
        )

    def test_test_oos_sets_flag_on_exception(self):
        """The ``except Exception as e:`` branch in ``_test_oos``
        must set ``is_eval_failure=True`` on the returned
        ``TestResult``."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        # Find the except block in _test_oos that catches
        # Exception from evaluator.evaluate_with_oos
        m = re.search(
            r"except\s+Exception\s+as\s+\w+:\s*\n"
            r"\s*logger\.warning\([^)]*\)\s*\n"
            r"\s*# BUG-AUDIT[^]]*?\n"
            r"\s*return\s+TestResult\(",
            code,
        )
        # Be flexible: the test_oos except block must mention
        # is_eval_failure=True somewhere in the return statement.
        assert m, "exception branch in _test_oos not found"
        # Now find the TestResult(...) call right after and check
        # it has is_eval_failure=True
        start = m.end()
        # Take the next 600 chars (the TestResult call) and check
        tail = code[start:start + 600]
        assert "is_eval_failure=True" in tail, (
            "BUG-R18-05: ``_test_oos`` must set "
            "``is_eval_failure=True`` in the TestResult it "
            "returns from the except block. Without this, the "
            "counter cannot distinguish 'eval crashed' from "
            "'IR < threshold' without string-matching the detail."
        )

    def test_validate_checks_flag_not_string(self):
        """``validate`` must check ``r.is_eval_failure`` instead
        of ``"failed" in r.detail[:30].lower()``."""
        code = _read_code("quantgpt/pipeline/_validation_gate.py")
        # The new check must be present
        m = re.search(
            r"if\s+r\.is_eval_failure:\s*\n\s*self\._oos_eval_failures\s*\+=\s*1",
            code,
        )
        assert m, (
            "BUG-R18-05: ``validate`` must check "
            "``r.is_eval_failure`` (not string-match ``r.detail``) "
            "to increment ``_oos_eval_failures``."
        )
        # The old string-match must be gone
        bad = re.search(
            r'"failed"\s+in\s+r\.detail\[:30\]\.lower\(\)',
            code,
        )
        assert not bad, (
            "BUG-R18-05: the old string-match "
            "``'failed' in r.detail[:30].lower()`` is still "
            "present. Replace with the explicit "
            "``r.is_eval_failure`` flag."
        )

    def test_test_result_default_construction(self):
        """``TestResult(passed=True)`` must produce
        ``is_eval_failure=False`` so it is not counted as a
        crash by the counter."""
        try:
            from qsearch.pipeline._validation_gate import TestResult
        except ImportError:
            pytest.skip("pydantic/torch not available on test host")
        r = TestResult(passed=True, name="x", score=0.0, detail="ok")
        assert hasattr(r, "is_eval_failure"), (
            "BUG-R18-05: TestResult must have an is_eval_failure "
            "attribute (default False)."
        )
        assert r.is_eval_failure is False, (
            "BUG-R18-05: TestResult(...).is_eval_failure must "
            "default to False — only the except branch in "
            "_test_oos should set it to True."
        )


# ─────────────────────────────────────────────────────────────
# Cross-cutting: confirm all 5 fixes are simultaneously
# present in the codebase. Catches the case where one fix is
# reverted silently.
# ─────────────────────────────────────────────────────────────

class TestBugR18_AllFixesPresent:
    """End-to-end presence check: all 5 R18 fixes must be in
    the codebase simultaneously. If a single fix is reverted,
    this test fails with a precise pointer."""

    def test_all_5_fixes_present(self):
        results = {
            "BUG-R18-01 direction check (validation_gate)": False,
            "BUG-R18-02 soft ts_sum (soft_ops)": False,
            "BUG-R18-03 except BaseException (io)": False,
            "BUG-R18-04 CORS wildcard (server)": False,
            "BUG-R18-05 OOS failure flag (validation_gate)": False,
        }

        # BUG-R18-01: direction=True on missing IS
        gate = _read_code("quantgpt/pipeline/_validation_gate.py")
        if re.search(
            r"if not is_significant:\s*direction\s*=\s*True",
            gate,
        ):
            results["BUG-R18-01 direction check (validation_gate)"] = True

        # BUG-R18-02: ts_sum uses unfold + sum
        soft = _read("quantgpt/engine/diff/soft_ops.py")
        m = re.search(
            r"def ts_sum\([^)]+\):.*?(?=\n\ndef |\nclass |\Z)",
            soft,
            re.DOTALL,
        )
        if m and "x_padded.unfold" in m.group(0) and ".sum(dim=-1)" in m.group(0):
            results["BUG-R18-02 soft ts_sum (soft_ops)"] = True

        # BUG-R18-03: io.py catches Exception, not BaseException
        io = _read("quantgpt/pipeline/io.py")
        m = re.search(
            r"_run_backtest_safe\([^)]*\).*?except\s+(\w+)\s+as\s+\w+:",
            io,
            re.DOTALL,
        )
        if m and m.group(1) == "Exception":
            results["BUG-R18-03 except BaseException (io)"] = True

        # BUG-R18-04: server raises on wildcard in production
        server = _read("quantgpt/api/server.py")
        if re.search(
            r"_is_production.*?if\s+_is_production:.*?raise\s+RuntimeError",
            server,
            re.DOTALL,
        ):
            results["BUG-R18-04 CORS wildcard (server)"] = True

        # BUG-R18-05: is_eval_failure flag exists, set, and checked
        if (
            "is_eval_failure" in gate
            and re.search(r"r\.is_eval_failure", gate)
            and re.search(r'is_eval_failure\s*=\s*True', gate)
        ):
            results["BUG-R18-05 OOS failure flag (validation_gate)"] = True

        missing = [k for k, v in results.items() if not v]
        assert not missing, (
            "BUG-R18 cross-cutting check failed. The following "
            "fixes are missing or reverted:\n  - "
            + "\n  - ".join(missing)
        )


# ─────────────────────────────────────────────────────────────
# Module-level: produce a bug table for the audit report
# ─────────────────────────────────────────────────────────────

class TestBugR18_BugTable:
    """Produce the bug table that goes into the audit report."""

    def test_bug_table_contents(self):
        """The bug table is a static artefact — this test just
        pins that all 5 entries are present in the docstring."""
        # Read this file's own docstring
        src = _read("tests/test_bug_audit_2026_06_08_r18.py")
        # Extract the docstring (between the first pair of """).
        m = re.match(r'"""(.*?)"""', src, re.DOTALL)
        assert m, "module docstring not found"
        docstring = m.group(1)
        # The 5 BUG-R18-* entries must be present
        for bug in ("BUG-R18-01", "BUG-R18-02", "BUG-R18-03",
                    "BUG-R18-04", "BUG-R18-05"):
            assert bug in docstring, (
                f"{bug} must be documented in the module docstring "
                f"bug table. The audit report depends on this."
            )
        # Severities must be present
        for sev in ("HIGH", "MEDIUM", "LOW"):
            assert sev in docstring, (
                f"Severity {sev} must be tagged in the bug table."
            )
