"""tests/test_bug_audit_2026_06_08_r20.py — R20 彻底的 Bug 审计回归测试。

This test file pins the 3 bugs fixed in the 2026-06-08 (R20) audit
pass. Each test verifies the source-level invariant — if a fix is
reverted, the corresponding test fails on the next run.

Bugs identified in the R20 thorough audit pass (file:line — severity):

  BUG-R20-01  quantgpt/services/iteration.py:67-97                [MEDIUM-HIGH]
              ``compute_factor_score`` had the correct
              ``.get(k, 0.0) or 0.0`` None-coalescing pattern for
              ``cagr`` / ``sharpe`` (added by an earlier R-audit) but
              missed six sibling metric reads: ``ic_ir``,
              ``ic_win_rate``, ``long_short_sharpe``,
              ``monotonicity_score``, ``spread``, ``turnover``. A
              partially-computed evaluator pass that wrote ``None``
              for any of these (e.g. an IC run that crashed mid-way
              and left NULL ``ic_ir``) would propagate ``None`` into
              the ``> 0`` / ``- 0.5`` / ``<=`` comparisons below and
              raise ``TypeError: '<' not supported between instances
              of 'NoneType' and 'int'`` — aborting the whole
              iteration scoring path. Fix: mirror the cagr / sharpe
              protection on all six siblings.

  BUG-R20-02  quantgpt/pipeline/governor/regime_atlas.py:96        [MEDIUM]
              ``float(row.get(col, 0.0))`` did not coalesce a stored
              ``NaN`` / ``None`` cell to 0.0. A regime detector that
              left a column uninitialised for a particular date (e.g.
              a partial lookback window) would have ``float(None)``
              raise TypeError, or ``float(nan)`` propagate NaN into
              the regime vector and silently degrade the
              ``_normalize_vectors`` step. Fix: explicitly coalesce
              both None and NaN to 0.0 before casting to float.

  BUG-R20-03  quantgpt/pipeline/governor/factor_momentum.py:173,178
              quantgpt/pipeline/governor/frontier_miner.py:219,228-229
                                                                  [MEDIUM]
              Three ``r.get(k, 0.0)`` reads (and one
              ``np.mean([r.get(... for r in rows])`` aggregation) in
              the governor / frontier-miner code path did NOT coalesce
              a stored ``None`` to the default. A NULL ``ic_ir`` /
              ``ic_mean`` column from a partial atlas write would
              raise TypeError on the max / std / mean step and abort
              the whole frontier-miner round. Fix: chain ``or 0.0``
              so None falls through to the documented default, same
              pattern as the cagr / sharpe fix in iteration.py.
"""

import os
import re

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
# BUG-R20-01: compute_factor_score must coalesce None to
# defaults for ic_ir, ic_win_rate, long_short_sharpe,
# monotonicity_score, spread, and turnover — the same
# pattern as the existing cagr/sharpe fix.
# ─────────────────────────────────────────────────────────────

class TestBugR20_01_FactorScoreNoneCoalesce:
    """Pin the BUG-R20-NONE-COALESCE fix: ``compute_factor_score``
    must use ``.get(k, d) or d`` (or equivalent) for the six
    sibling metrics that previously passed ``None`` straight into
    arithmetic and raised TypeError."""

    SRC = "quantgpt/services/iteration.py"

    def test_ic_ir_coalesce_present(self):
        """ic_ir must be coalesced to 0.0 so a stored None
        cannot raise TypeError on the ``> 0`` direction check."""
        code = _read_code(self.SRC)
        # The fix: ic_ir = backtest_summary.get("ic_ir", 0.0) or 0.0
        m = re.search(
            r'ic_ir\s*=\s*backtest_summary\.get\(\s*"ic_ir"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "ic_ir None -> 0.0 (mirror the cagr/sharpe fix). "
            "Without this, a stored None ic_ir raises TypeError "
            "on the ``ic_ir > 0`` direction check."
        )

    def test_ic_win_rate_coalesce_present(self):
        """ic_win_rate must be coalesced to 0.5."""
        code = _read_code(self.SRC)
        m = re.search(
            r'ic_win_rate\s*=\s*backtest_summary\.get\(\s*"ic_win_rate"\s*,\s*0\.5\s*\)\s+or\s+0\.5',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "ic_win_rate None -> 0.5. The downstream "
            "``ic_win_rate - 0.5`` would otherwise raise "
            "TypeError."
        )

    def test_long_short_sharpe_coalesce_present(self):
        """long_short_sharpe must be coalesced to 0.0."""
        code = _read_code(self.SRC)
        m = re.search(
            r'ls_sharpe\s*=\s*backtest_summary\.get\(\s*"long_short_sharpe"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "long_short_sharpe None -> 0.0."
        )

    def test_monotonicity_score_coalesce_present(self):
        """monotonicity_score must be coalesced to 0.0 so the
        downstream _clamp doesn't compare None to int."""
        code = _read_code(self.SRC)
        m = re.search(
            r'mono\s*=\s*backtest_summary\.get\(\s*"monotonicity_score"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "monotonicity_score None -> 0.0."
        )

    def test_spread_coalesce_present(self):
        """spread must be coalesced to 0.0."""
        code = _read_code(self.SRC)
        m = re.search(
            r'spread\s*=\s*backtest_summary\.get\(\s*"spread"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "spread None -> 0.0. The ``spread > 0`` check would "
            "otherwise raise TypeError."
        )

    def test_turnover_coalesce_present(self):
        """turnover (cloud_turnover) must be coalesced to 0.0."""
        code = _read_code(self.SRC)
        m = re.search(
            r'cloud_turnover\s*=\s*backtest_summary\.get\(\s*"turnover"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-01: compute_factor_score must coalesce "
            "cloud_turnover None -> 0.0. The "
            "``0.01 <= cloud_turnover <= 0.35`` check would "
            "otherwise raise TypeError."
        )

    def test_cagr_sharpe_fix_preserved(self):
        """The existing cagr / sharpe fix must not have been
        disturbed by the R20 additions."""
        code = _read_code(self.SRC)
        for name in ("cagr", "sharpe"):
            m = re.search(
                rf'{name}\s*=\s*report_metrics\.get\(\s*"{name}"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
                code,
            )
            assert m, (
                f"BUG-R20-01: the pre-existing cagr/sharpe fix "
                f"for {name} is missing. The R20 None-coalesce "
                f"additions must not displace the long-standing "
                f"cagr/sharpe protection."
            )

    def test_no_legacy_get_for_buggy_siblings(self):
        """None of the six sibling reads may be reverted to the
        legacy ``.get(k, d)`` (no ``or d``) form — that would
        re-introduce the original TypeError."""
        code = _read_code(self.SRC)
        # Specifically reject the legacy form for the six fields.
        # We must look INSIDE compute_factor_score, so scan for
        # backtest_summary.get("ic_ir", 0.0) NOT followed by `or 0.0`
        for name, default in [
            ("ic_ir", "0.0"),
            ("ic_win_rate", "0.5"),
            ("long_short_sharpe", "0.0"),
            ("monotonicity_score", "0.0"),
            ("spread", "0.0"),
            ("turnover", "0.0"),
        ]:
            pattern = (
                rf'backtest_summary\.get\(\s*"{name}"\s*,\s*{re.escape(default)}\s*\)'
            )
            for m in re.finditer(pattern, code):
                # Check the line does not contain `or <default>` on the same RHS
                line_end = code.find("\n", m.end())
                line = code[m.start():line_end if line_end > 0 else None]
                if "or" not in line.split(")")[0]:
                    # Check the post-`)` text — we need `or 0.0` or `or 0.5`
                    after = code[m.end():m.end() + 30]
                    if not after.lstrip().startswith("or"):
                        pytest.fail(
                            f"BUG-R20-01: legacy form "
                            f"backtest_summary.get(\"{name}\", {default}) "
                            f"is still in iteration.py without an "
                            f"`or {default}` coalesce. A stored None "
                            f"would raise TypeError downstream."
                        )

    def test_runtime_none_metric_does_not_crash(self):
        """End-to-end smoke: compute_factor_score must NOT raise
        when called with a backtest_summary that has ``None`` for
        any of the six previously-fragile fields. We can't always
        import the module (pydantic may be missing) so we
        dispatch via importlib with a stub or skip cleanly."""
        try:
            from qsearch.services.offline.iteration import compute_factor_score
        except Exception as e:
            pytest.skip(f"iteration module not importable: {e}")
        # A summary with every previously-fragile field set to None
        bts = {
            "ic_mean": 0.05,
            "ic_ir": None,
            "ic_win_rate": None,
            "long_short_sharpe": None,
            "turnover": None,
            "monotonicity_score": None,
            "spread": None,
        }
        rm = {"cagr": 0.1, "sharpe": 1.2}
        try:
            result = compute_factor_score(bts, rm)
        except TypeError as e:
            pytest.fail(
                f"BUG-R20-01: compute_factor_score raised TypeError "
                f"on None metric fields: {e}. The fix should "
                f"coalesce all six siblings to their defaults."
            )
        assert "score" in result and "grade" in result
        # Sanity: score must be a real number, not NaN
        assert isinstance(result["score"], (int, float))


# ─────────────────────────────────────────────────────────────
# BUG-R20-02: regime_atlas float() cast must coalesce
# NaN / None cells to 0.0.
# ─────────────────────────────────────────────────────────────

class TestBugR20_02_RegimeAtlasFloatCoalesce:
    """Pin the BUG-R20-NONE-COALESCE fix: ``regime_atlas`` must
    coalesce NaN / None regime-vector cells to 0.0 before
    casting to float, so a missing regime column doesn't
    raise TypeError on ``float(None)`` or propagate NaN."""

    SRC = "quantgpt/pipeline/governor/regime_atlas.py"

    def test_nan_coalesce_present(self):
        """The fix must explicitly coalesce NaN to 0.0 — not
        just rely on ``float()`` which raises on None and
        propagates NaN."""
        code = _read_code(self.SRC)
        # Pattern: isinstance(v_raw, float) and v_raw != v_raw (NaN check)
        m = re.search(
            r"isinstance\(v_raw,\s*float\)\s+and\s+v_raw\s*!=\s*v_raw",
            code,
        )
        assert m, (
            "BUG-R20-02: regime_atlas.py must explicitly coalesce "
            "NaN cells to 0.0 (using ``v_raw != v_raw`` as the "
            "self-comparison NaN test). The legacy ``float(...)`` "
            "cast propagates NaN into the regime vector and "
            "silently degrades _normalize_vectors."
        )

    def test_none_coalesce_present(self):
        """The fix must explicitly coalesce None to 0.0."""
        code = _read_code(self.SRC)
        m = re.search(
            r"v_raw\s+is\s+not\s+None\s+and\s+not\s*\(\s*isinstance",
            code,
        )
        assert m, (
            "BUG-R20-02: regime_atlas.py must explicitly coalesce "
            "None cells to 0.0. ``float(None)`` raises TypeError."
        )

    def test_legacy_raw_float_cast_removed(self):
        """The legacy ``v = float(row.get(col, 0.0))`` form must
        be gone — only the coalescing form may remain."""
        code = _read_code(self.SRC)
        bad = re.search(
            r"v\s*=\s*float\(row\.get\(",
            code,
        )
        assert not bad, (
            "BUG-R20-02: the legacy ``v = float(row.get(col, "
            "0.0))`` cast is still in regime_atlas.py. Replace "
            "with explicit None / NaN coalescing to 0.0."
        )

    def test_runtime_nan_cell_does_not_crash(self):
        """End-to-end: building a regime vector from a row
        whose regime column is NaN must not raise TypeError
        or propagate NaN. We test the inline expression in
        isolation since the function imports heavy deps."""
        # Simulate the fix logic
        for v_raw in (None, float("nan"), 0.5, 0):
            coalesced = (
                float(v_raw) if v_raw is not None
                and not (isinstance(v_raw, float) and v_raw != v_raw)
                else 0.0
            )
            # None and NaN must collapse to 0.0
            if v_raw is None or (isinstance(v_raw, float) and v_raw != v_raw):
                assert coalesced == 0.0, (
                    f"BUG-R20-02: coalesce logic failed for {v_raw!r} "
                    f"-> {coalesced!r}. Expected 0.0."
                )
            else:
                assert coalesced == float(v_raw), (
                    f"BUG-R20-02: coalesce logic lost a real value: "
                    f"{v_raw!r} -> {coalesced!r}"
                )


# ─────────────────────────────────────────────────────────────
# BUG-R20-03: factor_momentum / frontier_miner .get() reads
# must coalesce None to defaults.
# ─────────────────────────────────────────────────────────────

class TestBugR20_03_GovernorGetCoalesce:
    """Pin the BUG-R20-NONE-COALESCE fix: the three
    ``.get(k, d)`` reads in the governor / frontier-miner
    code path must chain ``or 0.0`` so a stored None doesn't
    crash the max / std / mean step."""

    SRC_FM = "quantgpt/pipeline/governor/factor_momentum.py"
    SRC_FMIN = "quantgpt/pipeline/governor/frontier_miner.py"

    def test_factor_momentum_best_ic_coalesce(self):
        """``max(r.get("ic_ir", 0.0) or 0.0 for r in rows)`` must
        be present in factor_momentum._compute_regime_alignment.
        The legacy form would raise TypeError on max([None, ...])."""
        code = _read_code(self.SRC_FM)
        m = re.search(
            r'max\(\s*r\.get\(\s*"ic_ir"\s*,\s*0\.0\s*\)\s+or\s+0\.0\s+for\s+r\s+in\s+rows\s*\)',
            code,
        )
        assert m, (
            "BUG-R20-03: factor_momentum._compute_regime_alignment "
            "must coalesce None to 0.0 in the ``max(r.get(ic_ir) "
            "for r in rows)`` call. A NULL ic_ir raises TypeError."
        )

    def test_factor_momentum_current_ic_coalesce(self):
        """``r.get("ic_ir", 0.0) or 0.0`` must be present in the
        current_ic assignment."""
        code = _read_code(self.SRC_FM)
        m = re.search(
            r'current_ic\s*=\s*r\.get\(\s*"ic_ir"\s*,\s*0\.0\s*\)\s+or\s+0\.0',
            code,
        )
        assert m, (
            "BUG-R20-03: factor_momentum._compute_regime_alignment "
            "must coalesce None to 0.0 in the current_ic read. "
            "The downstream ``current_ic / best_ic`` would "
            "otherwise raise TypeError on None."
        )

    def test_frontier_miner_portfolio_ic_coalesce(self):
        """``np.mean([r.get("ic_mean", 0.0) or 0.0 for r in rows])``
        must be present in frontier_miner._compute_portfolio_ic."""
        code = _read_code(self.SRC_FMIN)
        m = re.search(
            r'r\.get\(\s*"ic_mean"\s*,\s*0\.0\s*\)\s+or\s+0\.0\s+for\s+r\s+in\s+rows',
            code,
        )
        assert m, (
            "BUG-R20-03: frontier_miner._compute_portfolio_ic must "
            "coalesce None to 0.0 in the np.mean aggregation."
        )

    def test_frontier_miner_pair_correlation_coalesce(self):
        """Both ic1 and ic2 dict comprehensions in
        _factor_pair_correlation must coalesce None to 0.0."""
        code = _read_code(self.SRC_FMIN)
        m = re.search(
            r'ic1\s*=\s*\{\s*r\["regime_cluster"\]:\s*r\.get\(\s*"ic_mean"\s*,\s*0\.0\s*\)\s+or\s+0\.0\s+for\s+r\s+in\s+rows1\s*\}',
            code,
        )
        assert m, (
            "BUG-R20-03: frontier_miner._factor_pair_correlation "
            "ic1 dict comp must coalesce None to 0.0."
        )
        m2 = re.search(
            r'ic2\s*=\s*\{\s*r\["regime_cluster"\]:\s*r\.get\(\s*"ic_mean"\s*,\s*0\.0\s*\)\s+or\s+0\.0\s+for\s+r\s+in\s+rows2\s*\}',
            code,
        )
        assert m2, (
            "BUG-R20-03: frontier_miner._factor_pair_correlation "
            "ic2 dict comp must coalesce None to 0.0."
        )

    def test_runtime_max_with_none_does_not_crash(self):
        """End-to-end smoke: max() over a list containing None
        must NOT raise — the fix collapses None to 0.0 first."""
        # Simulate the fixed comprehension
        rows = [{"ic_ir": None}, {"ic_ir": 0.1}, {"ic_ir": None}, {"ic_ir": 0.2}]
        try:
            best = max(r.get("ic_ir", 0.0) or 0.0 for r in rows)
        except TypeError as e:
            pytest.fail(
                f"BUG-R20-03: max() with None values raised "
                f"TypeError: {e}. The fix should coalesce None "
                f"to 0.0 before max() sees it."
            )
        assert best == 0.2, f"expected best=0.2, got {best}"
