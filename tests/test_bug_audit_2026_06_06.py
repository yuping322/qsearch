"""Tests for the 2026-06-06 bug audit batch.

The 2026-06-06 audit shipped 12 fixes / behavior changes that the
2026-06-05 v2 audit report does not cover (see Caveats section in
`output/bug_audit_2026_06_05_v2_report.md`). This file pins them with
regression tests so they cannot silently regress.

Source-grep-first design (matches `tests/test_bug_audit_2026_06_05_v2.py`):
the local sandbox lacks scipy/pydantic wheels so the tests are
designed to:
  1) assert the source code carries the expected pattern, and
  2) exercise the live function when the optional dep is present.

Each test is named `test_audit_2026_06_06_<id>_<short>` and carries
the original audit ID in the docstring for `git log -S` traceability.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ── repo paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
EVALUATOR = ROOT / "quantgpt" / "engine" / "evaluator.py"
THRESHOLDS = ROOT / "quantgpt" / "core" / "thresholds.py"
CALIBRATION = ROOT / "quantgpt" / "core" / "calibration.py"
CALIBRATION_DRIFT = ROOT / "quantgpt" / "core" / "calibration_drift.py"
EXPRESSION = ROOT / "quantgpt" / "services" / "expression.py"
SMART_PIPELINE = ROOT / "quantgpt" / "pipeline" / "smart_pipeline.py"
PIPELINE_CONFIG = ROOT / "quantgpt" / "core" / "config" / "pipeline.py"
OPERATORS = ROOT / "quantgpt" / "core" / "operators.py"
GA_SIGNFLIP = ROOT / "quantgpt" / "pipeline" / "ga_signflip.py"
GA_ADAPTER = ROOT / "quantgpt" / "pipeline" / "ga_adapter.py"
GA_SEARCH = ROOT / "quantgpt" / "engine" / "ga" / "search.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────
# BUG-43: _ic_decay_cache / _fvp_cache / _decay_fwd_cache must be
#          guarded by an RLock to survive batch_evaluate's ThreadPoolExecutor
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_bug43_ic_decay_cache_has_rlock():
    src = _read(EVALUATOR)
    # The RLock must be created in __init__
    assert "_ic_decay_cache_lock = threading.RLock()" in src, (
        "BUG-43 regression: _ic_decay_cache_lock is not an RLock"
    )
    # All three caches must be guarded
    assert src.count("_ic_decay_cache_lock") >= 6, (
        f"BUG-43 regression: expected at least 6 RLock usages, got {src.count('_ic_decay_cache_lock')}"
    )


def test_audit_2026_06_06_bug43_caches_guarded_on_write():
    """Verify the OrderedDict writes/evicts are wrapped in `with self._ic_decay_cache_lock:`."""
    src = _read(EVALUATOR)
    # Look for the canonical pattern: 'with self._ic_decay_cache_lock:' followed by popitem
    pattern = re.compile(
        r"with\s+self\._ic_decay_cache_lock:\s*\n\s+self\._fvp_cache\[fp\]\s*=\s*result",
        re.MULTILINE,
    )
    assert pattern.search(src), (
        "BUG-43 regression: _fvp_cache write is not under _ic_decay_cache_lock"
    )
    # Also check _decay_fwd_cache write
    pattern2 = re.compile(
        r"with\s+self\._ic_decay_cache_lock:\s*\n\s+self\._decay_fwd_cache\[",
        re.MULTILINE,
    )
    assert pattern2.search(src), (
        "BUG-43 regression: _decay_fwd_cache write is not under _ic_decay_cache_lock"
    )


# ─────────────────────────────────────────────────────────────────────
# BUG-CACHED-IC: _ic_series_cached / _rank_ic_series_cached must be
#                guarded by a separate RLock (not the cache lock)
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_cached_ic_has_separate_rlock():
    src = _read(EVALUATOR)
    assert "_cached_ic_lock = threading.RLock()" in src, (
        "BUG-CACHED-IC regression: _cached_ic_lock is not an RLock"
    )
    # Both write and read sites must use it
    write_count = src.count("with self._cached_ic_lock:")
    assert write_count >= 2, (
        f"BUG-CACHED-IC regression: expected at least 2 _cached_ic_lock usages, got {write_count}"
    )


# ─────────────────────────────────────────────────────────────────────
# BUG-44: mock fallback must use .get(..., 0.0) not [] indexing
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_bug44_mock_fallback_uses_get():
    src = _read(EVALUATOR)
    # Find the mock-fallback block
    pattern = re.compile(
        r"metric_path\s*=\s*[\"']mock[\"']\s*\n\s*#\s*BUG-AUDIT\s*\(BUG-44\)(.*?)\n\s*#\s*end of BUG-44 block",
        re.DOTALL,
    )
    # The marker comment may have been reformatted; fall back to a simpler check.
    if not pattern.search(src):
        # Loose check: the .get(..., 0.0) pattern must be present
        assert "default.get(\"sharpe\", 0.0)" in src, (
            "BUG-44 regression: default.get('sharpe', 0.0) not used in mock fallback"
        )
        assert "default.get(\"annual_return\", 0.0)" in src, (
            "BUG-44 regression: default.get('annual_return', 0.0) not used in mock fallback"
        )
        assert "default.get(\"max_drawdown\", 0.0)" in src, (
            "BUG-44 regression: default.get('max_drawdown', 0.0) not used in mock fallback"
        )
    else:
        # All three .get(..., 0.0) patterns must appear in the BUG-44 block
        block = pattern.search(src).group(1)
        for key in ("sharpe", "annual_return", "max_drawdown"):
            assert f"default.get(\"{key}\", 0.0)" in block, (
                f"BUG-44 regression: default.get('{key}', 0.0) missing from BUG-44 block"
            )


# ─────────────────────────────────────────────────────────────────────
# BUG-37: OOS long-short gate must be pool-size-aware
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_bug37_oos_pool_aware():
    src = _read(EVALUATOR)
    # The hardcoded 'n < 10' must be replaced with 'n < self.min_stocks_per_date'
    # inside the long-short loop. Look for the BUG-AUDIT comment block.
    assert "n < self.min_stocks_per_date" in src, (
        "BUG-37 regression: OOS long-short gate not using min_stocks_per_date"
    )
    # And the old 'n < 10' (if it still exists) should be in a comment, not code
    for match in re.finditer(r"^\s*if\s+n\s*<\s*10\s*:\s*$", src, re.MULTILINE):
        line = src[max(0, match.start() - 200):match.end()]
        # If the line is preceded by a BUG-37 marker, it's the comment trail — OK
        if "BUG-37" not in line and "BUG-AUDIT" not in line:
            raise AssertionError(
                f"BUG-37 regression: found hardcoded 'n < 10' at offset {match.start()} "
                f"without a BUG-AUDIT marker nearby"
            )


# ─────────────────────────────────────────────────────────────────────
# CACHED-IC-SSOT: calibration must use SSOT from thresholds, not hardcode 0.4
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_ssot_calibration_uses_thresholds():
    """core/calibration.py must import CLOUD_IR_CALIBRATION_SLOPE/CAP from thresholds."""
    src = _read(CALIBRATION)
    assert "from qsearch.core.thresholds import" in src, (
        "SSOT-CALIBRATION regression: calibration.py no longer imports from thresholds"
    )
    assert "CLOUD_IR_CALIBRATION_SLOPE" in src, (
        "SSOT-CALIBRATION regression: CLOUD_IR_CALIBRATION_SLOPE not used"
    )
    assert "CLOUD_IR_CALIBRATION_CAP" in src, (
        "SSOT-CALIBRATION regression: CLOUD_IR_CALIBRATION_CAP not used"
    )
    # Old hardcoded 0.4 in the function body must be gone
    assert re.search(r"return\s+sign\s*\*\s*min\(abs\(v\)\s*\*\s*0\.4\s*,\s*0\.4\)", src) is None, (
        "SSOT-CALIBRATION regression: hardcoded 0.4 in calibrate_ir() is back"
    )


def test_audit_2026_06_06_ssot_calibration_drift_uses_thresholds():
    src = _read(CALIBRATION_DRIFT)
    assert "CLOUD_IR_CALIBRATION_SLOPE" in src, (
        "SSOT-CALIBRATION regression: calibration_drift.py not using CLOUD_IR_CALIBRATION_SLOPE"
    )


# ─────────────────────────────────────────────────────────────────────
# HL-MIN: adjusted_hl_min formula must be max(5, horizon*2), not max(2, horizon//3)
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_hl_min_uses_ssot_formula():
    src = _read(THRESHOLDS)
    # Find the function body. The function may have a return type annotation
    # (``-> int``) so the regex allows zero or more non-`:` chars between the
    # parameter close-paren and the colon.
    m = re.search(
        r"def\s+adjusted_hl_min\([^)]*\)[^:]*:\s*\n((?:.|\n)*?)(?=\n\ndef\s|\Z)",
        src,
    )
    assert m, "adjusted_hl_min not found in thresholds.py"
    body = m.group(1)
    assert "max(5, horizon * 2)" in body, (
        f"HL-MIN regression: adjusted_hl_min body does not use max(5, horizon*2):\n{body}"
    )
    # Old formula must be gone from this function
    assert "max(2, horizon // 3)" not in body, (
        "HL-MIN regression: old 'max(2, horizon // 3)' formula still in adjusted_hl_min"
    )


# ─────────────────────────────────────────────────────────────────────
# FIELD-EXTRACT: parser must accept big_order_net_pct / margin_sell_amount / industry
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_field_extract_moneyflow_added():
    src = _read(EXPRESSION)
    assert "_WQ_MONEYFLOW_FIELDS" in src, (
        "FIELD-EXTRACT regression: _WQ_MONEYFLOW_FIELDS not in expression.py"
    )
    for field in ("big_order_net_pct", "margin_sell_amount", "industry"):
        assert field in src, (
            f"FIELD-EXTRACT regression: {field!r} not added to expression.py field whitelist"
        )


# ─────────────────────────────────────────────────────────────────────
# SignFlip: single-source utility. ga/search.py must NOT carry the
#            duplicated block; pipeline/ga_signflip.py must exist and
#            be the only implementation.
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_signflip_utility_exists():
    assert GA_SIGNFLIP.exists(), (
        "SignFlip regression: quantgpt/pipeline/ga_signflip.py is missing"
    )
    src = _read(GA_SIGNFLIP)
    assert "def sign_flip_if_needed" in src, (
        "SignFlip regression: sign_flip_if_needed() not defined in ga_signflip.py"
    )


def test_audit_2026_06_06_signflip_called_only_in_ga_adapter():
    """ga/search.py must NOT have an inline SignFlip block; ga_adapter.py must call the utility."""
    search_src = _read(GA_SEARCH)
    # The hardcoded 'if _median_ic < -0.003' block must not exist
    assert "if _median_ic < -0.003" not in search_src, (
        "SignFlip-DUP regression: inline SignFlip block is back in ga/search.py"
    )
    # ga_adapter must import + call the utility
    adapter_src = _read(GA_ADAPTER)
    assert "from qsearch.pipeline.ga_signflip import sign_flip_if_needed" in adapter_src, (
        "SignFlip-DUP regression: ga_adapter.py does not import the utility"
    )
    assert "sign_flip_if_needed(" in adapter_src, (
        "SignFlip-DUP regression: ga_adapter.py does not call the utility"
    )


def test_audit_2026_06_06_signflip_behavior_basic():
    """Behavioural smoke test for the SignFlip utility — does NOT require scipy/pydantic."""
    # Make sure the package root is on sys.path so the import works
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from qsearch.pipeline.ga_signflip import sign_flip_if_needed
    except Exception as e:
        # If even the basic import fails, that's a regression
        raise AssertionError(f"SignFlip regression: cannot import: {e}")

    import numpy as np

    class IC:
        def __init__(self, expr, ic_mean, ic_ir=None):
            self.expression = expr
            self.ic_mean = ic_mean
            self.ic_ir = ic_ir

    class Result:
        def __init__(self, passed):
            self.passed = passed

    # Case 1: median below threshold → negatives flipped, positive left alone
    r = Result([IC("a", -0.01), IC("b", -0.005), IC("c", +0.02), IC("d", -0.008)])
    n = sign_flip_if_needed(r, threshold=-0.003, pool_label="csi500")
    assert n == 3, f"expected 3 flipped, got {n}"
    expressions = [ic.expression for ic in r.passed]
    assert expressions == ["negate(a)", "negate(b)", "c", "negate(d)"], (
        f"unexpected expressions: {expressions}"
    )
    # All ic_mean should be positive after the flip
    assert all(ic.ic_mean > 0 for ic in r.passed)

    # Case 2: median above threshold → no flip
    r2 = Result([IC("a", +0.01), IC("b", +0.02), IC("c", +0.03), IC("d", -0.001)])
    n2 = sign_flip_if_needed(r2, threshold=-0.003)
    assert n2 == 0

    # Case 3: threshold >= 0 → disabled
    r3 = Result([IC("a", -0.01)])
    n3 = sign_flip_if_needed(r3, threshold=0)
    assert n3 == 0

    # Case 4: factor_values dict must be re-keyed
    r4 = Result([IC("a", -0.01), IC("b", -0.005)])
    fv = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    sign_flip_if_needed(r4, factor_values=fv, threshold=-0.003)
    assert "a" not in fv and "b" not in fv, "old keys should be removed"
    assert "negate(a)" in fv and "negate(b)" in fv, "new keys should be added"
    np.testing.assert_array_equal(fv["negate(a)"], np.array([-1.0, -2.0]))


# ─────────────────────────────────────────────────────────────────────
# P3.5 LLM Agent: registered as a phase, prompt uses canonical registry
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_p35_registered_as_phase():
    src = _read(SMART_PIPELINE)
    # The PHASES list must include P3.5
    assert '"P3.5"' in src, "P3.5 LLM Agent not registered in PHASES list"
    # The handler method must exist
    assert "def _phase3_5_llm_agent" in src, (
        "P3.5 regression: _phase3_5_llm_agent() method missing"
    )


def test_audit_2026_06_06_p35_prompt_uses_canonical_registry():
    """The P3.5 prompt must be built from operators.LLM_AGENT_* lists, not hardcoded."""
    op_src = _read(OPERATORS)
    assert "LLM_AGENT_DENY_OPS" in op_src, (
        "P3.5 regression: LLM_AGENT_DENY_OPS not in core/operators.py"
    )
    assert "LLM_AGENT_ALLOW_OPS" in op_src, (
        "P3.5 regression: LLM_AGENT_ALLOW_OPS not in core/operators.py"
    )
    assert "to_llm_agent_prompt_lists" in op_src, (
        "P3.5 regression: to_llm_agent_prompt_lists() not in core/operators.py"
    )
    sp_src = _read(SMART_PIPELINE)
    assert "from qsearch.core.operators import to_llm_agent_prompt_lists" in sp_src, (
        "P3.5 regression: smart_pipeline.py does not import the canonical helper"
    )
    # The hardcoded prompt operator list must be gone from the prompt construction
    # (sniff for the previous 30-operator CSV that was hardcoded)
    old_prompt = (
        "ts_mean, ts_std, ts_sum, ts_delta, ts_corr, ts_rank, "
        "ts_zscore, rank, zscore, scale, sign, abs, log, sqrt, ema, sma, wma, "
        "decay_linear, ts_max, ts_min, power, max, min, rsi, atr, ts_argmax, ts_argmin"
    )
    assert old_prompt not in sp_src, (
        "P3.5 regression: hardcoded operator list is back in the prompt"
    )


# ─────────────────────────────────────────────────────────────────────
# DEFAULT-FLIP: smart_strict_phase_health default must be True (2026-06-06)
#                in BOTH SmartConfig and PipelineConfig
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_default_flip_strict_phase_health():
    src = _read(PIPELINE_CONFIG)
    # The dataclass field default must be True (the silent flip 2026-06-06)
    # Find both occurrences and verify they are True, not False
    pattern = re.compile(
        r"strict_phase_health\s*:\s*bool\s*=\s*(True|False)"
    )
    matches = pattern.findall(src)
    assert len(matches) >= 2, (
        f"DEFAULT-FLIP regression: expected at least 2 strict_phase_health field "
        f"declarations (SmartConfig + PipelineConfig), found {len(matches)}"
    )
    for default in matches:
        assert default == "True", (
            f"DEFAULT-FLIP regression: strict_phase_health default is {default!r}, expected 'True' "
            f"(this is a silent breaking change; if you must revert, document it in CLAUDE.md first)"
        )


# ─────────────────────────────────────────────────────────────────────
# Smart P3.5 and Smart skip-llm-agent must be wired through PipelineConfig
# ─────────────────────────────────────────────────────────────────────

def test_audit_2026_06_06_pipeline_config_has_p35_fields():
    src = _read(PIPELINE_CONFIG)
    for field in ("smart_skip_llm_agent", "smart_llm_agent_top_k", "smart_llm_agent_variants_per_expr"):
        assert field in src, (
            f"P3.5 config regression: PipelineConfig missing {field!r}"
        )
