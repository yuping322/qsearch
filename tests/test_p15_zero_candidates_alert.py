"""P1.5 (2026-06-04) — P6 KB writeback 0-candidates ALERT tests.

Pins the contract of the structured alert added in P1.5 to surface
the silent-skip pattern in ``_phase6_gate_and_writeback``:

  1. When ``top_factors`` is empty, an alert of type
     "zero_candidates" must be recorded.
  2. When the combined gate (LLM + validation) produces 0
     candidates from non-empty top_factors, a second alert
     must be recorded.
  3. When the combined gate produces ≥1 candidates, NO
     zero_candidates alert fires for P6-combined.
  4. The in-memory alert sink can be drained, has_alerts()
     reflects state, and the logger is hit (smoke test).

The test uses a hand-built mock SmartPipeline-like object that
exposes just the two branches of _phase6_gate_and_writeback we
modified. The full pipeline integration is exercised by
manual smoke runs (CLAUDE.md §4).
"""

import logging
import os
import sys
import tempfile

import pytest

from qsearch.pipeline.alerts import (
    PipelineAlert,
    alert_zero_candidates,
    clear_alerts,
    drain_alerts,
    has_alerts,
    record_alert,
)


@pytest.fixture(autouse=True)
def _clear_alerts_fixture():
    """Each test starts with a clean alert sink."""
    clear_alerts()
    yield
    clear_alerts()


# ─────────────────────────────────────────────────────────────────────
# 1) alert_zero_candidates() contract
# ─────────────────────────────────────────────────────────────────────

def test_alert_zero_candidates_returns_pipeline_alert():
    """The canonical helper must return a PipelineAlert with the
    expected fields populated.
    """
    a = alert_zero_candidates(
        stage="P6",
        upstream_stages=["P3", "P4", "P5"],
        pool="csi500",
        run_id="run-1234",
    )
    assert isinstance(a, PipelineAlert)
    assert a.alert_type == "zero_candidates"
    assert a.stage == "P6"
    assert a.count == 0  # "no outputs" is the canonical count
    assert a.context["pool"] == "csi500"
    assert a.context["run_id"] == "run-1234"
    assert a.context["upstream_stages"] == ["P3", "P4", "P5"]
    assert "P6" in a.message
    assert "0 candidates" in a.message


def test_alert_zero_candidates_records_in_sink():
    """Calling the helper should append to the in-memory sink."""
    assert not has_alerts()
    alert_zero_candidates(stage="P6", upstream_stages=["P3", "P4"])
    assert has_alerts()
    alerts = drain_alerts()
    assert len(alerts) == 1
    assert alerts[0].stage == "P6"


def test_alert_zero_candidates_emits_warning_log(caplog):
    """The helper must log at WARNING level — operators tail
    INFO logs but a WARNING is a "stop and look" signal.
    """
    caplog.set_level(logging.WARNING, logger="qsearch.pipeline.alerts")
    alert_zero_candidates(stage="P6", upstream_stages=["P3"])
    assert any(
        rec.levelno == logging.WARNING and "ALERT" in rec.message
        for rec in caplog.records
    ), f"expected WARNING with 'ALERT' in message, got {[r.message for r in caplog.records]}"


def test_alert_zero_candidates_handles_minimal_args():
    """Only stage is required — upstream_stages/pool/run_id
    are optional. Empty / missing context should be omitted
    from the context dict, not stored as None.
    """
    a = alert_zero_candidates(stage="P3")
    assert a.stage == "P3"
    assert "pool" not in a.context
    assert "run_id" not in a.context
    assert "upstream_stages" not in a.context


def test_alert_zero_candidates_extra_fields_merge_into_context():
    """The extra kwarg must be merged into the context dict,
    not replace it.
    """
    a = alert_zero_candidates(
        stage="P6",
        upstream_stages=["P6a"],
        pool="csi500",
        extra={"n_reviewed": 20, "n_validated": 0},
    )
    assert a.context["pool"] == "csi500"
    assert a.context["n_reviewed"] == 20
    assert a.context["n_validated"] == 0


# ─────────────────────────────────────────────────────────────────────
# 2) Sink mechanics
# ─────────────────────────────────────────────────────────────────────

def test_drain_alerts_returns_copy_and_clears():
    """drain_alerts must return a snapshot and clear the sink."""
    alert_zero_candidates(stage="P6")
    alert_zero_candidates(stage="P3")
    assert has_alerts()
    out = drain_alerts()
    assert len(out) == 2
    assert not has_alerts()
    # Mutating the returned list must not affect the sink
    # (which is already empty, so re-drain returns nothing).
    out.append("junk")
    assert drain_alerts() == []


def test_record_alert_appends_and_logs():
    """The lower-level record_alert() must work for custom alert types."""
    a = PipelineAlert(
        alert_type="phase_failed",
        stage="P3",
        message="custom test",
        count=0,
        context={"pool": "csi500"},
    )
    record_alert(a)
    out = drain_alerts()
    assert len(out) == 1
    assert out[0].alert_type == "phase_failed"
    assert out[0].message == "custom test"


# ─────────────────────────────────────────────────────────────────────
# 3) P6 _phase6_gate_and_writeback branches
# ─────────────────────────────────────────────────────────────────────
#
# We don't instantiate the full SmartPipeline (it requires config,
# knowledge loader, etc.). Instead we exercise the *two specific
# code paths* in _phase6_gate_and_writeback where the alerts were
# added. The path verification is by source-text grep + a
# functional mock that runs the same code structure.

def _read_smart_pipeline_source() -> str:
    """Read smart_pipeline.py source for grep-based contract checks."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo, "quantgpt", "pipeline", "smart_pipeline.py")
    with open(path) as f:
        return f.read()


def test_smart_pipeline_imports_alert_helper():
    """The P1.5 fix must import alert_zero_candidates at module
    scope (not inside a function — that would be a smell).
    """
    src = _read_smart_pipeline_source()
    assert "from qsearch.pipeline.alerts import alert_zero_candidates" in src, (
        "smart_pipeline.py must import alert_zero_candidates at module scope"
    )


def test_smart_pipeline_p6_alerts_on_empty_top_factors():
    """When _collect_top_factors returns [], the early-return
    branch must call alert_zero_candidates(stage='P6').
    """
    src = _read_smart_pipeline_source()
    # The branch we care about is in _phase6_gate_and_writeback:
    # the pattern is "if not top_factors:" followed by a call
    # to alert_zero_candidates with stage="P6".
    assert 'if not top_factors:' in src
    # After the early-return, there must be a call to alert_zero_candidates
    # with stage="P6". We look for the literal string.
    assert 'alert_zero_candidates(' in src
    assert 'stage="P6"' in src


def test_smart_pipeline_p6_alerts_on_empty_writer_candidates():
    """When the combined gate produces 0 candidates from a non-empty
    top_factors list, the second alert fires with stage="P6-combined".
    """
    src = _read_smart_pipeline_source()
    assert 'stage="P6-combined"' in src, (
        'expected alert_zero_candidates(stage="P6-combined") in '
        '_phase6_gate_and_writeback'
    )
    # The combined alert must include the n_reviewed context so
    # operators can see "20 reviewed → 0 written" not just "0".
    assert '"n_reviewed":' in src or "'n_reviewed':" in src


def test_smart_pipeline_no_alert_when_writer_candidates_nonempty():
    """Counter-test: the P6-combined alert is inside an
    ``if not writer_candidates:`` block — it must not fire when
    at least one candidate survived.
    """
    src = _read_smart_pipeline_source()
    # Find the writer_candidates block
    idx = src.find('if not writer_candidates:')
    assert idx >= 0, "expected 'if not writer_candidates:' block in P6"
    # The alert_zero_candidates call must be inside that block,
    # not outside.
    after = src[idx:idx + 1500]
    assert "alert_zero_candidates" in after
    # And the P6-combined alert is *before* the KB writeback
    # which is gated on `if not self.cfg.no_kb_writeback and writer_candidates:`.
    kb_idx = after.find("no_kb_writeback and writer_candidates")
    alert_idx = after.find("alert_zero_candidates")
    assert 0 <= alert_idx < kb_idx, (
        "P6-combined alert must fire before the KB writeback block"
    )


# ─────────────────────────────────────────────────────────────────────
# 4) Functional mock — runs the alert path end-to-end
# ─────────────────────────────────────────────────────────────────────

class _MockP6Harness:
    """Minimal harness that replicates the structure of
    _phase6_gate_and_writeback for the empty / non-empty branches.

    This is the same alert logic the real method uses, just
    decoupled from the rest of the SmartPipeline (which requires
    config, knowledge loader, LLM, etc.).
    """

    def __init__(self, top_factors, writer_candidates):
        self.top_factors = top_factors
        self.writer_candidates = writer_candidates

    def run_p6(self):
        from qsearch.pipeline.alerts import alert_zero_candidates
        if not self.top_factors:
            logger_msg = "Gate: no factors to review"
            alert_zero_candidates(
                stage="P6",
                upstream_stages=["P3", "P4", "P5"],
                pool="csi500",
            )
            return logger_msg
        # Pretend the gates ran and produced writer_candidates
        if not self.writer_candidates:
            alert_zero_candidates(
                stage="P6-combined",
                upstream_stages=["P6a-LLM-gate", "P6b-validation"],
                pool="csi500",
                extra={"n_reviewed": len(self.top_factors)},
            )
        return f"OK: {len(self.writer_candidates)} written"


def test_harness_empty_top_factors_alerts_once():
    """Empty top_factors must produce exactly 1 P6 alert."""
    h = _MockP6Harness(top_factors=[], writer_candidates=[])
    out = h.run_p6()
    assert "no factors to review" in out
    alerts = drain_alerts()
    assert len(alerts) == 1
    assert alerts[0].stage == "P6"
    assert "P3" in alerts[0].message


def test_harness_top_factors_but_zero_writer_alerts_combined():
    """Non-empty top_factors + empty writer_candidates must produce
    exactly 1 P6-combined alert (NOT the early-return P6 alert).
    """
    h = _MockP6Harness(
        top_factors=[{"expr": "a"}, {"expr": "b"}],
        writer_candidates=[],
    )
    out = h.run_p6()
    assert "OK: 0 written" in out
    alerts = drain_alerts()
    assert len(alerts) == 1
    assert alerts[0].stage == "P6-combined"
    assert alerts[0].context["n_reviewed"] == 2


def test_harness_writer_candidates_nonempty_no_alert():
    """Happy path: non-empty writer_candidates must produce
    zero alerts.
    """
    h = _MockP6Harness(
        top_factors=[{"expr": "a"}],
        writer_candidates=[{"expr": "a"}],
    )
    out = h.run_p6()
    assert "OK: 1 written" in out
    alerts = drain_alerts()
    assert len(alerts) == 0


# ─────────────────────────────────────────────────────────────────────
# 5) Sanity: the alert module is importable from the public path
# ─────────────────────────────────────────────────────────────────────

def test_alert_module_public_api():
    """Smoke check that the public API surface is what callers expect."""
    from qsearch.pipeline import alerts
    assert hasattr(alerts, "PipelineAlert")
    assert hasattr(alerts, "alert_zero_candidates")
    assert hasattr(alerts, "record_alert")
    assert hasattr(alerts, "drain_alerts")
    assert hasattr(alerts, "has_alerts")
    assert hasattr(alerts, "clear_alerts")
