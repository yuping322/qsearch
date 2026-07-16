"""Unit tests for PIT audit logic (check_proof_sufficient)."""

from __future__ import annotations

from tools.pit_lhb_audit import check_proof_sufficient


def test_proof_insufficient_when_few_entries():
    result = check_proof_sufficient([])
    assert not result["sufficient"]
    assert result["n_entries"] == 0
    assert result["required"] == 20


def test_proof_insufficient_below_threshold():
    entries = [{"verified": "True"}] * 19
    result = check_proof_sufficient(entries)
    assert not result["sufficient"]
    assert result["n_entries"] == 19


def test_proof_sufficient_above_threshold():
    entries = [{"verified": "True"}] * 20
    result = check_proof_sufficient(entries)
    assert result["sufficient"]


def test_proof_insufficient_below_95():
    entries = [{"verified": "True"}] * 18 + [{"verified": "False"}] * 2
    result = check_proof_sufficient(entries)
    assert not result["sufficient"]  # 18/20 = 90% < 95%


def test_proof_exact_95_percent():
    entries = [{"verified": "True"}] * 19 + [{"verified": "False"}] * 1
    result = check_proof_sufficient(entries)
    # 19/20 = 0.95 exactly, >= 0.95 -> sufficient
    assert result["sufficient"]
