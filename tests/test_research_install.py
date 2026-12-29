"""Refuse changed source revisions even when package versions are unchanged."""

import json
from types import SimpleNamespace

import pytest

from scripts import verify_research_install as verify


def test_deployment_uses_verified_commit_ids(monkeypatch):
    pins = verify.pinned_commits()
    installed = dict(pins)

    def receipt(project):
        payload = {"vcs_info": {"vcs": "git", "commit_id": installed[project]}}
        return SimpleNamespace(read_text=lambda _: json.dumps(payload))

    monkeypatch.setattr(verify, "distribution", receipt)
    assert verify.verified_environment() == {
        "QSEARCH_FACTOR_COMPUTE_COMMIT": pins["factor-compute"],
        "QSEARCH_FACTOR_EVALUATION_COMMIT": pins["factor-evaluation"],
    }
    for project in pins:
        installed[project] = "0" * 40
        with pytest.raises(ValueError, match=project):
            verify.verified_environment()
        installed[project] = pins[project]
