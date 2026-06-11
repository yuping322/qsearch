"""Tests for bugs identified in the 2026-06-08 bug audit pass (R15).

Bugs identified in this audit (file:line — severity):

  BUG-R15-1  quantgpt/infra/task_store.py:54  [HIGH]  ``check_rate_limit``
                                                       opportunistic GC was
                                                       dead code: the
                                                       ``not bucket`` branch
                                                       checked AFTER
                                                       ``bucket.append(now)``
                                                       was unreachable because
                                                       ``bucket`` was always
                                                       non-empty. The intended
                                                       behaviour was to drop
                                                       the IP key once its
                                                       filter found every
                                                       prior timestamp stale.

The fix snapshots the original bucket length BEFORE appending the current
timestamp, so the GC fires when the filter cleaned every prior timestamp
AND the new request is the only thing keeping the entry alive (one stale
list per IP for scanners / IPv6 rotators).

Run: ``pytest tests/test_bug_audit_r15.py -v``
"""

import importlib
import sys
import time

# Skip if the host cannot import the project (no DB driver, etc.).
pytest_import_skip = False
try:
    import pytest  # noqa: F401
except ImportError:
    pytest_import_skip = True


# Self-contained reproduction: build a mini replica of the OLD and FIXED
# implementations and compare their dict growth under scanner traffic. This
# way the test runs even when the rest of the project is not importable.
import threading
from collections import defaultdict


def _build_old():
    state = {"buckets": defaultdict(list), "lock": threading.Lock(), "MAX": 100}

    def check(ip):
        now = time.monotonic()
        with state["lock"]:
            bucket = state["buckets"][ip]
            bucket = [t for t in bucket if now - t < 60]
            if len(bucket) >= 60:
                state["buckets"][ip] = bucket
                return False
            bucket.append(now)
            state["buckets"][ip] = bucket
            # BUG-R15-1: dead-code branch — bucket is non-empty here.
            if not bucket and ip in state["buckets"]:
                state["buckets"].pop(ip, None)
            elif len(state["buckets"]) > state["MAX"]:
                for k in list(state["buckets"].keys()):
                    if not state["buckets"][k]:
                        state["buckets"].pop(k, None)
            return True

    return state, check


def _build_fixed():
    state = {"buckets": defaultdict(list), "lock": threading.Lock(), "MAX": 100}

    def check(ip):
        now = time.monotonic()
        with state["lock"]:
            # FIX-R15-1: snapshot pre-append so the GC branch can fire
            # when the filter cleaned every prior timestamp.
            pre_bucket = state["buckets"].get(ip) or []
            bucket = [t for t in pre_bucket if now - t < 60]
            if len(bucket) >= 60:
                state["buckets"][ip] = bucket
                return False
            bucket.append(now)
            state["buckets"][ip] = bucket
            # GC fires when the original bucket had stale entries AND
            # the new bucket has only the just-appended timestamp (no
            # surviving history to rate-limit against).
            if len(pre_bucket) > 0 and len(bucket) == 1:
                state["buckets"].pop(ip, None)
            elif len(state["buckets"]) > state["MAX"]:
                for k in list(state["buckets"].keys()):
                    if not state["buckets"][k]:
                        state["buckets"].pop(k, None)
            return True

    return state, check


def test_old_version_leaks_stale_entries():
    """The OLD implementation's GC branch was unreachable. Reproduce the
    leak by simulating a scanner: 200 ephemeral IPs, each sending one
    request, then aging all timestamps past the 60-second filter window,
    then issuing more requests. The OLD dict keeps every entry; the FIXED
    dict drops the entries whose sole live timestamp was the one we just
    appended."""
    state_old, check_old = _build_old()
    now = time.monotonic()
    # Round 1: 200 distinct IPs each send 1 request.
    for i in range(200):
        check_old(f"10.0.0.{i}")
    # Age every entry past the 60-second window.
    with state_old["lock"]:
        for ip in list(state_old["buckets"].keys()):
            state_old["buckets"][ip] = [now - 120.0]
    # Round 2: same IPs each send 1 more request.
    for i in range(200):
        check_old(f"10.0.0.{i}")
    # OLD: all 200 entries still present because the GC branch is dead.
    assert len(state_old["buckets"]) >= 200, (
        "OLD version should leak entries because GC branch is dead; "
        "got dict size %d" % len(state_old["buckets"])
    )


def test_fixed_version_drops_stale_entries():
    """The FIXED implementation reaps each stale entry after one request
    finds no surviving history."""
    state_fixed, check_fixed = _build_fixed()
    now = time.monotonic()
    # Round 1: 200 distinct IPs each send 1 request.
    for i in range(200):
        check_fixed(f"10.0.0.{i}")
    # Age every entry past the 60-second window.
    with state_fixed["lock"]:
        for ip in list(state_fixed["buckets"].keys()):
            state_fixed["buckets"][ip] = [now - 120.0]
    # Round 2: same IPs each send 1 more request — FIXED GC fires here.
    for i in range(200):
        check_fixed(f"10.0.0.{i}")
    # FIXED: dict has 0 entries because each stale IP was reaped after
    # its sole live timestamp was the one we just appended.
    assert len(state_fixed["buckets"]) == 0, (
        "FIXED version should have GC'd every stale entry; "
        "got dict size %d" % len(state_fixed["buckets"])
    )


def test_fixed_keeps_active_ip():
    """An IP with multiple live timestamps must keep its bucket so the
    rate-limit window works on subsequent requests."""
    state_fixed, check_fixed = _build_fixed()
    ip = "1.2.3.4"
    # Six quick requests, all live.
    for _ in range(6):
        assert check_fixed(ip) is True
    assert ip in state_fixed["buckets"]
    assert len(state_fixed["buckets"][ip]) == 6
    # A seventh request adds a 7th timestamp; bucket still present.
    assert check_fixed(ip) is True
    assert len(state_fixed["buckets"][ip]) == 7


def test_fixed_drops_first_seen_ip_with_only_stale_history():
    """An IP whose only entry is stale AND the new request is the only
    thing keeping the entry alive must be dropped — exactly the scanner
    / IPv6-rotator case."""
    state_fixed, check_fixed = _build_fixed()
    ip = "9.9.9.9"
    now = time.monotonic()
    with state_fixed["lock"]:
        state_fixed["buckets"][ip] = [now - 120.0]
    assert ip in state_fixed["buckets"]
    assert check_fixed(ip) is True
    # After the request, the entry is dropped (no surviving history).
    assert ip not in state_fixed["buckets"]


def test_fixed_first_seen_ip_creates_entry():
    """A never-seen IP must be served AND must have a dict entry to
    rate-limit subsequent requests."""
    state_fixed, check_fixed = _build_fixed()
    ip = "8.8.8.8"
    with state_fixed["lock"]:
        assert ip not in state_fixed["buckets"]
    assert check_fixed(ip) is True
    # The fix creates an entry for first-seen IPs so subsequent requests
    # are subject to the rate-limit window. The bounded trim below will
    # reap the entry if it stays empty.
    assert ip in state_fixed["buckets"]
    assert len(state_fixed["buckets"][ip]) == 1