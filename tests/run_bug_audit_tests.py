#!/usr/bin/env python3
"""Standalone runner for test_bug_audit_20260611.py.

Usage:
    python tests/run_bug_audit_tests.py          # compact output
    python tests/run_bug_audit_tests.py -v       # verbose
"""

import importlib.util
import inspect
import os
from pathlib import Path
import sys
import tempfile
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Packages are nested under foundation/
FOUNDATION_PATHS = [
    os.path.join(PROJECT_ROOT, "foundation", "alpha-engine"),
    os.path.join(PROJECT_ROOT, "foundation", "alpha-search"),
]
for p in FOUNDATION_PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)


def import_test_module():
    """Import test_bug_audit_20260611.py, stubbing out pytest."""
    import types
    pytest_stub = types.ModuleType("pytest")

    class MarkStub:
        def __getattr__(self, name):
            return lambda *a, **kw: (a[0] if a else (lambda f: f))

    pytest_stub.mark = MarkStub()
    sys.modules["pytest"] = pytest_stub

    spec = importlib.util.spec_from_file_location(
        "test_bug_audit_20260611",
        os.path.join(PROJECT_ROOT, "tests", "test_bug_audit_20260611.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_tests(mod, verbose):
    import unittest
    passed = failed = skipped = 0
    errors = []

    for name in sorted(dir(mod)):
        cls = getattr(mod, name)
        if not (isinstance(cls, type) and name.startswith("Test")):
            continue

        try:
            instance = cls()
        except Exception as e:
            print(f"  FAIL  {name} (cannot instantiate): {e}")
            failed += 1
            errors.append((name, e, traceback.format_exc()))
            continue

        method_names = sorted(
            m for m in dir(cls) if m.startswith("test_")
        )
        if not method_names:
            continue

        for method_name in method_names:
            method = getattr(instance, method_name)
            sig = inspect.signature(method)
            kwargs = {}
            if "tmp_path" in sig.parameters:
                kwargs["tmp_path"] = Path(tempfile.mkdtemp())

            label = f"{name}.{method_name}"
            try:
                method(**kwargs)
                if verbose:
                    print(f"  PASS  {label}")
                passed += 1
            except unittest.SkipTest as e:
                if verbose:
                    print(f"  SKIP  {label} — {e}")
                skipped += 1
            except Exception as e:
                if verbose:
                    print(f"  FAIL  {label}")
                failed += 1
                errors.append((label, e, traceback.format_exc()))

    return passed, failed, skipped, errors


def main():
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    print("=" * 60)
    print("  Bug Audit Test Suite — 2026-06-11")
    print("=" * 60)
    print()

    mod = import_test_module()
    passed, failed, skipped, errors = run_tests(mod, verbose=verbose)

    if not verbose and passed + failed + skipped > 0:
        print(f"  {passed} passed, {skipped} skipped, {failed} failed")

    if errors:
        print()
        for label, exc, tb in errors:
            print(f"  [{label}]")
            for line in tb.strip().splitlines():
                print(f"    {line}")
            print()

    print()
    print("=" * 60)
    print(f"  Total: {passed} passed, {skipped} skipped, {failed} failed")
    print("=" * 60)
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
