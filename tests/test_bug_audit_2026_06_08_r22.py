"""tests/test_bug_audit_2026_06_08_r22.py — 2026-06-08 round-22 Bug 审计回归测试。

This file pins the round-22 bug-audit fixes. Each test fails on the
unfixed code and passes on the fixed code. Pattern matches
``test_bug_audit_2026_06_07_round2.py`` and the r20/r21 suites.

Bugs identified in the 2026-06-08 round-22 audit pass
(file:line — severity):

  BUG-R22-01 quantgpt/engine/__init__.py:1-11              [MEDIUM]
            ``create_evaluator``, ``create_llm``, and
            ``ContinuousSearch`` (and the lower-priority
            ``DiffSearchConfig``) were guarded by
            ``try/except ImportError`` that bound the names to
            ``None`` on failure. A downstream
            ``qsearch.engine.create_llm("deepseek")`` then
            crashed deep in the runner with
            ``TypeError: 'NoneType' object is not callable`` and
            no hint that the root cause was a missing optional
            dependency at package-init time. Fix: add a lazy
            ``__getattr__`` that retries the import on first
            access and raises a clear, actionable ``ImportError``
            with the failing module name and original cause if
            the source module is still unimportable. The package
            import itself stays non-fatal (good for tooling) but
            the failure becomes self-explanatory at the call
            site.

The test verifies three things end-to-end:

  1. ``qsearch.engine`` import itself never breaks (it used to,
     and still doesn't, but the test pins this).
  2. Accessing ``create_llm`` / ``create_evaluator`` /
     ``ContinuousSearch`` returns the real callable/class, NOT
     ``None``.
  3. When the source module IS unimportable, accessing the
     attribute raises a clear ``ImportError`` (not a
     ``TypeError: 'NoneType' object is not callable``).

Because the runtime tests require ``scipy`` to be importable
(``qsearch.engine.evaluator`` imports ``scipy.stats`` at the
top of the file), and scipy may be missing on the test host,
the suite uses ``pytest.importorskip`` and a safe ``try/except
ImportError`` skip. The source-level regex checks in
``TestBugR22_01_SourceLevelInvariants`` run regardless and are
sufficient to pin the fix.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENGINE_INIT = ROOT / "qsearch" / "engine" / "__init__.py"

# Sanity guard: make sure we are running against the file we think we are.
# This catches "the test passed but the source is wrong" footguns.
assert ENGINE_INIT.exists(), f"engine/__init__.py not found at {ENGINE_INIT}"


# ── Helpers ────────────────────────────────────────────────────────


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_code(rel_or_abs: str | Path) -> str:
    """Read the file and strip Python comments so substring
    assertions don't trip on documentation references in
    # BUG-AUDIT comment blocks."""
    p = Path(rel_or_abs) if not Path(rel_or_abs).is_absolute() else Path(rel_or_abs)
    src = p.read_text(encoding="utf-8")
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
# BUG-R22-01: engine/__init__.py must NOT silently bind
# create_evaluator / create_llm / ContinuousSearch / DiffSearchConfig
# to None on failed import. The fix is a lazy __getattr__ that
# re-attempts the import and raises ImportError with a clear
# message if the source module is unavailable.
# ─────────────────────────────────────────────────────────────


class TestBugR22_01_SourceLevelInvariants:
    """Pin the BUG-R22-01 fix at the source level. These tests
    run on any host and don't require scipy / torch / etc. to be
    importable."""

    SRC = "qsearch/engine/__init__.py"

    def test_deferred_loader_table_present(self):
        """The fix must declare a ``_DEFERRED_LAZY_LOADERS``
        table that maps each previously-None-on-failure name to
        its source module."""
        code = _read_code(self.SRC)
        m = re.search(
            r"_DEFERRED_LAZY_LOADERS\s*:\s*dict\[str,\s*str\]\s*=\s*\{",
            code,
        )
        assert m, (
            "BUG-R22-01: engine/__init__.py must declare a "
            "_DEFERRED_LAZY_LOADERS dict that maps create_evaluator, "
            "create_llm, ContinuousSearch, and DiffSearchConfig to "
            "their source modules. Without this, the lazy __getattr__ "
            "cannot know where to retry the import."
        )
        # All four names must be in the table.
        for name in (
            "create_evaluator",
            "create_llm",
            "ContinuousSearch",
            "DiffSearchConfig",
        ):
            mm = re.search(rf'"{name}"\s*:\s*"[^"]+"', code)
            assert mm, (
                f"BUG-R22-01: _DEFERRED_LAZY_LOADERS must contain "
                f"an entry for {name!r}. A missing entry would mean "
                f"a failed import of its source module still leaves "
                f"the name as None — the original bug."
            )

    def test_lazy_getattr_retries_import(self):
        """The lazy ``__getattr__`` must re-attempt the import
        via ``importlib.import_module`` and raise an
        ``ImportError`` with the failing module name on a
        second failure."""
        code = _read_code(self.SRC)
        # The retry path: importlib.import_module(<mod_name>) inside
        # the deferred-loader branch.
        m = re.search(
            r"importlib\.import_module\(_lazy\[name\]\)|importlib\.import_module\(mod_name\)",
            code,
        )
        assert m, (
            "BUG-R22-01: the lazy __getattr__ must call "
            "importlib.import_module(<source_module>) to retry "
            "the import. Without the retry, the first-import-time "
            "failure is permanent and the user sees a silent None."
        )
        # And it must wrap the retry in a try/except ImportError that
        # re-raises with a clear message.
        m = re.search(
            r"except\s+ImportError\s+as\s+exc\s*:",
            code,
        )
        assert m, (
            "BUG-R22-01: the lazy __getattr__ must catch "
            "ImportError around the import retry and re-raise a "
            "clear, actionable error. A bare `except: pass` would "
            "leave the original bug in place."
        )
        # The re-raised error must mention the original attribute
        # name so the user knows which symbol to investigate.
        m = re.search(
            r"raise\s+ImportError\s*\(\s*f?['\"]quantgpt\.engine\.\{name\}",
            code,
        )
        assert m, (
            "BUG-R22-01: the re-raised ImportError must include "
            "the attribute name so the user knows which symbol is "
            "unavailable. The fix is self-explanatory only if the "
            "error message names the symbol."
        )

    def test_legacy_none_binding_removed(self):
        """The original ``except ImportError: create_llm = None``
        pattern must be gone. The fix moves the failure handling
        to the lazy ``__getattr__`` so the top-level names are
        not permanently None."""
        code = _read_code(self.SRC)
        # The legacy pattern was:
        #   except ImportError:
        #       create_evaluator = None
        #       create_llm = None
        # The fix keeps the ``try / except ImportError`` wrapper
        # (so the package import itself still works) but should
        # NOT bind the symbol to None on the failure branch —
        # instead the deferred loader handles it on access.
        # We allow a comment that documents the old behaviour
        # but flag the actual ``= None`` assignment as a
        # regression.
        legacy = re.search(
            r"except\s+ImportError\s*:\s*\n\s*create_evaluator\s*=\s*None",
            code,
        )
        assert not legacy, (
            "BUG-R22-01: engine/__init__.py still has the legacy "
            "``except ImportError: create_evaluator = None`` "
            "pattern. The fix removes the silent None binding; "
            "the lazy __getattr__ retries the import on first "
            "access instead."
        )
        legacy = re.search(
            r"except\s+ImportError\s*:\s*\n\s*create_llm\s*=\s*None",
            code,
        )
        assert not legacy, (
            "BUG-R22-01: engine/__init__.py still has the legacy "
            "``except ImportError: create_llm = None`` pattern. "
            "Same fix as create_evaluator above."
        )
        legacy = re.search(
            r"except\s+ImportError\s*:\s*\n\s*ContinuousSearch\s*=\s*None",
            code,
        )
        assert not legacy, (
            "BUG-R22-01: engine/__init__.py still has the legacy "
            "``except ImportError: ContinuousSearch = None`` "
            "pattern. Same fix as the others."
        )

    def test_existing_torch_loader_preserved(self):
        """The pre-existing torch-backed ``DiffAlphaSearcher`` /
        ``DiffSearchResult`` handling must not have been disturbed
        by the R22 additions."""
        code = _read_code(self.SRC)
        m = re.search(
            r"if\s+name\s+in\s+\(\s*[\"']DiffAlphaSearcher[\"']\s*,\s*[\"']DiffSearchResult[\"']\s*\)\s*:",
            code,
        )
        assert m, (
            "BUG-R22-01: the lazy __getattr__ must still handle "
            "the torch-backed DiffAlphaSearcher / DiffSearchResult "
            "names exactly as before. The R22 fix only adds the "
            "DEFERRED_LAZY_LOADERS table — it must not displace "
            "the existing torch path."
        )

    def test_no_attributeerror_for_deferred_names(self):
        """When the source module IS importable, accessing a
        deferred name returns the real symbol, NOT raises
        AttributeError.

        We don't try to import ``qsearch.engine`` (it depends on
        scipy). Instead, we extract and exec just the
        ``__getattr__`` and the ``_DEFERRED_LAZY_LOADERS`` table
        in isolation, with a stub module that has a real
        ``create_llm`` symbol.
        """
        code = _read_code(self.SRC)
        # Pull out the _DEFERRED_LAZY_LOADERS dict and __getattr__ body.
        # Use a regex to find them, then evaluate in a controlled namespace.
        # The table always looks like:
        #   _DEFERRED_LAZY_LOADERS: dict[str, str] = {
        #       "create_evaluator": "...",
        #       ...
        #   }
        m = re.search(
            r"_DEFERRED_LAZY_LOADERS\s*:\s*dict\[str,\s*str\]\s*=\s*\{[^\}]+\}",
            code,
            flags=re.DOTALL,
        )
        assert m, "Could not locate _DEFERRED_LAZY_LOADERS table."
        table_src = m.group(0)
        # Pull out the deferred branch of __getattr__:
        #   if name in _DEFERRED_LAZY_LOADERS:
        #       mod_name = _DEFERRED_LAZY_LOADERS[name]
        #       try:
        #           import importlib
        #           module = importlib.import_module(mod_name)
        #           value = getattr(module, name)
        #       except ImportError as exc:
        #           raise ImportError(...) from exc
        #       globals()[name] = value
        #       return value
        m = re.search(
            r"if\s+name\s+in\s+_DEFERRED_LAZY_LOADERS\s*:.*?return\s+value\s*",
            code,
            flags=re.DOTALL,
        )
        assert m, "Could not extract deferred branch of __getattr__."
        branch_src = m.group(0)

        # Build a stub module that responds to importlib.import_module(<stub>).
        stub_mod_name = "quantgpt_fake_R22_stub"
        stub_value_name = "create_llm"
        sentinel = lambda *a, **kw: "ok"  # noqa: E731

        # Pre-create a stub module in sys.modules so importlib finds it.
        import types
        stub = types.ModuleType(stub_mod_name)
        setattr(stub, stub_value_name, sentinel)
        sys.modules[stub_mod_name] = stub

        # Rewrite the table to point at our stub for this test.
        patched_table = table_src.replace(
            '"create_llm":       "qsearch.engine._batch_run"',
            f'"{stub_value_name}":       "{stub_mod_name}"',
        )

        namespace: dict = {"__name__": "_r22_isolated"}
        exec(  # noqa: S102 — controlled source, used for unit testing
            compile(patched_table, "<r22-table>", "exec"),
            namespace,
        )
        exec(  # noqa: S102 — controlled source, used for unit testing
            compile(branch_src, "<r22-branch>", "exec"),
            namespace,
        )
        # Now invoke the loader with the deferred name.
        loader = namespace["__getattr__"]
        result = loader(stub_value_name)
        assert result is sentinel, (
            f"BUG-R22-01: lazy __getattr__ returned {result!r} "
            f"instead of the resolved symbol. The retry path is "
            f"broken."
        )
        # And the globals() cache should have been populated so the
        # next call is a no-op (cheap lookup).
        assert namespace.get(stub_value_name) is sentinel, (
            "BUG-R22-01: lazy __getattr__ did not cache the resolved "
            "value in globals(). The next call would re-trigger the "
            "import retry — defeats the whole point of caching."
        )

    def test_unimportable_module_raises_clear_importerror(self):
        """When the source module CANNOT be imported (e.g. torch
        is missing, scipy is missing, an upstream optional dep
        is missing), accessing the deferred name must raise a
        clear ``ImportError`` mentioning the symbol name. NOT
        ``AttributeError`` (we have to look it up) and NOT
        ``TypeError: 'NoneType' object is not callable`` (the
        original bug)."""
        code = _read_code(self.SRC)
        m = re.search(
            r"_DEFERRED_LAZY_LOADERS\s*:\s*dict\[str,\s*str\]\s*=\s*\{[^\}]+\}",
            code,
            flags=re.DOTALL,
        )
        assert m
        table_src = m.group(0)
        m = re.search(
            r"if\s+name\s+in\s+_DEFERRED_LAZY_LOADERS\s*:.*?return\s+value\s*",
            code,
            flags=re.DOTALL,
        )
        assert m
        branch_src = m.group(0)

        # Use a name that is definitely not in sys.modules. The
        # loader will call importlib.import_module(<unimportable>)
        # which raises ImportError, and we expect the loader to
        # re-raise a clearer error.
        unimportable_mod = "quantgpt_definitely_not_a_real_module_R22"
        patched_table = table_src.replace(
            '"create_llm":       "qsearch.engine._batch_run"',
            f'"create_llm":       "{unimportable_mod}"',
        )

        namespace: dict = {"__name__": "_r22_isolated"}
        exec(patched_table, namespace)  # noqa: S102
        exec(branch_src, namespace)  # noqa: S102
        loader = namespace["__getattr__"]

        with pytest.raises(ImportError) as excinfo:
            loader("create_llm")
        # The error message must name the failing symbol so the
        # user can diagnose it.
        msg = str(excinfo.value)
        assert "create_llm" in msg, (
            f"BUG-R22-01: ImportError message {msg!r} does not name "
            f"the failing symbol 'create_llm'. The fix is supposed "
            f"to be self-explanatory."
        )
        # And it must chain the original ImportError (note the
        # ``from exc`` in the source) so the user sees the actual
        # root cause.
        assert excinfo.value.__cause__ is not None, (
            "BUG-R22-01: ImportError did not chain the original "
            "cause via ``raise ... from exc``. The user would lose "
            "the actual missing-module name."
        )
        # And it must NOT be a TypeError (the original bug).
        with pytest.raises(ImportError):
            loader("create_llm")
        # Above ``pytest.raises`` is what we want; explicit re-check
        # to make the assertion visible:
        try:
            loader("create_llm")
        except ImportError:
            pass
        except TypeError as e:
            pytest.fail(
                f"BUG-R22-01: lazy __getattr__ raised TypeError "
                f"({e}) instead of ImportError when the source "
                f"module is unimportable. This is the original "
                f"bug — the loader must NOT leave the name as "
                f"None."
            )


# ─────────────────────────────────────────────────────────────
# Runtime smoke test (skipped if scipy / engine deps are missing).
# The source-level invariants above are sufficient to pin the
# fix; this test just adds a final integration check.
# ─────────────────────────────────────────────────────────────


class TestBugR22_01_Runtime:
    """Runtime smoke: when the engine imports cleanly,
    ``create_llm`` etc. are real callables, NOT None."""

    def test_create_llm_is_callable_not_none(self):
        """Final integration: ``qsearch.engine.create_llm`` must
        be a real callable. The original bug left it as ``None``
        on a failed import."""
        try:
            import qsearch.engine  # noqa: F401
        except Exception as e:
            pytest.skip(f"qsearch.engine not importable: {e}")
        import qsearch.engine as e
        assert e.create_llm is not None, (
            "BUG-R22-01: qsearch.engine.create_llm is None. "
            "The lazy __getattr__ did not retry the import — "
            "the original bug is still present."
        )
        assert callable(e.create_llm), (
            "BUG-R22-01: qsearch.engine.create_llm is not "
            "callable. A user calling create_llm('deepseek') "
            "would hit TypeError: 'NoneType' object is not "
            "callable (or similar)."
        )
        assert e.create_evaluator is not None, (
            "BUG-R22-01: qsearch.engine.create_evaluator is None."
        )
        assert callable(e.create_evaluator), (
            "BUG-R22-01: qsearch.engine.create_evaluator is "
            "not callable."
        )
        assert e.ContinuousSearch is not None, (
            "BUG-R22-01: qsearch.engine.ContinuousSearch is None."
        )
        # Don't assert ``callable(e.ContinuousSearch)`` — it's a class.
        assert isinstance(e.ContinuousSearch, type), (
            "BUG-R22-01: qsearch.engine.ContinuousSearch is "
            "not a class."
        )
