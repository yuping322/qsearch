"""DiffSearch engine (torch-dependent, loaded lazily)."""
import importlib


def __getattr__(name: str):
    """Defer `import torch` until a symbol is actually accessed.

    BUG-AUDIT fix (R5+ Bug 30): the previous implementation did
    ``except ImportError: pass`` for sub-attribute access, which meant
    a missing optional dependency (e.g. ``torch`` not installed) on a
    *valid* submodule import would silently turn into ``AttributeError``.
    That makes it impossible for the user to distinguish "the symbol
    doesn't exist" from "the symbol exists but its import chain failed
    because torch is missing". Now we re-raise ImportError so the
    diagnostic points at the real cause.

    BUG-AUDIT fix (R5+ Bug 32 follow-up): we must NOT trigger the lazy
    loader for dunder / private attributes (e.g. ``__wrapped__``,
    ``__class__``, ``__path__``). Tools like ``inspect.getsource`` and
    importlib's machinery probe these; running the loader for them
    would (a) try to import a non-existent ``qsearch.engine.diff.
    __wrapped__`` submodule and (b) needlessly hit any optional
    dependency. Filter them out so the natural ``AttributeError``
    surfaces.
    """
    # BUG-AUDIT fix (R5+ Bug 32 follow-up): skip dunder / private probes
    # so ``inspect.getsource`` and friends work without invoking the
    # loader against a non-existent submodule.
    if name.startswith("_"):
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )
    _lazy = {
        "DiffAlphaSearcher": "qsearch.engine.diff.searcher",
        "DiffSearchResult": "qsearch.engine.diff.searcher",
        "DiffSearchConfig": "qsearch.engine.diff.config",
    }
    if name in _lazy:
        # Let ImportError propagate so the user sees the real missing
        # dependency (e.g. torch) instead of a misleading AttributeError.
        module = importlib.import_module(_lazy[name])
        obj = getattr(module, name)
        # Cache in globals so __getattr__ is only hit once per name
        globals()[name] = obj
        return obj
    # Allow accessing submodules directly (e.g. diff.searcher).
    # Re-raise ImportError so the user can see the missing dep.
    module = importlib.import_module(f".{name}", __name__)
    globals()[name] = module
    return module
