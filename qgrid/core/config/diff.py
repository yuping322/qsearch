"""Re-export from alpha_engine.core.config.diff.

DEVICE and DTYPE are lazy-loaded via __getattr__ so that importing
this module does NOT pull torch into the process.
"""
from alpha_engine.core.config.diff import *  # noqa: F401, F403


def __getattr__(name: str):
    """Lazy torch-backed re-exports (DEVICE, DTYPE)."""
    if name in ("DEVICE", "DTYPE"):
        from alpha_engine.core.config import diff as _core
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
