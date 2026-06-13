"""Backward-compat re-export — moved to qsearch.infra.resource_lock."""
import warnings
warnings.warn(
    "qsearch.pipeline._single_instance is deprecated; use qsearch.infra.resource_lock",
    DeprecationWarning, stacklevel=2,
)
from qsearch.infra.resource_lock import (  # noqa: F401
    single_instance_lock,
    resource_lock,
    try_resource_lock,
    _clean_stale_lock,
    _acquire_fcntl_lock,
    _read_pid,
    _pid_alive,
    LOCK_FILENAME,
    LOCK_ACQUIRE_TIMEOUT_S,
    LOCK_RETRY_INTERVAL_S,
    RESOURCE_LOCK_TIMEOUT_S,
    RESOURCE_LOCK_DIR,
)
