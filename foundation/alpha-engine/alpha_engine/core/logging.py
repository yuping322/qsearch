"""Centralized logging for QuantGPT.

Every entry point calls :func:`setup_logging` instead of
``logging.basicConfig``. Console (stderr) and an optional log file
always share the same formatter, so console output and ``logs/*.log``
stay in sync across all ``python -m quantgpt.xxx`` invocations.

``setup_logging`` tears down any prior handlers on the root logger
first, so it is the single source of truth for log format / level /
handlers in this process — no matter which module got imported first.
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

_FMT = "%(asctime)s %(name)s %(levelname)s %(message)s"
_DEFAULT_LEVEL = "INFO"
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3")


def _resolve_level(level) -> int:
    if level is None:
        level = os.environ.get("QUANTGPT_LOG_LEVEL", _DEFAULT_LEVEL).upper()
    if isinstance(level, str):
        return getattr(logging, level, logging.INFO)
    return int(level)


def setup_logging(log_file: "str | Path | None" = None, level=None, *, stream: bool = True) -> "Path | None":
    """Configure root logger: StreamHandler(stderr) + optional FileHandler.

    Idempotent — all existing root handlers are closed and removed before
    new ones are installed. Safe to call again (e.g. from the pipeline
    runner's main entry) to add a file handler after the process has
    already started logging to the console.

    Also installs the cross-run log dedup handler (see
    ``quantgpt.infra.dedup_logging``) so repeated warnings such as
    "Missing money flow columns" do not flood the log file. Disable
    by setting ``QUANTGPT_LOG_DEDUP=0`` in the environment.

    v3.7: pytest's ``caplog`` fixture installs a special
    ``LogCaptureHandler`` on the root logger before this function runs
    (because quantgpt modules call ``setup_logging()`` at import time).
    We must preserve that handler so test fixtures can still see log
    records. We detect it by class name and skip removal.
    When *stream* is ``False`` the StreamHandler is omitted entirely,
    useful for scripts whose output is redirected to a file and should
    not duplicate every log line via stderr.

    Returns the resolved log file path, or ``None`` if ``log_file`` was
    not provided.
    """
    lvl = _resolve_level(level)
    formatter = logging.Formatter(_FMT)
    root = logging.getLogger()
    root.setLevel(lvl)

    # v3.7: keep pytest's caplog handler (LogCaptureHandler) alive.
    for h in root.handlers[:]:
        if h.__class__.__name__ == "LogCaptureHandler":
            continue
        try:
            h.close()
        except Exception:
            pass
        root.removeHandler(h)

    if stream:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(formatter)
        sh.setLevel(lvl)
        root.addHandler(sh)

    file_path: "Path | None" = None
    if log_file is not None:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(file_path)
        fh.setFormatter(formatter)
        # v3.7: set FileHandler level to NOTSET so it inherits the root
        # logger's level. This lets callers dynamically bump the root
        # level to DEBUG (e.g. for diagnostic runs) without the file
        # silently dropping the new records.
        fh.setLevel(logging.NOTSET)
        root.addHandler(fh)

    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Install dedup handler unless explicitly disabled. Defaults to a
    # 60s window: short enough that operators see fresh warnings within
    # a minute, long enough to collapse a 4.6MB log-spam run to <1MB.
    if os.environ.get("QUANTGPT_LOG_DEDUP", "1") not in ("0", "false", "off", "no"):
        try:
            from alpha_engine.infra.dedup_logging import install_dedup_handler
            install_dedup_handler(window_seconds=60.0, level=logging.WARNING)
        except Exception as e:  # pragma: no cover - defensive
            # Logging must never crash the host; the dedup handler is
            # best-effort and downstream code keeps running without it.
            sys.stderr.write(f"[QuantGPT] dedup handler install failed: {e}\n")

    return file_path


def setup_pipeline_logging(log_dir: "str | Path | None" = None) -> Path:
    """Pipeline convenience: timestamped log file under ``logs/``."""
    if log_dir is None:
        log_dir = Path.cwd() / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"pipeline_{ts}.log"
    setup_logging(log_file=log_path)
    return log_path
