"""In-memory task store, rate limiter, and shared helpers for API workers."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import threading
import time
import uuid as uuid_mod
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from qsearch.core.settings import settings
from qsearch.infra.models import Report as ReportModel
from qsearch.infra.models import Session as SessionModel
from qsearch.infra.models import Task as TaskModel

logger = logging.getLogger(__name__)

# ---- Configuration (sourced from pydantic-settings) ----

MAX_ACTIVE_TASKS = settings.max_active_tasks
MAX_TOTAL_TASKS = settings.max_total_tasks
TASK_TTL_SECONDS = settings.task_ttl_seconds
TASK_TIMEOUT_SECONDS = settings.task_timeout_seconds
SSE_TIMEOUT_SECONDS = settings.sse_timeout_seconds
MAX_SSE_CONNECTIONS = settings.max_sse_connections
RATE_LIMIT_PER_MINUTE = settings.rate_limit_per_minute
MAX_PROMPT_LENGTH = settings.max_prompt_length
MAX_REPORT_FILES = settings.max_report_files
MAX_DATE_RANGE_YEARS = settings.max_date_range_years

# ---- Rate limiter (in-memory, per IP) ----

_rate_buckets: dict[str, list[float]] = defaultdict(list)
_rate_lock = threading.Lock()
# BUG-AUDIT (2026-06-08, BUG-RATE-BUCKET-LEAK): the previous
# implementation only filtered the per-IP bucket timestamps but
# never evicted the IP key from ``_rate_buckets`` after the
# bucket became empty. A scanner / health-check / IPv6 rotator
# touching the API with thousands of distinct ephemeral IPs
# would grow the dict without bound (one empty list per IP).
# Fix: after filtering, drop the key if the resulting bucket
# is empty AND no further request is being recorded for this
# IP. The cap on the number of tracked IPs also bounds the
# dict in case a misbehaving caller drives the bucket full
# repeatedly for the same IP.
_MAX_RATE_BUCKETS = 10_000


def check_rate_limit(ip: str) -> bool:
    now = time.monotonic()
    with _rate_lock:
        # BUG-AUDIT (2026-06-08, BUG-RATE-GC-DEAD-CODE): the previous
        # opportunistic GC at the bottom of this function read
        # ``bucket`` AFTER ``bucket.append(now)`` — i.e. the local
        # ``bucket`` list was guaranteed non-empty by the time the
        # GC check ran, so the ``not bucket`` branch was
        # unreachable. Capture the pre-append bucket length so the
        # GC actually fires when the filter found every prior
        # timestamp stale.
        pre_bucket = _rate_buckets.get(ip) or []
        bucket = [t for t in pre_bucket if now - t < 60]
        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            _rate_buckets[ip] = bucket
            return False
        bucket.append(now)
        _rate_buckets[ip] = bucket
        # Opportunistic GC: drop the key when the *original*
        # bucket was non-empty (so it had real history) but the
        # filtered bucket is empty (every prior timestamp was
        # stale). Without this, a scanner / IPv6 rotator touching
        # the API with thousands of ephemeral IPs grows the dict
        # without bound (one stale list per IP).
        # BUG-AUDIT (BUG-RATE-BUCKET-LEAK, 2026-06-08): the
        # original implementation never popped stale IPs,
        # letting the dict grow to one entry per distinct
        # source IP (or per source-port / IPv6 rotation).
        if len(pre_bucket) > 0 and len(bucket) == 1:
            # Every pre-existing timestamp was stale AND the only
            # live timestamp is the one we just appended. We
            # could delete the entry here — the next request
            # from this IP will re-create it. But the bucket is
            # only useful to protect against rapid bursts from
            # the same IP, and1 request is not a burst. Delete
            # the entry to free memory.
            _rate_buckets.pop(ip, None)
        elif len(_rate_buckets) > _MAX_RATE_BUCKETS:
            # Bounded fallback: trim the oldest empty buckets
            # so the dict size stays manageable. A full bucket
            # is never trimmed (we still want to honour the
            # rate limit) — only IPs that the filter found
            # empty are removed.
            for k in list(_rate_buckets.keys()):
                if not _rate_buckets[k]:
                    _rate_buckets.pop(k, None)
                    if len(_rate_buckets) <= _MAX_RATE_BUCKETS:
                        break
        return True


# ---- Task store (in-memory, bounded) ----

tasks: dict[str, dict] = {}
tasks_lock = threading.Lock()
active_sse_count = 0
sse_lock = threading.Lock()

main_loop: asyncio.AbstractEventLoop | None = None


def active_task_count() -> int:
    # BUG-AUDIT (2026-06-07): hold ``tasks_lock`` while iterating
    # ``tasks.values()``. The previous implementation read the dict
    # without the lock, and concurrent writers (e.g. ``_run_backtest``
    # background threads inserting via ``with tasks_lock:``) could
    # resize the dict mid-iteration, raising ``RuntimeError:
    # dictionary changed size during iteration``. The lock is also
    # required for correctness of the per-task status check (we
    # don't want a "completed" task to be evicted from the dict by
    # ``cleanup_tasks`` between the ``.values()`` snapshot and the
    # ``status`` lookup).
    with tasks_lock:
        return sum(
            1 for t in tasks.values()
            if t.get("status") not in ("completed", "failed", "cancelled", "iteration_completed")
        )


class CancelledException(Exception):
    pass


def check_cancelled(task_id: str):
    task = tasks.get(task_id)
    if task and task.get("cancelled"):
        raise CancelledException()


def cleanup_tasks():
    now = time.time()
    with tasks_lock:
        expired = [
            tid for tid, t in tasks.items()
            if now - t.get("created_at", now) > TASK_TTL_SECONDS
            and t.get("status") in ("completed", "failed", "iteration_completed")
        ]
        for tid in expired:
            tasks.pop(tid, None)


def cleanup_reports(user_id: str | None = None):
    if user_id:
        report_dir = Path(__file__).resolve().parent.parent.parent / "reports" / user_id
    else:
        report_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    if not report_dir.is_dir():
        return
    files = sorted(report_dir.glob("backtest_report_*.html"), key=lambda f: f.stat().st_mtime)
    if len(files) > MAX_REPORT_FILES:
        for f in files[:len(files) - MAX_REPORT_FILES]:
            try:
                f.unlink()
            except OSError:
                pass


def sanitize_task_response(task_dict: dict) -> dict:
    if not isinstance(task_dict, dict):
        return task_dict
    ca = task_dict.get("created_at")
    if isinstance(ca, (int, float)):
        task_dict["created_at"] = datetime.fromtimestamp(ca, tz=timezone.utc).isoformat()
    co = task_dict.get("completed_at")
    if isinstance(co, (int, float)):
        task_dict["completed_at"] = datetime.fromtimestamp(co, tz=timezone.utc).isoformat()
    if "duration_seconds" not in task_dict:
        _ca = task_dict.get("created_at")
        _co = task_dict.get("completed_at")
        if _ca and _co:
            try:
                t0 = datetime.fromisoformat(str(_ca)).timestamp() if isinstance(_ca, str) else float(_ca)
                t1 = datetime.fromisoformat(str(_co)).timestamp() if isinstance(_co, str) else float(_co)
                task_dict["duration_seconds"] = round(t1 - t0, 1)
            except Exception:
                pass
    return task_dict


# ---- DB persistence helpers ----

REPORT_DIR = Path(__file__).resolve().parent.parent.parent / "reports"
SAFE_FILENAME_RE = re.compile(r"^backtest_report_[\w]+\.html$")


async def _persist_task_impl(task_id: str, user_id: str, task_data: dict, report_filename: str | None = None):
    """Core async implementation of task persistence."""
    from .db import _get_session_factory

    factory = _get_session_factory()
    async with factory() as session:
        try:
            raw_session_id = task_data.get("session_id")
            session_id = uuid_mod.UUID(raw_session_id) if isinstance(raw_session_id, str) else raw_session_id
            real_created = task_data.get("created_at")
            real_completed = task_data.get("completed_at")
            ts_created = None
            ts_completed = None
            if isinstance(real_created, (int, float)):
                ts_created = datetime.fromtimestamp(real_created, tz=timezone.utc)
            if isinstance(real_completed, (int, float)):
                ts_completed = datetime.fromtimestamp(real_completed, tz=timezone.utc)

            task_record = TaskModel(
                id=task_id,
                user_id=uuid_mod.UUID(user_id) if isinstance(user_id, str) else user_id,
                session_id=session_id,
                status=task_data.get("status", "failed"),
                task_type=task_data.get("task_type", "backtest"),
                params=task_data.get("params"),
                expression=task_data.get("expression"),
                result=task_data.get("result"),
                error=task_data.get("error"),
            )
            if ts_created:
                task_record.created_at = ts_created
            if ts_completed:
                task_record.updated_at = ts_completed
            await session.merge(task_record)

            if report_filename:
                report_record = ReportModel(
                    user_id=uuid_mod.UUID(user_id) if isinstance(user_id, str) else user_id,
                    task_id=task_id,
                    filename=report_filename,
                )
                session.add(report_record)

            if session_id:
                result = await session.execute(
                    select(SessionModel).where(SessionModel.id == session_id)
                )
                sess_record = result.scalar_one_or_none()
                if sess_record and not sess_record.name:
                    prompt = (task_data.get("params") or {}).get("prompt", "")
                    if prompt:
                        sess_record.name = prompt[:30]

            await session.commit()
            logger.info(f"[{task_id}] persisted to DB")
        except Exception as e:
            await session.rollback()
            logger.error(f"[{task_id}] DB persist failed: {e}")


async def persist_task_to_db_async(task_id: str, user_id: str, task_data: dict, report_filename: str | None = None):
    """Async version — use from async (MCP) context. Never deadlocks."""
    await _persist_task_impl(task_id, user_id, task_data, report_filename)


def persist_task_to_db(task_id: str, user_id: str, task_data: dict, report_filename: str | None = None):
    """Sync wrapper — use from sync (HTTP route background) context only."""
    if main_loop and main_loop.is_running():
        future = asyncio.run_coroutine_threadsafe(
            _persist_task_impl(task_id, user_id, task_data, report_filename), main_loop
        )
        try:
            future.result(timeout=30)
        except Exception as e:
            logger.error(f"[{task_id}] DB persist error: {e}")
    else:
        def _run():
            try:
                asyncio.run(_persist_task_impl(task_id, user_id, task_data, report_filename))
            except Exception as e:
                logger.error(f"[{task_id}] DB persist thread error: {e}")
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=30)


# ---- SSE ticket store (short-lived, single-use) ----

_sse_tickets: dict[str, dict] = {}
_sse_tickets_lock = threading.Lock()


def create_sse_ticket(task_id: str, user_id: str) -> str:
    """Generate a short-lived, single-use ticket for SSE authentication.

    The ticket expires after 60 seconds and is consumed on first validation.
    """
    ticket = secrets.token_urlsafe()
    with _sse_tickets_lock:
        # Opportunistic cleanup of expired tickets
        now = time.monotonic()
        expired = [k for k, v in _sse_tickets.items() if v["expires"] < now]
        for k in expired:
            _sse_tickets.pop(k, None)

        _sse_tickets[ticket] = {
            "task_id": task_id,
            "user_id": user_id,
            "expires": now + 60,
        }
    return ticket


def validate_sse_ticket(ticket: str, task_id: str) -> str | None:
    """Validate and consume an SSE ticket.

    Returns the user_id if valid, or None if the ticket is invalid, expired,
    or does not match the requested task_id.
    """
    with _sse_tickets_lock:
        entry = _sse_tickets.pop(ticket, None)
        # BUG-AUDIT (2026-06-08, BUG-SSE-TICKET-LEAK): the
        # previous implementation only ran the opportunistic
        # cleanup of expired tickets when a *new* ticket was
        # created (``create_sse_ticket``). If no new tickets
        # were ever created, every expired ticket stayed in
        # the dict forever — a slow memory leak. Run the
        # same opportunistic cleanup here too, so expired
        # tickets are removed even when the workload is
        # "validate a few tickets, then idle".
        now = time.monotonic()
        expired = [k for k, v in _sse_tickets.items() if v["expires"] < now]
        for k in expired:
            _sse_tickets.pop(k, None)
    if entry is None:
        return None
    if entry["task_id"] != task_id:
        return None
    if time.monotonic() > entry["expires"]:
        return None
    return entry["user_id"]


def persist_report_to_db(task_id: str, user_id: str, report_filename: str):
    from .db import _get_session_factory

    async def _do():
        factory = _get_session_factory()
        async with factory() as session:
            try:
                report_record = ReportModel(
                    user_id=uuid_mod.UUID(user_id) if isinstance(user_id, str) else user_id,
                    task_id=task_id,
                    filename=report_filename,
                )
                session.add(report_record)
                await session.commit()
            except Exception as e:
                await session.rollback()
                logger.error(f"Report persist failed: {e}")

    if main_loop and main_loop.is_running():
        future = asyncio.run_coroutine_threadsafe(_do(), main_loop)
        try:
            future.result(timeout=30)
        except Exception as e:
            logger.error(f"Report persist error: {e}")
    else:
        # BUG-AUDIT (2026-06-06, BUG-69): the previous fallback just
        # logged an error and silently dropped the report metadata.
        # That meant ``Report`` rows for any task whose persist was
        # triggered before the lifespan (or after shutdown) never
        # made it into the DB, breaking the user→reports lookup and
        # the cleanup_reports() count. Mirror the threading fallback
        # used by ``persist_task_to_db`` so we get best-effort
        # persistence instead of a silent drop.
        def _run():
            try:
                asyncio.run(_do())
            except Exception as e:
                logger.error(f"Report persist thread error: {e}")
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=30)
