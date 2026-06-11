"""Shared task lifecycle helpers for MCP tools.

Ensures MCP tools create Task records identical to HTTP API routes,
so all tasks appear in the same list with consistent format.
Task records are written to DB at creation (running) AND completion,
so server restarts never lose data.

All functions are async — MCP tools are async, so we await DB writes
directly instead of using run_coroutine_threadsafe (which deadlocks
the event loop when called from async context).
"""

import logging
import time
import uuid as uuid_mod

from qsearch.infra.auth import DEV_AUTH_ENABLED, _DEV_USER_ID
from qsearch.infra.task_store import persist_task_to_db_async, tasks, tasks_lock

logger = logging.getLogger(__name__)

_DEV_USER_ID_STR = str(_DEV_USER_ID)


async def start_mcp_task(
    task_type: str,
    expression: str | None,
    params: dict,
    user_id: str | None = None,
) -> str:
    # BUG-AUDIT: in production mode MCP tools must not silently attribute
    # tasks to the dev user. The caller can pass an explicit ``user_id``
    # (e.g. resolved from a JWT in the HTTP layer that fronts the MCP
    # transport). If none is provided AND the server is not in dev mode,
    # we fail loudly so the misconfiguration is visible at the boundary
    # instead of leaking into the DB.
    if user_id is None:
        if DEV_AUTH_ENABLED:
            effective_user_id = _DEV_USER_ID_STR
        else:
            raise RuntimeError(
                "[mcp_task_helper] start_mcp_task called without an "
                "explicit user_id while DEV_AUTH_ENABLED=0. MCP tasks "
                "must carry an authenticated user_id in production."
            )
    else:
        effective_user_id = user_id

    task_id = uuid_mod.uuid4().hex[:12]
    params = {**params, "source": "mcp"}
    task = {
        "task_id": task_id,
        "user_id": effective_user_id,
        "session_id": None,
        "status": "running",
        "task_type": task_type,
        "cancelled": False,
        "params": params,
        "expression": expression,
        "created_at": time.time(),
    }
    with tasks_lock:
        tasks[task_id] = task

    try:
        await persist_task_to_db_async(task_id, effective_user_id, task)
    except Exception as e:
        logger.error(f"[{task_id}] MCP task initial persist error: {e}")

    return task_id


async def complete_mcp_task(
    task_id: str,
    result: dict | None = None,
    error: str | None = None,
    expression: str | None = None,
    user_id: str | None = None,
):
    # BUG-AUDIT: accept an optional user_id for the same reason as
    # start_mcp_task. When not provided, fall back to the in-memory
    # task's user_id (which was set at start time). If even the
    # in-memory task is missing, fall back to the dev user only in
    # dev mode; in production we must NOT silently attribute the
    # task to the dev user.
    effective_user_id = user_id
    if effective_user_id is None:
        task = tasks.get(task_id)
        if task and task.get("user_id"):
            effective_user_id = task["user_id"]
        elif DEV_AUTH_ENABLED:
            effective_user_id = _DEV_USER_ID_STR
        else:
            raise RuntimeError(
                f"[mcp_task_helper] complete_mcp_task({task_id}): no "
                "user_id resolvable and DEV_AUTH_ENABLED=0. Refusing to "
                "persist task to DB with a forged user_id."
            )

    task = tasks.get(task_id)
    if not task:
        logger.warning(f"[{task_id}] task evicted from memory, reconstructing for DB persist")
        task = {
            "task_id": task_id,
            "user_id": effective_user_id,
            "session_id": None,
            "status": "failed" if error else "completed",
            "task_type": "mcp_unknown",
            "cancelled": False,
            "params": {"source": "mcp", "note": "reconstructed after memory eviction"},
            "expression": expression,
            "created_at": time.time(),
            "completed_at": time.time(),
        }
        if error:
            task["error"] = error
        if result:
            task["result"] = result
        with tasks_lock:
            tasks[task_id] = task
    else:
        task["completed_at"] = time.time()
        if error:
            task["status"] = "failed"
            task["error"] = error
        else:
            task["status"] = "completed"

        if expression:
            task["expression"] = expression
        if result:
            task["result"] = result

    try:
        await persist_task_to_db_async(task_id, effective_user_id, task)
    except Exception as e:
        logger.error(f"[{task_id}] MCP task persist error: {e}")
