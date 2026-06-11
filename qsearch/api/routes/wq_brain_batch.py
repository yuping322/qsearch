"""WQ BRAIN batch operations — param sweep, batch submit by ID, batch status check, finalize."""

import itertools
import logging
import threading
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from qsearch.infra.auth import get_current_user
from qsearch.infra.models import User
from qsearch.infra.task_store import (
    active_task_count,
    check_rate_limit,
    persist_task_to_db,
    tasks,
    tasks_lock,
    MAX_ACTIVE_TASKS,
)
from qsearch.core.constants import (
    VALID_REGIONS_WQ as VALID_REGIONS,
    VALID_UNIVERSES_WQ as VALID_UNIVERSES,
    VALID_NEUTRALIZATIONS_WQ as VALID_NEUTRALIZATIONS,
    MAX_COMBINATIONS_WQ as MAX_COMBINATIONS,
    MAX_BATCH_SUBMIT_WQ as MAX_BATCH_SUBMIT,
)
from qsearch.core.settings import wq_settings
from qsearch.core.schemas import (
    WQBrainBatchRequest,
    BatchSubmitByIdRequest,
    BatchAlphaStatusRequest,
    BatchFinalizeRequest,
)
from qsearch.wq.client import get_client, is_configured
from qsearch.wq.service import (
    classify_alpha_check,
    finalize_alpha_statuses,
    fitness_to_grade,
    run_batch_simulation,
    run_check_alphas,
    run_submit_by_ids,
    safe_float,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/wq-brain", tags=["wq_brain_batch"])

FINALIZE_POLL_INTERVAL = wq_settings.finalize_interval
FINALIZE_MAX_WAIT = wq_settings.finalize_max_wait


_safe_float = safe_float


def _run_batch_task(task_id: str, req: WQBrainBatchRequest, user_id: str):
    task = tasks.get(task_id)
    if not task:
        return

    task["completed_combinations"] = 0

    try:
        account = req.account if req.account in ("primary", "alt") else "primary"
        client = get_client(account)
        task["status"] = "authenticating"
        if not client.authenticate():
            task["status"] = "failed"
            task["error"] = f"WQ BRAIN 认证失败 (account={account})"
            return

        task["status"] = "running"

        def on_progress(current, total, key):
            task["progress_message"] = f"[{current}/{total}] {key}"
            task["completed_combinations"] = current

        result = run_batch_simulation(
            client, expression=req.expression,
            regions=req.regions, delays=req.delays,
            universes=req.universes, neutralizations=req.neutralizations,
            decay=req.decay, truncation=req.truncation,
            auto_submit=req.auto_submit and account == "primary",
            user_id=user_id, tag=req.tag,
            on_progress=on_progress,
            check_cancelled=lambda: task.get("cancelled", False),
        )
        client.close()

        if task.get("cancelled"):
            task["status"] = "cancelled"
        elif not result.get("ok"):
            task["status"] = "failed"
            task["error"] = result.get("error", "all simulations failed")
            task["result"] = result
        else:
            task["status"] = "completed"
            task["result"] = result

    except Exception as e:
        logger.error(f"[{task_id}] batch task error: {e}")
        task["status"] = "failed"
        task["error"] = f"批量提交异常: {e}"
    finally:
        if "completed_at" not in task:
            task["completed_at"] = time.time()
        try:
            persist_task_to_db(task_id, user_id, task)
        except Exception as e:
            logger.error(f"[{task_id}] DB persist error: {e}")


@router.post("/batch-submit", status_code=202, summary="批量提交因子到 WQ BRAIN")
async def wq_brain_batch_submit(
    req: WQBrainBatchRequest,
    request: Request,
    user: User = Depends(get_current_user),
):
    if not is_configured():
        raise HTTPException(status_code=503, detail="WQ BRAIN 未配置")

    for r in req.regions:
        if r not in VALID_REGIONS:
            raise HTTPException(status_code=400, detail=f"无效 region: {r}，可选: {sorted(VALID_REGIONS)}")
    for u in req.universes:
        if u not in VALID_UNIVERSES:
            raise HTTPException(status_code=400, detail=f"无效 universe: {u}，可选: {sorted(VALID_UNIVERSES)}")
    for n in req.neutralizations:
        if n not in VALID_NEUTRALIZATIONS:
            raise HTTPException(status_code=400, detail=f"无效 neutralization: {n}，可选: {sorted(VALID_NEUTRALIZATIONS)}")
    for d in req.delays:
        if d not in (0, 1):
            raise HTTPException(status_code=400, detail=f"无效 delay: {d}，可选: 0, 1")

    total = len(req.regions) * len(req.delays) * len(req.universes) * len(req.neutralizations)
    if total > MAX_COMBINATIONS:
        raise HTTPException(status_code=400, detail=f"组合数 {total} 超过上限 {MAX_COMBINATIONS}")

    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="请求过于频繁")

    if active_task_count() >= MAX_ACTIVE_TASKS:
        raise HTTPException(status_code=503, detail="当前任务已满")

    task_id = uuid.uuid4().hex[:12]
    user_id = str(user.id)

    with tasks_lock:
        tasks[task_id] = {
            "task_id": task_id,
            "user_id": user_id,
            "session_id": req.session_id,
            "status": "pending",
            "task_type": "wq_brain_batch",
            "cancelled": False,
            "params": req.model_dump(exclude={"session_id"}),
            "expression": req.expression,
            "created_at": time.time(),
        }

    thread = threading.Thread(
        target=_run_batch_task, args=(task_id, req, user_id), daemon=True,
    )
    thread.start()

    return {"task_id": task_id, "status": "pending", "total_combinations": total}


# ---- Batch submit by alpha_id ----


def _run_batch_submit_by_id(task_id: str, alpha_ids: list[str], account: str, user_id: str):
    task = tasks.get(task_id)
    if not task:
        return

    task["completed"] = 0

    try:
        client = get_client(account)
        task["status"] = "authenticating"
        if not client.authenticate():
            task["status"] = "failed"
            task["error"] = f"WQ BRAIN 认证失败 (account={account})"
            return

        task["status"] = "running"

        def on_progress(current, total, aid):
            task["progress_message"] = f"[{current}/{total}] submitting {aid}"
            task["completed"] = current

        def on_each_done(aid, entry):
            task.setdefault("sub_results", {})[aid] = entry
            try:
                persist_task_to_db(task_id, user_id, task)
            except Exception as e:
                logger.warning(f"[{task_id}] incremental persist error: {e}")

        result = run_submit_by_ids(
            client, alpha_ids,
            on_progress=on_progress,
            check_cancelled=lambda: task.get("cancelled", False),
            on_each_done=on_each_done,
        )
        client.close()

        if task.get("cancelled"):
            task["status"] = "cancelled"
        else:
            task["status"] = "completed"
            task["result"] = result

        logger.info(
            f"[{task_id}] batch submit done: "
            f"{result.get('active', 0)} ACTIVE, {result.get('sc_fail', 0)} SC_FAIL, {result.get('timeout', 0)} TIMEOUT"
        )

    except Exception as e:
        logger.error(f"[{task_id}] batch submit error: {e}")
        task["status"] = "failed"
        task["error"] = f"批量提交异常: {e}"
    finally:
        if "completed_at" not in task:
            task["completed_at"] = time.time()
        try:
            persist_task_to_db(task_id, user_id, task)
        except Exception as e:
            logger.error(f"[{task_id}] DB persist error: {e}")


@router.post("/batch-submit-by-id", status_code=202, summary="批量提交已模拟因子")
async def wq_brain_batch_submit_by_id(
    req: BatchSubmitByIdRequest,
    request: Request,
    user: User = Depends(get_current_user),
):
    """Batch submit multiple already-simulated alphas by their alpha_id.

    Processes sequentially using one authenticated session.
    Returns a task_id for progress polling via GET /tasks/{task_id}.
    """
    if req.account != "primary":
        raise HTTPException(status_code=403, detail="Alpha 提交仅允许 primary 账号")
    if not is_configured(req.account):
        raise HTTPException(status_code=503, detail="WQ BRAIN 未配置")

    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="请求过于频繁")

    task_id = uuid.uuid4().hex[:12]
    user_id = str(user.id)

    with tasks_lock:
        tasks[task_id] = {
            "task_id": task_id,
            "user_id": user_id,
            "status": "pending",
            "task_type": "wq_brain_batch_submit_by_id",
            "cancelled": False,
            "params": {"alpha_ids": req.alpha_ids, "account": req.account},
            "created_at": time.time(),
        }

    thread = threading.Thread(
        target=_run_batch_submit_by_id,
        args=(task_id, req.alpha_ids, req.account, user_id),
        daemon=True,
    )
    thread.start()

    return {"task_id": task_id, "status": "pending", "total": len(req.alpha_ids)}


# ---- Batch alpha status check (synchronous) ----


@router.post("/batch-alpha-status", summary="批量查询因子平台状态")
async def wq_brain_batch_alpha_status(
    req: BatchAlphaStatusRequest,
    user: User = Depends(get_current_user),
    account: str = "primary",
):
    """Check platform status of multiple alphas in one call.

    Returns status, fitness, sharpe, SC check result for each alpha_id.
    """
    if not is_configured(account):
        raise HTTPException(status_code=503, detail=f"WQ BRAIN 未配置 (account={account})")

    client = get_client(account)
    if not client.authenticate():
        raise HTTPException(status_code=502, detail="WQ BRAIN 认证失败")

    result = run_check_alphas(client, req.alpha_ids)
    client.close()
    return result


# ---- Batch finalize (query real SC results for previously submitted alphas) ----


@router.post("/batch-finalize", summary="批量查询 SC 检查最终结果")
async def wq_brain_batch_finalize(
    req: BatchFinalizeRequest,
    user: User = Depends(get_current_user),
):
    """Query final SC check results for previously submitted alphas.

    Use after batch-submit-by-id when SC checks timed out (SC PENDING).
    Updates SubmittedAlpha DB records for resolved alphas.
    """
    if not is_configured(req.account):
        raise HTTPException(status_code=503, detail=f"WQ BRAIN 未配置 (account={req.account})")

    client = get_client(req.account)
    if not client.authenticate():
        raise HTTPException(status_code=502, detail="WQ BRAIN 认证失败")

    result = finalize_alpha_statuses(client, req.alpha_ids, user_id=str(user.id))
    client.close()

    return result
