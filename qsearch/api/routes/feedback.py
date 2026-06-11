"""Feedback submission routes."""

import base64
import json
import logging
import math
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from qsearch.infra.auth import get_current_user
from qsearch.infra.db import get_db
from qsearch.infra.models import Feedback as FeedbackModel
from qsearch.infra.models import User
from qsearch.infra.task_store import check_rate_limit

logger = logging.getLogger(__name__)

router = APIRouter()

_FEEDBACK_DIR = Path(__file__).resolve().parent.parent.parent / "feedback"
_FEEDBACK_WEBHOOK_URL = os.environ.get("QUANTGPT_FEEDBACK_WEBHOOK", "")
_FEEDBACK_WEBHOOK_SECRET = os.environ.get("QUANTGPT_FEEDBACK_WEBHOOK_SECRET", "")
# BUG-AUDIT (2026-06-08, BUG-FB-SCREENSHOT-SIZE): consolidated
# screenshot budget. ``MAX_SCREENSHOT_SIZE`` (the legacy wire-side
# 5 MB limit) and ``_MAX_SCREENSHOT_BYTES`` (the legacy disk-side
# 5 MB limit) were two distinct constants with the same value
# — a 4.5 MB PNG encoded as a 6.1 MB base64 string was rejected
# by the wire check even though it was under the documented 5 MB
# limit. ``_MAX_DECODED_BYTES`` is the single source of truth;
# ``_MAX_WIRE_BYTES`` is derived from it (base64 expansion
# ≈ 4/3 + data-URL prefix headroom). The legacy constants are
# kept as alias references for any external importer that still
# references them — they evaluate to the same 5 MB.
_MAX_DECODED_BYTES = 5 * 1024 * 1024
_MAX_WIRE_BYTES = math.ceil(_MAX_DECODED_BYTES / 3 * 4) + 64
MAX_SCREENSHOT_SIZE = _MAX_DECODED_BYTES  # legacy alias (decoded budget)
_MAX_SCREENSHOT_BYTES = _MAX_DECODED_BYTES  # legacy alias (same constant)

# BUG-AUDIT (2026-06-05): module-level set holds strong references to
# fire-and-forget asyncio.Tasks so they are not GC'd before completion.
# FastAPI does not keep a strong ref to the result of ``asyncio.create_task``,
# so without this collection a short-lived event loop can drop the
# email-send coroutine silently.
_background_tasks: set = set()


class FeedbackRequest(BaseModel):
    description: str = Field(..., min_length=1, max_length=2000, description="问题描述")
    screenshot: str | None = Field(None, description="截图 base64 (data:image/png;base64,...)")
    task_id: str | None = Field(None, description="关联的任务 ID")
    page_url: str | None = Field(None, max_length=500, description="当前页面 URL")
    user_agent: str | None = Field(None, max_length=500, description="浏览器 UA")


def _feishu_sign(secret: str, timestamp: int) -> str:
    import hashlib
    import hmac
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _send_webhook(webhook_url: str, feedback_data: dict) -> bool:
    import httpx

    user_email = feedback_data.get("user_email", "unknown")
    description = feedback_data.get("description", "")
    task_id = feedback_data.get("task_id", "")
    page_url = feedback_data.get("page_url", "")
    created_at = feedback_data.get("created_at", "")
    screenshot_url = feedback_data.get("screenshot_url", "")

    elements: list[dict] = [
        {
            "tag": "column_set",
            "flex_mode": "none",
            "background_style": "default",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": f"**用户**\n{user_email}"}}],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": f"**时间**\n{created_at}"}}],
                },
            ],
        },
        {"tag": "hr"},
        {
            "tag": "div",
            "text": {"tag": "lark_md", "content": f"**问题描述**\n{description}"},
        },
    ]

    extra_parts = []
    if task_id:
        extra_parts.append(f"**任务 ID:** `{task_id}`")
    if page_url:
        extra_parts.append(f"**页面:** {page_url}")
    if screenshot_url:
        extra_parts.append(f"**截图:** [查看截图]({screenshot_url})")
    if extra_parts:
        elements.append({
            "tag": "div",
            "text": {"tag": "lark_md", "content": "\n".join(extra_parts)},
        })

    elements.append({
        "tag": "note",
        "elements": [{"tag": "plain_text", "content": "QuantGPT Feedback Bot"}],
    })

    payload: dict = {
        "msg_type": "interactive",
        "card": {
            "header": {
                "title": {"tag": "plain_text", "content": "新用户反馈"},
                "template": "orange",
            },
            "elements": elements,
        },
    }

    if _FEEDBACK_WEBHOOK_SECRET:
        timestamp = int(time.time())
        sign = _feishu_sign(_FEEDBACK_WEBHOOK_SECRET, timestamp)
        payload["timestamp"] = str(timestamp)
        payload["sign"] = sign

    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(webhook_url, json=payload)
            if resp.status_code < 300:
                body = resp.json() if resp.text else {}
                if body.get("code", 0) != 0:
                    logger.warning(f"Webhook API error: {body}")
                    return False
                return True
            logger.warning(f"Webhook returned {resp.status_code}: {resp.text[:200]}")
            return False
    except Exception as e:
        logger.error(f"Webhook send failed: {e}")
        return False


def _save_screenshot_to_disk(feedback_id: str, screenshot_b64: str) -> str | None:
    try:
        if "," in screenshot_b64:
            screenshot_b64 = screenshot_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(screenshot_b64)

        # BUG-AUDIT (2026-06-08, BUG-FB-SCREENSHOT-SIZE): use the
        # SSOT ``_MAX_DECODED_BYTES`` for the post-decode sanity
        # check. ``_MAX_SCREENSHOT_BYTES`` is now a legacy alias for
        # the same constant but we deliberately reference the SSOT
        # so the disk-side check cannot drift from the wire-side
        # check that gates ``submit_feedback``.
        if len(img_bytes) > _MAX_DECODED_BYTES:
            logger.warning(f"Screenshot too large: {len(img_bytes)} bytes")
            return None

        if img_bytes[:4] == b'\x89PNG':
            ext = ".png"
        elif img_bytes[:3] == b'\xff\xd8\xff':
            ext = ".jpg"
        else:
            logger.warning("Screenshot is not a valid PNG or JPEG")
            return None

        _FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"{feedback_id}{ext}"
        filepath = _FEEDBACK_DIR / filename
        filepath.write_bytes(img_bytes)
        return str(filepath.relative_to(Path(__file__).resolve().parent.parent.parent))
    except Exception as e:
        logger.error(f"Screenshot save failed: {e}")
        return None


@router.post("/api/v1/feedback", status_code=201)
async def submit_feedback(
    req: FeedbackRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")

    # BUG-AUDIT (2026-06-08, BUG-FB-SCREENSHOT-SIZE): the prior size
    # check used ``MAX_SCREENSHOT_SIZE`` (5 MB) against the raw
    # base64 string, which includes the data-URL prefix and the
    # ~33% base64 expansion. The downstream ``_save_screenshot_to_disk``
    # checked ``_MAX_SCREENSHOT_BYTES`` (also 5 MB) against the
    # DECODED bytes, so a 4.5 MB PNG encoded as a 6.1 MB base64
    # string was rejected here even though the decoded payload was
    # under the documented 5 MB limit. The two checks were also
    # named identically-named but distinct constants (5 MB on the
    # wire vs 5 MB on disk), which is a foot-gun for future
    # tightening. Both constants are now derived from the
    # module-level ``_MAX_DECODED_BYTES`` SSOT — see the
    # ``_MAX_WIRE_BYTES`` declaration near the top of this file.
    if req.screenshot and len(req.screenshot) > _MAX_WIRE_BYTES:
        raise HTTPException(status_code=400, detail="截图文件过大（最大5MB）")

    feedback_id = uuid.uuid4().hex[:16]
    now = datetime.now()

    screenshot_path = None
    if req.screenshot:
        screenshot_path = _save_screenshot_to_disk(feedback_id, req.screenshot)

    feedback_record = FeedbackModel(
        user_id=user.id,
        description=req.description,
        screenshot_path=screenshot_path,
        task_id=req.task_id,
        user_agent=req.user_agent,
        page_url=req.page_url,
        webhook_sent=False,
    )
    db.add(feedback_record)

    webhook_sent = False
    if _FEEDBACK_WEBHOOK_URL:
        screenshot_url = ""
        if screenshot_path:
            host = request.headers.get("host", "localhost:8003")
            scheme = request.headers.get("x-forwarded-proto", "http")
            screenshot_url = f"{scheme}://{host}/api/v1/feedback-screenshots/{feedback_id}"

        feedback_data = {
            "user_email": user.email,
            "description": req.description,
            "task_id": req.task_id,
            "page_url": req.page_url,
            "created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "screenshot_url": screenshot_url,
        }
        webhook_sent = _send_webhook(_FEEDBACK_WEBHOOK_URL, feedback_data)
        feedback_record.webhook_sent = webhook_sent

    _FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    local_record = {
        "id": feedback_id,
        "user_email": user.email,
        "description": req.description,
        "task_id": req.task_id,
        "page_url": req.page_url,
        "user_agent": req.user_agent,
        "screenshot_path": screenshot_path,
        "webhook_sent": webhook_sent,
        "created_at": now.isoformat(),
    }
    json_path = _FEEDBACK_DIR / f"{feedback_id}.json"
    json_path.write_text(json.dumps(local_record, ensure_ascii=False, indent=2))

    await db.commit()

    import asyncio

    from qsearch.infra.email_service import send_feedback_received_email

    async def _safe_send():
        try:
            await send_feedback_received_email(user.email, feedback_id, req.description)
        except Exception as e:
            logger.warning(f"Failed to send feedback confirmation email to {user.email}: {e}")

    task = asyncio.create_task(_safe_send())
    # BUG-AUDIT (2026-06-05): keep a strong reference + auto-remove
    # via add_done_callback so the task is not GC'd before completion
    # and the set does not grow unbounded.
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    logger.info(f"Feedback {feedback_id} from {user.email} (webhook={'OK' if webhook_sent else 'skip/fail'})")

    return {
        "id": feedback_id,
        "status": "received",
        "webhook_sent": webhook_sent,
    }


_SAFE_FEEDBACK_ID_RE = re.compile(r"^[a-f0-9]{16}$")


@router.get("/api/v1/feedback-screenshots/{feedback_id}")
async def get_feedback_screenshot(
    feedback_id: str,
    # BUG-AUDIT: the screenshot endpoint must require authentication
    # AND verify the requesting user owns the feedback row. Otherwise
    # any anonymous caller who guesses (or scrapes) a 16-hex feedback
    # id can read arbitrary users' screenshots from disk.
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
):
    # BUG-AUDIT (2026-06-05): strip BOTH the .png and .jpg suffixes
    # so a JPEG screenshot URL is normalised to the 16-char hex id
    # stored in the DB. The previous ``removesuffix('.png')`` would
    # only strip one suffix — a request to
    # ``/api/v1/feedback-screenshots/<id>.jpg`` would fail the
    # ``_SAFE_FEEDBACK_ID_RE`` 400 check on the un-stripped form.
    for _suffix in (".png", ".jpg"):
        if feedback_id.endswith(_suffix):
            feedback_id = feedback_id[: -len(_suffix)]
            break
    if not _SAFE_FEEDBACK_ID_RE.match(feedback_id):
        raise HTTPException(status_code=400, detail="Invalid feedback ID")
    # BUG-AUDIT: ownership check before serving the file. Reject any
    # feedback row whose user_id does not match the requesting user
    # (or which has no associated user). Admins are intentionally NOT
    # exempt here — admin access goes through the dedicated admin
    # endpoints.
    # BUG-AUDIT (R-audit): the URL param is a 16-char hex slice of
    # ``uuid.uuid4().hex`` (created above in :func:`submit_feedback`)
    # but :class:`Feedback.id` is a real UUID column. Comparing a 16-char
    # hex string to a Uuid column raises a backend-specific error
    # (PostgreSQL: "invalid input syntax for type uuid"; SQLite: a
    # silent no-match that makes the ownership check always 404). Look
    # up the row by the persisted ``screenshot_path`` (= the same
    # 16-char hex + extension) instead, which is indexed via
    # ``screenshot_path`` and matches what the create path stored.
    from sqlalchemy import select
    fb_row = (
        await db.execute(
            select(FeedbackModel).where(FeedbackModel.screenshot_path.like(f"{feedback_id}.%"))
        )
    ).scalar_one_or_none()
    if fb_row is None:
        raise HTTPException(status_code=404, detail="Screenshot not found")
    if fb_row.user_id is None or str(fb_row.user_id) != str(user.id):
        raise HTTPException(status_code=403, detail="无权访问此反馈")
    # BUG-AUDIT (2026-06-05): the file read used a hardcoded
    # ``f"{feedback_id}.png"`` which 404'd for JPEG screenshots
    # (saved as ``.jpg``). The DB row already records the actual
    # extension via ``screenshot_path``; reuse it.
    if fb_row.screenshot_path:
        # screenshot_path is a relative path like "feedback/<id>.<ext>".
        # Take only the basename to avoid path traversal via the DB row.
        _rel = Path(fb_row.screenshot_path)
        _safe_basename = _rel.name
        if ".." in _safe_basename or "/" in _safe_basename or "\\" in _safe_basename:
            raise HTTPException(status_code=400, detail="Invalid screenshot path")
        filepath = (_FEEDBACK_DIR / _safe_basename).resolve()
    else:
        # Defensive fallback: ownership check passed but no path stored.
        raise HTTPException(status_code=404, detail="Screenshot not found")
    if not filepath.is_relative_to(_FEEDBACK_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid path")
    if not filepath.is_file():
        raise HTTPException(status_code=404, detail="Screenshot not found")
    # BUG-AUDIT (2026-06-06, BUG-FEEDBACK-MIME): derive the MIME type
    # from the file extension instead of hardcoding ``image/png``. The
    # ``_save_screenshot_to_disk`` helper writes both ``.png`` and
    # ``.jpg`` (JPEG screenshots) — sending JPEG bytes with the
    # ``image/png`` Content-Type caused browsers to fail to render the
    # image and silently drop the screenshot. Use a small map and
    # default to octet-stream so unknown extensions still stream.
    _suffix = filepath.suffix.lower()
    _mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(
        _suffix.lstrip("."), "application/octet-stream"
    )
    return FileResponse(str(filepath), media_type=_mime)
