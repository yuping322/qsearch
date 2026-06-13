"""REST API server for QuantGPT.

Endpoints:
    POST /api/v1/auto_backtest           — 提交回测任务（异步，立即返回 task_id）
    GET  /api/v1/tasks                   — 分页查询当前用户任务列表
    GET  /api/v1/tasks/{task_id}         — 查询任务状态和结果
    GET  /api/v1/tasks/{task_id}/stream  — SSE 实时推送任务状态
    POST /api/v1/tasks/{task_id}/iterate — 提交迭代优化任务
    POST /api/v1/tasks/{task_id}/select_candidate — 选择迭代候选因子
    GET  /api/v1/reports/{filename}      — 下载 HTML 报告
    POST /api/v1/feedback                — 提交问题反馈
    GET  /api/v1/health                  — 健康检查

启动: DEEPSEEK_API_KEY=sk-xxx python -m qsearch --transport http --port 8003
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, update

from qsearch.infra import task_store
from qsearch.infra.db import close_db, init_db
from qsearch.infra.models import Task as TaskModel, User

logger = logging.getLogger(__name__)


# ---- Lifespan ----

@asynccontextmanager
async def lifespan(app: FastAPI):
    task_store.main_loop = asyncio.get_running_loop()
    await init_db()
    logger.info("Database initialized")

    from qsearch.infra.db import _get_session_factory
    async with _get_session_factory()() as session:
        result = await session.execute(
            update(TaskModel)
            .where(TaskModel.status.in_(["pending", "running", "generating_expression", "validating", "fetching_data", "backtesting"]))
            .values(status="failed", error="进程重启，任务中断")
        )
        if result.rowcount:
            await session.commit()
            logger.info(f"Cleaned up {result.rowcount} stale running tasks")

    from qsearch.infra.auth import _DEV_USER_ID
    from qsearch.infra.db import _get_session_factory
    async with _get_session_factory()() as session:
        result = await session.execute(select(User).where(User.id == _DEV_USER_ID))
        if not result.scalar_one_or_none():
            session.add(User(id=_DEV_USER_ID, email="dev@localhost", nickname="Local User"))
            await session.commit()
    logger.info("QuantGPT running in local mode (no auth)")

    from zoneinfo import ZoneInfo

    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from apscheduler.triggers.cron import CronTrigger

    from qsearch.infra.scheduler_registry import record_job_run, register_job, register_scheduler
    CST = ZoneInfo("Asia/Shanghai")
    scheduler = AsyncIOScheduler()

    async def _market_data_refresh_job():
        import asyncio

        from qsearch.data.market import refresh_all_cached_stocks
        try:
            await asyncio.to_thread(refresh_all_cached_stocks)
            record_job_run("market_data_refresh", "success")
        except Exception as e:
            logger.error(f"Market data refresh failed: {e}")
            record_job_run("market_data_refresh", "failed", str(e))

    scheduler.add_job(_market_data_refresh_job, CronTrigger(hour=15, minute=10, day_of_week="mon-fri", timezone=CST), id="market_data_refresh")
    register_job("market_data_refresh", "行情数据增量更新", "收盘后从 akshare/baostock 增量更新缓存（禁用 rqdatac）", "周一至周五 15:10 CST")

    async def _weekly_report_job():
        from qsearch.infra.db import _get_session_factory
        from qsearch.output.weekly_report import get_latest_report_content, send_weekly_report
        md = get_latest_report_content()
        if not md:
            logger.warning("Factor research job: no report file found")
            record_job_run("weekly_report", "skipped", "no report file found")
            return
        async with _get_session_factory()() as db:
            try:
                stats = await send_weekly_report(db, md)
                logger.info(f"Factor research job completed: {stats}")
                record_job_run("weekly_report", "success")
            except Exception as e:
                logger.error(f"Factor research job failed: {e}")
                record_job_run("weekly_report", "failed", str(e))

    scheduler.add_job(_weekly_report_job, CronTrigger(hour=9, minute=3, day_of_week="mon", timezone=CST), id="weekly_report")
    register_job("weekly_report", "因子研究周报", "每周一发送因子深度研究报告邮件给订阅用户", "每周一 09:03 CST")

    async def _daily_summary_job():
        from qsearch.output.daily_summary import generate_daily_summary
        from qsearch.infra.db import _get_session_factory
        async with _get_session_factory()() as db:
            try:
                await generate_daily_summary(db, market="a_share")
                logger.info("Daily summary job completed")
                record_job_run("daily_summary", "success")
            except Exception as e:
                logger.error(f"Daily summary job failed: {e}")
                record_job_run("daily_summary", "failed", str(e))

    scheduler.add_job(_daily_summary_job, CronTrigger(hour=15, minute=30, day_of_week="mon-fri", timezone=CST), id="daily_summary")
    register_job("daily_summary", "每日大盘报告", "每个交易日收盘后生成因子信号驱动的市场解读报告", "周一至周五 15:30 CST")

    async def _decay_monitor_job():
        from pathlib import Path
        import json, dataclasses
        from qsearch.services.online.decay_monitor import DecayMonitor
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.data.provider import DataProvider
        try:
            zoo = AlphaZoo()
            provider = DataProvider()
            monitor = DecayMonitor(zoo, provider)
            report = await asyncio.to_thread(monitor.run_check)
            logger.info(f"Decay monitor: {report.healthy_count} healthy, {len(report.alerts)} decaying")
            for alert in report.alerts[:5]:
                logger.warning(f"Decay alert: {alert.expression[:60]} trend={alert.trend:.4f}/d")
            from qsearch.infra.scheduler_registry import record_job_run
            filepath = Path(__file__).resolve().parent.parent.parent / "data" / "monitor" / "decay_report.json"
            filepath.parent.mkdir(parents=True, exist_ok=True)
            filepath.write_text(json.dumps(dataclasses.asdict(report), default=str))
            record_job_run("decay_monitor", "success")
        except Exception as e:
            logger.error(f"Decay monitor failed: {e}")
            from qsearch.infra.scheduler_registry import record_job_run
            record_job_run("decay_monitor", "failed", str(e))

    scheduler.add_job(_decay_monitor_job, CronTrigger(hour=16, minute=0, day_of_week="mon-fri", timezone=CST), id="decay_monitor")
    register_job("decay_monitor", "因子衰减监控", "每日收盘后检查 Top 因子 IC 衰减，连续衰减触发告警", "周一至周五 16:00 CST")

    register_scheduler(scheduler)
    scheduler.start()
    logger.info("Scheduler started")

    from qsearch.api.mcp_server import mcp as _mcp_server
    _mcp_server.streamable_http_app()
    async with _mcp_server.session_manager.run():
        logger.info("MCP streamable-http session manager started")

        yield

    scheduler.shutdown(wait=False)
    from qsearch.infra.task_executor import shutdown_executor
    shutdown_executor()
    await close_db()
    task_store.main_loop = None
    logger.info("Database connection closed")


# ---- App ----

# BUG-AUDIT: default CORS to an empty list, NOT ``*``. A wildcard
# allow-origin lets any third-party site make credentialed requests
# to the API on behalf of a logged-in user, which is unsafe even
# though we use bearer tokens. The docker-compose example and the
# docs both recommend setting ``QUANTGPT_CORS_ORIGINS`` explicitly
# in production.
_cors_origins = os.environ.get("QUANTGPT_CORS_ORIGINS", "")
_env = os.environ.get("QUANTGPT_ENV", "development").strip().lower()
_is_production = _env in ("production", "prod", "live")
if _cors_origins.strip() == "*":
    if _is_production:
        # BUG-AUDIT (2026-06-08, BUG-CORS-WILDCARD): the previous
        # behaviour was to log a warning and still pass ``*`` to
        # CORSMiddleware. In production this allows any third-party
        # site to call the API (with credentials, if the browser
        # permits). The wildcard is convenient for dev / smoke
        # tests but should never ship. Refuse to start the server
        # with a wildcard origin in production so the operator
        # cannot accidentally deploy this config.
        raise RuntimeError(
            "QUANTGPT_CORS_ORIGINS=* is forbidden when "
            f"QUANTGPT_ENV={_env!r}. Set an explicit comma-separated "
            "allow-list (e.g. 'https://app.example.com,https://admin.example.com')."
        )
    # Dev / smoke-test path: log a one-shot warning and respect the
    # setting because some local workflows depend on it.
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "QUANTGPT_CORS_ORIGINS=* — this allows any site to call "
        "the API. Set an explicit allow-list before deploying."
    )
_cors_list = [o.strip() for o in _cors_origins.split(",") if o.strip() and o.strip() != "*"]

app = FastAPI(
    title="QuantGPT API",
    version="2.8.0",
    description="QuantGPT — Agent-Native 因子研究平台。AI Agent 通过本 API 自主完成因子设计、回测、评分、诊断、反过拟合检测和 WQ BRAIN 提交。",
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_list,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)

# Register route modules
from qsearch.api.routes.admin import router as admin_router
from qsearch.api.routes.backtest_tasks import router as backtest_tasks_router
from qsearch.api.routes.comparison import router as comparison_router
from qsearch.api.routes.composite import router as composite_router
from qsearch.api.routes.daily_summary import router as daily_summary_router
from qsearch.api.routes.factor_library import router as factor_library_router
from qsearch.api.routes.feedback import router as feedback_router
from qsearch.api.routes.iteration_routes import router as iteration_router
from qsearch.api.routes.sessions import router as sessions_router
from qsearch.api.routes.factor_values import router as factor_values_router
from qsearch.api.routes.wq_brain import router as wq_brain_router
from qsearch.api.routes.wq_brain_batch import router as wq_brain_batch_router
from qsearch.api.routes.cloud_upload import router as cloud_upload_router

app.include_router(sessions_router)
app.include_router(admin_router)
app.include_router(factor_library_router)
app.include_router(composite_router)
app.include_router(comparison_router)
app.include_router(daily_summary_router)
app.include_router(backtest_tasks_router)
app.include_router(iteration_router)
app.include_router(feedback_router)
app.include_router(factor_values_router)
app.include_router(wq_brain_router)
app.include_router(wq_brain_batch_router)
app.include_router(cloud_upload_router)


# ---- robots.txt ----

_ROBOTS_TXT = """\
User-agent: *
Disallow: /api/
Disallow: /mcp/
Disallow: /mcp-sse/
Allow: /
"""


@app.get("/robots.txt")
async def robots_txt():
    return HTMLResponse(content=_ROBOTS_TXT, media_type="text/plain")


# ---- SPA static files (production: serve frontend/dist) ----

_FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


def _mount_spa():
    if not _FRONTEND_DIST.is_dir():
        return

    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    _index_html = _FRONTEND_DIST / "index.html"

    @app.get("/{full_path:path}")
    async def spa_fallback(request: Request, full_path: str):
        from fastapi import HTTPException
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        # BUG-AUDIT (2026-06-10): reject any path that contains a ".."
        # segment or a percent-encoded variant BEFORE we hand it to
        # ``resolve()``. The previous implementation relied solely on
        # ``is_relative_to()`` after ``resolve()`` — but ``resolve()``
        # follows symlinks, and a symlink planted inside
        # ``frontend/dist`` (e.g. via the dev static-mount step) would
        # bypass the relative-to check while still escaping the
        # frontend directory. Rejecting obvious traversal sequences
        # up-front closes this bypass.
        from urllib.parse import unquote

        decoded = unquote(full_path)
        if ".." in decoded.split("/"):
            raise HTTPException(status_code=400, detail="Invalid path")
        if full_path and not full_path.startswith("."):
            static_file = (_FRONTEND_DIST / full_path).resolve()
            if static_file.is_file() and static_file.is_relative_to(_FRONTEND_DIST.resolve()):
                from fastapi.responses import FileResponse
                return FileResponse(str(static_file))
        if _index_html.is_file():
            return HTMLResponse(_index_html.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="Frontend not built")


# ---- Mount MCP at /mcp (both streamable-http and SSE) ----
from qsearch.api.mcp_server import mcp as _mcp_server

_mcp_app = _mcp_server.streamable_http_app()
_mcp_sse_app = _mcp_server.sse_app()
app.mount("/mcp", _mcp_app)
app.mount("/mcp-sse", _mcp_sse_app)

# ---- Serve chart images for email reports ----
_CHARTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "charts"
_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/charts", StaticFiles(directory=str(_CHARTS_DIR)), name="charts")


@app.middleware("http")
async def _mcp_path_rewrite(request: Request, call_next):
    if request.url.path == "/mcp":
        request.scope["path"] = "/mcp/"
    return await call_next(request)


_mount_spa()
