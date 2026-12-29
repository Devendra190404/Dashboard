"""FastAPI web application: server-rendered dashboard, JSON APIs, cron endpoint."""

from __future__ import annotations

import hmac
import logging
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from . import database
from .agents.publisher_agent import compute_dashboard_summary
from .config import ensure_utc, format_ist, format_ist_time, get_settings, utcnow
from .models import IPODecision, IPODecisionHistory, PipelineRun
from .orchestrator import PipelineBusyError, run_daily_pipeline, start_daily_pipeline
from .schemas.pipeline import PipelineRunSummary

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create tables automatically on startup - zero manual migrations."""

    database.init_db()
    yield


app = FastAPI(
    title="IPO Signal Desk",
    description=(
        "Multi-agent Telegram IPO signal extraction with verbatim quote "
        "verification, anti-hallucination auditing, and entity reconciliation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["ist"] = lambda value: format_ist(value)
templates.env.filters["ist_short"] = lambda value: format_ist(value, include_year=False)
templates.env.filters["ist_time"] = format_ist_time


# ---------------------------------------------------------------------------
# Serialization / view-model helpers
# ---------------------------------------------------------------------------


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    return ensure_utc(value).isoformat().replace("+00:00", "Z")


def _duration_seconds(started: datetime, finished: datetime | None) -> float | None:
    if finished is None:
        return None
    return max(0.0, (ensure_utc(finished) - ensure_utc(started)).total_seconds())


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    remaining = int(round(seconds % 60))
    if remaining == 60:
        minutes += 1
        remaining = 0
    return f"{minutes}m {remaining:02d}s"


def _history_sorted(decision: IPODecision) -> list[IPODecisionHistory]:
    return sorted(
        list(decision.history),
        key=lambda row: (
            ensure_utc(row.posted_at_utc),
            row.telegram_message_id,
            row.id or 0,
        ),
    )


def _decision_view(decision: IPODecision) -> dict[str, Any]:
    history = _history_sorted(decision)
    history_views: list[dict[str, Any]] = []
    for row in history:
        verdict = row.auditor_verdict or "QUOTE_VERIFIED"
        history_views.append(
            {
                "id": row.id,
                "telegram_message_id": row.telegram_message_id,
                "decision": row.decision,
                "evidence_quote": row.evidence_quote,
                "rationale": row.rationale,
                "posted_at_utc": row.posted_at_utc,
                "posted_at_ist": format_ist(row.posted_at_utc),
                "auditor_verdict": verdict,
                "auditor_verdict_short": verdict.split(":", 1)[0],
            }
        )
    segment = (decision.segment or "UNKNOWN").upper()
    return {
        "id": decision.id,
        "canonical_slug": decision.canonical_slug,
        "ipo_name": decision.ipo_name,
        "segment": segment,
        "current_status": decision.current_status,
        "application_category": decision.application_category,
        "latest_rationale": decision.latest_rationale or "",
        "latest_evidence_quote": decision.latest_evidence_quote or "",
        "latest_message_id": decision.latest_message_id,
        "confidence": float(decision.confidence or 0.0),
        "confidence_pct": int(round(float(decision.confidence or 0.0) * 100)),
        "first_seen_at_utc": decision.first_seen_at_utc,
        "first_seen_at_ist": format_ist(decision.first_seen_at_utc),
        "last_updated_at_utc": decision.last_updated_at_utc,
        "last_updated_at_ist": format_ist(decision.last_updated_at_utc),
        "history": history_views,
        "history_count": len(history_views),
    }


def _decision_api(decision: IPODecision) -> dict[str, Any]:
    history = _history_sorted(decision)
    return {
        "id": decision.id,
        "canonical_slug": decision.canonical_slug,
        "ipo_name": decision.ipo_name,
        "segment": decision.segment,
        "current_status": decision.current_status,
        "application_category": decision.application_category,
        "latest_rationale": decision.latest_rationale,
        "latest_evidence_quote": decision.latest_evidence_quote,
        "latest_message_id": decision.latest_message_id,
        "confidence": float(decision.confidence or 0.0),
        "first_seen_at_utc": _iso_utc(decision.first_seen_at_utc),
        "last_updated_at_utc": _iso_utc(decision.last_updated_at_utc),
        "history": [
            {
                "id": row.id,
                "ipo_decision_id": row.ipo_decision_id,
                "telegram_message_id": row.telegram_message_id,
                "decision": row.decision,
                "evidence_quote": row.evidence_quote,
                "rationale": row.rationale,
                "posted_at_utc": _iso_utc(row.posted_at_utc),
                "auditor_verdict": row.auditor_verdict,
            }
            for row in history
        ],
    }


def _run_view(run: PipelineRun) -> dict[str, Any]:
    duration = _duration_seconds(run.started_at_utc, run.finished_at_utc)
    error_text = run.error_message or ""
    first_error_line = error_text.splitlines()[0] if error_text else ""
    return {
        "id": run.id,
        "trigger_source": run.trigger_source,
        "status": run.status,
        "started_at_utc": run.started_at_utc,
        "started_at_ist": format_ist(run.started_at_utc),
        "finished_at_utc": run.finished_at_utc,
        "finished_at_ist": format_ist(run.finished_at_utc) if run.finished_at_utc else "—",
        "duration_seconds": duration,
        "duration_label": _format_duration(duration),
        "messages_fetched": run.messages_fetched,
        "messages_prefiltered": run.messages_prefiltered,
        "signals_extracted": run.signals_extracted,
        "signals_rejected": run.signals_rejected,
        "ipos_updated": run.ipos_updated,
        "error_message": error_text,
        "error_first_line": first_error_line[:240],
        "has_error": bool(error_text.strip()),
    }


def _run_api(run: PipelineRun) -> dict[str, Any]:
    duration = _duration_seconds(run.started_at_utc, run.finished_at_utc)
    if duration is None and run.status == "RUNNING":
        duration = max(0.0, (utcnow() - ensure_utc(run.started_at_utc)).total_seconds())
    return {
        "id": run.id,
        "trigger_source": run.trigger_source,
        "status": run.status,
        "started_at_utc": _iso_utc(run.started_at_utc),
        "finished_at_utc": _iso_utc(run.finished_at_utc),
        "duration_seconds": round(duration, 3) if duration is not None else None,
        "messages_fetched": run.messages_fetched,
        "messages_prefiltered": run.messages_prefiltered,
        "signals_extracted": run.signals_extracted,
        "signals_rejected": run.signals_rejected,
        "ipos_updated": run.ipos_updated,
        "error_message": run.error_message,
    }


def _active_running_run(db: Session, *, stale_minutes: int) -> PipelineRun | None:
    """Return a non-stale RUNNING pipeline row if one currently holds the lock."""

    cutoff = utcnow() - timedelta(minutes=max(1, int(stale_minutes)))
    return db.scalars(
        select(PipelineRun)
        .where(
            PipelineRun.status == "RUNNING",
            PipelineRun.started_at_utc >= cutoff,
        )
        .order_by(PipelineRun.started_at_utc.desc(), PipelineRun.id.desc())
        .limit(1)
    ).first()


def _manual_sync_cooldown_remaining(db: Session, *, cooldown_seconds: int) -> int:
    """Seconds remaining before another one-click manual sync is permitted."""

    if cooldown_seconds <= 0:
        return 0
    latest_completed = db.scalars(
        select(PipelineRun)
        .where(PipelineRun.status.in_(("SUCCESS", "PARTIAL")))
        .order_by(PipelineRun.finished_at_utc.desc(), PipelineRun.id.desc())
        .limit(1)
    ).first()
    if latest_completed is None:
        return 0
    finished_at = ensure_utc(
        latest_completed.finished_at_utc or latest_completed.started_at_utc
    )
    elapsed = (utcnow() - finished_at).total_seconds()
    remaining = cooldown_seconds - elapsed
    if remaining <= 0:
        return 0
    return int(math.ceil(remaining))


def _load_decisions(db: Session, status_filter: str | None = None) -> list[IPODecision]:
    statement = (
        select(IPODecision)
        .options(selectinload(IPODecision.history))
        .order_by(IPODecision.last_updated_at_utc.desc(), IPODecision.id.desc())
    )
    if status_filter:
        statement = statement.where(IPODecision.current_status == status_filter)
    decisions = list(db.scalars(statement).all())
    # SQLite stores naive UTC strings; sort explicitly on aware datetimes so
    # ordering is guaranteed across SQLite and PostgreSQL.
    decisions.sort(
        key=lambda decision: (
            ensure_utc(decision.last_updated_at_utc),
            decision.id or 0,
        ),
        reverse=True,
    )
    return decisions


def _load_runs(db: Session, limit: int = 50) -> list[PipelineRun]:
    return list(
        db.scalars(
            select(PipelineRun)
            .order_by(PipelineRun.started_at_utc.desc(), PipelineRun.id.desc())
            .limit(limit)
        ).all()
    )


# ---------------------------------------------------------------------------
# HTML pages
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse, tags=["pages"])
def dashboard_page(request: Request, db: Session = Depends(database.get_db)):
    settings = get_settings()
    summary = compute_dashboard_summary(db, settings=settings)
    decisions = _load_decisions(db)
    decision_views = [_decision_view(decision) for decision in decisions]
    recent_runs = _load_runs(db, limit=1)
    latest_run = _run_view(recent_runs[0]) if recent_runs else None
    active_run = _active_running_run(
        db, stale_minutes=settings.pipeline_lock_stale_minutes
    )

    counts = {
        "APPLY": sum(1 for item in decision_views if item["current_status"] == "APPLY"),
        "WATCH": sum(1 for item in decision_views if item["current_status"] == "WATCH"),
        "AVOID": sum(1 for item in decision_views if item["current_status"] == "AVOID"),
        "ALL": len(decision_views),
    }

    context = {
        "request": request,
        "active_page": "dashboard",
        "app_name": settings.app_name,
        "summary": summary,
        "decisions": decision_views,
        "counts": counts,
        "latest_run": latest_run,
        "active_run_id": int(active_run.id) if active_run is not None else None,
        "active_apply_days": settings.dashboard_active_apply_days,
        "generated_at_ist": format_ist_time(summary.generated_at_utc),
    }
    return templates.TemplateResponse(request=request, name="dashboard.html", context=context)


@app.get("/logs", response_class=HTMLResponse, tags=["pages"])
def logs_page(request: Request, db: Session = Depends(database.get_db)):
    settings = get_settings()
    runs = _load_runs(db, limit=100)
    run_views = [_run_view(run) for run in runs]
    summary = compute_dashboard_summary(db, settings=settings)
    active_run = _active_running_run(
        db, stale_minutes=settings.pipeline_lock_stale_minutes
    )
    status_counts = {
        key: sum(1 for run in run_views if run["status"] == key)
        for key in ("SUCCESS", "PARTIAL", "FAILED", "RUNNING")
    }
    context = {
        "request": request,
        "active_page": "logs",
        "app_name": settings.app_name,
        "runs": run_views,
        "status_counts": status_counts,
        "summary": summary,
        "active_run_id": int(active_run.id) if active_run is not None else None,
    }
    return templates.TemplateResponse(request=request, name="logs.html", context=context)


# ---------------------------------------------------------------------------
# Health + JSON API
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Lightweight wake-up probe for Render / GitHub Actions / cron-job.org."""

    return {"status": "ok"}


@app.get("/api/ipos", tags=["api"])
def api_ipos(
    status_filter: str | None = Query(
        default=None,
        alias="status",
        description="APPLY, WATCH, AVOID, or ALL. Omit/ALL returns every IPO.",
    ),
    db: Session = Depends(database.get_db),
) -> dict[str, Any]:
    normalized = (status_filter or "").strip().upper()
    if normalized in {"", "ALL"}:
        query_status: str | None = None
    elif normalized in {"APPLY", "WATCH", "AVOID"}:
        query_status = normalized
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="status must be one of APPLY, WATCH, AVOID, or ALL",
        )

    decisions = _load_decisions(db, query_status)
    items = [_decision_api(decision) for decision in decisions]
    return {"count": len(items), "items": items}


@app.get("/api/runs", tags=["api"])
def api_runs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(database.get_db),
) -> dict[str, Any]:
    runs = _load_runs(db, limit=limit)
    items = [_run_api(run) for run in runs]
    return {"count": len(items), "items": items}


# ---------------------------------------------------------------------------
# One-click dashboard sync (same-origin + cooldown + background execution)
# ---------------------------------------------------------------------------


def _verify_same_origin_dashboard_request(request: Request) -> None:
    """Reject cross-site form posts without forcing users to paste CRON_SECRET."""

    trigger = request.headers.get("x-sync-trigger", "").strip().lower()
    if trigger != "dashboard":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing dashboard sync header (X-Sync-Trigger: dashboard).",
        )

    expected_host = (request.headers.get("host") or request.url.netloc or "").strip().lower()
    origin = request.headers.get("origin", "").strip()
    referer = request.headers.get("referer", "").strip()
    candidate = origin or referer
    if candidate and expected_host:
        parsed_host = urlsplit(candidate).netloc.strip().lower()
        if not parsed_host or parsed_host != expected_host:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin sync requests are not allowed.",
            )


@app.post("/api/sync", status_code=status.HTTP_202_ACCEPTED, tags=["sync"])
def trigger_dashboard_sync(
    request: Request,
    db: Session = Depends(database.get_db),
):
    """One-click background sync for the dashboard Sync Now button.

    Uses the server's configured Telegram & LLM credentials without requiring
    the user to paste ``CRON_SECRET`` into the browser.  Protected by:
    - same-origin + custom header check (CSRF guard)
    - DB singleton lock (no overlapping runs)
    - short cooldown after a successful/partial run (protects free-tier quota)
    """

    _verify_same_origin_dashboard_request(request)
    settings = get_settings()

    active = _active_running_run(db, stale_minutes=settings.pipeline_lock_stale_minutes)
    if active is not None:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": "A sync is already running. Showing live progress.",
                "run_id": int(active.id),
                "status": "RUNNING",
            },
        )

    cooldown_remaining = _manual_sync_cooldown_remaining(
        db, cooldown_seconds=settings.manual_sync_cooldown_seconds
    )
    if cooldown_remaining > 0:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(cooldown_remaining)},
            content={
                "detail": (
                    f"Just synced! Please wait {cooldown_remaining}s before syncing again."
                ),
                "retry_after_seconds": cooldown_remaining,
            },
        )

    try:
        summary = start_daily_pipeline(trigger_source="manual")
    except PipelineBusyError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": str(exc),
                "run_id": exc.active_run_id,
                "status": "RUNNING",
            },
        )

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=summary.model_dump(mode="json"),
    )


@app.get("/api/sync/status", tags=["sync"])
def api_sync_status(
    run_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(database.get_db),
) -> dict[str, Any]:
    """Poll the active or most recent pipeline run for live dashboard progress."""

    settings = get_settings()
    target_run: PipelineRun | None
    if run_id is not None:
        target_run = db.get(PipelineRun, run_id)
    else:
        recent = _load_runs(db, limit=1)
        target_run = recent[0] if recent else None

    active = _active_running_run(db, stale_minutes=settings.pipeline_lock_stale_minutes)
    cooldown_remaining = _manual_sync_cooldown_remaining(
        db, cooldown_seconds=settings.manual_sync_cooldown_seconds
    )
    return {
        "status": target_run.status if target_run is not None else "IDLE",
        "is_running": active is not None,
        "run_id": int(target_run.id) if target_run is not None else None,
        "active_run_id": int(active.id) if active is not None else None,
        "cooldown_seconds": cooldown_remaining,
        "run": _run_api(target_run) if target_run is not None else None,
    }


# ---------------------------------------------------------------------------
# Protected cron trigger
# ---------------------------------------------------------------------------


def _verify_cron_authorization(request: Request) -> None:
    """Constant-time ``Authorization: Bearer <CRON_SECRET>`` verification."""

    expected = get_settings().cron_secret
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CRON_SECRET is not configured on the server.",
        )

    header = request.headers.get("authorization", "")
    scheme, separator, token = header.partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not token
        or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Authorization: Bearer <CRON_SECRET>.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.post(
    "/api/cron/daily-sync",
    response_model=PipelineRunSummary,
    tags=["cron"],
)
def trigger_daily_sync(request: Request):
    """Protected idempotent sync trigger used by GitHub Actions and Sync Now."""

    _verify_cron_authorization(request)

    requested_source = request.headers.get("x-trigger-source", "").strip().lower()
    trigger_source = "manual" if requested_source == "manual" else "github_cron"

    try:
        summary = run_daily_pipeline(trigger_source=trigger_source)
    except PipelineBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    if summary.status == "FAILED":
        # Surface a non-2xx status so the GitHub Actions workflow fails clearly,
        # while still returning the full PipelineRunSummary JSON body.
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=summary.model_dump(mode="json"),
        )
    return summary


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=status.HTTP_204_NO_CONTENT)
