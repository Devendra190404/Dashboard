"""Central multi-agent pipeline orchestrator.

Pipeline: Agent 1 (Telegram ingestion) -> Agent 2 (classification) ->
Agent 3 (audit + reconciliation) -> Agent 4 (transactional persistence).

Concurrency is controlled by a database-backed singleton lock implemented as
a partial unique index on ``pipeline_runs.status`` (WHERE status='RUNNING').
Locks older than 15 minutes are treated as stale and released automatically,
so a Render dyno restart or local crash never leaves the pipeline stuck.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from datetime import datetime, timedelta
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import database
from .agents import (
    auditor_agent,
    classifier_agent,
    ingestion_agent,
    publisher_agent,
)
from .config import Settings, ensure_utc, get_settings, utcnow
from .llm_client import LLMClient
from .models import PipelineRun
from .schemas.pipeline import (
    ExtractedSignal,
    PipelineRunSummary,
    RawTelegramMessage,
    RunStatus,
)

logger = logging.getLogger(__name__)

MAX_ERROR_MESSAGE_LENGTH = 8000


class PipelineBusyError(RuntimeError):
    """Another pipeline run currently owns the idempotency lock."""

    def __init__(self, message: str, *, active_run_id: int | None = None) -> None:
        super().__init__(message)
        self.active_run_id = active_run_id


def _build_llm_client(settings: Settings) -> LLMClient:
    """Indirection point for tests; production builds the real LLM client."""

    return LLMClient(settings)


def _summary_from_run(run: PipelineRun) -> PipelineRunSummary:
    started_at = ensure_utc(run.started_at_utc)
    finished_at = ensure_utc(run.finished_at_utc) if run.finished_at_utc else None
    duration = (
        max(0.0, (finished_at - started_at).total_seconds())
        if finished_at is not None
        else None
    )
    return PipelineRunSummary(
        run_id=int(run.id),
        trigger_source=run.trigger_source,
        status=run.status,  # type: ignore[arg-type]
        started_at_utc=started_at,
        finished_at_utc=finished_at,
        duration_seconds=duration,
        messages_fetched=int(run.messages_fetched or 0),
        messages_prefiltered=int(run.messages_prefiltered or 0),
        signals_extracted=int(run.signals_extracted or 0),
        signals_rejected=int(run.signals_rejected or 0),
        ipos_updated=int(run.ipos_updated or 0),
        error_message=run.error_message,
    )


def _empty_counts() -> dict[str, int]:
    return {
        "messages_fetched": 0,
        "messages_prefiltered": 0,
        "signals_extracted": 0,
        "signals_rejected": 0,
        "ipos_updated": 0,
    }


def acquire_pipeline_lock(
    session: Session,
    trigger_source: str,
    *,
    stale_minutes: int = 15,
    now: datetime | None = None,
) -> PipelineRun:
    """Atomically claim the singleton RUNNING lock or raise PipelineBusyError.

    The partial unique index guarantees at most one RUNNING row even if two
    requests race.  Rows stuck in RUNNING beyond ``stale_minutes`` are marked
    FAILED first, with the reason preserved for the audit log.
    """

    current = ensure_utc(now or utcnow())
    stale_cutoff = current - timedelta(minutes=max(1, int(stale_minutes)))

    session.rollback()
    stale_runs = session.scalars(
        select(PipelineRun).where(
            PipelineRun.status == "RUNNING",
            PipelineRun.started_at_utc < stale_cutoff,
        )
    ).all()
    if stale_runs:
        for stale in stale_runs:
            stale.status = "FAILED"
            stale.finished_at_utc = current
            note = (
                f"Stale RUNNING lock auto-released after {max(1, int(stale_minutes))} "
                "minutes (possible process restart)."
            )
            stale.error_message = (
                f"{stale.error_message}\n{note}" if stale.error_message else note
            )
        session.commit()
        logger.warning("Released %s stale RUNNING pipeline lock(s)", len(stale_runs))

    run = PipelineRun(
        started_at_utc=current,
        trigger_source=str(trigger_source)[:32] or "unknown",
        status="RUNNING",
        **_empty_counts(),
    )
    session.add(run)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        active = session.scalars(
            select(PipelineRun)
            .where(PipelineRun.status == "RUNNING")
            .order_by(PipelineRun.started_at_utc.desc())
            .limit(1)
        ).first()
        active_run_id = int(active.id) if active is not None else None
        started = ensure_utc(active.started_at_utc) if active is not None else None
        detail = f" Since {started.isoformat()}." if started else ""
        raise PipelineBusyError(
            "A sync is already running. Wait for it to finish and try again." + detail,
            active_run_id=active_run_id,
        ) from exc

    session.refresh(run)
    return run


def _finish_run(
    session: Session,
    run_id: int,
    *,
    status: RunStatus,
    counts: dict[str, int],
    error_message: str | None = None,
    finished_at: datetime | None = None,
) -> PipelineRunSummary:
    """Persist terminal status/counts and release the RUNNING lock."""

    try:
        session.rollback()
    except Exception:
        pass
    run = session.get(PipelineRun, run_id)
    if run is None:  # pragma: no cover - only possible if DB was wiped mid-run
        raise RuntimeError(f"Pipeline run {run_id} disappeared while finishing")

    finished = ensure_utc(finished_at or utcnow())
    started = ensure_utc(run.started_at_utc)
    if finished < started:
        finished = started
    run.status = status
    run.finished_at_utc = finished
    run.messages_fetched = int(counts.get("messages_fetched", 0))
    run.messages_prefiltered = int(counts.get("messages_prefiltered", 0))
    run.signals_extracted = int(counts.get("signals_extracted", 0))
    run.signals_rejected = int(counts.get("signals_rejected", 0))
    run.ipos_updated = int(counts.get("ipos_updated", 0))
    if error_message:
        run.error_message = error_message[:MAX_ERROR_MESSAGE_LENGTH]
    else:
        run.error_message = None
    session.commit()
    session.refresh(run)
    return _summary_from_run(run)


def _format_failure(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[
        :MAX_ERROR_MESSAGE_LENGTH
    ]


# ---------------------------------------------------------------------------
# Daily pipeline (Telegram -> dashboard)
# ---------------------------------------------------------------------------


def _update_run_progress(session: Session, run_id: int, counts: dict[str, int]) -> None:
    """Persist intermediate counts on the RUNNING row for live status polling."""

    try:
        run = session.get(PipelineRun, run_id)
        if run is None or run.status != "RUNNING":
            return
        run.messages_fetched = int(counts.get("messages_fetched", 0))
        run.messages_prefiltered = int(counts.get("messages_prefiltered", 0))
        run.signals_extracted = int(counts.get("signals_extracted", 0))
        run.signals_rejected = int(counts.get("signals_rejected", 0))
        run.ipos_updated = int(counts.get("ipos_updated", 0))
        session.commit()
    except Exception:  # pragma: no cover - progress reporting must never break a run
        try:
            session.rollback()
        except Exception:
            pass


def _execute_daily_pipeline(
    run_id: int,
    *,
    trigger_source: str,
    force_lookback_hours: int | None,
    settings: Settings,
) -> PipelineRunSummary:
    """Execute Agents 1-4 for an already-acquired ``RUNNING`` lock row."""

    session = database.SessionLocal()
    counts = _empty_counts()
    logger.info(
        "Daily pipeline started run_id=%s trigger=%s lookback=%s",
        run_id,
        trigger_source,
        force_lookback_hours,
    )

    try:
        # ---- Agent 1: ingestion, reply stitching, deterministic pre-filter --
        ingestion = ingestion_agent.fetch_and_store_messages(
            session,
            lookback_hours=force_lookback_hours,
            settings=settings,
        )
        counts["messages_fetched"] = int(ingestion.fetched_count)

        # Include any raw rows left unprocessed by a previous failed run.
        unprocessed = ingestion_agent.load_unprocessed_messages(session)
        prefilter = ingestion_agent.prefilter_messages(unprocessed)
        counts["messages_prefiltered"] = len(prefilter.kept)
        processed_ids = [message.telegram_message_id for message in unprocessed]
        _update_run_progress(session, run_id, counts)

        # ---- Agent 2: classify in chronological batches of 10 ---------------
        signals: list[ExtractedSignal] = []
        llm_client: LLMClient | Any | None = None
        if prefilter.kept:
            llm_client = _build_llm_client(settings)
            signals = classifier_agent.classify_signals(
                prefilter.kept,
                llm_client=llm_client,
                settings=settings,
            )
            counts["signals_extracted"] = len(signals)
            _update_run_progress(session, run_id, counts)

            # ---- Agent 3: audit, reconciliation, temporal state -------------
            audit_result, reconciled = auditor_agent.run_auditor_agent(
                session,
                signals,
                prefilter.kept,
                llm_client=llm_client,
                settings=settings,
            )
            counts["signals_rejected"] = len(audit_result.rejected)
            _update_run_progress(session, run_id, counts)
        else:
            reconciled = []

        # ---- Agent 4: transactional persistence + processed watermark -------
        if unprocessed:
            publish_result = publisher_agent.publish_decisions(
                session,
                reconciled,
                processed_ids,
                settings=settings,
            )
            counts["ipos_updated"] = int(publish_result.ipos_updated)

        summary = _finish_run(session, run_id, status="SUCCESS", counts=counts)
        logger.info(
            "Daily pipeline succeeded run_id=%s fetched=%s prefiltered=%s "
            "signals=%s rejected=%s ipos_updated=%s",
            run_id,
            counts["messages_fetched"],
            counts["messages_prefiltered"],
            counts["signals_extracted"],
            counts["signals_rejected"],
            counts["ipos_updated"],
        )
        return summary

    except Exception as exc:  # noqa: BLE001 - persist any failure for audit
        error_text = _format_failure(exc)
        logger.exception("Daily pipeline failed run_id=%s", run_id)
        try:
            session.rollback()
        except Exception:
            pass
        try:
            return _finish_run(
                session,
                run_id,
                status="FAILED",
                counts=counts,
                error_message=error_text,
            )
        except Exception:  # pragma: no cover - DB unavailable while finishing
            logger.exception("Could not mark pipeline run %s as FAILED", run_id)
            raise
    finally:
        session.close()


def run_daily_pipeline(
    trigger_source: str = "manual",
    force_lookback_hours: int | None = None,
) -> PipelineRunSummary:
    """Run Agent 1 -> Agent 2 -> Agent 3 -> Agent 4 for new Telegram messages.

    Returns a ``PipelineRunSummary`` for every outcome.  If the global lock is
    already held, ``PipelineBusyError`` is raised so the HTTP layer can return
    ``409 Conflict`` cleanly.  Non-lock failures are captured as ``FAILED`` with
    the traceback in ``pipeline_runs.error_message`` for the audit page.
    """

    if force_lookback_hours is not None and int(force_lookback_hours) <= 0:
        raise ValueError("force_lookback_hours must be a positive integer or None")

    database.init_db()
    settings = get_settings()
    session = database.SessionLocal()
    try:
        run = acquire_pipeline_lock(
            session,
            trigger_source,
            stale_minutes=settings.pipeline_lock_stale_minutes,
        )
        run_id = int(run.id)
    finally:
        session.close()

    return _execute_daily_pipeline(
        run_id,
        trigger_source=trigger_source,
        force_lookback_hours=force_lookback_hours,
        settings=settings,
    )


def start_daily_pipeline(
    trigger_source: str = "manual",
    force_lookback_hours: int | None = None,
) -> PipelineRunSummary:
    """Acquire the DB lock synchronously and run Agents 1-4 in a background thread.

    Used by the one-click dashboard Sync Now button so the HTTP request returns
    immediately (avoiding proxy/browser timeouts) while the client polls
    ``GET /api/sync/status`` until completion.
    """

    if force_lookback_hours is not None and int(force_lookback_hours) <= 0:
        raise ValueError("force_lookback_hours must be a positive integer or None")

    database.init_db()
    settings = get_settings()
    session = database.SessionLocal()
    try:
        run = acquire_pipeline_lock(
            session,
            trigger_source,
            stale_minutes=settings.pipeline_lock_stale_minutes,
        )
        summary = _summary_from_run(run)
        run_id = int(run.id)
    finally:
        session.close()

    def _worker() -> None:
        try:
            _execute_daily_pipeline(
                run_id,
                trigger_source=trigger_source,
                force_lookback_hours=force_lookback_hours,
                settings=settings,
            )
        except Exception:  # pragma: no cover - already logged/persisted inside helper
            logger.exception("Background daily pipeline crashed run_id=%s", run_id)

    thread = threading.Thread(
        target=_worker,
        name=f"ipo-sync-{run_id}",
        daemon=True,
    )
    thread.start()
    return summary


# ---------------------------------------------------------------------------
# Historical backfill (Telegram Desktop JSON export -> same Agents 2/3/4)
# ---------------------------------------------------------------------------


def run_backfill_pipeline(
    records: Sequence[RawTelegramMessage],
    *,
    limit: int | None = None,
    delay_seconds: float = 5.0,
    trigger_source: str = "backfill",
) -> PipelineRunSummary:
    """Resumable, rate-limit-throttled historical import.

    Raw export rows are persisted idempotently.  Deterministic noise is marked
    processed immediately (zero LLM cost).  Remaining pre-filtered messages are
    processed in batches of 10 and committed after every batch.  A quota/API
    failure leaves earlier batches committed and marks the run PARTIAL, so
    re-running the same command resumes from the first unprocessed message.

    ``limit`` caps how many pre-filtered messages this invocation sends through
    Agents 2-4.  ``delay_seconds`` is slept between LLM batches.
    """

    if limit is not None and int(limit) < 0:
        raise ValueError("limit must be >= 0 or None")
    delay = max(0.0, float(delay_seconds))

    database.init_db()
    settings = get_settings()
    session = database.SessionLocal()
    counts = _empty_counts()
    committed_chunks = 0

    try:
        run = acquire_pipeline_lock(
            session,
            trigger_source,
            stale_minutes=settings.pipeline_lock_stale_minutes,
        )
    except Exception:
        session.close()
        raise

    run_id = int(run.id)
    logger.info(
        "Backfill pipeline started run_id=%s records=%s limit=%s delay=%.1fs",
        run_id,
        len(records),
        limit,
        delay,
    )

    try:
        persisted = ingestion_agent.persist_raw_messages(session, records)
        counts["messages_fetched"] = int(persisted.fetched_count)

        unprocessed = ingestion_agent.load_unprocessed_messages(session)
        prefilter = ingestion_agent.prefilter_messages(unprocessed)

        # Noise has no LLM risk and is safe to mark processed / checkpoint now.
        if prefilter.skipped_message_ids:
            publisher_agent.mark_messages_processed(
                session, prefilter.skipped_message_ids
            )

        candidates = list(prefilter.kept)
        if limit is not None:
            candidates = candidates[: int(limit)]
        counts["messages_prefiltered"] = len(candidates)

        if candidates:
            batch_size = max(1, int(settings.llm_classifier_batch_size))
            chunks = [
                candidates[start : start + batch_size]
                for start in range(0, len(candidates), batch_size)
            ]
            llm_client = _build_llm_client(settings)

            for chunk_index, chunk in enumerate(chunks):
                if chunk_index > 0 and delay > 0:
                    logger.info(
                        "Backfill throttle: sleeping %.1fs before next LLM batch",
                        delay,
                    )
                    time.sleep(delay)

                signals = classifier_agent.classify_signals(
                    chunk,
                    llm_client=llm_client,
                    settings=settings,
                    batch_size=batch_size,
                )
                counts["signals_extracted"] += len(signals)

                audit_result, reconciled = auditor_agent.run_auditor_agent(
                    session,
                    signals,
                    chunk,
                    llm_client=llm_client,
                    settings=settings,
                )
                counts["signals_rejected"] += len(audit_result.rejected)

                publish_result = publisher_agent.publish_decisions(
                    session,
                    reconciled,
                    [message.telegram_message_id for message in chunk],
                    settings=settings,
                )
                counts["ipos_updated"] += int(publish_result.ipos_updated)
                committed_chunks += 1
                logger.info(
                    "Backfill chunk %s/%s committed (messages=%s signals=%s ipos_updated=%s)",
                    chunk_index + 1,
                    len(chunks),
                    len(chunk),
                    len(signals),
                    publish_result.ipos_updated,
                )

        summary = _finish_run(session, run_id, status="SUCCESS", counts=counts)
        logger.info(
            "Backfill succeeded run_id=%s chunks=%s processed=%s",
            run_id,
            committed_chunks,
            counts["messages_prefiltered"],
        )
        return summary

    except Exception as exc:  # noqa: BLE001
        error_text = _format_failure(exc)
        logger.exception(
            "Backfill failed run_id=%s after %s committed chunk(s)",
            run_id,
            committed_chunks,
        )
        try:
            session.rollback()
        except Exception:
            pass
        status: RunStatus = "PARTIAL" if committed_chunks > 0 else "FAILED"
        try:
            return _finish_run(
                session,
                run_id,
                status=status,
                counts=counts,
                error_message=error_text,
            )
        except Exception:  # pragma: no cover
            logger.exception("Could not mark backfill run %s as %s", run_id, status)
            raise
    finally:
        session.close()
