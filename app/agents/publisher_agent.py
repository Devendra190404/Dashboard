"""Agent 4 - transactional persistence and dashboard metrics."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ..config import (
    Settings,
    ensure_utc,
    format_ist,
    get_settings,
    next_scheduled_run_ist,
    utcnow,
)
from ..models import IPODecision, IPODecisionHistory, PipelineRun, TelegramMessage
from ..schemas.pipeline import (
    DashboardSummary,
    PublishResult,
    ReconciledSignal,
)

logger = logging.getLogger(__name__)

_SQL_IN_CHUNK = 400


def _chunks(values: Sequence[int], size: int = _SQL_IN_CHUNK) -> Iterable[Sequence[int]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _mark_messages_processed_in_transaction(
    session: Session, message_ids: Sequence[int]
) -> int:
    unique_ids = sorted({int(value) for value in message_ids})
    marked = 0
    for chunk in _chunks(unique_ids):
        result = session.execute(
            update(TelegramMessage)
            .where(
                TelegramMessage.telegram_message_id.in_(chunk),
                TelegramMessage.is_processed.is_(False),
            )
            .values(is_processed=True)
            .execution_options(synchronize_session="fetch")
        )
        marked += int(result.rowcount or 0)
    return marked


def mark_messages_processed(session: Session, message_ids: Sequence[int]) -> int:
    """Mark deterministic-pre-filter noise as scanned in its own transaction."""

    unique_ids = sorted({int(value) for value in message_ids})
    if not unique_ids:
        return 0
    try:
        marked = _mark_messages_processed_in_transaction(session, unique_ids)
        session.commit()
        return marked
    except Exception:
        session.rollback()
        raise


def publish_decisions(
    session: Session,
    reconciled: Sequence[ReconciledSignal],
    processed_message_ids: Sequence[int] = (),
    *,
    settings: Settings | None = None,
) -> PublishResult:
    """Upsert IPO decisions, append history, and mark messages processed.

    Everything is committed in one transaction.  ``is_processed`` is only set
    (and therefore the watermark only advances) after the decision/history
    changes commit successfully.  History rows are idempotent via the
    ``(ipo_decision_id, telegram_message_id)`` lookup.
    """

    _ = settings
    ordered = sorted(
        reconciled,
        key=lambda item: (ensure_utc(item.posted_at_utc), item.signal.telegram_message_id),
    )
    slugs = sorted({item.canonical_slug for item in ordered})

    ipos_created = 0
    ipos_state_updated = 0
    history_rows_added = 0
    history_rows_skipped = 0
    touched_slugs: set[str] = set()

    try:
        decisions_by_slug: dict[str, IPODecision] = {}
        if slugs:
            existing_decisions = session.scalars(
                select(IPODecision)
                .where(IPODecision.canonical_slug.in_(slugs))
                .with_for_update()
            ).all()
            decisions_by_slug = {
                decision.canonical_slug: decision for decision in existing_decisions
            }

        recorded_pairs: set[tuple[int, int]] = set()
        for item in ordered:
            signal = item.signal
            posted_at = ensure_utc(item.posted_at_utc)
            slug = item.canonical_slug
            decision = decisions_by_slug.get(slug)
            created_now = False

            if decision is None:
                decision = IPODecision(
                    canonical_slug=slug,
                    ipo_name=item.ipo_name[:255],
                    segment=signal.segment,
                    current_status=item.resulting_status,
                    application_category=signal.application_category,
                    latest_rationale=signal.rationale_summary,
                    latest_evidence_quote=signal.verbatim_evidence_quote,
                    latest_message_id=signal.telegram_message_id,
                    confidence=float(signal.confidence),
                    first_seen_at_utc=posted_at,
                    last_updated_at_utc=posted_at,
                )
                session.add(decision)
                session.flush()
                decisions_by_slug[slug] = decision
                created_now = True
                ipos_created += 1
                ipos_state_updated += 1
                touched_slugs.add(slug)
            else:
                if posted_at < ensure_utc(decision.first_seen_at_utc):
                    decision.first_seen_at_utc = posted_at

            # Idempotency guard: one history row per (IPO, Telegram message).
            pair = (int(decision.id), int(signal.telegram_message_id))
            if pair in recorded_pairs:
                history_rows_skipped += 1
                continue
            already_recorded = session.scalar(
                select(IPODecisionHistory.id).where(
                    IPODecisionHistory.ipo_decision_id == decision.id,
                    IPODecisionHistory.telegram_message_id
                    == signal.telegram_message_id,
                )
            )
            if already_recorded is not None:
                recorded_pairs.add(pair)
                history_rows_skipped += 1
                continue

            session.add(
                IPODecisionHistory(
                    ipo_decision_id=decision.id,
                    telegram_message_id=signal.telegram_message_id,
                    decision=signal.decision,
                    evidence_quote=signal.verbatim_evidence_quote,
                    rationale=signal.rationale_summary,
                    posted_at_utc=posted_at,
                    auditor_verdict=item.audited_signal.auditor_verdict,
                )
            )
            recorded_pairs.add(pair)
            history_rows_added += 1

            if created_now:
                # Initial latest_* fields were already populated above.
                continue

            if item.update_current:
                decision.current_status = item.resulting_status
                if signal.application_category is not None:
                    decision.application_category = signal.application_category
                decision.latest_rationale = signal.rationale_summary
                decision.latest_evidence_quote = signal.verbatim_evidence_quote
                decision.latest_message_id = signal.telegram_message_id
                decision.confidence = float(signal.confidence)
                decision.last_updated_at_utc = posted_at
                if signal.segment != "UNKNOWN":
                    decision.segment = signal.segment
                ipos_state_updated += 1
                touched_slugs.add(slug)

        marked = _mark_messages_processed_in_transaction(session, processed_message_ids)
        session.commit()
    except Exception:
        session.rollback()
        raise

    return PublishResult(
        ipos_updated=len(touched_slugs),
        ipos_created=ipos_created,
        ipos_state_updated=ipos_state_updated,
        history_rows_added=history_rows_added,
        history_rows_skipped=history_rows_skipped,
        messages_marked_processed=marked,
    )


def compute_dashboard_summary(
    session: Session,
    *,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> DashboardSummary:
    """Compute KPI cards, sync banner timestamps, and audit counters."""

    cfg = settings or get_settings()
    current = ensure_utc(now or utcnow())
    active_cutoff = current - timedelta(days=cfg.dashboard_active_apply_days)

    status_rows = session.execute(
        select(IPODecision.current_status, func.count(IPODecision.id)).group_by(
            IPODecision.current_status
        )
    ).all()
    status_counts = {str(status): int(count) for status, count in status_rows}

    active_apply_count = int(
        session.scalar(
            select(func.count(IPODecision.id)).where(
                IPODecision.current_status == "APPLY",
                IPODecision.last_updated_at_utc >= active_cutoff,
            )
        )
        or 0
    )

    total_messages_scanned = int(
        session.scalar(
            select(func.count(TelegramMessage.id)).where(
                TelegramMessage.is_processed.is_(True)
            )
        )
        or 0
    )
    # Agent 3 logs every discarded/downgraded signal in signals_rejected, which
    # includes deterministic hallucination blocks.  This powers the KPI.
    hallucinations_blocked = int(
        session.scalar(
            select(func.coalesce(func.sum(PipelineRun.signals_rejected), 0))
        )
        or 0
    )
    total_pipeline_runs = int(
        session.scalar(select(func.count(PipelineRun.id))) or 0
    )

    last_success = session.scalars(
        select(PipelineRun)
        .where(PipelineRun.status == "SUCCESS")
        .order_by(PipelineRun.finished_at_utc.desc(), PipelineRun.id.desc())
        .limit(1)
    ).first()
    last_success_utc: datetime | None = None
    if last_success is not None:
        last_success_utc = ensure_utc(
            last_success.finished_at_utc or last_success.started_at_utc
        )

    next_run_ist = next_scheduled_run_ist(current)

    return DashboardSummary(
        active_apply_count=active_apply_count,
        apply_total_count=status_counts.get("APPLY", 0),
        watch_count=status_counts.get("WATCH", 0),
        avoid_count=status_counts.get("AVOID", 0),
        total_messages_scanned=total_messages_scanned,
        hallucinations_blocked=hallucinations_blocked,
        total_pipeline_runs=total_pipeline_runs,
        last_successful_sync_utc=last_success_utc,
        last_successful_sync_ist=(
            format_ist(last_success_utc) if last_success_utc is not None else "Never"
        ),
        next_scheduled_run_utc=ensure_utc(next_run_ist),
        next_scheduled_run_ist=format_ist(next_run_ist),
        generated_at_utc=current,
    )
