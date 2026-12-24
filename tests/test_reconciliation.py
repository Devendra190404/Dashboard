"""Reconciliation, transactional publishing, locking and orchestrator tests."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from app import database, orchestrator
from app.agents import auditor_agent, classifier_agent, ingestion_agent, publisher_agent
from app.agents.auditor_agent import reconcile_signals
from app.agents.publisher_agent import compute_dashboard_summary, publish_decisions
from app.config import (
    IST,
    Settings,
    ensure_utc,
    format_ist,
    next_scheduled_run_ist,
)
from app.llm_client import LLMError
from app.models import IPODecision, IPODecisionHistory, PipelineRun, TelegramMessage
from app.orchestrator import (
    PipelineBusyError,
    _finish_run,
    acquire_pipeline_lock,
    run_backfill_pipeline,
    run_daily_pipeline,
)
from app.schemas.pipeline import (
    AuditedSignal,
    ExtractedSignal,
    IngestionResult,
    RawTelegramMessage,
)


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


@pytest.fixture()
def db(tmp_path: Path):
    engine = database.configure_database(f"sqlite:///{tmp_path / 'test.db'}")
    database.init_db()
    yield database
    engine.dispose()


def raw(
    message_id: int,
    text: str,
    posted_at: datetime,
    *,
    parent_context: str | None = None,
) -> RawTelegramMessage:
    return RawTelegramMessage(
        telegram_message_id=message_id,
        channel_name="Test IPO Channel",
        posted_at_utc=posted_at,
        text=text,
        parent_context=parent_context,
    )


def accepted(
    *,
    message: RawTelegramMessage,
    decision: str,
    quote: str,
    name: str,
    category: str | None = "Retail - 1 Lot",
    rationale: str = "Author states a personal stance.",
    segment: str = "SME",
    confidence: float = 0.9,
    auditor_verdict: str = "QUOTE_VERIFIED",
    evidence_source: str = "message",
) -> AuditedSignal:
    signal = ExtractedSignal(
        telegram_message_id=message.telegram_message_id,
        ipo_name_raw=name,
        segment=segment,
        decision=decision,
        application_category=category,
        rationale_summary=rationale,
        verbatim_evidence_quote=quote,
        confidence=confidence,
    )
    return AuditedSignal(
        signal=signal,
        evidence_source=evidence_source,
        auditor_verdict=auditor_verdict,
    )


def _history_rows(session: Any, decision_id: int) -> list[IPODecisionHistory]:
    rows = session.scalars(
        select(IPODecisionHistory).where(
            IPODecisionHistory.ipo_decision_id == decision_id
        )
    ).all()
    return sorted(
        rows,
        key=lambda row: (ensure_utc(row.posted_at_utc), row.telegram_message_id, row.id),
    )


# ---------------------------------------------------------------------------
# Temporal reconciliation
# ---------------------------------------------------------------------------


def test_watch_then_apply_updates_state_and_older_backfill_never_overrides(db) -> None:
    day0 = datetime(2026, 11, 30, 9, 0, tzinfo=timezone.utc)
    day1 = day0 + timedelta(days=1)
    day2 = day0 + timedelta(days=2)
    day3 = day0 + timedelta(days=3)
    name = "ABC Technologies IPO"
    msgs = {
        5: raw(5, "Avoiding ABC IPO, valuations stretched.", day0),
        10: raw(10, "Watching ABC IPO, will decide after Day 3 QIB numbers.", day1),
        15: raw(15, "Avoiding ABC IPO after all, skipping.", day2),
        20: raw(20, "Applying ABC IPO retail 1 lot.", day3),
    }
    # Deliberately unsorted input: reconciliation must order chronologically.
    input_accepted = [
        accepted(
            message=msgs[20],
            decision="APPLY",
            quote=msgs[20].text,
            name=name,
            category="Retail - 1 Lot",
            rationale="Author commits to applying retail.",
        ),
        accepted(
            message=msgs[10],
            decision="WATCH",
            quote=msgs[10].text,
            name=name,
            category=None,
            rationale="Author is waiting for QIB data.",
        ),
        accepted(
            message=msgs[5],
            decision="AVOID",
            quote=msgs[5].text,
            name=name,
            category=None,
            rationale="Author rejects the IPO on valuations.",
        ),
    ]

    with database.SessionLocal() as session:
        reconciled = reconcile_signals(
            session, input_accepted, list(msgs.values()), settings=make_settings()
        )
    assert [item.signal.telegram_message_id for item in reconciled] == [5, 10, 20]
    assert [item.resulting_status for item in reconciled] == ["AVOID", "WATCH", "APPLY"]
    assert [item.update_current for item in reconciled] == [True, True, True]
    assert [item.is_new_ipo for item in reconciled] == [True, False, False]
    assert {item.canonical_slug for item in reconciled} == {"abc-technologies"}
    assert all(item.ipo_name == name for item in reconciled)

    with database.SessionLocal() as session:
        ingestion_agent.persist_raw_messages(session, list(msgs.values()))
        result = publish_decisions(
            session, reconciled, [5, 10, 15, 20], settings=make_settings()
        )
    assert result.ipos_created == 1
    assert result.ipos_updated == 1
    assert result.ipos_state_updated == 3
    assert result.history_rows_added == 3
    assert result.history_rows_skipped == 0
    assert result.messages_marked_processed == 4

    with database.SessionLocal() as session:
        decision = session.scalars(select(IPODecision)).one()
        decision_id = decision.id
        assert decision.canonical_slug == "abc-technologies"
        assert decision.ipo_name == name
        assert decision.current_status == "APPLY"
        assert decision.latest_message_id == 20
        assert decision.latest_evidence_quote == msgs[20].text
        assert decision.latest_rationale == "Author commits to applying retail."
        assert decision.application_category == "Retail - 1 Lot"
        assert ensure_utc(decision.first_seen_at_utc) == day0
        assert ensure_utc(decision.last_updated_at_utc) == day3
        history = _history_rows(session, decision_id)
        assert [h.telegram_message_id for h in history] == [5, 10, 20]
        assert [h.decision for h in history] == ["AVOID", "WATCH", "APPLY"]
        assert [h.evidence_quote for h in history] == [
            msgs[5].text,
            msgs[10].text,
            msgs[20].text,
        ]
        assert all(h.auditor_verdict == "QUOTE_VERIFIED" for h in history)
        processed_ids = session.scalars(
            select(TelegramMessage.telegram_message_id).where(
                TelegramMessage.is_processed.is_(True)
            )
        ).all()
        assert sorted(processed_ids) == [5, 10, 15, 20]
        assert ingestion_agent.get_last_processed_watermark(session) == 20

    # Out-of-order historical backfill event: appended to history, never overrides.
    older_accepted = [
        accepted(
            message=msgs[15],
            decision="AVOID",
            quote=msgs[15].text,
            name="ABC Technologies Ltd",
            category=None,
            rationale="Author skips the IPO.",
        )
    ]
    with database.SessionLocal() as session:
        reconciled_old = reconcile_signals(
            session, older_accepted, [msgs[15]], settings=make_settings()
        )
        assert len(reconciled_old) == 1
        older = reconciled_old[0]
        assert older.canonical_slug == "abc-technologies"
        assert older.is_new_ipo is False
        assert older.update_current is False
        assert older.resulting_status == "AVOID"
        result_old = publish_decisions(
            session, reconciled_old, [15], settings=make_settings()
        )
        assert result_old.ipos_created == 0
        assert result_old.history_rows_added == 1
        assert result_old.ipos_state_updated == 0
        assert result_old.ipos_updated == 0
        assert result_old.messages_marked_processed == 0

    with database.SessionLocal() as session:
        decision = session.scalars(select(IPODecision)).one()
        assert decision.id == decision_id
        assert decision.current_status == "APPLY"
        assert decision.latest_message_id == 20
        assert decision.latest_evidence_quote == msgs[20].text
        assert decision.latest_rationale == "Author commits to applying retail."
        assert ensure_utc(decision.last_updated_at_utc) == day3
        history = _history_rows(session, decision_id)
        assert [h.telegram_message_id for h in history] == [5, 10, 15, 20]
        assert [h.decision for h in history] == ["AVOID", "WATCH", "AVOID", "APPLY"]

    # Replaying the newest message is idempotent: no duplicate history row,
    # no overwrite, and the publisher reports the skip.
    replay = [
        accepted(
            message=msgs[20],
            decision="APPLY",
            quote=msgs[20].text,
            name="ABC Technologies Ltd",
            category="Retail - 1 Lot",
            rationale="Replay should not overwrite.",
        )
    ]
    with database.SessionLocal() as session:
        reconciled_replay = reconcile_signals(
            session, replay, [msgs[20]], settings=make_settings()
        )
        assert reconciled_replay[0].update_current is True
        result_replay = publish_decisions(
            session, reconciled_replay, [20], settings=make_settings()
        )
        assert result_replay.history_rows_added == 0
        assert result_replay.history_rows_skipped == 1
        assert result_replay.ipos_state_updated == 0
        assert result_replay.ipos_updated == 0
        assert result_replay.messages_marked_processed == 0

    with database.SessionLocal() as session:
        decision = session.scalars(select(IPODecision)).one()
        assert decision.latest_rationale == "Author commits to applying retail."
        history = _history_rows(session, decision_id)
        assert len(history) == 4
        assert [h.telegram_message_id for h in history] == [5, 10, 15, 20]


def test_reconciliation_merges_name_variants_and_separates_unrelated_ipos(db) -> None:
    base = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)
    m1 = raw(1, "Applying in ABC Technologies IPO retail 1 lot.", base)
    m2 = raw(
        2,
        "Will watch ABC Tech Ltd, waiting for subscription data.",
        base + timedelta(hours=2),
    )
    m3 = raw(
        3,
        "Applying in Zenith Hospitality IPO, retail category.",
        base + timedelta(hours=4),
    )
    items = [
        accepted(
            message=m1,
            decision="APPLY",
            quote=m1.text,
            name="ABC Technologies IPO",
            category="Retail - 1 Lot",
            rationale="Author applies.",
        ),
        accepted(
            message=m2,
            decision="WATCH",
            quote=m2.text,
            name="ABC Tech Ltd",
            category=None,
            rationale="Author waits for subscription data.",
        ),
        accepted(
            message=m3,
            decision="APPLY",
            quote=m3.text,
            name="Zenith Hospitality IPO",
            category="Retail",
            rationale="Author applies.",
        ),
    ]
    with database.SessionLocal() as session:
        ingestion_agent.persist_raw_messages(session, [m1, m2, m3])
        reconciled = reconcile_signals(
            session, items, [m1, m2, m3], settings=make_settings()
        )
        assert [item.canonical_slug for item in reconciled] == [
            "abc-technologies",
            "abc-technologies",
            "zenith-hospitality",
        ]
        assert [item.is_new_ipo for item in reconciled] == [True, False, True]
        assert reconciled[1].ipo_name == "ABC Technologies IPO"
        result = publish_decisions(session, reconciled, [1, 2, 3], settings=make_settings())
    assert result.ipos_created == 2
    assert result.ipos_updated == 2
    assert result.history_rows_added == 3
    assert result.messages_marked_processed == 3

    with database.SessionLocal() as session:
        decisions = {
            decision.canonical_slug: decision
            for decision in session.scalars(select(IPODecision)).all()
        }
        assert set(decisions) == {"abc-technologies", "zenith-hospitality"}
        abc = decisions["abc-technologies"]
        assert abc.ipo_name == "ABC Technologies IPO"
        assert abc.current_status == "WATCH"
        assert abc.latest_message_id == 2
        assert abc.segment == "SME"
        abc_history = _history_rows(session, abc.id)
        assert [h.telegram_message_id for h in abc_history] == [1, 2]
        assert [h.decision for h in abc_history] == ["APPLY", "WATCH"]
        assert decisions["zenith-hospitality"].current_status == "APPLY"


# ---------------------------------------------------------------------------
# Transactional publisher
# ---------------------------------------------------------------------------


def test_publish_rolls_back_everything_when_marking_processed_fails(
    db, monkeypatch: pytest.MonkeyPatch
) -> None:
    posted = datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc)
    message = raw(77, "Applying 1 lot in Rollback IPO.", posted)
    item = accepted(
        message=message,
        decision="APPLY",
        quote=message.text,
        name="Rollback IPO",
        category="Retail",
        rationale="Author applies.",
    )

    with database.SessionLocal() as session:
        ingestion_agent.persist_raw_messages(session, [message])
        reconciled = reconcile_signals(
            session, [item], [message], settings=make_settings()
        )

        def explode(_session: Any, _ids: Any) -> int:
            raise RuntimeError("simulated failure while marking processed")

        with monkeypatch.context() as patch:
            patch.setattr(
                publisher_agent, "_mark_messages_processed_in_transaction", explode
            )
            with pytest.raises(RuntimeError, match="simulated failure"):
                publish_decisions(session, reconciled, [77], settings=make_settings())

    # Nothing was committed: no decision, no history, message still unprocessed.
    with database.SessionLocal() as session:
        assert session.scalars(select(IPODecision)).all() == []
        assert session.scalars(select(IPODecisionHistory)).all() == []
        row = session.scalars(select(TelegramMessage)).one()
        assert row.is_processed is False
        assert ingestion_agent.get_last_processed_watermark(session) is None

    # Retrying the same reconciled payload succeeds and advances the watermark.
    with database.SessionLocal() as session:
        reconciled = reconcile_signals(
            session, [item], [message], settings=make_settings()
        )
        result = publish_decisions(session, reconciled, [77], settings=make_settings())
        assert result.ipos_created == 1
        assert result.history_rows_added == 1
        assert result.messages_marked_processed == 1
    with database.SessionLocal() as session:
        assert len(session.scalars(select(IPODecision)).all()) == 1
        assert session.scalars(select(TelegramMessage)).one().is_processed is True
        assert ingestion_agent.get_last_processed_watermark(session) == 77


def test_publish_deduplicates_duplicate_signals_for_same_message_in_one_batch(db) -> None:
    posted = datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc)
    message = raw(88, "Applying in DUP IPO retail 1 lot.", posted)
    first = accepted(
        message=message,
        decision="APPLY",
        quote=message.text,
        name="DUP IPO",
        rationale="Author applies.",
    )
    duplicate = accepted(
        message=message,
        decision="WATCH",
        quote="Applying in DUP IPO",
        name="DUP IPO Ltd",
        rationale="Duplicate should be ignored.",
    )
    with database.SessionLocal() as session:
        ingestion_agent.persist_raw_messages(session, [message])
        reconciled = reconcile_signals(
            session, [first, duplicate], [message], settings=make_settings()
        )
        result = publish_decisions(session, reconciled, [88], settings=make_settings())
        assert result.ipos_created == 1
        assert result.history_rows_added == 1
        assert result.history_rows_skipped == 1
    with database.SessionLocal() as session:
        decision = session.scalars(select(IPODecision)).one()
        assert decision.current_status == "APPLY"
        assert len(_history_rows(session, decision.id)) == 1


# ---------------------------------------------------------------------------
# Dashboard metrics
# ---------------------------------------------------------------------------


def _decision_row(
    slug: str, status: str, updated: datetime, *, segment: str = "MAINBOARD"
) -> IPODecision:
    return IPODecision(
        canonical_slug=slug,
        ipo_name=slug.replace("-", " ").title(),
        segment=segment,
        current_status=status,
        application_category="Retail",
        latest_rationale="Rationale.",
        latest_evidence_quote="Quote.",
        latest_message_id=1,
        confidence=0.9,
        first_seen_at_utc=updated - timedelta(days=1),
        last_updated_at_utc=updated,
    )


def test_compute_dashboard_summary_metrics(db) -> None:
    now = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)  # 3:30 PM IST
    with database.SessionLocal() as session:
        session.add_all(
            [
                _decision_row("recent-apply", "APPLY", now - timedelta(days=5)),
                _decision_row("stale-apply", "APPLY", now - timedelta(days=20)),
                _decision_row("watch-one", "WATCH", now - timedelta(days=1)),
                _decision_row("avoid-one", "AVOID", now - timedelta(days=2)),
            ]
        )
        for message_id, processed in [(1, True), (2, True), (3, True), (4, False)]:
            session.add(
                TelegramMessage(
                    telegram_message_id=message_id,
                    channel_name="Test",
                    posted_at_utc=now - timedelta(hours=message_id),
                    text=f"message {message_id}",
                    is_processed=processed,
                )
            )
        session.add_all(
            [
                PipelineRun(
                    started_at_utc=now - timedelta(days=2),
                    finished_at_utc=now - timedelta(days=1),
                    trigger_source="github_cron",
                    status="SUCCESS",
                    signals_rejected=1,
                ),
                PipelineRun(
                    started_at_utc=now - timedelta(hours=3),
                    finished_at_utc=now - timedelta(hours=2),
                    trigger_source="github_cron",
                    status="SUCCESS",
                    signals_rejected=2,
                ),
                PipelineRun(
                    started_at_utc=now - timedelta(hours=2),
                    finished_at_utc=now - timedelta(hours=1, minutes=50),
                    trigger_source="manual",
                    status="FAILED",
                    signals_rejected=3,
                    error_message="RuntimeError: boom",
                ),
            ]
        )
        session.commit()
        summary = compute_dashboard_summary(
            session, now=now, settings=make_settings(dashboard_active_apply_days=14)
        )

    assert summary.active_apply_count == 1
    assert summary.apply_total_count == 2
    assert summary.watch_count == 1
    assert summary.avoid_count == 1
    assert summary.total_messages_scanned == 3
    assert summary.hallucinations_blocked == 6
    assert summary.total_pipeline_runs == 3
    assert ensure_utc(summary.last_successful_sync_utc) == now - timedelta(hours=2)
    assert summary.last_successful_sync_ist == format_ist(now - timedelta(hours=2))
    assert summary.last_successful_sync_ist == "23 Dec 2026, 1:30 PM IST"
    assert summary.next_scheduled_run_utc == datetime(
        2026, 12, 24, 15, 0, tzinfo=IST
    )
    assert summary.next_scheduled_run_ist == "24 Dec 2026, 3:00 PM IST"
    assert summary.generated_at_utc == now


def test_dashboard_summary_on_empty_database(db) -> None:
    now = datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc)  # 1:30 PM IST
    with database.SessionLocal() as session:
        summary = compute_dashboard_summary(session, now=now, settings=make_settings())
    assert summary.active_apply_count == 0
    assert summary.apply_total_count == 0
    assert summary.watch_count == 0
    assert summary.avoid_count == 0
    assert summary.total_messages_scanned == 0
    assert summary.hallucinations_blocked == 0
    assert summary.total_pipeline_runs == 0
    assert summary.last_successful_sync_utc is None
    assert summary.last_successful_sync_ist == "Never"
    assert summary.next_scheduled_run_ist == "23 Dec 2026, 3:00 PM IST"


def test_next_scheduled_run_ist_rolls_forward_after_3pm() -> None:
    before = datetime(2026, 12, 23, 8, 0, tzinfo=timezone.utc)  # 1:30 PM IST
    exactly = datetime(2026, 12, 23, 9, 30, tzinfo=timezone.utc)  # 3:00 PM IST
    after = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)  # 3:30 PM IST
    assert format_ist(next_scheduled_run_ist(before)) == "23 Dec 2026, 3:00 PM IST"
    assert format_ist(next_scheduled_run_ist(exactly)) == "24 Dec 2026, 3:00 PM IST"
    assert format_ist(next_scheduled_run_ist(after)) == "24 Dec 2026, 3:00 PM IST"
    assert next_scheduled_run_ist(after).hour == 15
    assert next_scheduled_run_ist(after).minute == 0


# ---------------------------------------------------------------------------
# Database lock
# ---------------------------------------------------------------------------


def test_pipeline_lock_blocks_overlap_and_auto_releases_stale_running_row(db) -> None:
    t0 = datetime(2026, 12, 23, 9, 30, tzinfo=timezone.utc)
    session1 = database.SessionLocal()
    session2 = database.SessionLocal()
    try:
        run1 = acquire_pipeline_lock(session1, "github_cron", stale_minutes=15, now=t0)
        assert run1.status == "RUNNING"
        run1_id = int(run1.id)

        # Five minutes later the RUNNING row is still fresh -> overlap rejected.
        with pytest.raises(PipelineBusyError, match="already running"):
            acquire_pipeline_lock(
                session2, "manual", stale_minutes=15, now=t0 + timedelta(minutes=5)
            )

        # Sixteen minutes later the lock is stale -> old row FAILED, new lock acquired.
        run2 = acquire_pipeline_lock(
            session2, "manual", stale_minutes=15, now=t0 + timedelta(minutes=16)
        )
        run2_id = int(run2.id)
        assert run2_id != run1_id
        assert run2.status == "RUNNING"
        assert run2.trigger_source == "manual"

        # Even a third caller is blocked while run2 is fresh.
        session3 = database.SessionLocal()
        try:
            with pytest.raises(PipelineBusyError):
                acquire_pipeline_lock(
                    session3, "github_cron", stale_minutes=15, now=t0 + timedelta(minutes=20)
                )
        finally:
            session3.close()
    finally:
        session1.close()
        session2.close()

    with database.SessionLocal() as session:
        old = session.get(PipelineRun, run1_id)
        new = session.get(PipelineRun, run2_id)
        assert old is not None and old.status == "FAILED"
        assert old.finished_at_utc is not None
        assert "Stale RUNNING lock auto-released after 15 minutes" in (
            old.error_message or ""
        )
        assert new is not None and new.status == "RUNNING"

        summary = _finish_run(
            session,
            run2_id,
            status="SUCCESS",
            counts={
                "messages_fetched": 4,
                "messages_prefiltered": 3,
                "signals_extracted": 2,
                "signals_rejected": 1,
                "ipos_updated": 2,
            },
        )
        assert summary.run_id == run2_id
        assert summary.status == "SUCCESS"
        assert summary.trigger_source == "manual"
        assert summary.messages_fetched == 4
        assert summary.messages_prefiltered == 3
        assert summary.signals_extracted == 2
        assert summary.signals_rejected == 1
        assert summary.ipos_updated == 2
        assert summary.error_message is None
        assert summary.finished_at_utc is not None
        assert summary.duration_seconds is not None and summary.duration_seconds >= 0

        running = session.scalars(
            select(PipelineRun).where(PipelineRun.status == "RUNNING")
        ).all()
        assert running == []


# ---------------------------------------------------------------------------
# Orchestrator with stubbed LLM / Telegram
# ---------------------------------------------------------------------------


class PipelineFakeLLM:
    """Classifier + passive auditor fake for the daily pipeline test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        self.calls.append((system_prompt, user_prompt))
        if system_prompt == classifier_agent.CLASSIFIER_SYSTEM_PROMPT:
            messages = json.loads(user_prompt)["messages"]
            signals = []
            for item in messages:
                if "I am applying for ABC Technologies IPO" in item["text"]:
                    signals.append(
                        {
                            "telegram_message_id": item["telegram_message_id"],
                            "ipo_name_raw": "ABC Technologies IPO",
                            "segment": "MAINBOARD",
                            "decision": "APPLY",
                            "application_category": "Retail - 1 Lot",
                            "rationale_summary": "Author states they are applying for retail.",
                            "verbatim_evidence_quote": item["text"],
                            "confidence": 0.95,
                        }
                    )
                elif "GMP is 45" in item["text"]:
                    # Deliberate classifier error: passive GMP info labeled APPLY.
                    signals.append(
                        {
                            "telegram_message_id": item["telegram_message_id"],
                            "ipo_name_raw": "DEF IPO",
                            "segment": "UNKNOWN",
                            "decision": "APPLY",
                            "application_category": None,
                            "rationale_summary": "GMP looks strong.",
                            "verbatim_evidence_quote": item["text"],
                            "confidence": 0.7,
                        }
                    )
            return {"signals": signals}

        if system_prompt == auditor_agent.PASSIVE_AUDIT_SYSTEM_PROMPT:
            candidates = json.loads(user_prompt)["candidates"]
            verdicts = []
            for item in candidates:
                if "GMP is 45" in item["message_text"]:
                    verdicts.append(
                        {
                            "index": item["index"],
                            "verdict": "NOISE",
                            "is_personal_commitment": False,
                            "reason": "Passive GMP data only.",
                        }
                    )
                else:
                    verdicts.append(
                        {
                            "index": item["index"],
                            "verdict": "APPLY",
                            "is_personal_commitment": True,
                            "reason": "Direct personal application statement.",
                        }
                    )
            return {"verdicts": verdicts}
        raise AssertionError(f"Unexpected system prompt: {system_prompt[:60]!r}")


def test_run_daily_pipeline_end_to_end_with_stubs(
    db, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = datetime(2026, 12, 23, 8, 30, tzinfo=timezone.utc)
    records = [
        raw(1, "I am applying for ABC Technologies IPO retail 1 lot.", base),
        raw(2, "GMP is 45, looks strong.", base + timedelta(minutes=1)),
        raw(3, "Good morning team!", base + timedelta(minutes=2)),
    ]
    fetch_plan: list[list[RawTelegramMessage]] = [list(records), []]

    def fake_fetch(session: Any, *, lookback_hours: Any = None, settings: Any = None) -> IngestionResult:
        current = fetch_plan.pop(0) if fetch_plan else []
        persisted = ingestion_agent.persist_raw_messages(session, current)
        return IngestionResult(
            fetched_count=persisted.fetched_count,
            inserted_count=persisted.inserted_count,
            channel_name="Test IPO Channel",
            watermark_before=None,
            new_message_ids=persisted.new_message_ids,
        )

    fake_llm = PipelineFakeLLM()
    built: list[Any] = []

    def fake_build_client(settings: Settings) -> PipelineFakeLLM:
        built.append(settings)
        return fake_llm

    monkeypatch.setattr(ingestion_agent, "fetch_and_store_messages", fake_fetch)
    monkeypatch.setattr(orchestrator, "_build_llm_client", fake_build_client)
    monkeypatch.setattr(
        orchestrator,
        "get_settings",
        lambda: make_settings(llm_classifier_batch_size=10),
    )

    summary = run_daily_pipeline(trigger_source="github_cron")
    assert summary.status == "SUCCESS"
    assert summary.trigger_source == "github_cron"
    assert summary.messages_fetched == 3
    assert summary.messages_prefiltered == 2
    assert summary.signals_extracted == 2
    assert summary.signals_rejected == 1
    assert summary.ipos_updated == 1
    assert summary.error_message is None
    assert summary.duration_seconds is not None and summary.duration_seconds >= 0
    assert len(built) == 1
    assert len(fake_llm.calls) == 2  # one classifier batch + one passive audit call

    with database.SessionLocal() as session:
        decision = session.scalars(select(IPODecision)).one()
        assert decision.canonical_slug == "abc-technologies"
        assert decision.ipo_name == "ABC Technologies IPO"
        assert decision.current_status == "APPLY"
        assert decision.segment == "MAINBOARD"
        assert decision.latest_message_id == 1
        assert decision.latest_evidence_quote == (
            "I am applying for ABC Technologies IPO retail 1 lot."
        )
        history = _history_rows(session, decision.id)
        assert len(history) == 1
        assert history[0].telegram_message_id == 1
        assert history[0].decision == "APPLY"
        assert history[0].auditor_verdict.startswith("PASSIVE_AUDIT_CONFIRMED:")
        # The rejected DEF/GMP candidate never got an IPO row or history row.
        assert "DEF" not in " ".join(
            d.ipo_name for d in session.scalars(select(IPODecision)).all()
        )
        assert len(session.scalars(select(IPODecisionHistory)).all()) == 1
        processed = session.scalars(
            select(TelegramMessage.telegram_message_id).where(
                TelegramMessage.is_processed.is_(True)
            )
        ).all()
        assert sorted(processed) == [1, 2, 3]
        assert ingestion_agent.get_last_processed_watermark(session) == 3
        run = session.scalars(select(PipelineRun)).one()
        assert run.status == "SUCCESS"
        assert run.signals_rejected == 1
        dashboard = compute_dashboard_summary(
            session, now=base + timedelta(hours=2), settings=make_settings()
        )
        assert dashboard.active_apply_count == 1
        assert dashboard.hallucinations_blocked == 1
        assert dashboard.total_messages_scanned == 3

    # Second run: nothing new -> no LLM calls, no duplicate rows, watermark stays 3.
    second = run_daily_pipeline(trigger_source="github_cron")
    assert second.status == "SUCCESS"
    assert second.messages_fetched == 0
    assert second.messages_prefiltered == 0
    assert second.signals_extracted == 0
    assert second.signals_rejected == 0
    assert second.ipos_updated == 0
    assert len(built) == 1  # LLM client not even constructed for empty input
    assert len(fake_llm.calls) == 2
    with database.SessionLocal() as session:
        assert len(session.scalars(select(IPODecision)).all()) == 1
        assert len(session.scalars(select(IPODecisionHistory)).all()) == 1
        assert len(session.scalars(select(PipelineRun)).all()) == 2
        assert all(
            run.status == "SUCCESS" for run in session.scalars(select(PipelineRun)).all()
        )
        assert ingestion_agent.get_last_processed_watermark(session) == 3


class BackfillFakeLLM:
    """Fake classifier + auditor for resumable backfill tests."""

    NAME_BY_TOKEN = {
        "Alpha": "Alpha Industries IPO",
        "Beta": "Beta Motors IPO",
        "Gamma": "Gamma Pharma IPO",
        "Delta": "Delta Foods IPO",
    }

    def __init__(self, *, fail_from_call: int | None = None) -> None:
        self.calls = 0
        self.fail_from_call = fail_from_call

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        self.calls += 1
        if self.fail_from_call is not None and self.calls >= self.fail_from_call:
            raise LLMError("simulated LLM quota exhaustion")
        if system_prompt == classifier_agent.CLASSIFIER_SYSTEM_PROMPT:
            messages = json.loads(user_prompt)["messages"]
            signals = []
            for item in messages:
                text = item["text"]
                name = "Unknown IPO"
                for token, resolved in self.NAME_BY_TOKEN.items():
                    if token in text:
                        name = resolved
                        break
                signals.append(
                    {
                        "telegram_message_id": item["telegram_message_id"],
                        "ipo_name_raw": name,
                        "segment": "SME" if "SME" in text else "MAINBOARD",
                        "decision": "APPLY",
                        "application_category": "Retail",
                        "rationale_summary": "Author states a personal application.",
                        "verbatim_evidence_quote": text,
                        "confidence": 0.9,
                    }
                )
            return {"signals": signals}
        if system_prompt == auditor_agent.PASSIVE_AUDIT_SYSTEM_PROMPT:
            candidates = json.loads(user_prompt)["candidates"]
            return {
                "verdicts": [
                    {
                        "index": item["index"],
                        "verdict": "APPLY",
                        "is_personal_commitment": True,
                        "reason": "Direct personal application.",
                    }
                    for item in candidates
                ]
            }
        raise AssertionError("Unexpected system prompt in backfill fake")


def _backfill_records() -> list[RawTelegramMessage]:
    base = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
    return [
        raw(1, "Applying in Alpha Industries IPO retail 1 lot.", base),
        raw(2, "Good morning team, chai time and lunch soon.", base + timedelta(minutes=1)),
        raw(3, "Applying in Beta Motors IPO retail 1 lot.", base + timedelta(minutes=2)),
        raw(4, "Applying in Gamma Pharma IPO retail 1 lot.", base + timedelta(minutes=3)),
    ]


def _processed_ids() -> list[int]:
    with database.SessionLocal() as session:
        return sorted(
            session.scalars(
                select(TelegramMessage.telegram_message_id).where(
                    TelegramMessage.is_processed.is_(True)
                )
            ).all()
        )


def _decision_slugs() -> list[str]:
    with database.SessionLocal() as session:
        return sorted(
            session.scalars(select(IPODecision.canonical_slug)).all()
        )


def test_backfill_limit_creates_checkpoint_and_rerun_resumes(
    db, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "get_settings",
        lambda: make_settings(llm_classifier_batch_size=1),
    )
    records = _backfill_records()

    with monkeypatch.context() as patch:
        patch.setattr(
            orchestrator, "_build_llm_client", lambda _settings: BackfillFakeLLM()
        )
        first = run_backfill_pipeline(records, limit=1, delay_seconds=0.0)
    assert first.status == "SUCCESS"
    assert first.messages_fetched == 4
    assert first.messages_prefiltered == 1
    assert first.signals_extracted == 1
    assert first.ipos_updated == 1
    # Noise (id 2) is marked immediately; only the first kept message (id 1) ran.
    assert _processed_ids() == [1, 2]
    assert _decision_slugs() == ["alpha-industries"]

    with monkeypatch.context() as patch:
        patch.setattr(
            orchestrator, "_build_llm_client", lambda _settings: BackfillFakeLLM()
        )
        second = run_backfill_pipeline(records, limit=None, delay_seconds=0.0)
    assert second.status == "SUCCESS"
    assert second.messages_prefiltered == 2
    assert second.signals_extracted == 2
    assert second.ipos_updated == 2
    assert _processed_ids() == [1, 2, 3, 4]
    assert _decision_slugs() == ["alpha-industries", "beta-motors", "gamma-pharma"]


def test_backfill_marks_partial_after_failure_then_resumes_with_throttle(
    db, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "get_settings",
        lambda: make_settings(llm_classifier_batch_size=1),
    )
    records = _backfill_records()

    # Batch 1 (Alpha): classifier call 1 + auditor call 2 succeed and commit.
    # Batch 2 (Beta): classifier call 3 fails -> PARTIAL with the first chunk saved.
    failing_llm = BackfillFakeLLM(fail_from_call=3)
    with monkeypatch.context() as patch:
        patch.setattr(
            orchestrator, "_build_llm_client", lambda _settings: failing_llm
        )
        partial = run_backfill_pipeline(records, limit=None, delay_seconds=0.0)

    assert partial.status == "PARTIAL"
    assert partial.messages_prefiltered == 3
    assert partial.signals_extracted == 1
    assert partial.ipos_updated == 1
    assert "simulated LLM quota exhaustion" in (partial.error_message or "")
    assert failing_llm.calls == 3
    assert _processed_ids() == [1, 2]
    assert _decision_slugs() == ["alpha-industries"]

    # Resume: only Beta + Gamma remain unprocessed. With two chunks, the throttle
    # delay is slept exactly once between chunk 1 and chunk 2.
    sleeps: list[float] = []
    resume_llm = BackfillFakeLLM()
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "_build_llm_client", lambda _settings: resume_llm)
        patch.setattr(orchestrator.time, "sleep", sleeps.append)
        resumed = run_backfill_pipeline(records, limit=None, delay_seconds=0.25)

    assert resumed.status == "SUCCESS"
    assert resumed.messages_prefiltered == 2
    assert resumed.signals_extracted == 2
    assert resumed.signals_rejected == 0
    assert resumed.ipos_updated == 2
    assert resume_llm.calls == 4
    assert sleeps == [0.25]
    assert _processed_ids() == [1, 2, 3, 4]
    assert _decision_slugs() == ["alpha-industries", "beta-motors", "gamma-pharma"]

    with database.SessionLocal() as session:
        runs = session.scalars(
            select(PipelineRun).order_by(PipelineRun.id.asc())
        ).all()
        assert [run.status for run in runs] == ["PARTIAL", "SUCCESS"]
        assert [run.trigger_source for run in runs] == ["backfill", "backfill"]
        assert ingestion_agent.get_last_processed_watermark(session) == 4


def test_backfill_busy_lock_raises_pipeline_busy_error(
    db, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "get_settings",
        lambda: make_settings(llm_classifier_batch_size=1),
    )
    holder = database.SessionLocal()
    try:
        acquire_pipeline_lock(holder, "github_cron", stale_minutes=15)
        with pytest.raises(PipelineBusyError):
            run_backfill_pipeline(_backfill_records(), delay_seconds=0.0)
    finally:
        holder.close()


def test_import_export_script_defaults_and_arguments() -> None:
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "import_telegram_export.py"
    )
    spec = importlib.util.spec_from_file_location(
        "import_telegram_export_under_test", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parser = module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.export_path == "result.json"
    assert defaults.limit is None
    assert defaults.delay == 5.0

    custom = parser.parse_args(["exports/result.json", "--limit", "200", "--delay", "2.5"])
    assert custom.export_path == "exports/result.json"
    assert custom.limit == 200
    assert custom.delay == 2.5
