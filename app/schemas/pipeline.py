"""Pydantic v2 contracts for all multi-agent handoffs.

Every agent boundary in the pipeline exchanges these models, never loose
dictionaries, so malformed LLM or agent output is rejected at the edge.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import ensure_utc

Segment = Literal["MAINBOARD", "SME", "UNKNOWN"]
ActionDecision = Literal["APPLY", "AVOID", "WATCH"]
SignalDecision = Literal["APPLY", "AVOID", "WATCH", "NOISE"]
RunStatus = Literal["RUNNING", "SUCCESS", "PARTIAL", "FAILED"]


class RawTelegramMessage(BaseModel):
    """A Telegram message plus its resolved parent context (if it is a reply)."""

    model_config = ConfigDict(extra="forbid")

    telegram_message_id: int = Field(gt=0)
    channel_name: str = ""
    posted_at_utc: datetime
    text: str = ""
    reply_to_msg_id: int | None = None
    parent_context: str | None = None

    @field_validator("posted_at_utc")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("channel_name", mode="before")
    @classmethod
    def _channel_default(cls, value: object) -> object:
        return "" if value is None else value


class PersistResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fetched_count: int = 0
    inserted_count: int = 0
    updated_count: int = 0
    new_message_ids: list[int] = Field(default_factory=list)


class IngestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fetched_count: int = 0
    inserted_count: int = 0
    channel_name: str = ""
    watermark_before: int | None = None
    new_message_ids: list[int] = Field(default_factory=list)


class PrefilterResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kept: list[RawTelegramMessage] = Field(default_factory=list)
    skipped_message_ids: list[int] = Field(default_factory=list)


class ExtractedSignal(BaseModel):
    """One IPO stance extracted by Agent 2 (or downgraded by Agent 3)."""

    model_config = ConfigDict(extra="forbid")

    telegram_message_id: int = Field(gt=0)
    ipo_name_raw: str = Field(min_length=1, max_length=255)
    segment: Segment
    decision: SignalDecision
    application_category: str | None = Field(default=None, max_length=128)
    rationale_summary: str = Field(min_length=1, max_length=600)
    verbatim_evidence_quote: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("segment", mode="before")
    @classmethod
    def _segment_upper(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().upper()
            return {"MAIN BOARD": "MAINBOARD", "MAIN-BOARD": "MAINBOARD"}.get(
                cleaned, cleaned
            )
        return value

    @field_validator("decision", mode="before")
    @classmethod
    def _decision_upper(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("ipo_name_raw", "rationale_summary", "verbatim_evidence_quote")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("application_category", mode="before")
    @classmethod
    def _clean_category(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = " ".join(value.strip().split())
            if not cleaned or cleaned.lower() in {
                "null",
                "none",
                "n/a",
                "na",
                "not mentioned",
                "unspecified",
            }:
                return None
            return cleaned
        return value


class RejectedSignal(BaseModel):
    """A signal discarded by Agent 3 with a machine-readable reason."""

    model_config = ConfigDict(extra="forbid")

    signal: ExtractedSignal
    reason: str
    auditor_verdict: str
    hallucination: bool = False


class AuditedSignal(BaseModel):
    """A verified, actionable signal that survived Agent 3's audits."""

    model_config = ConfigDict(extra="forbid")

    signal: ExtractedSignal
    evidence_source: Literal["message", "parent_context"]
    auditor_verdict: str


class AuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: list[AuditedSignal] = Field(default_factory=list)
    rejected: list[RejectedSignal] = Field(default_factory=list)
    signals_rejected: int = 0
    hallucinations_blocked: int = 0


class ReconciledSignal(BaseModel):
    """An accepted signal mapped to a canonical IPO entity."""

    model_config = ConfigDict(extra="forbid")

    audited_signal: AuditedSignal
    canonical_slug: str
    ipo_name: str
    is_new_ipo: bool
    update_current: bool
    resulting_status: ActionDecision
    posted_at_utc: datetime

    @field_validator("posted_at_utc")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @property
    def signal(self) -> ExtractedSignal:
        return self.audited_signal.signal


class PublishResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ipos_updated: int = 0
    ipos_created: int = 0
    ipos_state_updated: int = 0
    history_rows_added: int = 0
    history_rows_skipped: int = 0
    messages_marked_processed: int = 0


class PipelineRunSummary(BaseModel):
    """JSON-safe summary returned by the orchestrator and cron endpoint."""

    model_config = ConfigDict(extra="forbid")

    run_id: int
    trigger_source: str
    status: RunStatus
    started_at_utc: datetime
    finished_at_utc: datetime | None = None
    duration_seconds: float | None = None
    messages_fetched: int = 0
    messages_prefiltered: int = 0
    signals_extracted: int = 0
    signals_rejected: int = 0
    ipos_updated: int = 0
    error_message: str | None = None


class DashboardSummary(BaseModel):
    """Metrics powering the dashboard KPI cards and status banner."""

    model_config = ConfigDict(extra="forbid")

    active_apply_count: int = 0
    apply_total_count: int = 0
    watch_count: int = 0
    avoid_count: int = 0
    total_messages_scanned: int = 0
    hallucinations_blocked: int = 0
    total_pipeline_runs: int = 0
    last_successful_sync_utc: datetime | None = None
    last_successful_sync_ist: str = "Never"
    next_scheduled_run_utc: datetime
    next_scheduled_run_ist: str
    generated_at_utc: datetime
