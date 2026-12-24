"""SQLAlchemy 2.0 ORM models for the IPO dashboard."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .config import utcnow
from .database import Base


class TelegramMessage(Base):
    """Raw Telegram message persisted before the deterministic pre-filter."""

    __tablename__ = "telegram_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    telegram_message_id: Mapped[int] = mapped_column(
        BigInteger, unique=True, index=True, nullable=False
    )
    channel_name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    posted_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reply_to_msg_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    parent_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_processed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class IPODecision(Base):
    """Canonical IPO entity with its latest reconciled decision."""

    __tablename__ = "ipo_decisions"
    __table_args__ = (
        Index("ix_ipo_decisions_status_updated", "current_status", "last_updated_at_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    canonical_slug: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    ipo_name: Mapped[str] = mapped_column(String(255), nullable=False)
    segment: Mapped[str] = mapped_column(String(32), nullable=False, default="UNKNOWN")
    current_status: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True
    )
    application_category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latest_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    latest_evidence_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    latest_message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    first_seen_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_updated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    history: Mapped[list["IPODecisionHistory"]] = relationship(
        back_populates="ipo_decision",
        cascade="all, delete-orphan",
        order_by=lambda: (
            IPODecisionHistory.posted_at_utc,
            IPODecisionHistory.telegram_message_id,
            IPODecisionHistory.id,
        ),
    )


class IPODecisionHistory(Base):
    """Append-only chronological trail of verified decisions for an IPO."""

    __tablename__ = "ipo_decision_history"
    __table_args__ = (
        UniqueConstraint(
            "ipo_decision_id",
            "telegram_message_id",
            name="uq_ipo_history_decision_message",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ipo_decision_id: Mapped[int] = mapped_column(
        ForeignKey("ipo_decisions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    telegram_message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    posted_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    auditor_verdict: Mapped[str | None] = mapped_column(Text, nullable=True)

    ipo_decision: Mapped[IPODecision] = relationship(back_populates="history")


class PipelineRun(Base):
    """Audit row for one daily sync or historical backfill invocation.

    A partial unique index on ``status`` (WHERE status = 'RUNNING') gives us a
    database-backed singleton lock.  A RUNNING row older than the stale timeout
    (15 minutes by default) is marked FAILED and released automatically, so a
    Render restart can never leave the pipeline permanently locked.
    """

    __tablename__ = "pipeline_runs"
    __table_args__ = (
        Index(
            "uq_pipeline_runs_single_running",
            "status",
            unique=True,
            postgresql_where=text("status = 'RUNNING'"),
            sqlite_where=text("status = 'RUNNING'"),
        ),
        Index("ix_pipeline_runs_started", "started_at_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    finished_at_utc: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    trigger_source: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="RUNNING")
    messages_fetched: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    messages_prefiltered: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    signals_extracted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    signals_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ipos_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
