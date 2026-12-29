"""Application configuration and IST/UTC time helpers.

Everything in the database is stored in UTC.  All user-facing timestamps are
converted to Asia/Kolkata (IST) at the presentation boundary.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

IST = ZoneInfo("Asia/Kolkata")
_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "IPO Signal Desk"

    # Storage.  When DATABASE_URL is unset the app falls back to local SQLite.
    database_url: str | None = None

    # Telegram (Telethon StringSession - never prompts for OTP in production).
    telegram_api_id: int | None = None
    telegram_api_hash: str = ""
    telegram_string_session: str = ""
    telegram_channel: str = ""
    telegram_bootstrap_days: int = Field(default=7, ge=1, le=30)
    telegram_fetch_limit: int = Field(default=1000, ge=1, le=10000)
    telegram_reply_depth: int = Field(default=3, ge=0, le=10)

    # OpenAI-compatible free-tier LLM endpoint.
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_request_delay_seconds: float = Field(default=4.0, ge=0.0, le=300.0)
    llm_max_retries: int = Field(default=5, ge=0, le=12)
    llm_base_backoff_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    llm_timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    llm_classifier_batch_size: int = Field(default=10, ge=1, le=25)
    llm_max_output_tokens: int = Field(default=4096, ge=256, le=32768)

    # Shared secret for POST /api/cron/daily-sync.
    cron_secret: str = ""

    # Pipeline reliability knobs.
    pipeline_lock_stale_minutes: int = Field(default=15, ge=1, le=1440)
    manual_sync_cooldown_seconds: int = Field(default=60, ge=0, le=3600)
    dashboard_active_apply_days: int = Field(default=14, ge=1, le=365)

    @field_validator("telegram_api_id", mode="before")
    @classmethod
    def _blank_api_id_is_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator(
        "database_url",
        "telegram_api_hash",
        "telegram_string_session",
        "telegram_channel",
        "llm_api_key",
        "cron_secret",
        mode="before",
    )
    @classmethod
    def _strip_strings(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def _normalize_base_url(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned and not cleaned.endswith("/"):
                cleaned += "/"
            return cleaned
        return value

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)

    @property
    def telegram_configured(self) -> bool:
        return bool(
            self.telegram_api_id
            and self.telegram_api_hash
            and self.telegram_string_session
            and self.telegram_channel
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object (cached)."""

    return Settings()


def utcnow() -> datetime:
    """Timezone-aware current UTC timestamp."""

    return datetime.now(timezone.utc)


def ensure_utc(value: datetime) -> datetime:
    """Attach UTC to naive values (SQLite) and convert aware values to UTC."""

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def to_ist(value: datetime | None) -> datetime | None:
    """Convert a DB/API timestamp to Asia/Kolkata."""

    if value is None:
        return None
    return ensure_utc(value).astimezone(IST)


def format_ist(
    value: datetime | None,
    *,
    include_year: bool = True,
    fallback: str = "—",
    with_zone: bool = True,
) -> str:
    """Format a timestamp in IST, e.g. ``23 Dec 2026, 2:54 PM IST``.

    A manual formatter is used instead of ``strftime('%-I')`` because the
    latter is not portable to Windows local development.
    """

    if value is None:
        return fallback
    dt = to_ist(value)
    assert dt is not None
    hour = dt.hour % 12 or 12
    suffix = "AM" if dt.hour < 12 else "PM"
    if include_year:
        date_part = f"{dt.day} {_MONTHS[dt.month - 1]} {dt.year}"
    else:
        date_part = f"{dt.day} {_MONTHS[dt.month - 1]}"
    zone = " IST" if with_zone else ""
    return f"{date_part}, {hour}:{dt.minute:02d} {suffix}{zone}"


def format_ist_time(value: datetime | None, *, fallback: str = "—") -> str:
    """Format just the IST clock time, e.g. ``2:54 PM IST``."""

    if value is None:
        return fallback
    dt = to_ist(value)
    assert dt is not None
    hour = dt.hour % 12 or 12
    suffix = "AM" if dt.hour < 12 else "PM"
    return f"{hour}:{dt.minute:02d} {suffix} IST"


def next_scheduled_run_ist(now: datetime | None = None) -> datetime:
    """Next daily 3:00 PM IST scheduled sync target (aware IST datetime)."""

    reference = to_ist(now or utcnow())
    assert reference is not None
    target = reference.replace(hour=15, minute=0, second=0, microsecond=0)
    if target <= reference:
        target += timedelta(days=1)
    return target


def ensure_utc_or_none(value: datetime | None) -> datetime | None:
    return ensure_utc(value) if value is not None else None
