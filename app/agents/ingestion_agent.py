"""Agent 1 - Telegram ingestion, reply-chain stitching, and token pre-filter.

Responsibilities
----------------
* Fetch messages above the processed ``telegram_message_id`` watermark from a
  public (@username) or private numeric Telegram channel via Telethon.
* Resolve reply parents from the current batch, Postgres, or Telegram itself so
  replies like "Applying 1 lot" inherit their IPO context.
* Persist raw messages idempotently.
* Drop empty/media-only messages and obvious non-IPO noise deterministically
  before any LLM tokens are spent.
* Parse Telegram Desktop JSON exports for resumable historical backfills.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import Settings, ensure_utc, get_settings, utcnow
from ..models import TelegramMessage
from ..schemas.pipeline import (
    IngestionResult,
    PersistResult,
    PrefilterResult,
    RawTelegramMessage,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Deterministic pre-filter
# ---------------------------------------------------------------------------

# Generous English + Hinglish IPO/application cue matcher.  It only needs to
# separate IPO-related conversation from memes/media/greetings; precision is
# Agent 2's job.  Word boundaries prevent "pan" matching "company" or "lot"
# matching "lottery".
IPO_CUE_PATTERN = re.compile(
    r"(?i)(?<![a-z0-9])(?:"
    r"ipos?|"
    r"appl(?:y|ying|ied|ies|ication|ications)|"
    r"lot(?:s)?|"
    r"retail(?:er|ers)?|"
    r"hni|shni|bhni|sme|mainboard|"
    r"gmp|"
    r"avoid(?:ing|ed)?|"
    r"skip(?:ping|ped|s)?|"
    r"pan(?:s)?|"
    r"allotment(?:s)?|"
    r"qib|"
    r"subscription(?:s)?|"
    r"kar\s+raha(?:\s+(?:hoon|hu|hun|hai|hain))?|"
    r"laga\s+raha(?:\s+(?:hoon|hu|hun|hai|hain))?|"
    r"bhar\s+raha(?:\s+(?:hoon|hu|hun|hai|hain))?|"
    r"apply\s+kar(?:unga|na|diya|raha|rahi|du)?|"
    r"lagana|lagunga|lagaunga|bharne|bharna|bharunga|"
    r"chhod\s+raha|chhod\s+diya|"
    r"ipo\s+me(?:n)?"
    r")(?![a-z0-9])"
)

# Telegram Desktop exports use numeric message IDs; keep chain context bounded
# so a long reply thread never explodes LLM prompts.
# (Chain depth is configured by TELEGRAM_REPLY_DEPTH / --max-chain.)


def has_ipo_cue(text: str | None) -> bool:
    """True when text contains any English/Hinglish IPO or application cue."""

    if not text:
        return False
    return IPO_CUE_PATTERN.search(text) is not None


def should_prefilter_keep(message: RawTelegramMessage) -> bool:
    """Keep a message if it has text AND any IPO cue in message/parent text."""

    text = (message.text or "").strip()
    if not text:
        # Empty message, sticker, photo without caption, poll, etc.
        return False
    return has_ipo_cue(text) or has_ipo_cue(message.parent_context)


def prefilter_messages(messages: Sequence[RawTelegramMessage]) -> PrefilterResult:
    """Split messages into LLM-bound ``kept`` and deterministic ``skipped``."""

    kept: list[RawTelegramMessage] = []
    skipped_ids: list[int] = []
    for message in messages:
        if should_prefilter_keep(message):
            kept.append(message)
        else:
            skipped_ids.append(message.telegram_message_id)
    return PrefilterResult(kept=kept, skipped_message_ids=skipped_ids)


# ---------------------------------------------------------------------------
# Telegram channel reference + export parsing / reply stitching
# ---------------------------------------------------------------------------


def parse_channel_ref(channel: str) -> str | int:
    """Convert channel config into a Telethon username or numeric peer ID."""

    cleaned = (channel or "").strip()
    if not cleaned:
        raise ValueError("TELEGRAM_CHANNEL is empty")
    if re.fullmatch(r"-?\d+", cleaned):
        return int(cleaned)
    if cleaned.startswith(("https://t.me/", "http://t.me/", "t.me/")):
        path = cleaned.split("t.me/", 1)[1].strip("/")
        cleaned = path.split("/", 1)[0]
        if not cleaned or cleaned in {"c", "joinchat"} or cleaned.startswith("+"):
            raise ValueError(
                "Private invite links are not supported. Use @username or the "
                "numeric channel ID (e.g. -1001234567890)."
            )
    if not cleaned.startswith("@"):
        cleaned = f"@{cleaned}"
    return cleaned


def _telegram_export_text(value: Any) -> str:
    """Flatten Telegram Desktop's string-or-rich-text-list message format."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(text, list):
                    parts.append(_telegram_export_text(text))
        return "".join(parts)
    return str(value)


def _parse_export_timestamp(item: dict[str, Any]) -> datetime:
    unix_value = item.get("date_unixtime")
    if unix_value not in (None, ""):
        return datetime.fromtimestamp(float(unix_value), tz=timezone.utc)
    date_value = item.get("date")
    if not date_value:
        raise ValueError("Telegram export message has neither date_unixtime nor date")
    raw = str(date_value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        # Telegram Desktop's human-readable date has no offset; treat as UTC.
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def stitch_export_messages(
    records: Sequence[RawTelegramMessage], *, max_chain_messages: int = 4
) -> list[RawTelegramMessage]:
    """Attach resolved reply-chain context to exported messages.

    The context is ordered oldest-ancestor first and immediate parent last.
    For a direct reply this is exactly the parent's text.
    """

    by_id = {record.telegram_message_id: record for record in records}
    max_depth = max(1, int(max_chain_messages))
    stitched: list[RawTelegramMessage] = []

    def chain_text(node_id: int, depth: int, visiting: set[int]) -> str:
        if depth > max_depth or node_id in visiting:
            return ""
        node = by_id.get(node_id)
        if node is None:
            return ""
        visiting.add(node_id)
        parts: list[str] = []
        if node.reply_to_msg_id is not None and depth < max_depth:
            ancestor = chain_text(node.reply_to_msg_id, depth + 1, visiting)
            if ancestor:
                parts.append(ancestor)
        visiting.discard(node_id)
        own = (node.text or "").strip()
        if own:
            parts.append(own)
        return "\n\n".join(parts)

    for record in records:
        parent_context: str | None = None
        if record.reply_to_msg_id is not None and record.reply_to_msg_id in by_id:
            parent_context = (
                chain_text(record.reply_to_msg_id, 1, {record.telegram_message_id})
                or None
            )
        stitched.append(record.model_copy(update={"parent_context": parent_context}))
    return stitched


def parse_export_payload(
    payload: dict[str, Any], *, channel_name: str | None = None
) -> list[RawTelegramMessage]:
    """Parse a Telegram Desktop ``result.json`` payload into raw messages."""

    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise ValueError("Not a Telegram Desktop JSON export (missing 'messages' list)")

    resolved_channel = str(channel_name or payload.get("name") or "telegram-export")
    records: list[RawTelegramMessage] = []

    for item in payload["messages"]:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message":
            # Skip service events (joins, pins, title changes, etc.).
            continue
        message_id = _parse_optional_int(item.get("id"))
        if message_id is None or message_id <= 0:
            continue
        try:
            posted_at = _parse_export_timestamp(item)
        except (ValueError, TypeError, OverflowError) as exc:
            logger.warning("Skipping export message %s with bad date: %s", message_id, exc)
            continue
        text = _telegram_export_text(item.get("text"))
        records.append(
            RawTelegramMessage(
                telegram_message_id=message_id,
                channel_name=resolved_channel,
                posted_at_utc=posted_at,
                text=text,
                reply_to_msg_id=_parse_optional_int(item.get("reply_to_message_id")),
                parent_context=None,
            )
        )

    records.sort(key=lambda record: record.telegram_message_id)
    return records


def parse_telegram_export_file(
    path: str | Path, *, max_chain_messages: int = 4
) -> list[RawTelegramMessage]:
    """Read a Telegram Desktop JSON export and reconstruct reply chains."""

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Telegram export not found: {file_path}")
    with file_path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    raw_records = parse_export_payload(payload)
    return stitch_export_messages(raw_records, max_chain_messages=max_chain_messages)


# ---------------------------------------------------------------------------
# Persistence helpers (Agent 1 writes raw messages only)
# ---------------------------------------------------------------------------


def _chunks(values: Sequence[Any], size: int = 400) -> Iterable[Sequence[Any]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def row_to_raw_message(row: TelegramMessage) -> RawTelegramMessage:
    return RawTelegramMessage(
        telegram_message_id=int(row.telegram_message_id),
        channel_name=row.channel_name or "",
        posted_at_utc=ensure_utc(row.posted_at_utc),
        text=row.text or "",
        reply_to_msg_id=row.reply_to_msg_id,
        parent_context=row.parent_text,
    )


def get_last_processed_watermark(session: Session) -> int | None:
    """Highest processed Telegram message ID, or ``None`` on first bootstrap."""

    value = session.scalar(
        select(func.max(TelegramMessage.telegram_message_id)).where(
            TelegramMessage.is_processed.is_(True)
        )
    )
    return int(value) if value is not None else None


def load_unprocessed_messages(session: Session) -> list[RawTelegramMessage]:
    """All unprocessed raw messages in chronological order."""

    rows = session.scalars(
        select(TelegramMessage)
        .where(TelegramMessage.is_processed.is_(False))
        .order_by(
            TelegramMessage.posted_at_utc.asc(),
            TelegramMessage.telegram_message_id.asc(),
            TelegramMessage.id.asc(),
        )
    ).all()
    return [row_to_raw_message(row) for row in rows]


def persist_raw_messages(
    session: Session, records: Sequence[RawTelegramMessage]
) -> PersistResult:
    """Idempotently insert/update raw Telegram messages and commit."""

    unique: dict[int, RawTelegramMessage] = {}
    for record in records:
        unique[int(record.telegram_message_id)] = record
    if not unique:
        return PersistResult(fetched_count=0, inserted_count=0, updated_count=0)

    ids = list(unique.keys())
    existing_by_id: dict[int, TelegramMessage] = {}
    for chunk in _chunks(ids):
        rows = session.scalars(
            select(TelegramMessage).where(TelegramMessage.telegram_message_id.in_(chunk))
        ).all()
        for row in rows:
            existing_by_id[int(row.telegram_message_id)] = row

    inserted = 0
    updated = 0
    new_ids: list[int] = []
    try:
        for message_id in sorted(ids):
            record = unique[message_id]
            existing = existing_by_id.get(message_id)
            if existing is None:
                parent_context = (
                    record.parent_context.strip()
                    if record.parent_context and record.parent_context.strip()
                    else None
                )
                session.add(
                    TelegramMessage(
                        telegram_message_id=message_id,
                        channel_name=record.channel_name or "",
                        posted_at_utc=ensure_utc(record.posted_at_utc),
                        text=record.text or "",
                        reply_to_msg_id=record.reply_to_msg_id,
                        parent_text=parent_context,
                        is_processed=False,
                    )
                )
                inserted += 1
                new_ids.append(message_id)
            else:
                changed = False
                incoming_context = (
                    record.parent_context.strip() if record.parent_context else None
                )
                if incoming_context and not (existing.parent_text or "").strip():
                    existing.parent_text = incoming_context
                    changed = True
                if record.reply_to_msg_id and existing.reply_to_msg_id is None:
                    existing.reply_to_msg_id = record.reply_to_msg_id
                    changed = True
                if (record.text or "").strip() and not (existing.text or "").strip():
                    existing.text = record.text
                    changed = True
                if (record.channel_name or "").strip() and not existing.channel_name:
                    existing.channel_name = record.channel_name
                    changed = True
                if changed:
                    updated += 1
        session.commit()
    except Exception:
        session.rollback()
        raise

    return PersistResult(
        fetched_count=len(ids),
        inserted_count=inserted,
        updated_count=updated,
        new_message_ids=sorted(new_ids),
    )


# ---------------------------------------------------------------------------
# Telethon headless ingestion
# ---------------------------------------------------------------------------


class TelegramConfigurationError(ValueError):
    """Missing/invalid Telegram environment configuration."""


class TelegramAuthenticationError(RuntimeError):
    """StringSession expired or not authorized."""


class TelegramChannelResolutionError(RuntimeError):
    """The configured channel could not be resolved for this account."""


@dataclass
class _TelegramNode:
    text: str
    reply_to: int | None


def _message_text(obj: Any) -> str:
    text = getattr(obj, "message", None)
    if isinstance(text, str) and text.strip():
        return text
    raw_text = getattr(obj, "raw_text", None)
    if isinstance(raw_text, str):
        return raw_text
    return text if isinstance(text, str) else ""


def _reply_to_id(obj: Any) -> int | None:
    reply_to_msg_id = getattr(obj, "reply_to_msg_id", None)
    if isinstance(reply_to_msg_id, int):
        return reply_to_msg_id
    reply_to = getattr(obj, "reply_to", None)
    nested = getattr(reply_to, "reply_to_msg_id", None)
    if isinstance(nested, int):
        return nested
    return None


async def _resolve_telegram_entity(client: Any, ref: str | int, utils: Any) -> Any:
    """Resolve @username or a numeric private channel ID.

    Numeric IDs need an access hash in Telethon's entity cache.  A fresh
    StringSession on Render has no cache, so on first failure we scan dialogs
    once (which populates the cache) and return the matching entity directly.
    """

    if isinstance(ref, int):
        try:
            return await client.get_entity(ref)
        except (ValueError, TypeError):
            pass
        async for dialog in client.iter_dialogs():
            entity = getattr(dialog, "entity", None)
            if entity is None:
                continue
            candidate_ids: set[int] = set()
            raw_entity_id = getattr(entity, "id", None)
            if isinstance(raw_entity_id, int):
                candidate_ids.add(raw_entity_id)
            try:
                candidate_ids.add(int(utils.get_peer_id(entity)))
            except Exception:
                pass
            if ref in candidate_ids or abs(ref) == abs(raw_entity_id or 0):
                return entity
        raise TelegramChannelResolutionError(
            f"Could not resolve numeric channel {ref}. Make sure the Telegram "
            "account in TELEGRAM_STRING_SESSION has joined that channel and the "
            "ID includes the -100 prefix for supergroups/channels."
        )

    try:
        return await client.get_entity(ref)
    except (ValueError, TypeError) as exc:
        raise TelegramChannelResolutionError(
            f"Could not resolve Telegram channel {ref!r}: {exc}"
        ) from exc


async def _fetch_messages_telethon(
    *,
    settings: Settings,
    watermark: int | None = None,
    lookback_hours: int | None = None,
    db_parent_lookup: Callable[[int], tuple[str, str | None] | None] | None = None,
) -> list[RawTelegramMessage]:
    """Async Telethon fetch with DB/batch/API parent-chain resolution."""

    from telethon import TelegramClient, utils
    from telethon.sessions import StringSession

    if not settings.telegram_configured:
        raise TelegramConfigurationError(
            "Telegram is not configured. Set TELEGRAM_API_ID, TELEGRAM_API_HASH, "
            "TELEGRAM_STRING_SESSION, and TELEGRAM_CHANNEL."
        )

    channel_ref = parse_channel_ref(settings.telegram_channel)
    client: Any | None = None
    try:
        client = TelegramClient(
            StringSession(settings.telegram_string_session),
            int(settings.telegram_api_id or 0),
            settings.telegram_api_hash,
            connection_retries=3,
            retry_delay=2,
            timeout=30,
        )
        await client.connect()
        if not await client.is_user_authorized():
            raise TelegramAuthenticationError(
                "TELEGRAM_STRING_SESSION is not authorized. Generate a fresh "
                "session locally with scripts/generate_session.py and update Render."
            )

        entity = await _resolve_telegram_entity(client, channel_ref, utils)
        channel_name = str(
            getattr(entity, "title", None) or settings.telegram_channel or "telegram"
        )

        # All three modes use reverse=True (oldest -> newest):
        #  * reverse=True flips offset_date to "messages AFTER this date"
        #  * with min_id it starts exclusively just above the watermark
        #  * limiting from the oldest unprocessed message guarantees no gaps
        fetched_objects: list[Any] = []
        if lookback_hours is not None:
            offset_date = utcnow() - timedelta(hours=int(lookback_hours))
            async for item in client.iter_messages(
                entity,
                limit=settings.telegram_fetch_limit,
                offset_date=offset_date,
                reverse=True,
            ):
                fetched_objects.append(item)
        elif watermark is not None:
            async for item in client.iter_messages(
                entity,
                limit=settings.telegram_fetch_limit,
                min_id=int(watermark),
                reverse=True,
            ):
                fetched_objects.append(item)
        else:
            offset_date = utcnow() - timedelta(days=settings.telegram_bootstrap_days)
            async for item in client.iter_messages(
                entity,
                limit=settings.telegram_fetch_limit,
                offset_date=offset_date,
                reverse=True,
            ):
                fetched_objects.append(item)

        # De-duplicate by Telegram message ID and sort chronologically.
        raw_by_id: dict[int, Any] = {}
        for item in fetched_objects:
            item_id = _parse_optional_int(getattr(item, "id", None))
            if item_id is not None and item_id > 0:
                raw_by_id[item_id] = item

        batch_nodes: dict[int, _TelegramNode] = {
            message_id: _TelegramNode(
                text=_message_text(obj), reply_to=_reply_to_id(obj)
            )
            for message_id, obj in raw_by_id.items()
        }
        api_nodes: dict[int, _TelegramNode | None] = {}
        db_context_cache: dict[int, str] = {}

        async def fetch_api_node(node_id: int) -> _TelegramNode | None:
            if node_id in api_nodes:
                return api_nodes[node_id]
            try:
                fetched = await client.get_messages(entity, ids=node_id)
            except Exception as exc:  # network/API error -> abort, do not silently lose context
                raise RuntimeError(
                    f"Failed to fetch parent Telegram message {node_id}: {exc}"
                ) from exc
            if isinstance(fetched, (list, tuple)):
                fetched = fetched[0] if fetched else None
            if fetched is None:
                api_nodes[node_id] = None
                return None
            node = _TelegramNode(text=_message_text(fetched), reply_to=_reply_to_id(fetched))
            api_nodes[node_id] = node
            return node

        async def node_context(node_id: int, depth: int, visiting: set[int]) -> str:
            """Combined oldest-ancestor -> node text for node_id and ancestors.

            Resolution order matches the spec: current batch -> Postgres ->
            Telegram API.  Database parents never cost an API round-trip.
            """

            if depth > max(1, settings.telegram_reply_depth) or node_id in visiting:
                return ""
            if node_id in db_context_cache:
                return db_context_cache[node_id]

            node = batch_nodes.get(node_id)
            if node is None:
                # Check Postgres BEFORE asking Telegram for older parents.
                db_row = db_parent_lookup(node_id) if db_parent_lookup else None
                if db_row is not None:
                    db_text, db_parent_text = db_row
                    pieces = [
                        piece.strip()
                        for piece in (db_parent_text or "", db_text or "")
                        if piece and piece.strip()
                    ]
                    if pieces:
                        combined = "\n\n".join(pieces)
                        db_context_cache[node_id] = combined
                        return combined
                node = await fetch_api_node(node_id)
            if node is None:
                return ""

            visiting.add(node_id)
            parts: list[str] = []
            if node.reply_to is not None and depth < max(1, settings.telegram_reply_depth):
                ancestor = await node_context(node.reply_to, depth + 1, visiting)
                if ancestor:
                    parts.append(ancestor)
            visiting.discard(node_id)
            own = (node.text or "").strip()
            if own:
                parts.append(own)
            return "\n\n".join(parts)

        raw_messages: list[RawTelegramMessage] = []
        for message_id in sorted(raw_by_id.keys()):
            obj = raw_by_id[message_id]
            reply_to = _reply_to_id(obj)
            parent_context: str | None = None
            if reply_to is not None:
                parent_context = (
                    await node_context(reply_to, 1, {message_id}) or None
                )
            raw_messages.append(
                RawTelegramMessage(
                    telegram_message_id=message_id,
                    channel_name=channel_name,
                    posted_at_utc=ensure_utc(obj.date),
                    text=_message_text(obj),
                    reply_to_msg_id=reply_to,
                    parent_context=parent_context,
                )
            )
        return raw_messages
    finally:
        if client is not None:
            try:
                await client.disconnect()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning("Telethon disconnect failed: %s", exc)


def fetch_messages_from_telegram(
    *,
    settings: Settings | None = None,
    watermark: int | None = None,
    lookback_hours: int | None = None,
    db_parent_lookup: Callable[[int], tuple[str, str | None] | None] | None = None,
) -> list[RawTelegramMessage]:
    """Synchronous entry point used by the orchestrator/scripts."""

    cfg = settings or get_settings()
    return asyncio.run(
        _fetch_messages_telethon(
            settings=cfg,
            watermark=watermark,
            lookback_hours=lookback_hours,
            db_parent_lookup=db_parent_lookup,
        )
    )


def fetch_and_store_messages(
    session: Session,
    *,
    lookback_hours: int | None = None,
    settings: Settings | None = None,
) -> IngestionResult:
    """Fetch new messages from Telegram, stitch parents, and persist them."""

    cfg = settings or get_settings()
    watermark = get_last_processed_watermark(session)
    session.rollback()  # release any read transaction before network I/O

    def db_parent_lookup(message_id: int) -> tuple[str, str | None] | None:
        row = session.scalar(
            select(TelegramMessage).where(
                TelegramMessage.telegram_message_id == int(message_id)
            )
        )
        if row is None:
            return None
        return (row.text or "", row.parent_text)

    records = fetch_messages_from_telegram(
        settings=cfg,
        watermark=watermark,
        lookback_hours=lookback_hours,
        db_parent_lookup=db_parent_lookup,
    )
    # Close any implicit read transaction opened by parent lookups before write.
    session.rollback()
    persisted = persist_raw_messages(session, records)
    return IngestionResult(
        fetched_count=persisted.fetched_count,
        inserted_count=persisted.inserted_count,
        channel_name=records[0].channel_name if records else cfg.telegram_channel,
        watermark_before=watermark,
        new_message_ids=persisted.new_message_ids,
    )
