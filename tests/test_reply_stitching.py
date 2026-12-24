"""Tests for Agent 1: reply-chain stitching, export parsing, pre-filter, Telethon."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents import ingestion_agent
from app.agents.ingestion_agent import (
    TelegramConfigurationError,
    _fetch_messages_telethon,
    has_ipo_cue,
    parse_channel_ref,
    parse_export_payload,
    parse_telegram_export_file,
    prefilter_messages,
    should_prefilter_keep,
    stitch_export_messages,
)
from app.config import Settings
from app.schemas.pipeline import RawTelegramMessage

BASE = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def telegram_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "telegram_api_id": 123456,
        "telegram_api_hash": "hash-value",
        "telegram_string_session": "fake-session",
        "telegram_channel": "@testchan",
        "telegram_bootstrap_days": 7,
        "telegram_fetch_limit": 50,
        "telegram_reply_depth": 2,
    }
    values.update(overrides)
    return Settings(**values)


# ---------------------------------------------------------------------------
# Channel references
# ---------------------------------------------------------------------------


def test_parse_channel_ref_supports_usernames_links_and_numeric_ids() -> None:
    assert parse_channel_ref("@abc") == "@abc"
    assert parse_channel_ref("abc") == "@abc"
    assert parse_channel_ref("https://t.me/abc") == "@abc"
    assert parse_channel_ref("http://t.me/abc/") == "@abc"
    assert parse_channel_ref("https://t.me/abc/123") == "@abc"
    assert parse_channel_ref("t.me/abc") == "@abc"
    assert parse_channel_ref("-1001234567890") == -1001234567890
    assert parse_channel_ref("1234567890") == 1234567890


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "https://t.me/+invitehash",
        "https://t.me/joinchat/abc",
        "https://t.me/c/123456/789",
    ],
)
def test_parse_channel_ref_rejects_empty_and_invite_links(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_channel_ref(bad)


# ---------------------------------------------------------------------------
# Telegram Desktop export parsing + stitched reply chains
# ---------------------------------------------------------------------------


def _export_payload() -> dict[str, Any]:
    return {
        "name": "IPO Export Channel",
        "type": "public_channel",
        "messages": [
            {
                "id": 10,
                "type": "message",
                "date_unixtime": "1764579600",
                "text": "Root: ABC IPO opens today",
            },
            {
                "id": 11,
                "type": "message",
                "date": "2026-12-01T10:30:00",
                "reply_to_message_id": 10,
                "text": [
                    "Parent: SME issue ",
                    {"type": "bold", "text": "details"},
                    " here",
                ],
            },
            {
                "id": 12,
                "type": "service",
                "date_unixtime": "1764579600",
                "text": "Channel created",
                "action": "create_channel",
            },
            {
                "id": "not-a-number",
                "type": "message",
                "date_unixtime": "1764579600",
                "text": "Bad id skipped",
            },
            {
                "id": 13,
                "type": "message",
                "text": "Missing date skipped",
            },
            {
                "id": 14,
                "type": "message",
                "date_unixtime": "1764586800",
                "text": [{"type": "plain", "text": "Done "}, {"type": "link", "text": "t.me/x"}],
                "reply_to_message_id": "11",
            },
            "not-a-dict-row",
        ],
    }


def test_parse_export_payload_flattens_text_and_skips_bad_rows() -> None:
    records = parse_export_payload(_export_payload())
    assert [record.telegram_message_id for record in records] == [10, 11, 14]
    assert all(record.channel_name == "IPO Export Channel" for record in records)
    assert records[0].text == "Root: ABC IPO opens today"
    assert records[0].posted_at_utc == datetime.fromtimestamp(1764579600, tz=timezone.utc)
    assert records[0].reply_to_msg_id is None
    assert records[0].parent_context is None
    assert records[1].text == "Parent: SME issue details here"
    assert records[1].posted_at_utc == datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc)
    assert records[1].reply_to_msg_id == 10
    assert records[2].text == "Done t.me/x"
    assert records[2].reply_to_msg_id == 11

    overridden = parse_export_payload(_export_payload(), channel_name="Override")
    assert {record.channel_name for record in overridden} == {"Override"}

    with pytest.raises(ValueError):
        parse_export_payload({"messages": "not-a-list"})
    with pytest.raises(ValueError):
        parse_export_payload({"foo": []})


def test_stitch_export_messages_builds_ordered_ancestor_context() -> None:
    records = [
        RawTelegramMessage(
            telegram_message_id=1,
            channel_name="Export",
            posted_at_utc=BASE,
            text="Root: XYZ SME IPO opens today",
        ),
        RawTelegramMessage(
            telegram_message_id=2,
            channel_name="Export",
            posted_at_utc=BASE + timedelta(minutes=1),
            text="Applying 1 lot retail",
            reply_to_msg_id=1,
        ),
        RawTelegramMessage(
            telegram_message_id=3,
            channel_name="Export",
            posted_at_utc=BASE + timedelta(minutes=2),
            text="Done",
            reply_to_msg_id=2,
        ),
        RawTelegramMessage(
            telegram_message_id=4,
            channel_name="Export",
            posted_at_utc=BASE + timedelta(minutes=3),
            text="Standalone GMP update",
        ),
    ]

    stitched = {m.telegram_message_id: m for m in stitch_export_messages(records, max_chain_messages=3)}
    assert stitched[1].parent_context is None
    assert stitched[2].parent_context == "Root: XYZ SME IPO opens today"
    assert stitched[3].parent_context == "Root: XYZ SME IPO opens today\n\nApplying 1 lot retail"
    assert stitched[4].parent_context is None

    shallow = {m.telegram_message_id: m for m in stitch_export_messages(records, max_chain_messages=1)}
    assert shallow[2].parent_context == "Root: XYZ SME IPO opens today"
    # depth=1 only resolves the immediate parent's own text.
    assert shallow[3].parent_context == "Applying 1 lot retail"


def test_stitch_export_messages_survives_cycles_and_missing_parents() -> None:
    cyclic = [
        RawTelegramMessage(
            telegram_message_id=1,
            posted_at_utc=BASE,
            text="Node 1 asks about IPO",
            reply_to_msg_id=2,
        ),
        RawTelegramMessage(
            telegram_message_id=2,
            posted_at_utc=BASE + timedelta(minutes=1),
            text="Node 2 replies",
            reply_to_msg_id=1,
        ),
        RawTelegramMessage(
            telegram_message_id=3,
            posted_at_utc=BASE + timedelta(minutes=2),
            text="Orphan reply",
            reply_to_msg_id=999,
        ),
    ]
    stitched = {m.telegram_message_id: m for m in stitch_export_messages(cyclic, max_chain_messages=5)}
    assert len(stitched) == 3
    assert "Node 2 replies" in (stitched[1].parent_context or "")
    assert "Node 1 asks about IPO" in (stitched[2].parent_context or "")
    assert stitched[3].parent_context is None


def test_parse_telegram_export_file_reads_bom_json_and_stitches(tmp_path: Path) -> None:
    payload = {
        "name": "File Channel",
        "messages": [
            {"id": 1, "type": "message", "date_unixtime": "1764579600", "text": "XYZ SME IPO opens today"},
            {
                "id": 2,
                "type": "message",
                "date_unixtime": "1764579660",
                "reply_to_message_id": 1,
                "text": "Applying 1 lot retail",
            },
            {
                "id": 3,
                "type": "message",
                "date_unixtime": "1764579720",
                "reply_to_message_id": 2,
                "text": "Done",
            },
        ],
    }
    export_file = tmp_path / "result.json"
    export_file.write_text(json.dumps(payload), encoding="utf-8-sig")

    records = {m.telegram_message_id: m for m in parse_telegram_export_file(export_file, max_chain_messages=4)}
    assert records[1].parent_context is None
    assert records[2].parent_context == "XYZ SME IPO opens today"
    assert records[3].parent_context == "XYZ SME IPO opens today\n\nApplying 1 lot retail"

    with pytest.raises(FileNotFoundError):
        parse_telegram_export_file(tmp_path / "missing.json")

    not_an_export = tmp_path / "messages.html"
    not_an_export.write_text(json.dumps({"messages": []}), encoding="utf-8")
    parsed_empty = parse_telegram_export_file(not_an_export)
    assert parsed_empty == []
    not_json = tmp_path / "bad.json"
    not_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        parse_telegram_export_file(not_json)


# ---------------------------------------------------------------------------
# Deterministic pre-filter (English + Hinglish)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I am applying for the ABC IPO", True),
        ("Main XYZ IPO me apply kar raha hoon", True),
        ("Main apply kar raha hoon", True),
        ("Retail 1 lot", True),
        ("GMP 45, subscription 3x", True),
        ("SME issue opens today", True),
        ("Mainboard IPO", True),
        ("sHNI category", True),
        ("Nahi laga raha, skip", True),
        ("Main avoid kar raha hoon", True),
        ("Chhod raha hoon ye IPO", True),
        ("Bhar raha hoon 2 lots", True),
        ("PAN se apply kiya", True),
        ("Allotment update", True),
        ("QIB subscription data", True),
        ("My company is great", False),
        ("I have a plan for lunch", False),
        ("Lottery tickets", False),
        ("Good morning everyone!", False),
        ("Aaj lunch me biryani thi", False),
        ("", False),
    ],
)
def test_has_ipo_cue_english_and_hinglish(text: str, expected: bool) -> None:
    assert has_ipo_cue(text) is expected
    assert has_ipo_cue(None) is False


def test_prefilter_messages_splits_kept_and_skipped() -> None:
    messages = [
        RawTelegramMessage(
            telegram_message_id=1,
            posted_at_utc=BASE,
            text="Main XYZ IPO me apply kar raha hoon, retail 1 lot.",
        ),
        RawTelegramMessage(telegram_message_id=2, posted_at_utc=BASE, text="Aaj lunch me biryani thi"),
        RawTelegramMessage(telegram_message_id=3, posted_at_utc=BASE, text=""),
        RawTelegramMessage(
            telegram_message_id=4,
            posted_at_utc=BASE,
            text="",
            parent_context="ABC SME IPO",
        ),
        RawTelegramMessage(telegram_message_id=5, posted_at_utc=BASE, text="GMP 45, subscription 3x"),
        RawTelegramMessage(telegram_message_id=6, posted_at_utc=BASE, text="Skipping this, nahi laga raha"),
        RawTelegramMessage(telegram_message_id=7, posted_at_utc=BASE, text="Good morning everyone!"),
        RawTelegramMessage(
            telegram_message_id=8,
            posted_at_utc=BASE,
            text="Done",
            parent_context="I am applying in ABC IPO",
        ),
        RawTelegramMessage(telegram_message_id=9, posted_at_utc=BASE, text="Avoid this IPO"),
        RawTelegramMessage(telegram_message_id=10, posted_at_utc=BASE, text="This company is good"),
    ]
    result = prefilter_messages(messages)
    assert [m.telegram_message_id for m in result.kept] == [1, 5, 6, 8, 9]
    assert result.skipped_message_ids == [2, 3, 4, 7, 10]
    assert should_prefilter_keep(messages[3]) is False
    assert should_prefilter_keep(messages[7]) is True


# ---------------------------------------------------------------------------
# Telethon ingestion (headless) with a fake client
# ---------------------------------------------------------------------------


class FakeTelegramMessage:
    def __init__(
        self,
        message_id: int,
        *,
        minutes: int,
        text: str,
        reply_to_msg_id: int | None = None,
    ) -> None:
        self.id = message_id
        self.date = BASE + timedelta(minutes=minutes)
        self.message = text
        self.raw_text = text
        self.reply_to_msg_id = reply_to_msg_id


def _install_fake_telethon(
    monkeypatch: pytest.MonkeyPatch,
    *,
    messages: list[FakeTelegramMessage],
    api_parents: dict[int, FakeTelegramMessage | None] | None = None,
    fail_get_entity: bool = False,
    fail_parent_ids: set[int] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "instances": [],
        "api_calls": [],
        "iter_kwargs": [],
        "connected": False,
        "disconnected": False,
    }
    parents = api_parents or {}
    failing = fail_parent_ids or set()

    class FakeTelegramClient:
        def __init__(self, session: Any, api_id: int, api_hash: str, **kwargs: Any) -> None:
            self.session = session
            self.api_id = api_id
            self.api_hash = api_hash
            self.extra_kwargs = kwargs
            state["instances"].append(self)

        async def connect(self) -> None:
            state["connected"] = True

        async def is_user_authorized(self) -> bool:
            return True

        async def disconnect(self) -> None:
            state["disconnected"] = True

        async def get_entity(self, ref: Any) -> Any:
            if fail_get_entity:
                raise RuntimeError("entity resolution exploded")
            return SimpleNamespace(id=123, title="Test IPO Channel")

        async def iter_messages(self, entity: Any, **kwargs: Any):
            state["iter_kwargs"].append(kwargs)
            for message in messages:
                yield message

        async def get_messages(self, entity: Any, ids: Any = None) -> Any:
            state["api_calls"].append(ids)
            if ids in failing:
                raise RuntimeError(f"Telegram API failure for parent {ids}")
            return parents.get(ids)

    monkeypatch.setattr("telethon.TelegramClient", FakeTelegramClient)
    monkeypatch.setattr(
        "telethon.sessions.StringSession",
        lambda value: SimpleNamespace(value=value),
    )
    return state


def test_telethon_resolves_parent_from_db_before_api_and_always_disconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = [
        FakeTelegramMessage(101, minutes=0, text="Applying 1 lot", reply_to_msg_id=99),
        FakeTelegramMessage(102, minutes=5, text="Done", reply_to_msg_id=101),
    ]
    state = _install_fake_telethon(monkeypatch, messages=messages)
    db_rows = {99: ("DB parent about ABC IPO", "Grandparent IPO context")}
    lookups: list[int] = []

    def db_parent_lookup(message_id: int) -> tuple[str, str | None] | None:
        lookups.append(message_id)
        return db_rows.get(message_id)

    fetched = asyncio.run(
        _fetch_messages_telethon(
            settings=telegram_settings(),
            watermark=50,
            db_parent_lookup=db_parent_lookup,
        )
    )

    assert [m.telegram_message_id for m in fetched] == [101, 102]
    assert fetched[0].text == "Applying 1 lot"
    assert fetched[0].parent_context == "Grandparent IPO context\n\nDB parent about ABC IPO"
    # 102 replies to 101 in the same batch -> 101's DB-resolved chain + 101's text.
    assert fetched[1].parent_context == (
        "Grandparent IPO context\n\nDB parent about ABC IPO\n\nApplying 1 lot"
    )
    assert fetched[0].channel_name == "Test IPO Channel"
    assert fetched[0].posted_at_utc == BASE

    # DB hit means the Telegram API is never asked for parent 99 (or batch parent 101).
    assert 99 in lookups
    assert state["api_calls"] == []
    # Watermark fetch starts strictly above the watermark and goes oldest -> newest.
    assert len(state["iter_kwargs"]) == 1
    assert state["iter_kwargs"][0]["min_id"] == 50
    assert state["iter_kwargs"][0]["reverse"] is True
    assert state["iter_kwargs"][0]["limit"] == 50

    # Headless session lifecycle.
    assert len(state["instances"]) == 1
    assert state["instances"][0].api_id == 123456
    assert state["instances"][0].api_hash == "hash-value"
    assert state["instances"][0].session.value == "fake-session"
    assert state["connected"] is True
    assert state["disconnected"] is True


def test_telethon_falls_back_to_api_when_parent_not_in_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = [
        FakeTelegramMessage(201, minutes=0, text="Applying 2 lots", reply_to_msg_id=199),
        FakeTelegramMessage(202, minutes=2, text="Orphan reply", reply_to_msg_id=500),
    ]
    api_parents = {
        199: FakeTelegramMessage(199, minutes=-10, text="Parent from Telegram: QRS IPO"),
        500: None,
    }
    state = _install_fake_telethon(
        monkeypatch, messages=messages, api_parents=api_parents
    )

    fetched = asyncio.run(
        _fetch_messages_telethon(
            settings=telegram_settings(),
            db_parent_lookup=lambda _mid: None,
        )
    )
    assert fetched[0].parent_context == "Parent from Telegram: QRS IPO"
    assert fetched[1].parent_context is None
    assert state["api_calls"] == [199, 500]
    assert state["disconnected"] is True
    # Bootstrap (no watermark, no lookback) uses a lookback offset, oldest first.
    kwargs = state["iter_kwargs"][0]
    assert "offset_date" in kwargs
    assert "min_id" not in kwargs
    assert kwargs["reverse"] is True
    assert kwargs["offset_date"] < datetime.now(timezone.utc)


def test_telethon_disconnects_when_parent_api_fails_or_entity_resolution_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = [FakeTelegramMessage(301, minutes=0, text="Applying", reply_to_msg_id=300)]
    state = _install_fake_telethon(monkeypatch, messages=messages, fail_parent_ids={300})

    with pytest.raises(RuntimeError, match="Telegram API failure"):
        asyncio.run(
            _fetch_messages_telethon(
                settings=telegram_settings(), db_parent_lookup=lambda _mid: None
            )
        )
    assert state["disconnected"] is True

    state_fail = _install_fake_telethon(
        monkeypatch, messages=messages, fail_get_entity=True
    )
    with pytest.raises(RuntimeError, match="entity resolution exploded"):
        asyncio.run(
            _fetch_messages_telethon(
                settings=telegram_settings(), db_parent_lookup=lambda _mid: None
            )
        )
    assert state_fail["disconnected"] is True


def test_telethon_lookback_mode_and_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = [FakeTelegramMessage(401, minutes=0, text="Main apply kar raha hoon 1 lot")]
    state = _install_fake_telethon(monkeypatch, messages=messages)
    fetched = asyncio.run(
        _fetch_messages_telethon(
            settings=telegram_settings(),
            lookback_hours=36,
            db_parent_lookup=lambda _mid: None,
        )
    )
    assert [m.telegram_message_id for m in fetched] == [401]
    kwargs = state["iter_kwargs"][0]
    assert kwargs["reverse"] is True
    assert "min_id" not in kwargs
    assert "offset_date" in kwargs
    assert kwargs["offset_date"] <= datetime.now(timezone.utc) - timedelta(hours=35)
    assert state["disconnected"] is True

    with pytest.raises(TelegramConfigurationError):
        asyncio.run(
            _fetch_messages_telethon(settings=Settings(_env_file=None), watermark=1)
        )
    assert ingestion_agent.IPO_CUE_PATTERN.search("apply kar raha hoon") is not None
