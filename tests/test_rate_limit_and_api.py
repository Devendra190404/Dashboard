"""LLM rate-limit/retry behavior and FastAPI endpoint tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import database
from app import main as main_module
from app.config import (
    Settings,
    format_ist,
    next_scheduled_run_ist,
    utcnow,
)
from app.llm_client import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMResponseFormatError,
)
from app.models import IPODecision, IPODecisionHistory, PipelineRun, TelegramMessage
from app.orchestrator import PipelineBusyError
from app.schemas.pipeline import PipelineRunSummary


# ---------------------------------------------------------------------------
# LLM client retries / throttle / JSON recovery
# ---------------------------------------------------------------------------


class FakeStatusError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
        self.response = SimpleNamespace(headers=headers, status_code=status_code)


class FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=outcome))
            ]
        )


class FakeOpenAI:
    def __init__(self, outcomes: list[Any]) -> None:
        self.completions = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def make_llm_client(
    outcomes: list[Any],
    *,
    request_delay: float = 0.0,
    max_retries: int = 3,
    base_backoff: float = 2.0,
    clock: Any | None = None,
) -> tuple[LLMClient, FakeOpenAI, list[float]]:
    fake = FakeOpenAI(outcomes)
    sleeps: list[float] = []
    cfg = Settings(
        _env_file=None,
        llm_request_delay_seconds=request_delay,
        llm_max_retries=max_retries,
        llm_base_backoff_seconds=base_backoff,
        llm_max_output_tokens=1024,
    )
    client = LLMClient(
        cfg,
        client=fake,
        sleeper=sleeps.append,
        monotonic=clock if clock is not None else (lambda: 0.0),
        max_output_tokens=1024,
    )
    return client, fake, sleeps


def test_llm_retries_429_honoring_retry_after_header() -> None:
    llm, fake, sleeps = make_llm_client(
        [FakeStatusError(429, retry_after="3"), '{"ok": true}']
    )
    assert llm.generate_json("system", "user") == {"ok": True}
    assert len(fake.completions.calls) == 2
    # max(exponential 2.0, Retry-After 3.0) == 3.0
    assert sleeps == [3.0]


def test_llm_retries_503_with_exponential_backoff() -> None:
    llm, fake, sleeps = make_llm_client(
        [FakeStatusError(503), FakeStatusError(503), '{"ok": 1}']
    )
    assert llm.generate_json("system", "user") == {"ok": 1}
    assert len(fake.completions.calls) == 3
    assert sleeps == [2.0, 4.0]


def test_llm_retries_timeouts_and_empty_completions() -> None:
    llm, fake, sleeps = make_llm_client(
        [TimeoutError("read timed out"), "", '{"ok": 2}']
    )
    assert llm.generate_json("system", "user") == {"ok": 2}
    assert len(fake.completions.calls) == 3
    assert sleeps == [2.0, 4.0]


def test_llm_does_not_retry_non_retryable_client_errors() -> None:
    llm, fake, sleeps = make_llm_client(
        [FakeStatusError(400, retry_after="30"), '{"never": true}']
    )
    with pytest.raises(LLMError) as excinfo:
        llm.generate_json("system", "user")
    assert "400" in str(excinfo.value)
    assert len(fake.completions.calls) == 1
    assert sleeps == []


def test_llm_gives_up_after_max_retries() -> None:
    llm, fake, sleeps = make_llm_client(
        [FakeStatusError(503), FakeStatusError(503)], max_retries=1
    )
    with pytest.raises(LLMError):
        llm.generate_json("system", "user")
    assert len(fake.completions.calls) == 2
    assert sleeps == [2.0]


def test_llm_throttles_requests_by_request_delay_seconds() -> None:
    clock_value = [100.0]

    def clock() -> float:
        return clock_value[0]

    llm, fake, sleeps = make_llm_client(
        ['{"a": 1}', '{"b": 2}', '{"c": 3}'],
        request_delay=4.0,
        clock=clock,
    )
    assert llm.generate_json("system", "user") == {"a": 1}
    assert sleeps == []

    clock_value[0] = 101.0  # only 1s elapsed since the first request finished
    assert llm.generate_json("system", "user") == {"b": 2}
    assert sleeps == [3.0]

    clock_value[0] = 106.0  # 5s elapsed -> no further sleep needed
    assert llm.generate_json("system", "user") == {"c": 3}
    assert sleeps == [3.0]
    assert len(fake.completions.calls) == 3


def test_llm_zero_request_delay_never_sleeps_between_calls() -> None:
    llm, _fake, sleeps = make_llm_client(
        ['{"a": 1}', '{"b": 2}'], request_delay=0.0, clock=lambda: 100.0
    )
    llm.generate_json("system", "user")
    llm.generate_json("system", "user")
    assert sleeps == []


def test_llm_parses_markdown_fenced_json_without_extra_call() -> None:
    llm, fake, sleeps = make_llm_client(['```json\n{"signals": []}\n```'])
    assert llm.generate_json("system", "user") == {"signals": []}
    assert len(fake.completions.calls) == 1
    assert sleeps == []


def test_llm_repairs_unparseable_json_with_one_format_retry() -> None:
    llm, fake, sleeps = make_llm_client(
        ["I think the answer is yes.", '{"fixed": true}'], request_delay=0.0
    )
    assert llm.generate_json("system", "user") == {"fixed": True}
    assert len(fake.completions.calls) == 2
    second_messages = fake.completions.calls[1]["messages"]
    assert second_messages[0] == {"role": "system", "content": "system"}
    assert second_messages[1] == {"role": "user", "content": "user"}
    assert second_messages[2]["role"] == "assistant"
    assert second_messages[2]["content"] == "I think the answer is yes."
    assert second_messages[3]["role"] == "user"
    assert "valid JSON" in second_messages[3]["content"]
    assert sleeps == []


def test_llm_raises_format_error_after_repair_attempt_fails() -> None:
    llm, fake, sleeps = make_llm_client(["nope", "still nope"], request_delay=0.0)
    with pytest.raises(LLMResponseFormatError):
        llm.generate_json("system", "user")
    assert len(fake.completions.calls) == 2
    assert sleeps == []


def test_llm_client_requires_api_key_when_building_real_client() -> None:
    with pytest.raises(LLMConfigurationError):
        LLMClient(Settings(_env_file=None, llm_api_key=""))


# ---------------------------------------------------------------------------
# FastAPI app fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = database.configure_database(f"sqlite:///{tmp_path / 'api.db'}")
    database.init_db()
    cfg = Settings(
        _env_file=None,
        app_name="IPO Signal Desk",
        cron_secret="test-cron-secret",
        dashboard_active_apply_days=14,
    )
    monkeypatch.setattr(main_module, "get_settings", lambda: cfg)
    with TestClient(main_module.app) as client:
        yield client, cfg, engine
    engine.dispose()


def _add_decision(
    session: Any,
    *,
    slug: str,
    name: str,
    status: str,
    updated: datetime,
    quote: str,
    rationale: str,
    segment: str = "MAINBOARD",
    category: str | None = "Retail",
    history: list[tuple[int, str, str, datetime, str]] | None = None,
) -> IPODecision:
    decision = IPODecision(
        canonical_slug=slug,
        ipo_name=name,
        segment=segment,
        current_status=status,
        application_category=category,
        latest_rationale=rationale,
        latest_evidence_quote=quote,
        latest_message_id=1,
        confidence=0.9,
        first_seen_at_utc=updated - timedelta(days=1),
        last_updated_at_utc=updated,
    )
    session.add(decision)
    session.flush()
    for message_id, hist_status, hist_quote, posted, verdict in history or []:
        session.add(
            IPODecisionHistory(
                ipo_decision_id=decision.id,
                telegram_message_id=message_id,
                decision=hist_status,
                evidence_quote=hist_quote,
                rationale=f"History rationale for {hist_status}.",
                posted_at_utc=posted,
                auditor_verdict=verdict,
            )
        )
    return decision


def _seed_feed(now: datetime) -> dict[str, datetime]:
    """Seed APPLY/WATCH/AVOID cards plus a stale APPLY and a successful run."""
    finished = now - timedelta(hours=1)
    with database.SessionLocal() as session:
        _add_decision(
            session,
            slug="abc-technologies",
            name="ABC Technologies",
            status="APPLY",
            updated=now - timedelta(hours=2),
            quote="Applying ABC Technologies IPO retail 1 lot.",
            rationale="Author commits to applying for retail quota.",
            segment="MAINBOARD",
            category="Retail - 1 Lot",
            history=[
                # Deliberately out of order to prove chronological sorting.
                (
                    102,
                    "APPLY",
                    "Applying ABC Technologies IPO retail 1 lot.",
                    now - timedelta(hours=2),
                    "PASSIVE_AUDIT_CONFIRMED: Direct personal statement.",
                ),
                (
                    101,
                    "WATCH",
                    "Will watch ABC Tech, deciding after Day 3.",
                    now - timedelta(days=1),
                    "QUOTE_VERIFIED",
                ),
            ],
        )
        _add_decision(
            session,
            slug="stale-corp",
            name="Stale Corp",
            status="APPLY",
            updated=now - timedelta(days=30),
            quote="Applying Stale Corp IPO.",
            rationale="Old call outside the 14-day active window.",
            segment="SME",
            category="sHNI",
            history=[
                (
                    55,
                    "APPLY",
                    "Applying Stale Corp IPO.",
                    now - timedelta(days=30),
                    "PASSIVE_AUDIT_CONFIRMED: Direct statement.",
                )
            ],
        )
        _add_decision(
            session,
            slug="beta-motors",
            name="Beta Motors",
            status="WATCH",
            updated=now - timedelta(hours=5),
            quote="Waiting for Day 3 subscription data on Beta Motors.",
            rationale="Undecided until subscription numbers arrive.",
            segment="MAINBOARD",
            category=None,
            history=[
                (
                    201,
                    "WATCH",
                    "Waiting for Day 3 subscription data on Beta Motors.",
                    now - timedelta(hours=5),
                    "QUOTE_VERIFIED",
                )
            ],
        )
        _add_decision(
            session,
            slug="gamma-pharma",
            name="Gamma Pharma",
            status="AVOID",
            updated=now - timedelta(hours=7),
            quote="Skipping Gamma Pharma IPO, valuations too rich.",
            rationale="Author explicitly avoids the issue.",
            segment="SME",
            category=None,
            history=[
                (
                    301,
                    "AVOID",
                    "Skipping Gamma Pharma IPO, valuations too rich.",
                    now - timedelta(hours=7),
                    "QUOTE_VERIFIED",
                )
            ],
        )
        session.add(
            PipelineRun(
                started_at_utc=finished - timedelta(seconds=40),
                finished_at_utc=finished,
                trigger_source="github_cron",
                status="SUCCESS",
                messages_fetched=12,
                messages_prefiltered=5,
                signals_extracted=4,
                signals_rejected=1,
                ipos_updated=2,
            )
        )
        session.add_all(
            [
                TelegramMessage(
                    telegram_message_id=message_id,
                    channel_name="Test Channel",
                    posted_at_utc=now - timedelta(hours=message_id),
                    text=f"scanned message {message_id}",
                    is_processed=True,
                )
                for message_id in (1, 2, 3)
            ]
        )
        session.commit()
    return {"finished": finished}


# ---------------------------------------------------------------------------
# HTML pages
# ---------------------------------------------------------------------------


def test_health_endpoint(api_env) -> None:
    client, _cfg, _engine = api_env
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dashboard_html_renders_banner_kpis_tabs_cards_and_history(api_env) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()
    seeded = _seed_feed(now)

    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text

    # Dark-by-default theme + light toggle + one-click live sync wiring.
    assert '<html lang="en" class="dark">' in html
    assert 'id="themeToggle"' in html
    assert "localStorage.getItem(\"ipo-theme\")" in html
    assert 'x-data="appShell()"' in html
    assert 'id="sync-now-button"' in html
    assert 'id="cron-secret-input"' not in html
    assert 'type="password"' not in html
    assert "/api/sync" in html
    assert "/api/sync/status" in html
    assert "X-Sync-Trigger" in html

    # Minimal header last updated timestamp + footer daily schedule note.
    assert f"Updated {format_ist(seeded['finished'])}" in html
    assert "Updated daily at 3:00 PM IST" in html

    # Clutter / marketing hero / internal KPIs removed.
    for removed in (
        "Verified IPO calls, all in one place",
        "Noise Filtered",
        "Updates Reviewed",
        "Hallucinations Blocked",
        "Messages Scanned",
        "Browse APPLY calls",
    ):
        assert removed not in html

    # Compact filter tabs and search.
    assert 'role="tablist"' in html
    for tab_key in ("APPLY", "WATCH", "AVOID", "ALL"):
        assert f"@click=\"tab = '{tab_key}'\"" in html
    assert 'id="ipo-search"' in html
    assert "Search IPO..." in html

    # Cards: all four rendered, ordered by last_updated desc; older call behind toggle.
    assert html.count('<article id="ipo-') == 4
    assert html.count('data-status="APPLY"') == 2
    assert html.count('data-status="WATCH"') == 1
    assert html.count('data-status="AVOID"') == 1
    assert html.count('data-recent="1"') == 3
    assert html.count('data-recent="0"') == 1
    assert "Show older (1)" in html
    abc_index = html.index("ABC Technologies")
    stale_index = html.index("Stale Corp")
    beta_index = html.index("Beta Motors")
    gamma_index = html.index("Gamma Pharma")
    assert abc_index < beta_index < gamma_index < stale_index

    # Badges: status, segment, category.
    assert "Mainboard" in html and ">SME<" in html
    assert "Retail - 1 Lot" in html and "sHNI" in html
    assert ">Apply<" in html and ">Watch<" in html and ">Avoid<" in html

    # Rewritten first-person summary displayed; raw verbatim quote hidden.
    assert "I am applying for retail quota." in html
    assert "Author commits to" not in html
    assert "The author" not in html
    assert "Applying ABC Technologies IPO retail 1 lot." not in html
    assert "Verified note" not in html
    assert "Confidence 90%" not in html

    # Previous updates toggle present with clean summaries (no raw quotes).
    assert "Previous updates (2)" in html
    assert "History rationale for APPLY." in html
    assert "History rationale for WATCH." in html
    assert "Will watch ABC Tech, deciding after Day 3." not in html

    # Ensure source and internal pipeline details are completely hidden.
    lower_html = html.lower()
    for leaked in (
        "telegram",
        "pipeline logs",
        'href="/logs"',
        'href="/docs"',
        "agent 1",
        "agent 2",
        "agent 3",
        "agent 4",
        "4-agent",
        "passive_audit_confirmed",
        "import_telegram_export",
        "ai classifier",
        "msg #",
        "$0/month",
        "the author",
    ):
        assert leaked not in lower_html, f"Unexpected public leak: {leaked}"


def test_clean_display_summary_strips_emojis_and_uses_first_person() -> None:
    cases = [
        (
            "🚀🔥 The author explicitly commits to applying for 1 lot retail in this Telegram message! ✅",
            "APPLY",
            "I am applying for 1 lot retail!",
        ),
        (
            "The author explicitly states applying only for Supreet Chemicals IPO while avoiding the rest.",
            "APPLY",
            "I am applying only for Supreet Chemicals IPO while avoiding the rest.",
        ),
        (
            "The author states that they applied for the IPO from all accounts.",
            "APPLY",
            "I applied for the IPO from all accounts.",
        ),
        (
            "The author explicitly states applying from all demat accounts in HNI with full force.",
            "APPLY",
            "I am applying from all demat accounts in HNI with full force.",
        ),
        (
            "The author confirms applying for Ujjin Pharma in the retail category.",
            "APPLY",
            "I am applying for Ujjin Pharma in the retail category.",
        ),
        (
            "The author is waiting for Day 3 QIB numbers.",
            "WATCH",
            "I am waiting for Day 3 QIB numbers.",
        ),
        (
            "The author plans to skip this issue due to rich valuation.",
            "AVOID",
            "I am skipping this issue due to rich valuation.",
        ),
    ]
    for raw, decision, expected in cases:
        cleaned = main_module.clean_display_summary(raw, decision)
        assert cleaned == expected, f"Input: {raw!r} -> Got: {cleaned!r}"
        assert "author" not in cleaned.lower()
        assert "telegram" not in cleaned.lower()

    assert main_module.clean_display_summary("🔥🚀", "WATCH") == (
        "I am watching this IPO and waiting for more data before deciding."
    )
    assert main_module.strip_emojis("ABC Tech 🚀✨ IPO") == "ABC Tech IPO"


def test_dashboard_caps_previous_updates_to_latest_two(api_env) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()
    with database.SessionLocal() as session:
        decision = IPODecision(
            canonical_slug="delta-corp",
            ipo_name="Delta Corp 🚀",
            segment="MAINBOARD",
            current_status="APPLY",
            latest_rationale="The admin says applying for 1 lot retail. 🔥",
            latest_evidence_quote="RAW COPY PASTE TEXT 999",
            latest_message_id=504,
            confidence=0.95,
            first_seen_at_utc=now - timedelta(days=5),
            last_updated_at_utc=now - timedelta(hours=1),
        )
        session.add(decision)
        session.flush()
        for offset, msg_id, status_val, text in (
            (5, 501, "WATCH", "First old update text."),
            (4, 502, "WATCH", "Second old update text."),
            (2, 503, "AVOID", "Third earlier update text."),
            (1, 504, "APPLY", "Current latest duplicate text."),
        ):
            session.add(
                IPODecisionHistory(
                    ipo_decision_id=decision.id,
                    telegram_message_id=msg_id,
                    decision=status_val,
                    evidence_quote=f"RAW QUOTE {msg_id}",
                    rationale=text,
                    posted_at_utc=now - timedelta(days=offset),
                    auditor_verdict="QUOTE_VERIFIED",
                )
            )
        session.commit()

    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "Delta Corp" in html
    assert "🚀" not in html and "🔥" not in html
    assert "I am applying for 1 lot retail." in html
    assert "the admin" not in html.lower()
    assert "RAW COPY PASTE TEXT 999" not in html
    assert "Previous updates (2)" in html
    assert "Third earlier update text." in html
    assert "Second old update text." in html
    assert "First old update text." not in html
    assert "Current latest duplicate text." not in html


def test_dashboard_empty_state_hides_source_details(api_env) -> None:
    client, _cfg, _engine = api_env
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "No IPO calls yet" in html
    assert "Click Sync" in html
    assert "Never" in html  # last successful sync fallback
    assert "telegram" not in html.lower()
    assert "import_telegram_export" not in html.lower()


def test_logs_and_docs_pages_are_removed(api_env) -> None:
    client, _cfg, _engine = api_env
    assert client.get("/logs").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------


def test_api_ipos_filters_and_sorts_by_last_updated_desc(api_env) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()
    _seed_feed(now)

    apply_response = client.get("/api/ipos", params={"status": "APPLY"})
    assert apply_response.status_code == 200
    apply_body = apply_response.json()
    assert apply_body["count"] == 2
    assert [item["ipo_name"] for item in apply_body["items"]] == [
        "ABC Technologies",
        "Stale Corp",
    ]
    first = apply_body["items"][0]
    assert first["canonical_slug"] == "abc-technologies"
    assert first["current_status"] == "APPLY"
    assert first["segment"] == "MAINBOARD"
    assert first["application_category"] == "Retail - 1 Lot"
    assert "latest_evidence_quote" not in first
    assert first["latest_rationale"] == "I am applying for retail quota."
    assert first["confidence"] == pytest.approx(0.9)
    assert first["first_seen_at_utc"].endswith("Z")
    assert first["last_updated_at_utc"].endswith("Z")
    assert "latest_message_id" not in first
    # History is chronological ascending (older WATCH first, newer APPLY last).
    history = first["history"]
    assert [row["decision"] for row in history] == ["WATCH", "APPLY"]
    assert "evidence_quote" not in history[0]
    assert "telegram_message_id" not in history[0]
    assert "auditor_verdict" not in history[0]
    assert history[0]["posted_at_utc"].endswith("Z")
    assert history[0]["ipo_decision_id"] == first["id"]

    watch_response = client.get("/api/ipos", params={"status": "watch"})
    assert watch_response.status_code == 200
    assert [item["ipo_name"] for item in watch_response.json()["items"]] == ["Beta Motors"]

    avoid_response = client.get("/api/ipos", params={"status": "AVOID"})
    assert avoid_response.status_code == 200
    assert [item["ipo_name"] for item in avoid_response.json()["items"]] == ["Gamma Pharma"]

    all_response = client.get("/api/ipos", params={"status": "ALL"})
    assert all_response.status_code == 200
    all_body = all_response.json()
    assert all_body["count"] == 4
    assert [item["ipo_name"] for item in all_body["items"]] == [
        "ABC Technologies",
        "Beta Motors",
        "Gamma Pharma",
        "Stale Corp",
    ]

    omitted = client.get("/api/ipos")
    assert omitted.status_code == 200
    assert [item["ipo_name"] for item in omitted.json()["items"]] == [
        "ABC Technologies",
        "Beta Motors",
        "Gamma Pharma",
        "Stale Corp",
    ]

    invalid = client.get("/api/ipos", params={"status": "BOGUS"})
    assert invalid.status_code == 400
    assert "status must be one of" in invalid.json()["detail"]


def test_api_runs_returns_recent_runs_newest_first(api_env) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()
    with database.SessionLocal() as session:
        session.add_all(
            [
                PipelineRun(
                    started_at_utc=now - timedelta(hours=5),
                    finished_at_utc=now - timedelta(hours=4),
                    trigger_source="github_cron",
                    status="SUCCESS",
                    messages_fetched=10,
                    messages_prefiltered=4,
                    signals_extracted=3,
                    signals_rejected=1,
                    ipos_updated=2,
                ),
                PipelineRun(
                    started_at_utc=now - timedelta(hours=2),
                    finished_at_utc=now - timedelta(hours=1),
                    trigger_source="manual",
                    status="FAILED",
                    messages_fetched=6,
                    messages_prefiltered=2,
                    signals_extracted=1,
                    signals_rejected=0,
                    ipos_updated=0,
                    error_message="RuntimeError: boom",
                ),
            ]
        )
        session.commit()

    # Unauthenticated access is blocked so run internals aren't leaked publicly.
    assert client.get("/api/runs").status_code == 401

    auth = {"Authorization": "Bearer test-cron-secret"}
    response = client.get("/api/runs", headers=auth)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [item["trigger_source"] for item in body["items"]] == ["manual", "github_cron"]
    newest = body["items"][0]
    assert newest["status"] == "FAILED"
    assert newest["error_message"] == "RuntimeError: boom"
    assert newest["duration_seconds"] == pytest.approx(3600.0, rel=0.01)
    assert newest["started_at_utc"].endswith("Z")
    older = body["items"][1]
    assert older["status"] == "SUCCESS"
    assert older["error_message"] is None
    assert older["messages_fetched"] == 10
    assert older["signals_rejected"] == 1
    assert older["ipos_updated"] == 2

    limited = client.get("/api/runs", params={"limit": 1}, headers=auth)
    assert limited.status_code == 200
    assert [item["trigger_source"] for item in limited.json()["items"]] == ["manual"]
    assert client.get("/api/runs", params={"limit": 0}, headers=auth).status_code == 422
    assert client.get("/api/runs", params={"limit": 500}, headers=auth).status_code == 422


# ---------------------------------------------------------------------------
# Cron endpoint authentication / responses
# ---------------------------------------------------------------------------


def _summary(**overrides: Any) -> PipelineRunSummary:
    values: dict[str, Any] = {
        "run_id": 42,
        "trigger_source": "github_cron",
        "status": "SUCCESS",
        "started_at_utc": datetime(2026, 12, 23, 9, 20, tzinfo=timezone.utc),
        "finished_at_utc": datetime(2026, 12, 23, 9, 21, tzinfo=timezone.utc),
        "duration_seconds": 60.0,
        "messages_fetched": 12,
        "messages_prefiltered": 5,
        "signals_extracted": 4,
        "signals_rejected": 1,
        "ipos_updated": 2,
        "error_message": None,
    }
    values.update(overrides)
    return PipelineRunSummary(**values)


def test_cron_endpoint_rejects_missing_or_wrong_bearer_token(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env
    calls: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> PipelineRunSummary:
        calls.append(kwargs)
        return _summary(trigger_source=kwargs["trigger_source"])

    monkeypatch.setattr(main_module, "run_daily_pipeline", fake_run)

    missing = client.post("/api/cron/daily-sync")
    assert missing.status_code == 401
    assert "WWW-Authenticate" in missing.headers

    wrong = client.post(
        "/api/cron/daily-sync", headers={"Authorization": "Bearer wrong-secret"}
    )
    assert wrong.status_code == 401

    wrong_scheme = client.post(
        "/api/cron/daily-sync",
        headers={"Authorization": "Basic test-cron-secret"},
    )
    assert wrong_scheme.status_code == 401

    empty_token = client.post(
        "/api/cron/daily-sync", headers={"Authorization": "Bearer "}
    )
    assert empty_token.status_code == 401

    extra_token = client.post(
        "/api/cron/daily-sync",
        headers={"Authorization": "Bearer test-cron-secret extra"},
    )
    assert extra_token.status_code == 401
    assert calls == []

    # Server-side secret missing -> 503 (not a misleading 401).
    with monkeypatch.context() as patch:
        patch.setattr(
            main_module, "get_settings", lambda: Settings(_env_file=None, cron_secret="")
        )
        unconfigured = client.post(
            "/api/cron/daily-sync",
            headers={"Authorization": "Bearer test-cron-secret"},
        )
        assert unconfigured.status_code == 503
        assert "CRON_SECRET is not configured" in unconfigured.json()["detail"]
    assert calls == []


def test_cron_endpoint_success_returns_pipeline_summary_and_trigger_source(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env
    calls: list[str] = []

    def fake_run(*, trigger_source: str) -> PipelineRunSummary:
        calls.append(trigger_source)
        return _summary(trigger_source=trigger_source)

    monkeypatch.setattr(main_module, "run_daily_pipeline", fake_run)

    response = client.post(
        "/api/cron/daily-sync",
        headers={"Authorization": "Bearer test-cron-secret"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == 42
    assert body["status"] == "SUCCESS"
    assert body["trigger_source"] == "github_cron"
    assert body["messages_fetched"] == 12
    assert body["messages_prefiltered"] == 5
    assert body["signals_extracted"] == 4
    assert body["signals_rejected"] == 1
    assert body["ipos_updated"] == 2
    assert body["duration_seconds"] == pytest.approx(60.0)
    assert body["error_message"] is None
    assert calls == ["github_cron"]

    # Sync Now modal sends X-Trigger-Source: manual.
    manual = client.post(
        "/api/cron/daily-sync",
        headers={
            "Authorization": "Bearer test-cron-secret",
            "X-Trigger-Source": "manual",
        },
    )
    assert manual.status_code == 200
    assert manual.json()["trigger_source"] == "manual"
    assert calls == ["github_cron", "manual"]


def test_cron_endpoint_returns_409_when_pipeline_lock_busy(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env

    def fake_busy(**_kwargs: Any) -> PipelineRunSummary:
        raise PipelineBusyError(
            "A sync is already running. Wait for it to finish and try again."
        )

    monkeypatch.setattr(main_module, "run_daily_pipeline", fake_busy)
    response = client.post(
        "/api/cron/daily-sync",
        headers={"Authorization": "Bearer test-cron-secret"},
    )
    assert response.status_code == 409
    assert "already running" in response.json()["detail"]


def test_cron_endpoint_returns_non_2xx_with_summary_when_run_failed(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env

    def fake_failed(**_kwargs: Any) -> PipelineRunSummary:
        return _summary(
            run_id=77,
            status="FAILED",
            error_message="LLMError: simulated provider outage",
            finished_at_utc=datetime(2026, 12, 23, 9, 22, tzinfo=timezone.utc),
        )

    monkeypatch.setattr(main_module, "run_daily_pipeline", fake_failed)
    response = client.post(
        "/api/cron/daily-sync",
        headers={"Authorization": "Bearer test-cron-secret"},
    )
    # GitHub Actions treats any non-2xx as failure, while the full summary is
    # still returned for debugging.
    assert response.status_code == 500
    body = response.json()
    assert body["run_id"] == 77
    assert body["status"] == "FAILED"
    assert body["error_message"] == "LLMError: simulated provider outage"


def test_favicon_returns_no_content(api_env) -> None:
    client, _cfg, _engine = api_env
    assert client.get("/favicon.ico").status_code == 204


# ---------------------------------------------------------------------------
# One-click dashboard sync (/api/sync and /api/sync/status)
# ---------------------------------------------------------------------------


def test_dashboard_sync_requires_header_and_same_origin(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env
    calls: list[str] = []

    def fake_start(*, trigger_source: str = "manual") -> PipelineRunSummary:
        calls.append(trigger_source)
        return _summary(run_id=91, status="RUNNING", trigger_source=trigger_source, finished_at_utc=None)

    monkeypatch.setattr(main_module, "start_daily_pipeline", fake_start)

    missing_header = client.post("/api/sync")
    assert missing_header.status_code == 403

    bad_origin = client.post(
        "/api/sync",
        headers={
            "X-Sync-Trigger": "dashboard",
            "Origin": "https://evil.example.com",
        },
    )
    assert bad_origin.status_code == 403
    assert "Cross-origin" in bad_origin.json()["detail"]

    bad_referer = client.post(
        "/api/sync",
        headers={
            "X-Sync-Trigger": "dashboard",
            "Referer": "https://evil.example.com/page",
        },
    )
    assert bad_referer.status_code == 403
    assert calls == []

    allowed = client.post(
        "/api/sync",
        headers={
            "X-Sync-Trigger": "dashboard",
            "Origin": "http://testserver",
        },
    )
    assert allowed.status_code == 202
    assert allowed.json()["run_id"] == 91
    assert allowed.json()["status"] == "RUNNING"
    assert calls == ["manual"]


def test_dashboard_sync_returns_409_with_active_run_and_status_tracks_it(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()
    with database.SessionLocal() as session:
        run = PipelineRun(
            started_at_utc=now - timedelta(seconds=10),
            finished_at_utc=None,
            trigger_source="manual",
            status="RUNNING",
            messages_fetched=14,
            messages_prefiltered=6,
            signals_extracted=2,
            signals_rejected=0,
            ipos_updated=0,
        )
        session.add(run)
        session.commit()
        run_id = int(run.id)

    conflict = client.post("/api/sync", headers={"X-Sync-Trigger": "dashboard"})
    assert conflict.status_code == 409
    assert conflict.json()["run_id"] == run_id
    assert conflict.json()["status"] == "RUNNING"

    status_res = client.get("/api/sync/status", params={"run_id": run_id})
    assert status_res.status_code == 200
    status_body = status_res.json()
    assert status_body["status"] == "RUNNING"
    assert status_body["is_running"] is True
    assert status_body["run_id"] == run_id
    assert status_body["run"]["messages_fetched"] == 14
    assert status_body["run"]["signals_extracted"] == 2
    assert status_body["run"]["duration_seconds"] >= 9.0

    # Dashboard HTML passes active_run_id so refreshes keep polling automatically.
    page = client.get("/")
    assert page.status_code == 200
    assert f'data-active-run-id="{run_id}"' in page.text


def test_dashboard_sync_cooldown_applies_only_after_success_or_partial(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _cfg, _engine = api_env
    now = utcnow()

    monkeypatch.setattr(
        main_module,
        "start_daily_pipeline",
        lambda *, trigger_source="manual": _summary(
            run_id=105,
            status="RUNNING",
            trigger_source=trigger_source,
            finished_at_utc=None,
        ),
    )

    # Empty DB -> IDLE status, sync allowed.
    idle = client.get("/api/sync/status")
    assert idle.status_code == 200
    assert idle.json()["status"] == "IDLE"
    assert idle.json()["is_running"] is False
    assert idle.json()["cooldown_seconds"] == 0

    # Recent FAILED run -> immediate retry allowed (no cooldown), error sanitized.
    with database.SessionLocal() as session:
        session.add(
            PipelineRun(
                started_at_utc=now - timedelta(seconds=15),
                finished_at_utc=now - timedelta(seconds=10),
                trigger_source="manual",
                status="FAILED",
                error_message="TelegramAuthenticationError: TELEGRAM_STRING_SESSION expired",
            )
        )
        session.commit()

    failed_status = client.get("/api/sync/status").json()
    assert failed_status["status"] == "FAILED"
    assert "telegram" not in (failed_status["run"]["error_message"] or "").lower()
    assert "trigger_source" not in failed_status["run"]

    retry = client.post("/api/sync", headers={"X-Sync-Trigger": "dashboard"})
    assert retry.status_code == 202

    # Recent SUCCESS run -> 429 with Retry-After during default 60s cooldown.
    with database.SessionLocal() as session:
        session.add(
            PipelineRun(
                started_at_utc=now - timedelta(seconds=20),
                finished_at_utc=now - timedelta(seconds=5),
                trigger_source="manual",
                status="SUCCESS",
            )
        )
        session.commit()

    blocked = client.post("/api/sync", headers={"X-Sync-Trigger": "dashboard"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert blocked.json()["retry_after_seconds"] >= 1
    assert "wait" in blocked.json()["detail"].lower()
