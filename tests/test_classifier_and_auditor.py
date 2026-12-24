"""Tests for Agent 2 (classifier) and Agent 3's quote/passive audits."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pytest

from app.agents import auditor_agent, classifier_agent
from app.agents.auditor_agent import (
    audit_signals,
    canonicalize_ipo_name,
    clean_ipo_display_name,
    find_matching_ipo,
    is_generic_ipo_name,
    match_existing_ipo,
    normalize_for_quote_match,
    parse_passive_audit_payload,
    quote_in_text,
    score_existing_ipo,
    verify_verbatim_quote,
)
from app.agents.classifier_agent import (
    CLASSIFIER_SYSTEM_PROMPT,
    ClassifierResponseError,
    classify_signals,
    parse_classifier_payload,
)
from app.config import Settings
from app.llm_client import LLMResponseFormatError, extract_json_payload
from app.schemas.pipeline import ExtractedSignal, RawTelegramMessage

BASE_TIME = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def make_message(
    message_id: int,
    text: str,
    *,
    hours: int = 0,
    parent_context: str | None = None,
) -> RawTelegramMessage:
    return RawTelegramMessage(
        telegram_message_id=message_id,
        channel_name="Test IPO Channel",
        posted_at_utc=BASE_TIME + timedelta(hours=hours),
        text=text,
        parent_context=parent_context,
    )


def make_signal(
    message_id: int,
    decision: str,
    quote: str,
    *,
    name: str = "ABC IPO",
    segment: str = "SME",
    category: str | None = "Retail - 1 Lot",
    rationale: str = "Author states a personal stance.",
    confidence: float = 0.9,
) -> ExtractedSignal:
    return ExtractedSignal(
        telegram_message_id=message_id,
        ipo_name_raw=name,
        segment=segment,
        decision=decision,
        application_category=category,
        rationale_summary=rationale,
        verbatim_evidence_quote=quote,
        confidence=confidence,
    )


def make_settings(**_overrides: Any) -> Settings:
    return Settings(_env_file=None, **_overrides)


class RecordingLLM:
    """Fake LLM client that records every call and returns scripted payloads."""

    def __init__(self, responder: Callable[[int, str, str], Any]) -> None:
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self.responder(len(self.calls), system_prompt, user_prompt)


# ---------------------------------------------------------------------------
# JSON recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"signals": []}',
        '```json\n{"signals": []}\n```',
        'Here is the JSON:\n```\n{"signals": []}\n```\nDone.',
        'Noise before {"signals": []} and noise after',
    ],
)
def test_extract_json_payload_handles_fences_and_surrounding_prose(raw: str) -> None:
    assert extract_json_payload(raw) == {"signals": []}


def test_extract_json_payload_rejects_unusable_text() -> None:
    with pytest.raises(LLMResponseFormatError):
        extract_json_payload("")
    with pytest.raises(LLMResponseFormatError):
        extract_json_payload("I could not classify this, sorry!")


# ---------------------------------------------------------------------------
# Agent 2 - classifier contract and batching
# ---------------------------------------------------------------------------


def _classifier_item(
    message_id: int,
    *,
    decision: str = "APPLY",
    name: str = "ABC Technologies",
    quote: str = "I am applying",
    **overrides: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "telegram_message_id": message_id,
        "ipo_name_raw": name,
        "segment": "SME",
        "decision": decision,
        "application_category": "Retail - 1 Lot",
        "rationale_summary": "Author is applying.",
        "verbatim_evidence_quote": quote,
        "confidence": 0.9,
    }
    item.update(overrides)
    return item


def test_parse_classifier_payload_normalizes_and_filters_unknown_ids() -> None:
    payload = {
        "signals": [
            _classifier_item(
                1,
                segment="main board",
                decision="apply",
                application_category="Retail - 1 Lot",
            ),
            _classifier_item(999, name="Ghost IPO"),  # unknown message ID -> dropped
            _classifier_item(
                2,
                decision="noise",
                application_category="not mentioned",
                quote="GMP is 45",
            ),
            _classifier_item(3, decision="AvOiD", application_category="null", quote="Skipping"),
        ]
    }
    parsed = parse_classifier_payload(payload, valid_message_ids={1, 2, 3})
    assert [item.telegram_message_id for item in parsed] == [1, 2, 3]
    assert parsed[0].segment == "MAINBOARD"
    assert parsed[0].decision == "APPLY"
    assert parsed[0].application_category == "Retail - 1 Lot"
    assert parsed[1].decision == "NOISE"
    assert parsed[1].application_category is None
    assert parsed[2].decision == "AVOID"
    assert parsed[2].application_category is None


def test_parse_classifier_payload_accepts_bare_list_and_single_object() -> None:
    as_list = parse_classifier_payload(
        [_classifier_item(1)], valid_message_ids={1}
    )
    assert len(as_list) == 1
    as_single = parse_classifier_payload(
        _classifier_item(1), valid_message_ids={1}
    )
    assert len(as_single) == 1 and as_single[0].telegram_message_id == 1


@pytest.mark.parametrize(
    "bad_item",
    [
        _classifier_item(1, decision="MAYBE"),
        _classifier_item(1, confidence=1.5),
        _classifier_item(1, confidence=-0.1),
        _classifier_item(1, quote="   "),
        _classifier_item(1, name=""),
        _classifier_item(1, unexpected_key="boom"),
        {k: v for k, v in _classifier_item(1).items() if k != "verbatim_evidence_quote"},
        {k: v for k, v in _classifier_item(1).items() if k != "confidence"},
        _classifier_item(0),
    ],
)
def test_parse_classifier_payload_rejects_schema_violations(
    bad_item: dict[str, Any],
) -> None:
    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload({"signals": [bad_item]}, valid_message_ids={1})


def test_parse_classifier_payload_rejects_missing_signals_container() -> None:
    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload({"results": []}, valid_message_ids={1})
    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload({"signals": "not-a-list"}, valid_message_ids={1})
    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload("nope", valid_message_ids={1})


def test_classify_signals_batches_ten_in_chronological_order() -> None:
    messages = [
        make_message(message_id, f"IPO message {message_id}", hours=message_id)
        for message_id in reversed(range(1, 24))  # intentionally unsorted
    ]
    fake = RecordingLLM(lambda call, system, user: {"signals": []})
    settings = make_settings(llm_classifier_batch_size=10)

    signals = classify_signals(messages, llm_client=fake, settings=settings)

    assert signals == []
    assert len(fake.calls) == 3
    observed_ids: list[list[int]] = []
    for call in fake.calls:
        assert call["system_prompt"] == CLASSIFIER_SYSTEM_PROMPT
        assert call["temperature"] == 0.0
        assert call["max_tokens"] == settings.llm_max_output_tokens
        payload = json.loads(call["user_prompt"])
        observed_ids.append(
            [item["telegram_message_id"] for item in payload["messages"]]
        )
    assert [len(ids) for ids in observed_ids] == [10, 10, 3]
    assert observed_ids[0] == list(range(1, 11))
    assert observed_ids[1] == list(range(11, 21))
    assert observed_ids[2] == [21, 22, 23]


def test_classify_signals_returns_validated_signals_for_each_batch() -> None:
    messages = [make_message(i, f"Applying in IPO {i}") for i in (1, 2)]
    prompts_seen: list[list[int]] = []

    def responder(_call: int, _system: str, user: str) -> dict[str, Any]:
        ids = [m["telegram_message_id"] for m in json.loads(user)["messages"]]
        prompts_seen.append(ids)
        return {
            "signals": [
                _classifier_item(
                    ids[0],
                    decision="WATCH",
                    name="XYZ",
                    quote="Will decide",
                    application_category=None,
                )
            ]
        }

    fake = RecordingLLM(responder)
    signals = classify_signals(
        messages,
        llm_client=fake,
        settings=make_settings(llm_classifier_batch_size=1),
    )
    assert prompts_seen == [[1], [2]]
    assert [signal.decision for signal in signals] == ["WATCH", "WATCH"]
    assert all(isinstance(signal, ExtractedSignal) for signal in signals)


def test_classify_signals_rejects_invalid_batch_response() -> None:
    fake = RecordingLLM(lambda *_: {"signals": [_classifier_item(1, confidence=9)]})
    with pytest.raises(ClassifierResponseError):
        classify_signals(
            [make_message(1, "Applying")], llm_client=fake, settings=make_settings()
        )
    assert len(fake.calls) == 2  # original attempt + one schema-repair retry


def test_parse_classifier_payload_tolerates_null_name_only_on_noise() -> None:
    payload = {
        "signals": [
            _classifier_item(
                2,
                decision="NOISE",
                name=None,
                quote="GMP is 45",
                rationale_summary="Passive GMP update without a personal stance.",
            )
        ]
    }
    parsed = parse_classifier_payload(payload, valid_message_ids={2})
    assert len(parsed) == 1
    assert parsed[0].decision == "NOISE"
    assert parsed[0].ipo_name_raw == "Unspecified IPO"

    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload(
            {"signals": [_classifier_item(2, decision="APPLY", name=None)]},
            valid_message_ids={2},
        )
    with pytest.raises(ClassifierResponseError):
        parse_classifier_payload(
            {"signals": [_classifier_item(2, decision="WATCH", name="   ")]},
            valid_message_ids={2},
        )


def test_classify_signals_repairs_one_schema_validation_failure() -> None:
    messages = [make_message(1, "Applying 1 lot in ABC IPO.")]

    def responder(call: int, _system: str, user: str) -> dict[str, Any]:
        if call == 1:
            return {"signals": [_classifier_item(1, decision="APPLY", name=None)]}
        assert "CORRECTION REQUIRED" in user
        return {
            "signals": [
                _classifier_item(1, decision="APPLY", quote="Applying 1 lot in ABC IPO.")
            ]
        }

    fake = RecordingLLM(responder)
    signals = classify_signals(messages, llm_client=fake, settings=make_settings())
    assert len(fake.calls) == 2
    assert "CORRECTION REQUIRED" in fake.calls[1]["user_prompt"]
    assert fake.calls[1]["user_prompt"].startswith(fake.calls[0]["user_prompt"])
    assert [signal.telegram_message_id for signal in signals] == [1]
    assert signals[0].decision == "APPLY"


# ---------------------------------------------------------------------------
# Agent 3 - deterministic quote verification
# ---------------------------------------------------------------------------


def test_normalize_for_quote_match_collapses_case_whitespace_and_punctuation() -> None:
    assert (
        normalize_for_quote_match("  I am applying — for ABC-IPO!!  ")
        == "i am applying for abc ipo"
    )
    assert normalize_for_quote_match("no-apply") == normalize_for_quote_match("NO APPLY")
    assert normalize_for_quote_match("") == ""


def test_quote_verification_accepts_normalized_quotes_and_rejects_fabrications() -> None:
    message = make_message(
        1,
        "Main ABC IPO me apply kar raha hoon, retail 1 lot!",
        parent_context="ABC Technologies SME IPO opens today\n\nGMP is 45",
    )
    assert normalize_for_quote_match("retail 1 lot!") in normalize_for_quote_match(
        message.text
    )
    assert verify_verbatim_quote("main abc ipo me apply kar raha hoon retail 1 lot", message) == "message"
    assert verify_verbatim_quote("ABC Technologies SME IPO opens today", message) == "parent_context"
    assert verify_verbatim_quote("Applying 1 lot in ABC", message) is None
    assert verify_verbatim_quote("XYZ", message) is None
    assert verify_verbatim_quote("!!", message) is None
    assert verify_verbatim_quote("retail 1 lot", make_message(2, "")) is None


def test_quote_cannot_straddle_two_parent_context_sections() -> None:
    message = make_message(
        1,
        "Done",
        parent_context="First parent says apply\n\nSecond parent says avoid",
    )
    assert verify_verbatim_quote("First parent says apply", message) == "parent_context"
    assert verify_verbatim_quote("Second parent says avoid", message) == "parent_context"
    assert verify_verbatim_quote("says apply Second parent says", message) is None
    assert quote_in_text("apply second parent", message.parent_context) is True


# ---------------------------------------------------------------------------
# Agent 3 - mixed deterministic + batched passive audit
# ---------------------------------------------------------------------------


def test_audit_rejects_hallucinated_quotes_before_llm_and_accepts_verified_ones() -> None:
    m1 = make_message(1, "I am applying for ABC IPO – retail 1 lot!", hours=1)
    m2 = make_message(2, "Skipping this IPO, too expensive.", hours=2)
    m3 = make_message(
        3,
        "Applying 1 lot retail",
        hours=3,
        parent_context="ABC Technologies SME IPO opens today\n\nGMP is 45",
    )
    m4 = make_message(
        4, "Done", hours=4, parent_context="ABC IPO application submitted"
    )
    signals = [
        make_signal(1, "APPLY", "i am applying for abc ipo retail 1 lot"),
        make_signal(2, "AVOID", "Skipping this IPO, too expensive!"),
        make_signal(3, "APPLY", "Applying 1 lot retail", name="ABC Technologies"),
        make_signal(
            3,
            "APPLY",
            "ABC Technologies SME IPO opens today",
            name="ABC Technologies",
        ),
        make_signal(1, "AVOID", "I will never apply to this IPO"),  # fabricated
        make_signal(4, "APPLY", "Done"),
        make_signal(2, "APPLY", "I am applying tomorrow"),  # fabricated
    ]

    def responder(_call: int, _system: str, user: str) -> dict[str, Any]:
        candidates = json.loads(user)["candidates"]
        return {
            "verdicts": [
                {
                    "index": item["index"],
                    "verdict": "APPLY",
                    "is_personal_commitment": True,
                    "reason": "Author commits personally.",
                }
                for item in candidates
            ]
        }

    fake = RecordingLLM(responder)
    result = audit_signals(signals, [m1, m2, m3, m4], llm_client=fake, settings=make_settings())

    # Only APPLY signals with verified quotes reach the passive auditor:
    # m1 APPLY, m3 APPLY (text quote), m3 APPLY (parent quote), m4 APPLY.
    assert len(fake.calls) == 1
    candidates = json.loads(fake.calls[0]["user_prompt"])["candidates"]
    assert [c["index"] for c in candidates] == [0, 1, 2, 3]
    assert [c["telegram_message_id"] for c in candidates] == [1, 3, 3, 4]
    assert [c["evidence_source"] for c in candidates] == [
        "message",
        "message",
        "parent_context",
        "message",
    ]

    assert [(a.signal.telegram_message_id, a.signal.decision) for a in result.accepted] == [
        (1, "APPLY"),
        (2, "AVOID"),
        (3, "APPLY"),
        (3, "APPLY"),
        (4, "APPLY"),
    ]
    assert result.accepted[0].evidence_source == "message"
    assert result.accepted[3].evidence_source == "parent_context"
    assert result.accepted[1].auditor_verdict == "QUOTE_VERIFIED"
    assert result.accepted[0].auditor_verdict.startswith("PASSIVE_AUDIT_CONFIRMED")

    assert len(result.rejected) == 2
    assert all(r.hallucination for r in result.rejected)
    assert all(r.auditor_verdict == "HALLUCINATION_REJECTED" for r in result.rejected)
    assert [r.signal.telegram_message_id for r in result.rejected] == [1, 2]
    assert result.signals_rejected == 2
    assert result.hallucinations_blocked == 2


def test_passive_audit_downgrades_and_rejects_misclassified_apply_signals() -> None:
    m1 = make_message(10, "GMP is 45. Subscription 3x. Looks strong.", hours=1)
    m2 = make_message(11, "Will decide tomorrow after subscription data.", hours=2)
    m3 = make_message(12, "Applying 1 lot retail in DEF IPO.", hours=3)
    signals = [
        make_signal(10, "APPLY", "GMP is 45. Subscription 3x. Looks strong.", name="ABC"),
        make_signal(11, "APPLY", "Will decide tomorrow after subscription data.", name="GHI"),
        make_signal(12, "APPLY", "Applying 1 lot retail in DEF IPO.", name="DEF"),
    ]

    def responder(_call: int, system: str, user: str) -> dict[str, Any]:
        assert system == auditor_agent.PASSIVE_AUDIT_SYSTEM_PROMPT
        candidates = json.loads(user)["candidates"]
        assert len(candidates) == 3
        return {
            "verdicts": [
                {
                    "index": 0,
                    "verdict": "NOISE",
                    "is_personal_commitment": False,
                    "reason": "Passive GMP and subscription data only.",
                },
                {
                    "index": 1,
                    "verdict": "WATCH",
                    "is_personal_commitment": False,
                    "reason": "Author is waiting for subscription data.",
                },
                {
                    "index": 2,
                    "verdict": "APPLY",
                    "is_personal_commitment": True,
                    "reason": "Author states they are applying.",
                },
            ]
        }

    fake = RecordingLLM(responder)
    result = audit_signals(signals, [m1, m2, m3], llm_client=fake, settings=make_settings())

    assert len(fake.calls) == 1  # single batched call for all APPLY candidates
    assert [(a.signal.telegram_message_id, a.signal.decision) for a in result.accepted] == [
        (11, "WATCH"),
        (12, "APPLY"),
    ]
    watch_item, apply_item = result.accepted
    assert watch_item.signal.decision == "WATCH"
    assert watch_item.signal.verbatim_evidence_quote == "Will decide tomorrow after subscription data."
    assert watch_item.auditor_verdict.startswith("PASSIVE_AUDIT_DOWNGRADED_TO_WATCH:")
    assert "waiting for subscription" in watch_item.auditor_verdict
    assert apply_item.auditor_verdict.startswith("PASSIVE_AUDIT_CONFIRMED:")

    assert len(result.rejected) == 1
    rejected = result.rejected[0]
    assert rejected.signal.telegram_message_id == 10
    assert rejected.hallucination is False
    assert rejected.auditor_verdict.startswith("PASSIVE_AUDIT_NOISE:")
    assert "GMP" in rejected.reason
    assert result.signals_rejected == 1
    assert result.hallucinations_blocked == 0


def test_passive_audit_contradictory_apply_flag_is_downgraded_to_noise() -> None:
    m1 = make_message(30, "I am thinking about applying maybe.", hours=1)
    fake = RecordingLLM(
        lambda *_: {
            "verdicts": [
                {
                    "index": 0,
                    "verdict": "APPLY",
                    "is_personal_commitment": False,
                    "reason": "Only considering it.",
                }
            ]
        }
    )
    result = audit_signals(
        [make_signal(30, "APPLY", "I am thinking about applying maybe.")],
        [m1],
        llm_client=fake,
        settings=make_settings(),
    )
    assert result.accepted == []
    assert len(result.rejected) == 1
    assert result.rejected[0].auditor_verdict.startswith(
        "PASSIVE_AUDIT_DOWNGRADED_TO_NOISE:"
    )
    assert result.rejected[0].hallucination is False
    assert result.signals_rejected == 1


def test_passive_audit_missing_index_fails_closed() -> None:
    m1 = make_message(40, "Applying 1 lot in AAA IPO.", hours=1)
    m2 = make_message(41, "Applying 1 lot in BBB IPO.", hours=2)
    fake = RecordingLLM(
        lambda *_: {
            "verdicts": [
                {
                    "index": 0,
                    "verdict": "APPLY",
                    "is_personal_commitment": True,
                    "reason": "Clear personal application.",
                }
            ]
        }
    )
    result = audit_signals(
        [
            make_signal(40, "APPLY", "Applying 1 lot in AAA IPO.", name="AAA"),
            make_signal(41, "APPLY", "Applying 1 lot in BBB IPO.", name="BBB"),
        ],
        [m1, m2],
        llm_client=fake,
        settings=make_settings(),
    )
    assert [a.signal.telegram_message_id for a in result.accepted] == [40]
    assert len(result.rejected) == 1
    rejected = result.rejected[0]
    assert rejected.signal.telegram_message_id == 41
    assert rejected.auditor_verdict == "PASSIVE_AUDIT_MISSING_INDEX_FAIL_CLOSED"
    assert rejected.hallucination is False
    assert result.signals_rejected == 1
    assert result.hallucinations_blocked == 0


def test_passive_audit_payload_parser_is_strict() -> None:
    parsed = parse_passive_audit_payload(
        {"verdicts": [{"index": 0, "verdict": "APPLY", "is_personal_commitment": True}]}
    )
    assert parsed[0].verdict == "APPLY"
    parsed_list = parse_passive_audit_payload(
        [{"index": 2, "verdict": "NOISE", "reason": "passive"}]
    )
    assert parsed_list[2].verdict == "NOISE"
    with pytest.raises(auditor_agent.PassiveAuditResponseError):
        parse_passive_audit_payload({"verdicts": "bad"})
    with pytest.raises(auditor_agent.PassiveAuditResponseError):
        parse_passive_audit_payload({"verdicts": [{"index": 0, "verdict": "MAYBE"}]})
    with pytest.raises(auditor_agent.PassiveAuditResponseError):
        parse_passive_audit_payload(["not-an-object"])


def test_passive_audit_normalizes_case_and_repairs_bad_payload() -> None:
    parsed = parse_passive_audit_payload(
        {"verdicts": [{"index": 0, "verdict": " apply ", "is_personal_commitment": True}]}
    )
    assert parsed[0].verdict == "APPLY"

    m1 = make_message(70, "Applying 1 lot in ZZZ IPO.", hours=1)

    def responder(call: int, _system: str, user: str) -> dict[str, Any]:
        if call == 1:
            return {"verdicts": [{"index": 0, "verdict": "MAYBE"}]}
        assert "CORRECTION REQUIRED" in user
        return {
            "verdicts": [
                {
                    "index": 0,
                    "verdict": "APPLY",
                    "is_personal_commitment": True,
                    "reason": "Author applies personally.",
                }
            ]
        }

    fake = RecordingLLM(responder)
    result = audit_signals(
        [make_signal(70, "APPLY", "Applying 1 lot in ZZZ IPO.", name="ZZZ")],
        [m1],
        llm_client=fake,
        settings=make_settings(),
    )
    assert len(fake.calls) == 2
    assert [item.signal.telegram_message_id for item in result.accepted] == [70]
    assert result.rejected == []


@pytest.mark.parametrize(
    "name",
    [
        "Unspecified IPO",
        "Unknown",
        "SME IPOs",
        "All 3 IPO",
        "IPO",
        "Both SME IPO",
        "Unnamed",
        "   ",
        "N/A",
        "All IPOs",
    ],
)
def test_is_generic_ipo_name_detects_placeholders(name: str) -> None:
    assert is_generic_ipo_name(name) is True


@pytest.mark.parametrize(
    "name",
    ["Silver Stone", "ABC Technologies", "TMC Transformers", "Sillverton", "Oyo Hotels"],
)
def test_is_generic_ipo_name_keeps_real_company_names(name: str) -> None:
    assert is_generic_ipo_name(name) is False


def test_generic_ipo_name_is_rejected_before_passive_audit_llm() -> None:
    m1 = make_message(80, "Applying from all accounts in this IPO.", hours=1)
    fake = RecordingLLM(lambda *_: {"verdicts": []})
    result = audit_signals(
        [
            make_signal(
                80,
                "APPLY",
                "Applying from all accounts in this IPO.",
                name="Unspecified IPO",
            )
        ],
        [m1],
        llm_client=fake,
        settings=make_settings(),
    )
    assert fake.calls == []
    assert result.accepted == []
    assert len(result.rejected) == 1
    assert result.rejected[0].hallucination is True
    assert result.rejected[0].auditor_verdict.startswith("HALLUCINATION_REJECTED")
    assert result.signals_rejected == 1


def test_noise_is_ignored_and_non_apply_signals_need_no_llm() -> None:
    m1 = make_message(50, "Skipping this IPO due to valuations.", hours=1)
    result = audit_signals(
        [
            make_signal(50, "NOISE", "this quote does not exist", category=None),
            make_signal(50, "AVOID", "Skipping this IPO due to valuations."),
        ],
        [m1],
        llm_client=None,
        settings=make_settings(),
    )
    assert [(a.signal.decision, a.evidence_source) for a in result.accepted] == [
        ("AVOID", "message")
    ]
    assert result.accepted[0].auditor_verdict == "QUOTE_VERIFIED"
    assert result.rejected == []
    assert result.signals_rejected == 0


def test_hallucinated_apply_never_reaches_passive_audit_llm() -> None:
    m1 = make_message(60, "GMP is 45, listing soon.", hours=1)
    fake = RecordingLLM(lambda *_: {"verdicts": []})
    result = audit_signals(
        [make_signal(60, "APPLY", "I am applying for 5 lots")],
        [m1],
        llm_client=fake,
        settings=make_settings(),
    )
    assert fake.calls == []  # zero-cost deterministic rejection happened first
    assert result.accepted == []
    assert len(result.rejected) == 1
    assert result.rejected[0].auditor_verdict == "HALLUCINATION_REJECTED"
    assert result.hallucinations_blocked == 1


# ---------------------------------------------------------------------------
# Agent 3 - canonicalisation and fuzzy entity matching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_name",
    [
        "ABC Technologies",
        "ABC Technologies IPO",
        "ABC Technologies Ltd.",
        "ABC Technologies Limited",
        "ABC Technologies SME IPO",
        "  abc   technologies  ",
        "ABC Technologies Ltd. IPO",
    ],
)
def test_canonicalize_ipo_name_strips_suffixes(raw_name: str) -> None:
    assert canonicalize_ipo_name(raw_name) == "abc-technologies"


def test_canonicalize_handles_segment_words_ampersand_and_degenerate_names() -> None:
    assert canonicalize_ipo_name("XYZ Main Board IPO") == "xyz"
    assert canonicalize_ipo_name("XYZ Mainboard Limited") == "xyz"
    assert canonicalize_ipo_name("Alpha & Beta SME IPO") == "alpha-and-beta"
    assert canonicalize_ipo_name("IPO Ltd") == "ipo-ltd"  # never an empty slug
    assert canonicalize_ipo_name("") == "unknown-ipo"
    assert clean_ipo_display_name('  "ABC   Tech"  ') == "ABC Tech"
    assert clean_ipo_display_name("") == "Unnamed IPO"


def test_fuzzy_entity_matching_threshold_86() -> None:
    existing = [
        {"canonical_slug": "abc-technologies", "ipo_name": "ABC Technologies"},
        {"canonical_slug": "tata-technologies", "ipo_name": "Tata Technologies"},
    ]
    # Exact canonical slug wins immediately.
    assert match_existing_ipo("ABC Technologies Ltd.", existing) is existing[0]
    assert match_existing_ipo("ABC Technologies SME IPO", existing) is existing[0]
    # rapidfuzz WRatio("abc tech", "abc technologies") == 90 >= 86.
    assert score_existing_ipo("abc-tech", "abc-technologies") == pytest.approx(90.0)
    assert match_existing_ipo("ABC Tech IPO", existing) is existing[0]
    # WRatio("abc", "abc technologies") == 90 as well.
    assert match_existing_ipo("ABC", existing) is existing[0]
    # Unrelated names stay separate.
    assert match_existing_ipo("Zenith Hospitality IPO", existing) is None
    # Threshold is respected when raised above the fuzzy score.
    match, score = find_matching_ipo("ABC Tech", existing, threshold=95.0)
    assert match is None
    assert score == pytest.approx(90.0)
    # Existing ORM-like objects (attribute access) also work.
    simple = type("Row", (), {"canonical_slug": "abc-technologies", "ipo_name": "ABC Technologies"})
    assert match_existing_ipo("ABC Tech Limited", [simple()]) is not None
    assert find_matching_ipo("ABC", []) == (None, 0.0)
