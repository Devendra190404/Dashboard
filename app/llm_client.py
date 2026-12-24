"""OpenAI-compatible free-tier LLM client with throttling and JSON recovery.

Works with Google AI Studio's Gemini OpenAI-compatibility endpoint, Groq, and
OpenRouter by changing ``LLM_BASE_URL`` / ``LLM_MODEL``.  No paid SDK or heavy
ML dependency is required.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import httpx
from openai import OpenAI

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

RETRYABLE_HTTP_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
MAX_BACKOFF_SECONDS = 60.0
MAX_RETRY_AFTER_SECONDS = 300.0


class LLMError(RuntimeError):
    """Base error for LLM failures."""


class LLMConfigurationError(LLMError):
    """Raised when credentials or endpoint settings are missing."""


class LLMResponseFormatError(LLMError):
    """Raised when the model output cannot be parsed as valid JSON."""


class LLMEmptyCompletionError(LLMError):
    """Raised when the provider returns an empty completion."""


def _decode_first_json(text: str) -> Any:
    """Decode the first valid JSON object/array from arbitrary model text."""

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, _end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            return value
    raise LLMResponseFormatError("No valid JSON object or array found in model output")


def extract_json_payload(text: str) -> Any:
    """Parse strict JSON even when a free model wraps it in markdown fences.

    Fallback order:
    1. Direct ``json.loads`` of the stripped response.
    2. Content of the first fenced code block (```` ```json ... ``` ````).
    3. First decodable JSON object/array embedded in surrounding prose.
    """

    if not isinstance(text, str) or not text.strip():
        raise LLMResponseFormatError("Model returned an empty response")

    cleaned = text.replace("\ufeff", "").replace("\u200b", "").strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = re.search(
        r"```(?:json|JSON)?\s*\n?(.*?)```", cleaned, flags=re.DOTALL
    )
    if fence_match:
        fenced = fence_match.group(1).strip()
        try:
            parsed = json.loads(fenced)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
        try:
            return _decode_first_json(fenced)
        except LLMResponseFormatError:
            pass

    try:
        return _decode_first_json(cleaned)
    except LLMResponseFormatError as exc:
        preview = " ".join(cleaned.split())[:300]
        raise LLMResponseFormatError(
            f"Model did not return valid JSON. Preview: {preview!r}"
        ) from exc


def _content_to_text(content: Any) -> str:
    """Normalize OpenAI message content (string or content-part list)."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "status", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        raw = None
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    try:
        seconds = float(raw_str)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw_str)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except Exception:
            return None
    if seconds < 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


class LLMClient:
    """Small JSON-mode wrapper around the OpenAI Python SDK.

    Free-tier safeguards:
    - Global inter-request spacing (``LLM_REQUEST_DELAY_SECONDS``, default 4s)
      so a 15 RPM free key is never hammered.
    - Exponential backoff with optional ``Retry-After`` honoring on HTTP 429,
      5xx, timeout, and connection errors.
    - One automatic format-repair retry when a model wraps JSON in prose or
      trims output; all output still passes strict Pydantic validation later.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        request_delay_seconds: float | None = None,
        max_retries: int | None = None,
        base_backoff_seconds: float | None = None,
        timeout_seconds: float | None = None,
        max_output_tokens: int | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        cfg = settings or get_settings()
        self.api_key = (api_key if api_key is not None else cfg.llm_api_key).strip()
        self.base_url = (base_url if base_url is not None else cfg.llm_base_url).strip()
        self.model = (model if model is not None else cfg.llm_model).strip()
        self.request_delay_seconds = float(
            cfg.llm_request_delay_seconds
            if request_delay_seconds is None
            else request_delay_seconds
        )
        self.max_retries = int(
            cfg.llm_max_retries if max_retries is None else max_retries
        )
        self.base_backoff_seconds = float(
            cfg.llm_base_backoff_seconds
            if base_backoff_seconds is None
            else base_backoff_seconds
        )
        self.timeout_seconds = float(
            cfg.llm_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        self.max_output_tokens = int(
            cfg.llm_max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        )
        self._sleep = sleeper
        self._monotonic = monotonic
        self._last_request_finished_at: float | None = None
        self._sleep_calls: list[float] = []

        if client is not None:
            self._client = client
        else:
            if not self.api_key:
                raise LLMConfigurationError(
                    "LLM_API_KEY is not configured. Add a free Google AI Studio, "
                    "Groq, or OpenRouter key to the environment."
                )
            if not self.base_url or not self.model:
                raise LLMConfigurationError(
                    "LLM_BASE_URL and LLM_MODEL must both be configured."
                )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds, connect=15.0),
                max_retries=0,  # retries are handled explicitly below
            )

    # ------------------------------------------------------------------ public
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        max_format_retries: int = 1,
    ) -> Any:
        """Request a JSON response and return the parsed dict/list.

        Format errors trigger a corrective follow-up message (bounded by
        ``max_format_retries``).  Transport/rate-limit errors are retried with
        exponential backoff inside :meth:`_request_completion`.
        """

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        token_budget = max_tokens or self.max_output_tokens
        last_format_error: LLMResponseFormatError | None = None

        for format_attempt in range(max(0, max_format_retries) + 1):
            raw = self._request_completion(
                messages, temperature=temperature, max_tokens=token_budget
            )
            try:
                return extract_json_payload(raw)
            except LLMResponseFormatError as exc:
                last_format_error = exc
                logger.warning(
                    "LLM JSON parse failed (format attempt %s): %s",
                    format_attempt + 1,
                    exc,
                )
                if format_attempt >= max_format_retries:
                    break
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": raw[:4000]},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was not valid JSON. Return ONLY "
                            "the corrected valid JSON object with no markdown fences, "
                            "no explanations, and no trailing commentary."
                        ),
                    },
                ]

        assert last_format_error is not None
        raise last_format_error

    # --------------------------------------------------------------- internals
    def _throttle(self) -> None:
        if self.request_delay_seconds <= 0:
            return
        if self._last_request_finished_at is None:
            return
        elapsed = self._monotonic() - self._last_request_finished_at
        remaining = self.request_delay_seconds - elapsed
        if remaining > 0:
            self._sleep_calls.append(remaining)
            self._sleep(remaining)

    def _compute_backoff(self, attempt: int, retry_after: float | None) -> float:
        exponential = self.base_backoff_seconds * (2**attempt)
        if retry_after is not None:
            delay = max(exponential, retry_after)
        else:
            delay = exponential
        return min(max(delay, 0.0), MAX_RETRY_AFTER_SECONDS)

    def _request_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        last_error: BaseException | None = None

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise LLMEmptyCompletionError("LLM returned no choices")
                message = getattr(choices[0], "message", None)
                content = _content_to_text(getattr(message, "content", None))
                if not content.strip():
                    raise LLMEmptyCompletionError("LLM returned an empty completion")
                return content
            except Exception as exc:  # noqa: BLE001 - provider SDK raises many types
                last_error = exc
                retryable, retry_after = self._classify_exception(exc)
                if not retryable or attempt >= self.max_retries:
                    if isinstance(exc, LLMError):
                        raise
                    raise LLMError(
                        f"LLM request failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                delay = self._compute_backoff(attempt, retry_after)
                logger.warning(
                    "LLM request failed (%s); retry %s/%s in %.1fs",
                    type(exc).__name__,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                self._sleep_calls.append(delay)
                self._sleep(delay)
            finally:
                self._last_request_finished_at = self._monotonic()

        if isinstance(last_error, LLMError):
            raise last_error
        raise LLMError(f"LLM request failed: {last_error}")

    @staticmethod
    def _classify_exception(exc: BaseException) -> tuple[bool, float | None]:
        if isinstance(exc, LLMEmptyCompletionError):
            return True, None
        status = _extract_status_code(exc)
        if status is not None:
            if status in RETRYABLE_HTTP_STATUSES:
                return True, _extract_retry_after(exc)
            return False, None
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True, None
        name = type(exc).__name__.lower()
        retryable_markers = (
            "ratelimit",
            "timeout",
            "connection",
            "internalserver",
            "serviceunavailable",
            "overloaded",
            "temporary",
        )
        if any(marker in name for marker in retryable_markers):
            return True, _extract_retry_after(exc)
        return False, None


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Factory used by agents and scripts."""

    return LLMClient(settings)
