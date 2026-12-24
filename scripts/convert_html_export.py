#!/usr/bin/env python3
"""Convert a Telegram Desktop HTML export into a ``result.json``-style export.

Telegram Desktop can export a chat as HTML (``messages.html``, ``messages2.html``,
...).  The IPO dashboard's resumable backfill (``scripts/import_telegram_export.py``)
and Telethon ingestion path consume the JSON export format instead.  This script
rebuilds that JSON locally from the HTML pages, without uploading anything:

    python scripts/convert_html_export.py "..\\ChatExport_2026-12-23" -o result.json

It extracts, for every real message (service events such as date separators,
pins and joins are skipped):

- ``id``                 numeric Telegram message ID (``message123`` -> 123)
- ``date`` / ``date_unixtime``  from the ``DD.MM.YYYY HH:MM:SS GMT+05:30`` title
- ``from``               sender name (``joined`` messages inherit the previous one)
- ``reply_to_message_id`` when the message replies to another message
- ``text``               plain text with emoji preserved, ``<br>`` -> newline,
                         formatting tags flattened (links keep their visible text)

Multi-page exports are merged, de-duplicated by message ID and sorted
chronologically.  Media-only messages (photos without captions, voice notes,
polls, ...) are kept with ``"text": ""`` so the pipeline's deterministic
pre-filter marks them processed at zero LLM cost, exactly like a native JSON
export.  No third-party dependencies are required.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterator

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_PAGE_FILE_RE = re.compile(r"^messages(\d*)\.html$", re.IGNORECASE)
_MESSAGE_ID_RE = re.compile(r"^message(\d+)$")
_DATE_TITLE_RE = re.compile(
    r"^(\d{2})\.(\d{2})\.(\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT([+-])(\d{2}):(\d{2})$"
)
_REPLY_HREF_RE = re.compile(r"go_to_message(\d+)")
_REPLY_ONCLICK_RE = re.compile(r"GoToMessage\((\d+)\)")


# ---------------------------------------------------------------------------
# Minimal HTML DOM (stdlib only)
# ---------------------------------------------------------------------------


class _Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: dict[str, str] | None = None) -> None:
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[_Node | str] = []


class _DOMBuilder(HTMLParser):
    """Build a lightweight element tree from well-formed Telegram HTML pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("document")
        self._stack: list[_Node] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _Node(tag, {key: value or "" for key, value in attrs})
        self._stack[-1].children.append(node)
        if tag not in _VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _Node(tag, {key: value or "" for key, value in attrs})
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index].tag == tag:
                del self._stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if data:
            self._stack[-1].children.append(data)


def _classes(node: _Node) -> set[str]:
    return set(node.attrs.get("class", "").split())


def _walk(node: _Node) -> Iterator[_Node]:
    yield node
    for child in node.children:
        if isinstance(child, _Node):
            yield from _walk(child)


def _find_all(node: _Node, predicate: Callable[[_Node], bool]) -> list[_Node]:
    return [item for item in _walk(node) if predicate(item)]


def _first(node: _Node, predicate: Callable[[_Node], bool]) -> _Node | None:
    for item in _walk(node):
        if predicate(item):
            return item
    return None


def _direct_child(
    node: _Node,
    *,
    tag: str,
    required: set[str] | frozenset[str] = frozenset(),
    excluded: set[str] | frozenset[str] = frozenset(),
) -> _Node | None:
    for child in node.children:
        if not isinstance(child, _Node) or child.tag != tag:
            continue
        tokens = _classes(child)
        if required <= tokens and not (excluded & tokens):
            return child
    return None


def _collect_text(node: _Node) -> str:
    """Flatten formatting tags to plain text; ``<br>`` becomes a newline."""

    parts: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            parts.append(child)
        elif child.tag == "br":
            parts.append("\n")
        elif child.tag in {"script", "style"}:
            continue
        else:
            parts.append(_collect_text(child))
    return "".join(parts)


def _clean_text(raw: str) -> str:
    """Drop only the export's surrounding indentation; keep inner spacing."""

    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------


def _parse_date_title(title: str, *, message_id: int) -> tuple[str, str]:
    """Return ``(local ISO datetime with offset, unix seconds as string)``."""

    match = _DATE_TITLE_RE.match(title.strip())
    if match is None:
        raise ValueError(
            f"Message {message_id} has an unexpected date title {title!r}; "
            "expected 'DD.MM.YYYY HH:MM:SS GMT+HH:MM'."
        )
    day, month, year, hour, minute, second = (int(match.group(i)) for i in range(1, 7))
    sign = 1 if match.group(7) == "+" else -1
    offset = timezone(
        timedelta(hours=int(match.group(8)), minutes=int(match.group(9))) * sign
    )
    try:
        local = datetime(year, month, day, hour, minute, second, tzinfo=offset)
    except ValueError as exc:
        raise ValueError(
            f"Message {message_id} has an invalid date title {title!r}: {exc}"
        ) from exc
    return local.isoformat(), str(int(local.timestamp()))


def _extract_reply_target(reply_div: _Node | None) -> int | None:
    if reply_div is None:
        return None
    for anchor in _find_all(reply_div, lambda node: node.tag == "a"):
        href_match = _REPLY_HREF_RE.search(anchor.attrs.get("href", ""))
        if href_match is not None:
            return int(href_match.group(1))
        onclick_match = _REPLY_ONCLICK_RE.search(anchor.attrs.get("onclick", ""))
        if onclick_match is not None:
            return int(onclick_match.group(1))
    return None


def _extract_channel_name(dom: _Node) -> str | None:
    header = _first(dom, lambda node: "page_header" in _classes(node))
    if header is None:
        return None
    text_div = _first(
        header, lambda node: node.tag == "div" and "text" in _classes(node)
    )
    if text_div is None:
        return None
    name = " ".join(_collect_text(text_div).split())
    return name or None


def _parse_document(
    document: str, *, source: str
) -> tuple[list[dict[str, Any]], str | None, dict[str, int]]:
    """Extract message dicts + header name + counters from one HTML page."""

    builder = _DOMBuilder()
    builder.feed(document)
    builder.close()
    dom = builder.root

    channel_name = _extract_channel_name(dom)
    history = _first(dom, lambda node: node.tag == "div" and "history" in _classes(node))
    if history is None:
        raise ValueError(
            f"{source}: no Telegram 'history' container found. "
            "Is this a Telegram Desktop HTML export?"
        )

    counters = {"service_skipped": 0, "malformed_skipped": 0}
    messages: list[dict[str, Any]] = []
    current_from = channel_name or ""

    for node in history.children:
        if not isinstance(node, _Node) or node.tag != "div":
            continue
        tokens = _classes(node)
        if "message" not in tokens:
            continue
        if "service" in tokens or "default" not in tokens:
            counters["service_skipped"] += 1
            continue

        id_match = _MESSAGE_ID_RE.match(node.attrs.get("id", ""))
        if id_match is None:
            counters["malformed_skipped"] += 1
            continue
        message_id = int(id_match.group(1))

        body = _direct_child(node, tag="div", required={"body"})
        if body is None:
            counters["malformed_skipped"] += 1
            continue

        date_div = _direct_child(
            body, tag="div", required={"pull_right", "date"}
        )
        if date_div is None or not date_div.attrs.get("title"):
            raise ValueError(f"{source}: message {message_id} has no date title.")
        date_iso, date_unix = _parse_date_title(
            date_div.attrs["title"], message_id=message_id
        )

        # "joined" messages omit the sender and reuse the previous sender.
        from_div = _direct_child(body, tag="div", required={"from_name"})
        if from_div is not None:
            sender = " ".join(_collect_text(from_div).split())
            if sender:
                current_from = sender
        sender = current_from or channel_name or ""

        # The text block is either a direct child (normal messages) or inside a
        # forwarded body; reply headers, media metadata and reactions never carry
        # the "text" class.
        text_div = _first(
            body, lambda item: item.tag == "div" and "text" in _classes(item)
        )
        text = _clean_text(_collect_text(text_div)) if text_div is not None else ""

        reply_div = _direct_child(body, tag="div", required={"reply_to"})
        reply_to = _extract_reply_target(reply_div)

        item: dict[str, Any] = {
            "id": message_id,
            "type": "message",
            "date": date_iso,
            "date_unixtime": date_unix,
            "from": sender,
            "text": text,
        }
        if reply_to is not None:
            item["reply_to_message_id"] = reply_to
        messages.append(item)

    return messages, channel_name, counters


# ---------------------------------------------------------------------------
# Export discovery + conversion
# ---------------------------------------------------------------------------


def _page_sort_key(path: Path) -> tuple[int, str]:
    match = _PAGE_FILE_RE.match(path.name)
    if match is None:
        return (10**9, path.name.lower())
    number = int(match.group(1)) if match.group(1) else 1
    return (number, path.name.lower())


def discover_export_pages(export_path: str | Path) -> list[Path]:
    """Return the HTML page(s) of an export directory or a single HTML file."""

    path = Path(export_path)
    if path.is_dir():
        pages = sorted(
            (item for item in path.iterdir() if item.is_file() and _PAGE_FILE_RE.match(item.name)),
            key=_page_sort_key,
        )
        if not pages:
            raise FileNotFoundError(
                f"No 'messages.html' / 'messages2.html' pages found in {path}"
            )
        return pages
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"Export path not found: {path}")


def convert_html_export(
    export_path: str | Path, *, name_override: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert an HTML export to a JSON-export payload plus summary stats."""

    pages = discover_export_pages(export_path)
    channel_name: str | None = None
    totals = {"service_skipped": 0, "malformed_skipped": 0, "duplicates_skipped": 0}
    seen_ids: set[int] = set()
    items: list[dict[str, Any]] = []

    for page in pages:
        document = page.read_text(encoding="utf-8-sig")
        messages, page_name, counters = _parse_document(document, source=page.name)
        if channel_name is None and page_name:
            channel_name = page_name
        for key, value in counters.items():
            totals[key] += value
        for item in messages:
            message_id = int(item["id"])
            if message_id in seen_ids:
                totals["duplicates_skipped"] += 1
                continue
            seen_ids.add(message_id)
            items.append(item)

    if not items:
        raise ValueError(
            f"No Telegram messages found in {export_path}. "
            "Is this a Telegram Desktop HTML export?"
        )

    items.sort(key=lambda item: int(item["id"]))
    resolved_name = (name_override or channel_name or "Telegram Export").strip()
    payload: dict[str, Any] = {"name": resolved_name, "messages": items}

    text_count = sum(1 for item in items if item["text"])
    stats: dict[str, Any] = {
        "pages": len(pages),
        "channel_name": resolved_name,
        "messages": len(items),
        "messages_with_text": text_count,
        "media_only_messages": len(items) - text_count,
        "replies": sum(1 for item in items if "reply_to_message_id" in item),
        "first_message_id": int(items[0]["id"]),
        "last_message_id": int(items[-1]["id"]),
        **totals,
    }
    return payload, stats


def default_output_path(export_path: str | Path) -> Path:
    """``result.json`` in the current directory (matches the backfill CLI)."""

    _ = export_path
    return Path("result.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Telegram Desktop HTML export (messages.html, messages2.html, ...) "
            "into a single result.json understood by scripts/import_telegram_export.py."
        )
    )
    parser.add_argument(
        "export_path",
        help="Export directory (containing messages.html) or a single messages*.html file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSON path (default: result.json in the current directory).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Override the channel name (default: channel title from the HTML header).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = Path(args.output) if args.output else default_output_path(args.export_path)

    try:
        payload, stats = convert_html_export(args.export_path, name_override=args.name)
    except (FileNotFoundError, ValueError, OSError, UnicodeDecodeError) as exc:
        print(f"Could not convert HTML export: {exc}", file=sys.stderr)
        return 1

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except OSError as exc:
        print(f"Could not write {output_path}: {exc}", file=sys.stderr)
        return 1

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Converted {stats['messages']} messages from {stats['pages']} HTML page(s).")
    print(f"  Channel:            {stats['channel_name']}")
    print(f"  Message IDs:        {stats['first_message_id']} .. {stats['last_message_id']}")
    print(f"  With text:          {stats['messages_with_text']}")
    print(f"  Media-only/empty:   {stats['media_only_messages']}")
    print(f"  Replies linked:     {stats['replies']}")
    print(
        "  Skipped:            "
        f"{stats['service_skipped']} service events, "
        f"{stats['duplicates_skipped']} duplicate IDs, "
        f"{stats['malformed_skipped']} malformed"
    )
    print(f"Wrote {output_path.resolve()} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
