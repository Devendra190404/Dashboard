"""Tests for scripts/convert_html_export.py (HTML export -> result.json)."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from app.agents.ingestion_agent import parse_telegram_export_file


def _load_converter():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "convert_html_export.py"
    )
    spec = importlib.util.spec_from_file_location(
        "convert_html_export_under_test", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


converter = _load_converter()


PAGE_ONE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>Exported Data</title></head>
<body>
<div class="page_wrap">
 <div class="page_header"><div class="content"><div class="text bold">
Test IPO Channel
 </div></div></div>
 <div class="page_body chat_page"><div class="history">
  <div class="message service" id="message-1"><div class="body details">8 December 2026</div></div>
  <div class="message service" id="message1"><div class="body details">Channel created</div></div>

  <div class="message default clearfix" id="message10">
   <div class="body">
    <div class="pull_right date details" title="08.12.2026 15:30:05 GMT+05:30">15:30</div>
    <div class="from_name">Admin</div>
    <div class="text">
<strong>Applying in ABC IPO</strong> &amp; <em>retail</em> <a href="https://example.test/ipo">https://example.test/ipo</a><br><br>Line 2&nbsp;end
    </div>
    <span class="reactions"><span class="reaction"><span class="emoji">🔥</span><span class="count">3</span></span></span>
   </div>
  </div>

  <div class="message default clearfix joined" id="message11">
   <div class="body">
    <div class="pull_right date details" title="08.12.2026 15:31:00 GMT+05:30">15:31</div>
    <div class="reply_to details">In reply to <a href="#go_to_message10" onclick="return GoToMessage(10)">this message</a></div>
    <div class="text">Applying 1 lot retail</div>
   </div>
  </div>

  <div class="message default clearfix joined" id="message12">
   <div class="body">
    <div class="pull_right date details" title="08.12.2026 15:32:00 GMT+05:30">15:32</div>
    <div class="media_wrap clearfix"><div class="media clearfix pull_left media_photo">
     <div class="title bold">Photo</div>
     <div class="description">Not included, change data exporting settings to download.</div>
    </div></div>
   </div>
  </div>

  <div class="message default clearfix" id="message13">
   <div class="body">
    <div class="pull_right date details" title="08.12.2026 15:33:00 GMT+05:30">15:33</div>
    <div class="from_name">Admin</div>
    <div class="reply_to details">In reply to <a href="messages2.html#go_to_message20">this message</a></div>
    <div class="forwarded body">
     <div class="from_name">Someone Else <span class="date details" title="01.01.2026 10:00:00 GMT+05:30"> 01.01.2026 10:00:00</span></div>
     <div class="text">Forwarded <strong>text</strong> only</div>
    </div>
   </div>
  </div>

  <div class="message default clearfix" id="message-not-a-number"><div class="body"></div></div>
  <div class="message default clearfix" id="message14"><div class="pull_left userpic_wrap"></div></div>
 </div></div>
</div>
</body></html>
"""

PAGE_TWO = """<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body><div class="page_wrap">
 <div class="page_header"><div class="content"><div class="text bold">
Test IPO Channel
 </div></div></div>
 <div class="page_body chat_page"><div class="history">
  <a class="pagination block_link" href="messages.html">Previous messages</a>
  <div class="message service" id="message-2"><div class="body details">9 December 2026</div></div>

  <div class="message default clearfix" id="message20">
   <div class="body">
    <div class="pull_right date details" title="09.12.2026 09:00:00 GMT+05:30">09:00</div>
    <div class="from_name">Admin</div>
    <div class="reply_to details">In reply to <a href="#go_to_message12" onclick="return GoToMessage(12)">this message</a></div>
    <div class="text">Will decide after subscription data</div>
   </div>
  </div>

  <div class="message default clearfix joined" id="message21">
   <div class="body">
    <div class="pull_right date details" title="09.12.2026 09:05:00 GMT+05:30">09:05</div>
    <div class="text">Done</div>
   </div>
  </div>

  <div class="message default clearfix" id="message20">
   <div class="body">
    <div class="pull_right date details" title="09.12.2026 09:00:00 GMT+05:30">09:00</div>
    <div class="from_name">Admin</div>
    <div class="text">Duplicate copy of message 20 must be ignored</div>
   </div>
  </div>
 </div></div>
</div></body></html>
"""


def _write_export(tmp_path: Path, pages: dict[str, str] | None = None) -> Path:
    export_dir = tmp_path / "ChatExport_test"
    export_dir.mkdir()
    for name, html in (
        pages or {"messages.html": PAGE_ONE, "messages2.html": PAGE_TWO}
    ).items():
        (export_dir / name).write_text(html, encoding="utf-8")
    return export_dir


def test_convert_html_export_extracts_fields_and_merges_pages(tmp_path: Path) -> None:
    export_dir = _write_export(tmp_path)
    payload, stats = converter.convert_html_export(export_dir)

    assert payload["name"] == "Test IPO Channel"
    items = payload["messages"]
    assert [item["id"] for item in items] == [10, 11, 12, 13, 20, 21]

    first = items[0]
    assert first["type"] == "message"
    assert first["from"] == "Admin"
    assert first["date"] == "2026-12-08T15:30:05+05:30"
    assert int(first["date_unixtime"]) == int(
        datetime(2026, 12, 8, 10, 0, 5, tzinfo=timezone.utc).timestamp()
    )
    # Formatting flattened, entities decoded, <br> -> newline, nbsp preserved.
    assert first["text"] == (
        "Applying in ABC IPO & retail https://example.test/ipo\n\nLine 2\xa0end"
    )
    assert "reply_to_message_id" not in first

    # Joined message inherits sender and resolves an anchor reply.
    reply = items[1]
    assert reply["from"] == "Admin"
    assert reply["reply_to_message_id"] == 10
    assert reply["text"] == "Applying 1 lot retail"

    # Media-only message is kept with empty text (pre-filter skips it for free).
    media_only = items[2]
    assert media_only["from"] == "Admin"
    assert media_only["text"] == ""

    # Forwarded body text is used; cross-page reply href is understood.
    forwarded = items[3]
    assert forwarded["from"] == "Admin"
    assert forwarded["text"] == "Forwarded text only"
    assert forwarded["reply_to_message_id"] == 20

    page_two_first = items[4]
    assert page_two_first["reply_to_message_id"] == 12
    assert page_two_first["date"] == "2026-12-09T09:00:00+05:30"
    # The duplicate ID 20 from page two was ignored in favour of page one's copy.
    assert page_two_first["text"] == "Will decide after subscription data"
    assert items[5] == {
        "id": 21,
        "type": "message",
        "date": "2026-12-09T09:05:00+05:30",
        "date_unixtime": items[5]["date_unixtime"],
        "from": "Admin",  # joined message inherits the previous sender on the page
        "text": "Done",
    }

    assert stats["pages"] == 2
    assert stats["channel_name"] == "Test IPO Channel"
    assert stats["messages"] == 6
    assert stats["messages_with_text"] == 5
    assert stats["media_only_messages"] == 1
    assert stats["replies"] == 3
    assert stats["first_message_id"] == 10
    assert stats["last_message_id"] == 21
    assert stats["service_skipped"] == 3
    assert stats["malformed_skipped"] == 2
    assert stats["duplicates_skipped"] == 1


def test_html_conversion_is_consumable_by_the_export_parser(tmp_path: Path) -> None:
    export_dir = _write_export(tmp_path)
    output = tmp_path / "result.json"
    exit_code = converter.main([str(export_dir), "-o", str(output)])
    assert exit_code == 0
    assert output.is_file()

    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["name"] == "Test IPO Channel"

    records = parse_telegram_export_file(output, max_chain_messages=3)
    assert [record.telegram_message_id for record in records] == [10, 11, 12, 13, 20, 21]
    by_id = {record.telegram_message_id: record for record in records}

    # 15:30:05 IST == 10:00:05 UTC.
    assert by_id[10].posted_at_utc == datetime(2026, 12, 8, 10, 0, 5, tzinfo=timezone.utc)
    assert by_id[10].reply_to_msg_id is None
    assert by_id[10].parent_context is None
    assert by_id[10].text.startswith("Applying in ABC IPO & retail")

    assert by_id[11].reply_to_msg_id == 10
    assert by_id[11].text == "Applying 1 lot retail"
    assert by_id[11].parent_context == by_id[10].text

    assert by_id[12].text == ""
    assert by_id[12].parent_context is None
    assert by_id[20].reply_to_msg_id == 12
    assert by_id[20].parent_context is None  # media-only parent has no text
    assert by_id[21].text == "Done"


def test_html_conversion_accepts_single_file_and_name_override(tmp_path: Path) -> None:
    export_dir = _write_export(tmp_path, {"messages.html": PAGE_ONE})
    payload, stats = converter.convert_html_export(
        export_dir / "messages.html", name_override="Custom Name"
    )
    assert payload["name"] == "Custom Name"
    assert stats["channel_name"] == "Custom Name"
    assert [item["id"] for item in payload["messages"]] == [10, 11, 12, 13]


def test_html_conversion_discovers_pages_numerically_and_ignores_other_files(
    tmp_path: Path,
) -> None:
    export_dir = _write_export(tmp_path, {"messages.html": PAGE_ONE})
    (export_dir / "messages10.html").write_text(PAGE_TWO, encoding="utf-8")
    (export_dir / "other.html").write_text("<html></html>", encoding="utf-8")
    pages = converter.discover_export_pages(export_dir)
    assert [page.name for page in pages] == ["messages.html", "messages10.html"]

    payload, stats = converter.convert_html_export(export_dir)
    assert stats["pages"] == 2
    assert [item["id"] for item in payload["messages"]] == [10, 11, 12, 13, 20, 21]


def _write_single(tmp_path: Path, html: str, name: str = "messages.html") -> Path:
    path = tmp_path / name
    path.write_text(html, encoding="utf-8")
    return path


def test_html_conversion_rejects_non_export_and_missing_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(FileNotFoundError):
        converter.discover_export_pages(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        converter.discover_export_pages(empty_dir)

    not_export = _write_single(tmp_path, "<html><body><p>Hello</p></body></html>")
    with pytest.raises(ValueError, match="history"):
        converter.convert_html_export(not_export)

    no_messages = _write_single(
        tmp_path,
        '<html><body><div class="history"><div class="message service" id="message1">'
        '<div class="body details">x</div></div></div></body></html>',
        "empty_messages.html",
    )
    with pytest.raises(ValueError, match="No Telegram messages"):
        converter.convert_html_export(no_messages)

    assert converter.main([str(tmp_path / "missing")]) == 1
    assert "Could not convert HTML export" in capsys.readouterr().err


def test_html_conversion_rejects_bad_date_title(tmp_path: Path) -> None:
    html = PAGE_ONE.replace(
        'title="08.12.2026 15:30:05 GMT+05:30"', 'title="not a date"', 1
    )
    path = _write_single(tmp_path, html)
    with pytest.raises(ValueError, match="unexpected date title"):
        converter.convert_html_export(path)


def test_html_conversion_parser_defaults(tmp_path: Path) -> None:
    parser = converter.build_parser()
    args = parser.parse_args(["export_dir"])
    assert args.export_path == "export_dir"
    assert args.output is None
    assert args.name is None
    assert converter.default_output_path("export_dir") == Path("result.json")
