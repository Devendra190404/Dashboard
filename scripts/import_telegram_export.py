#!/usr/bin/env python3
"""Import a Telegram Desktop JSON export (``result.json``) as a resumable backfill.

The export is processed on your laptop, never uploaded:

1. Raw messages are persisted idempotently (``telegram_message_id`` is unique).
2. Reply chains are reconstructed from ``reply_to_message_id`` so a short reply
   like "Applying 1 lot" inherits the IPO named in its parent.
3. Deterministic non-IPO noise is marked processed immediately (no LLM cost).
4. Remaining messages go through Agents 2, 3 and 4 in batches of 10, with a
   throttle delay between LLM batches and a checkpoint commit after each batch.

If the LLM quota runs out mid-import the run is marked ``PARTIAL``; run the
exact same command again to resume from the first unprocessed message.

Examples::

    python scripts/import_telegram_export.py result.json --limit 200 --delay 5
    python scripts/import_telegram_export.py result.json --limit 200 --delay 5

Exit codes: 0 success, 1 failed, 2 partial (safe to resume), 3 pipeline busy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a resumable IPO extraction backfill over a Telegram Desktop "
            "result.json export."
        )
    )
    parser.add_argument(
        "export_path",
        nargs="?",
        default="result.json",
        help="Path to the Telegram Desktop result.json export (default: result.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of pre-filtered messages to send through Agents 2-4 "
            "in this invocation (default: no cap). Re-run to continue."
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Seconds to sleep between LLM batches for rate-limit safety (default: 5.0).",
    )
    parser.add_argument(
        "--max-chain",
        type=int,
        default=None,
        help=(
            "Maximum reply-chain depth reconstructed from the export "
            "(default: TELEGRAM_REPLY_DEPTH or 4)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.delay < 0:
        parser.error("--delay must be >= 0")
    if args.max_chain is not None and args.max_chain < 1:
        parser.error("--max-chain must be >= 1")

    from app.agents.ingestion_agent import parse_telegram_export_file
    from app.config import get_settings
    from app.orchestrator import PipelineBusyError, run_backfill_pipeline

    max_chain = (
        args.max_chain
        if args.max_chain is not None
        else max(1, int(get_settings().telegram_reply_depth))
    )

    try:
        records = parse_telegram_export_file(args.export_path, max_chain_messages=max_chain)
    except FileNotFoundError as exc:
        print(f"Export file not found: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"Could not read Telegram export: {exc}", file=sys.stderr)
        return 2

    if not records:
        print(
            f"No messages found in {args.export_path}. Is this a Telegram Desktop "
            "'result.json' export (not an HTML export)?",
            file=sys.stderr,
        )
        return 2

    print(
        f"Parsed {len(records)} Telegram messages from {args.export_path}. "
        f"Starting resumable backfill (limit={args.limit}, delay={args.delay}s)...",
        file=sys.stderr,
    )

    try:
        summary = run_backfill_pipeline(
            records,
            limit=args.limit,
            delay_seconds=args.delay,
            trigger_source="backfill",
        )
    except PipelineBusyError as exc:
        print(f"Pipeline busy: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"Backfill could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(summary.model_dump_json(indent=2))

    if summary.status == "SUCCESS":
        print(
            "Backfill complete. Re-run the same command if you used --limit and "
            "want to scan more history.",
            file=sys.stderr,
        )
        return 0
    if summary.status == "PARTIAL":
        print(
            "Backfill PARTIAL: committed batches are saved. Run the same command "
            "again to resume from the first unprocessed message. First error: "
            + (summary.error_message or "").splitlines()[0][:300],
            file=sys.stderr,
        )
        return 2

    print(
        "Backfill FAILED: " + (summary.error_message or "").splitlines()[0][:300],
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
