#!/usr/bin/env python3
"""Run the daily pipeline locally (same Agents 1-4 as the cron endpoint).

Examples::

    python scripts/run_sync.py
    python scripts/run_sync.py --lookback-hours 48

Uses the local SQLite fallback when ``DATABASE_URL`` is unset, or your Neon
database when ``DATABASE_URL`` is configured in ``.env``.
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Telegram -> IPO dashboard pipeline once."
    )
    parser.add_argument(
        "--lookback-hours",
        type=int,
        default=None,
        help=(
            "Fetch messages from the last N hours instead of using the normal "
            "processed-message watermark/bootstrap window."
        ),
    )
    parser.add_argument(
        "--trigger-source",
        default="cli",
        help="Label stored on the pipeline run (default: cli).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.lookback_hours is not None and args.lookback_hours <= 0:
        parser.error("--lookback-hours must be a positive integer")

    from app.orchestrator import PipelineBusyError, run_daily_pipeline

    try:
        summary = run_daily_pipeline(
            trigger_source=args.trigger_source,
            force_lookback_hours=args.lookback_hours,
        )
    except PipelineBusyError as exc:
        print(f"Pipeline busy: {exc}", file=sys.stderr)
        return 2

    print(summary.model_dump_json(indent=2))
    if summary.status == "SUCCESS":
        return 0
    print(f"Pipeline finished with status {summary.status}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
