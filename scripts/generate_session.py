#!/usr/bin/env python3
"""Generate a Telethon ``StringSession`` for headless Render ingestion.

Run this ONCE on your laptop from the project root::

    python scripts/generate_session.py

You will be prompted for the Telegram login code (and 2FA password if set).
Only the session string is printed to stdout so you can capture it directly::

    python scripts/generate_session.py > session.txt

Copy the value into ``TELEGRAM_STRING_SESSION`` on Render and delete the file.
Treat the string like a password: it grants full access to that Telegram account.
"""

from __future__ import annotations

import argparse
import asyncio
import os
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


def _parse_credentials(args: argparse.Namespace) -> tuple[int, str]:
    raw_id = args.api_id or os.environ.get("TELEGRAM_API_ID", "")
    api_hash = args.api_hash or os.environ.get("TELEGRAM_API_HASH", "")

    raw_id_text = str(raw_id).strip()
    if not raw_id_text:
        raise SystemExit(
            "TELEGRAM_API_ID is missing. Set it in .env or pass --api-id."
        )
    try:
        api_id = int(raw_id_text)
    except ValueError as exc:
        raise SystemExit(f"Invalid TELEGRAM_API_ID {raw_id_text!r}: must be numeric.") from exc
    if api_id <= 0:
        raise SystemExit("TELEGRAM_API_ID must be a positive integer.")

    api_hash_text = str(api_hash).strip()
    if not api_hash_text:
        raise SystemExit(
            "TELEGRAM_API_HASH is missing. Set it in .env or pass --api-hash."
        )
    return api_id, api_hash_text


async def _create_string_session(api_id: int, api_hash: str) -> str:
    from telethon import TelegramClient
    from telethon.sessions import StringSession

    client = TelegramClient(StringSession(), api_id, api_hash)
    try:
        await client.start()
        me = await client.get_me()
        username = getattr(me, "username", None)
        print(
            f"Signed in as {getattr(me, 'first_name', '') or 'Telegram user'}"
            + (f" (@{username})" if username else "")
            + ". Generating session...",
            file=sys.stderr,
        )
        return client.session.save()
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a Telethon StringSession for TELEGRAM_STRING_SESSION."
    )
    parser.add_argument("--api-id", default="", help="Defaults to TELEGRAM_API_ID.")
    parser.add_argument(
        "--api-hash", default="", help="Defaults to TELEGRAM_API_HASH."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_env()
    args = _build_parser().parse_args(argv)
    api_id, api_hash = _parse_credentials(args)

    print(
        "Telegram will ask for your phone number (international format), the "
        "login code it sends you, and your 2FA password if enabled.",
        file=sys.stderr,
    )
    try:
        session_string = asyncio.run(_create_string_session(api_id, api_hash))
    except KeyboardInterrupt:
        print("\nCancelled before login completed.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"Could not create session: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if not session_string:
        print("Telegram returned an empty session string.", file=sys.stderr)
        return 1

    print(session_string)
    print(
        "Copy the line above into TELEGRAM_STRING_SESSION. Keep it secret.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
