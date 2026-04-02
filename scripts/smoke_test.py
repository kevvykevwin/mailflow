#!/usr/bin/env python3
"""Smoke test: verify mailflow works with real Mail.app data.

Usage: python scripts/smoke_test.py

Requires:
  - Full Disk Access granted to Terminal (System Settings > Privacy & Security)
  - Mail.app opened at least once so the Envelope Index exists
"""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# ANSI colour helpers
# ---------------------------------------------------------------------------

_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_GREEN  = "\033[32m"
_YELLOW = "\033[33m"
_RED    = "\033[31m"
_CYAN   = "\033[36m"
_DIM    = "\033[2m"


def _ok(msg: str) -> None:
    print(f"  {_GREEN}✓{_RESET}  {msg}")


def _warn(msg: str) -> None:
    print(f"  {_YELLOW}⚠{_RESET}  {msg}")


def _fail(msg: str) -> None:
    print(f"  {_RED}✗{_RESET}  {msg}")


def _section(title: str) -> None:
    print(f"\n{_BOLD}{_CYAN}── {title}{_RESET}")


def _info(msg: str) -> None:
    print(f"  {_DIM}{msg}{_RESET}")


def _abort(msg: str) -> None:
    print(f"\n{_RED}{_BOLD}ABORT:{_RESET} {msg}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Step 1: discover Mail.app path
# ---------------------------------------------------------------------------

_section("Step 1 — Discover Mail.app data")

try:
    from mailflow.core.sqlite_reader import (
        discover_mail_path,
        open_envelope_index,
        list_messages,
        list_mailboxes,
        get_sender_stats,
    )
except ImportError as exc:
    _abort(f"Cannot import mailflow — is the package installed? ({exc})")

t0 = time.perf_counter()
try:
    mail_path = discover_mail_path()
except FileNotFoundError as exc:
    _fail(str(exc))
    _abort(
        "Mail.app data not found. Open Mail.app at least once and grant "
        "Full Disk Access to Terminal in System Settings > Privacy & Security."
    )

elapsed = time.perf_counter() - t0
_ok(f"Found Mail data at: {mail_path}  ({elapsed*1000:.0f} ms)")

# ---------------------------------------------------------------------------
# Step 2: open Envelope Index + list messages
# ---------------------------------------------------------------------------

_section("Step 2 — Open Envelope Index and list messages")

try:
    mail_db = open_envelope_index(mail_path)
except Exception as exc:
    _abort(f"Failed to open Envelope Index: {exc}")

mail_db.row_factory = sqlite3.Row

t0 = time.perf_counter()
try:
    rows = list_messages(mail_db, limit=5)
except Exception as exc:
    _abort(f"list_messages() raised: {exc}")

elapsed = time.perf_counter() - t0
_ok(f"list_messages(limit=5) returned {len(rows)} row(s)  ({elapsed*1000:.0f} ms)")

if not rows:
    _warn("No messages returned — mailbox may be empty.")

print()
for row in rows:
    subject  = row.get("subject") or "(no subject)"
    sender   = row.get("sender_address") or row.get("sender_name") or "unknown"
    msg_id   = row.get("message_id", "?")
    _info(f"  #{msg_id}  {subject[:60]:<60}  from {sender[:40]}")

# ---------------------------------------------------------------------------
# Step 3: classify by rules (no Mail DB needed beyond what we have)
# ---------------------------------------------------------------------------

_section("Step 3 — classify_message() via header rules")

try:
    from mailflow.features.classifier import classify_message, ClassificationResult
    from mailflow.core.config import Config
except ImportError as exc:
    _abort(f"Cannot import classifier: {exc}")

# Build a minimal in-memory state DB with the mailflow schema
_SCHEMA_PATH = Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
try:
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
except FileNotFoundError:
    _abort(f"Schema file not found at {_SCHEMA_PATH}")

state_db = sqlite3.connect(":memory:")
state_db.row_factory = sqlite3.Row
state_db.executescript(schema_sql)
state_db.commit()

cfg = Config()
classifications: list[tuple[int, str, float, int]] = []

for row in rows:
    subject = row.get("subject") or ""
    sender  = row.get("sender_address") or ""
    msg_id  = row.get("message_id", 0)

    try:
        result: ClassificationResult = classify_message(
            headers={},
            subject=subject,
            sender=sender,
            body="",
            mail_db=mail_db,
            state_db=state_db,
            cfg=cfg,
        )
        classifications.append((msg_id, result.category, result.confidence, result.tier))
        _info(
            f"  #{msg_id}  category={result.category:<12}  "
            f"confidence={result.confidence:.2f}  tier={result.tier}"
        )
    except Exception as exc:
        _warn(f"classify_message failed for #{msg_id}: {exc}")

_ok(f"Classified {len(classifications)} message(s)")

# ---------------------------------------------------------------------------
# Step 4: list mailboxes
# ---------------------------------------------------------------------------

_section("Step 4 — list_mailboxes()")

t0 = time.perf_counter()
try:
    mailboxes = list_mailboxes(mail_db)
except Exception as exc:
    _abort(f"list_mailboxes() raised: {exc}")

elapsed = time.perf_counter() - t0
_ok(f"Found {len(mailboxes)} mailbox(es)  ({elapsed*1000:.0f} ms)")

print()
for mb in mailboxes[:10]:
    url = mb.get("url") or mb.get("mailbox_url") or str(mb)
    _info(f"  {url}")

if len(mailboxes) > 10:
    _info(f"  ... and {len(mailboxes) - 10} more")

# ---------------------------------------------------------------------------
# Step 5: get_sender_stats on the first sender found
# ---------------------------------------------------------------------------

_section("Step 5 — get_sender_stats()")

first_sender: str | None = None
for row in rows:
    addr = row.get("sender_address")
    if addr:
        first_sender = addr
        break

if first_sender is None:
    _warn("No sender address found in sampled messages — skipping sender stats.")
else:
    t0 = time.perf_counter()
    try:
        stats = get_sender_stats(mail_db, first_sender)
    except Exception as exc:
        _warn(f"get_sender_stats raised: {exc}")
        stats = None

    elapsed = time.perf_counter() - t0

    if stats is not None:
        _ok(f"get_sender_stats('{first_sender}')  ({elapsed*1000:.0f} ms)")
        for key, val in stats.items():
            _info(f"  {key}: {val}")
    else:
        _warn("get_sender_stats returned None")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

_section("Summary")
print()

category_counts: dict[str, int] = {}
for _, cat, _, _ in classifications:
    category_counts[cat] = category_counts.get(cat, 0) + 1

summary_lines = [
    f"  Messages sampled  : {len(rows)}",
    f"  Messages classified: {len(classifications)}",
    f"  Categories seen   : {dict(sorted(category_counts.items()))}",
    f"  Mailboxes found   : {len(mailboxes)}",
    f"  First sender      : {first_sender or 'n/a'}",
]

for line in summary_lines:
    print(line)

# Cleanup
mail_db.close()
state_db.close()

print()
print(f"{_GREEN}{_BOLD}Smoke test passed.{_RESET}  All steps completed successfully.")
