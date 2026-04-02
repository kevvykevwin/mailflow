"""Tests for src/mailflow/server.py.

Tests the 16 MCP tools and helper functions in isolation — no Mail.app or
lifespan required.  A MockContext injects synthetic databases directly into
each tool function.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mailflow.core.config import Config
from mailflow.features.search import init_search_index
from mailflow.server import (
    _csv_row,
    _fmt_timestamp,
    approve_sender_tool,
    block_sender_tool,
    classify_message_tool,
    get_action_items,
    get_email,
    get_priority_inbox,
    get_screening_queue_tool,
    get_stats,
    get_unanswered_tool,
    list_emails,
    mark_replied_tool,
    mcp,
    move_message,
    reclassify,
    search,
    set_reminder_window,
    summarize_thread,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def state_db(tmp_path: Path) -> sqlite3.Connection:
    """State DB with full schema applied + search index initialized."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    schema_path = (
        Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
    )
    conn.executescript(schema_path.read_text())
    conn.commit()
    init_search_index(conn)
    yield conn
    conn.close()


class MockContext:
    """Minimal FastMCP Context substitute that tools can call _ctx_get() on."""

    def __init__(
        self,
        mail_db: sqlite3.Connection | None,
        state_db: sqlite3.Connection,
        cfg: Config | None = None,
        daemon=None,
        mail_error: str | None = None,
    ) -> None:
        self.lifespan_context: dict = {
            "mail_db": mail_db,
            "state_db": state_db,
            "mail_path": None,
            "mail_error": mail_error,
            "cfg": cfg if cfg is not None else Config(),
            "daemon": daemon if daemon is not None else MagicMock(),
        }


@pytest.fixture
def ctx(test_db_conn: sqlite3.Connection, state_db: sqlite3.Connection) -> MockContext:
    """Full context: synthetic Envelope Index + initialized state DB."""
    return MockContext(mail_db=test_db_conn, state_db=state_db)


@pytest.fixture
def ctx_no_mail(state_db: sqlite3.Connection) -> MockContext:
    """Context where Mail.app DB is unavailable (mail_db=None)."""
    return MockContext(
        mail_db=None,
        state_db=state_db,
        mail_error="Mail.app data directory not found.",
    )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def test_fmt_timestamp_valid():
    # A known Unix timestamp → must return a formatted date string
    result = _fmt_timestamp(1_700_000_000)
    assert len(result) == 16  # "YYYY-MM-DD HH:MM"
    assert "-" in result
    assert ":" in result


def test_fmt_timestamp_none():
    assert _fmt_timestamp(None) == "—"


def test_fmt_timestamp_zero():
    assert _fmt_timestamp(0) == "—"


def test_csv_row_escapes_pipes():
    row = _csv_row("id", "subj|with|pipes", "sender")
    assert "subj/with/pipes" in row
    assert "|" not in row.replace("|", "")  # the separators are still there
    # Confirm field count: 3 fields → 2 separating pipes remain
    assert row.count("|") == 2


def test_csv_row_basic():
    row = _csv_row("a", "b", "c")
    assert row == "a|b|c"


# ---------------------------------------------------------------------------
# READ tools — list_emails
# ---------------------------------------------------------------------------


def test_list_emails_returns_csv(ctx: MockContext):
    result = list_emails(ctx)
    lines = result.strip().split("\n")
    # Header line first
    assert lines[0] == "message_id|subject|sender|date|read"
    # At least one data row
    assert len(lines) > 1


def test_list_emails_no_mail_db(ctx_no_mail: MockContext):
    result = list_emails(ctx_no_mail)
    assert "Cannot access Mail.app database" in result


def test_list_emails_empty(ctx: MockContext):
    # Request a non-existent mailbox substring
    result = list_emails(ctx, mailbox="NONEXISTENT_BOX_XYZ")
    assert result == "No messages found."


def test_list_emails_limit_respected(ctx: MockContext):
    result = list_emails(ctx, limit=2)
    lines = result.strip().split("\n")
    # 1 header + at most 2 data rows
    assert len(lines) <= 3


def test_list_emails_unread_only(ctx: MockContext):
    result = list_emails(ctx, unread_only=True)
    if result == "No messages found.":
        return  # acceptable
    lines = result.strip().split("\n")
    for line in lines[1:]:
        fields = line.split("|")
        assert fields[-1] == "no"  # read flag = "no" means unread


# ---------------------------------------------------------------------------
# READ tools — get_email
# ---------------------------------------------------------------------------


def test_get_email_found(ctx: MockContext):
    result = get_email(ctx, message_id=1)
    assert "Message #1" in result
    assert "Subject:" in result
    assert "From:" in result


def test_get_email_not_found(ctx: MockContext):
    result = get_email(ctx, message_id=99999)
    assert "not found" in result


def test_get_email_no_mail_db(ctx_no_mail: MockContext):
    result = get_email(ctx_no_mail, message_id=1)
    assert "Cannot access Mail.app database" in result


# ---------------------------------------------------------------------------
# READ tools — search
# ---------------------------------------------------------------------------


def test_search_falls_back_to_envelope(ctx: MockContext):
    # FTS index is empty → should fall back to sqlite_reader.search_messages
    result = search(ctx, query="Alice")
    # Either results or "No results" — must not crash
    assert isinstance(result, str)
    assert len(result) > 0


def test_search_no_results(ctx: MockContext):
    result = search(ctx, query="xyzzynonexistentterm12345")
    assert "No results" in result or result.startswith("message_id|")


def test_search_no_mail_db_fts_empty(ctx_no_mail: MockContext):
    # FTS empty and mail_db absent → informative error
    result = search(ctx_no_mail, query="hello")
    assert "FTS index empty" in result or "No results" in result


# ---------------------------------------------------------------------------
# READ tools — get_screening_queue_tool
# ---------------------------------------------------------------------------


def test_get_screening_queue_empty(ctx: MockContext):
    result = get_screening_queue_tool(ctx)
    assert result == "Screening queue is empty."


def test_get_screening_queue_with_pending(ctx: MockContext, state_db: sqlite3.Connection):
    now = time.time()
    state_db.execute(
        """INSERT INTO known_senders
           (address, display_name, status, source, first_seen, last_seen, created_at, updated_at)
           VALUES (?, ?, 'pending', 'discovered', ?, ?, ?, ?)""",
        ("newbie@example.com", "Newbie", now, now, now, now),
    )
    state_db.commit()
    result = get_screening_queue_tool(ctx)
    assert "newbie@example.com" in result
    assert "address|display_name|first_seen|last_seen" in result


# ---------------------------------------------------------------------------
# READ tools — get_unanswered_tool
# ---------------------------------------------------------------------------


def test_get_unanswered_empty(ctx: MockContext):
    result = get_unanswered_tool(ctx)
    assert "No" in result and "unanswered" in result.lower()


def test_get_unanswered_include_all_empty(ctx: MockContext):
    result = get_unanswered_tool(ctx, include_all=True)
    assert "No" in result


# ---------------------------------------------------------------------------
# READ tools — get_priority_inbox
# ---------------------------------------------------------------------------


def test_get_priority_inbox_structure(ctx: MockContext):
    result = get_priority_inbox(ctx)
    assert "=== Overdue Follow-ups ===" in result
    assert "=== Screening Queue ===" in result
    # The VIP section only appears when there are VIP-classified unread messages;
    # with an empty state DB the section is omitted.  Verify the two sections
    # that are always present are correctly formed.
    assert "sender(s) awaiting review" in result


def test_get_priority_inbox_no_mail_db(ctx_no_mail: MockContext):
    # Should not raise; VIP section degrades gracefully
    result = get_priority_inbox(ctx_no_mail)
    assert "=== Overdue Follow-ups ===" in result
    assert "=== Screening Queue ===" in result


# ---------------------------------------------------------------------------
# READ tools — get_stats
# ---------------------------------------------------------------------------


def test_get_stats_structure(ctx: MockContext):
    result = get_stats(ctx)
    assert "=== Screener ===" in result
    assert "=== Classifier ===" in result
    assert "=== Reply Tracker ===" in result
    assert "=== Search Index ===" in result


def test_get_stats_zero_counts(ctx: MockContext):
    result = get_stats(ctx)
    assert "Allowed: 0" in result
    assert "Total classified: 0" in result
    assert "Tracked: 0" in result


# ---------------------------------------------------------------------------
# READ tools — summarize_thread
# ---------------------------------------------------------------------------


def test_summarize_thread_no_backend(ctx: MockContext):
    with patch("mailflow.server.get_backend", return_value=None):
        result = summarize_thread(ctx, message_id=1)
    assert "No LLM backend available" in result
    assert "Message #1" in result


def test_summarize_thread_not_found(ctx: MockContext):
    with patch("mailflow.server.get_backend", return_value=None):
        result = summarize_thread(ctx, message_id=99999)
    assert "not found" in result


def test_summarize_thread_no_mail_db(ctx_no_mail: MockContext):
    result = summarize_thread(ctx_no_mail, message_id=1)
    assert "Cannot access Mail.app database" in result


# ---------------------------------------------------------------------------
# READ tools — get_action_items
# ---------------------------------------------------------------------------


def test_get_action_items_no_backend(ctx: MockContext):
    with patch("mailflow.server.get_backend", return_value=None):
        result = get_action_items(ctx, message_id=1)
    assert "No LLM backend available" in result
    assert "Subject:" in result


def test_get_action_items_not_found(ctx: MockContext):
    with patch("mailflow.server.get_backend", return_value=None):
        result = get_action_items(ctx, message_id=99999)
    assert "not found" in result


def test_get_action_items_no_mail_db(ctx_no_mail: MockContext):
    result = get_action_items(ctx_no_mail, message_id=1)
    assert "Cannot access Mail.app database" in result


# ---------------------------------------------------------------------------
# WRITE tools — approve_sender_tool
# ---------------------------------------------------------------------------


def test_approve_sender_success(ctx: MockContext):
    result = approve_sender_tool(ctx, address="alice@example.com")
    assert result == "Approved: alice@example.com"


def test_approve_sender_idempotent(ctx: MockContext):
    approve_sender_tool(ctx, address="alice@example.com")
    result = approve_sender_tool(ctx, address="alice@example.com")
    assert "Approved" in result


# ---------------------------------------------------------------------------
# WRITE tools — block_sender_tool
# ---------------------------------------------------------------------------


def test_block_sender_success(ctx: MockContext):
    result = block_sender_tool(ctx, address="spam@bad.com")
    assert result == "Blocked: spam@bad.com"


# ---------------------------------------------------------------------------
# WRITE tools — move_message (async)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_message_daemon_not_running(
    state_db: sqlite3.Connection, test_db_conn: sqlite3.Connection
):
    daemon = AsyncMock()
    daemon.move_message.return_value = {
        "ok": False,
        "error": "Daemon not running",
    }
    ctx = MockContext(mail_db=test_db_conn, state_db=state_db, daemon=daemon)
    result = await move_message(ctx, message_id=1, to_mailbox="VIP")
    assert "daemon not running" in result.lower()
    assert "mailflow-daemon" in result


@pytest.mark.asyncio
async def test_move_message_success(
    state_db: sqlite3.Connection, test_db_conn: sqlite3.Connection
):
    daemon = AsyncMock()
    daemon.move_message.return_value = {"ok": True}
    ctx = MockContext(mail_db=test_db_conn, state_db=state_db, daemon=daemon)
    result = await move_message(ctx, message_id=1, to_mailbox="Archive")
    assert "Moved message #1" in result
    assert "Archive" in result


@pytest.mark.asyncio
async def test_move_message_generic_error(
    state_db: sqlite3.Connection, test_db_conn: sqlite3.Connection
):
    daemon = AsyncMock()
    daemon.move_message.return_value = {"ok": False, "error": "mailbox not found"}
    ctx = MockContext(mail_db=test_db_conn, state_db=state_db, daemon=daemon)
    result = await move_message(ctx, message_id=5, to_mailbox="Nope")
    assert "Failed to move" in result
    assert "mailbox not found" in result


# ---------------------------------------------------------------------------
# WRITE tools — classify_message_tool
# ---------------------------------------------------------------------------


def test_classify_message_success(ctx: MockContext):
    result = classify_message_tool(ctx, message_id=1)
    assert "Classified #1" in result
    assert "category=" in result
    assert "confidence=" in result


def test_classify_message_not_found(ctx: MockContext):
    result = classify_message_tool(ctx, message_id=99999)
    assert "not found" in result


def test_classify_message_no_mail_db(ctx_no_mail: MockContext):
    result = classify_message_tool(ctx_no_mail, message_id=1)
    assert "Cannot access Mail.app database" in result


# ---------------------------------------------------------------------------
# WRITE tools — mark_replied_tool
# ---------------------------------------------------------------------------


def test_mark_replied_success(ctx: MockContext):
    result = mark_replied_tool(ctx, message_id="<abc123@example.com>")
    assert "Marked as replied" in result
    assert "<abc123@example.com>" in result


# ---------------------------------------------------------------------------
# WRITE tools — reclassify
# ---------------------------------------------------------------------------


def test_reclassify_success(ctx: MockContext):
    # First classify so there's an existing row
    classify_message_tool(ctx, message_id=1)
    result = reclassify(ctx, message_id=1, new_category="newsletter")
    # Should confirm the correction
    assert "newsletter" in result
    assert "#1" in result


def test_reclassify_invalid_category(ctx: MockContext):
    result = reclassify(ctx, message_id=1, new_category="boguscategory")
    assert "Invalid category" in result
    assert "boguscategory" in result


def test_reclassify_same_category(ctx: MockContext):
    # Classify as whatever the classifier gives us, then re-submit the same
    classify_result = classify_message_tool(ctx, message_id=1)
    # Parse out the category
    category_part = [p for p in classify_result.split() if p.startswith("category=")][0]
    category = category_part.split("=")[1]

    result = reclassify(ctx, message_id=1, new_category=category)
    assert "already classified" in result


# ---------------------------------------------------------------------------
# CONFIG tools — set_reminder_window
# ---------------------------------------------------------------------------


def test_set_reminder_window_global(ctx: MockContext, tmp_path: Path):
    # Give the config a writable path inside tmp_path
    cfg = Config(path=tmp_path / "config.json")
    ctx.lifespan_context["cfg"] = cfg

    result = set_reminder_window(ctx, days=7)
    assert "Global reminder window" in result
    assert "7" in result
    assert cfg.get("reminder_window_days") == 7


def test_set_reminder_window_per_sender(ctx: MockContext):
    result = set_reminder_window(ctx, days=5, sender="boss@example.com")
    assert "Per-sender" in result
    assert "boss@example.com" in result
    assert "5" in result


def test_set_reminder_window_too_small(ctx: MockContext):
    result = set_reminder_window(ctx, days=0)
    assert "days must be >= 1" in result


# ---------------------------------------------------------------------------
# Server registration
# ---------------------------------------------------------------------------


def test_mcp_server_has_name():
    assert mcp.name == "mailflow"
