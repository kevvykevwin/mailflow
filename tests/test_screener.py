"""Tests for src/mailflow/features/screener.py.

All tests run against a synthetic SQLite state DB and a synthetic Mail
Envelope Index — no Mail.app installation required.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from mailflow.features.screener import (
    ScreenResult,
    approve_sender,
    block_sender,
    extract_list_id,
    get_screener_stats,
    get_screening_queue,
    get_sender_status,
    is_known_sender,
    normalize_address,
    screen_message,
    seed_known_senders,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def state_db(tmp_path):
    """Create the mailflow state schema and yield an open connection."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    schema_path = Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
    conn.executescript(schema_path.read_text())
    conn.commit()
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Address normalization (12 tests)
# ---------------------------------------------------------------------------


def test_normalize_basic():
    assert normalize_address("  Alice@Example.COM  ") == "alice@example.com"


def test_normalize_gmail_plus_alias():
    assert normalize_address("user+tag@gmail.com") == "user@gmail.com"


def test_normalize_gmail_dots():
    assert normalize_address("j.o.h.n@gmail.com") == "john@gmail.com"


def test_normalize_gmail_plus_and_dots():
    assert normalize_address("j.o.h.n+tag@gmail.com") == "john@gmail.com"


def test_normalize_googlemail():
    assert normalize_address("j.a.n.e+news@googlemail.com") == "jane@googlemail.com"


def test_normalize_non_gmail_keeps_dots():
    # Dots are significant for non-Gmail providers
    assert normalize_address("j.o.h.n@example.com") == "j.o.h.n@example.com"


def test_normalize_non_gmail_keeps_plus():
    # Plus is significant for non-Gmail providers
    assert normalize_address("user+tag@example.com") == "user+tag@example.com"


def test_normalize_empty():
    assert normalize_address("") == ""


def test_normalize_no_at():
    assert normalize_address("notanemail") == ""


def test_normalize_multiple_at():
    assert normalize_address("a@b@c.com") == ""


def test_normalize_whitespace_only():
    assert normalize_address("   ") == ""


def test_normalize_empty_local_or_domain():
    assert normalize_address("@domain.com") == ""
    assert normalize_address("user@") == ""


# ---------------------------------------------------------------------------
# List-Id extraction (5 tests)
# ---------------------------------------------------------------------------


def test_extract_list_id_with_angle_brackets():
    headers = {"List-Id": "<list.example.com>"}
    assert extract_list_id(headers) == "list.example.com"


def test_extract_list_id_with_name():
    headers = {"List-Id": "Example List <list.example.com>"}
    assert extract_list_id(headers) == "list.example.com"


def test_extract_list_id_raw_value():
    # No angle brackets — return the raw stripped value
    headers = {"List-Id": "list.example.com"}
    assert extract_list_id(headers) == "list.example.com"


def test_extract_list_id_missing():
    assert extract_list_id({}) is None
    assert extract_list_id({"Subject": "Hello"}) is None


def test_extract_list_id_case_insensitive():
    # Both capitalizations must work
    assert extract_list_id({"List-Id": "<a.b.com>"}) == "a.b.com"
    assert extract_list_id({"list-id": "<a.b.com>"}) == "a.b.com"


# ---------------------------------------------------------------------------
# DB operations (10 tests)
# ---------------------------------------------------------------------------


def test_is_known_sender_allowed(state_db):
    approve_sender(state_db, "alice@example.com")
    assert is_known_sender(state_db, "alice@example.com") is True


def test_is_known_sender_blocked(state_db):
    block_sender(state_db, "spam@example.com")
    # Blocked is NOT "known" in the allowed sense
    assert is_known_sender(state_db, "spam@example.com") is False


def test_is_known_sender_unknown(state_db):
    assert is_known_sender(state_db, "ghost@example.com") is False


def test_approve_sender(state_db):
    approve_sender(state_db, "bob@example.com", display_name="Bob")
    assert get_sender_status(state_db, "bob@example.com") == "allowed"


def test_block_sender(state_db):
    block_sender(state_db, "badactor@example.com")
    assert get_sender_status(state_db, "badactor@example.com") == "blocked"


def test_approve_updates_blocked_to_allowed(state_db):
    block_sender(state_db, "reconsider@example.com")
    assert get_sender_status(state_db, "reconsider@example.com") == "blocked"
    approve_sender(state_db, "reconsider@example.com")
    assert get_sender_status(state_db, "reconsider@example.com") == "allowed"


def test_get_screening_queue_empty(state_db):
    result = get_screening_queue(state_db)
    assert result == []


def test_get_screening_queue_returns_pending(state_db):
    # Insert one pending and one allowed — only pending should appear in queue
    now = time.time()
    state_db.execute(
        """INSERT INTO known_senders
           (address, display_name, status, source, first_seen, last_seen, created_at, updated_at)
           VALUES (?, ?, 'pending', 'discovered', ?, ?, ?, ?)""",
        ("pending@example.com", None, now, now, now, now),
    )
    state_db.commit()
    approve_sender(state_db, "allowed@example.com")

    queue = get_screening_queue(state_db)
    addresses = [row["address"] for row in queue]
    assert "pending@example.com" in addresses
    assert "allowed@example.com" not in addresses


def test_get_screener_stats(state_db):
    approve_sender(state_db, "a1@example.com")
    approve_sender(state_db, "a2@example.com")
    block_sender(state_db, "b1@example.com")

    now = time.time()
    state_db.execute(
        """INSERT INTO known_senders
           (address, display_name, status, source, first_seen, last_seen, created_at, updated_at)
           VALUES (?, NULL, 'pending', 'discovered', ?, ?, ?, ?)""",
        ("p1@example.com", now, now, now, now),
    )
    state_db.commit()

    stats = get_screener_stats(state_db)
    assert stats["allowed"] == 2
    assert stats["blocked"] == 1
    assert stats["pending"] == 1
    assert stats["total"] == 4


def test_approve_normalizes_address(state_db):
    # Address with Gmail alias and mixed case must be stored normalized
    approve_sender(state_db, "User+Tag@Gmail.com")
    assert get_sender_status(state_db, "user@gmail.com") == "allowed"
    # The raw form should not produce a separate row
    assert get_sender_status(state_db, "User+Tag@Gmail.com") == "allowed"


# ---------------------------------------------------------------------------
# Seeding from Mail Envelope Index (4 tests)
# ---------------------------------------------------------------------------


def test_seed_known_senders_adds_from_sent(state_db, test_db_conn):
    """Addresses in Sent mailbox recipients are seeded as allowed."""
    count = seed_known_senders(state_db, test_db_conn)
    assert count > 0
    # alice@example.com was a recipient of a Sent message in the test DB
    assert get_sender_status(state_db, "alice@example.com") == "allowed"


def test_seed_known_senders_returns_count(state_db, test_db_conn):
    count = seed_known_senders(state_db, test_db_conn)
    assert isinstance(count, int)
    assert count > 0


def test_seed_known_senders_respects_blocked(state_db, test_db_conn):
    """A pre-blocked sender is not overridden to allowed by seeding."""
    block_sender(state_db, "alice@example.com")
    seed_known_senders(state_db, test_db_conn)
    # Should remain blocked — seed never overrides an explicit block
    assert get_sender_status(state_db, "alice@example.com") == "blocked"


def test_seed_known_senders_idempotent(state_db, test_db_conn):
    """Running seed twice does not duplicate entries."""
    count1 = seed_known_senders(state_db, test_db_conn)
    count2 = seed_known_senders(state_db, test_db_conn)
    # Second run adds zero new rows
    assert count2 == 0
    # But all senders are still allowed
    assert get_sender_status(state_db, "alice@example.com") == "allowed"


# ---------------------------------------------------------------------------
# screen_message (8 tests)
# ---------------------------------------------------------------------------


def test_screen_noreply_skips(state_db):
    result = screen_message(state_db, "noreply@example.com", {})
    assert result.action == "skip"
    assert result.is_new_sender is False


def test_screen_mailing_list_skips(state_db):
    headers = {"List-Id": "<news.example.com>"}
    result = screen_message(state_db, "sender@example.com", headers)
    assert result.action == "skip"
    assert result.is_mailing_list is True
    assert result.list_id == "news.example.com"


def test_screen_known_allowed(state_db):
    approve_sender(state_db, "trusted@example.com")
    result = screen_message(state_db, "trusted@example.com", {})
    assert result.action == "allow"
    assert result.sender_status == "allowed"


def test_screen_known_blocked(state_db):
    block_sender(state_db, "blocked@example.com")
    result = screen_message(state_db, "blocked@example.com", {})
    assert result.action == "block"
    assert result.sender_status == "blocked"


def test_screen_new_sender(state_db):
    result = screen_message(state_db, "brand_new@example.com", {})
    assert result.action == "screen"
    # Sender is now present in the DB as pending
    assert get_sender_status(state_db, "brand_new@example.com") == "pending"


def test_screen_new_sender_is_new(state_db):
    result = screen_message(state_db, "first_time@example.com", {})
    assert result.is_new_sender is True


def test_screen_pending_sender_again(state_db):
    # First encounter
    screen_message(state_db, "repeat@example.com", {})
    # Second encounter — same pending sender
    result = screen_message(state_db, "repeat@example.com", {})
    assert result.action == "screen"
    assert result.is_new_sender is False


def test_screen_invalid_address(state_db):
    result = screen_message(state_db, "", {})
    assert result.action == "skip"
    result2 = screen_message(state_db, "notanemail", {})
    assert result2.action == "skip"
