"""Tests for src/mailflow/core/sqlite_reader.py.

All tests use the synthetic Envelope Index created by tests/fixtures/create_test_db.py
and exposed via the conftest fixtures `test_db` and `test_db_conn`.
No real Mail.app installation is required.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mailflow.core.sqlite_reader import (
    discover_accounts,
    discover_mail_path,
    get_message,
    get_sender_stats,
    list_mailboxes,
    list_messages,
    open_envelope_index,
    search_messages,
)


# ---------------------------------------------------------------------------
# discover_mail_path — basic smoke test (no real Mail needed)
# ---------------------------------------------------------------------------


def test_discover_mail_path_raises_when_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """discover_mail_path should raise FileNotFoundError when no V{9,10,11} exists."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(FileNotFoundError):
        discover_mail_path()


def test_discover_mail_path_returns_first_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """discover_mail_path should return V11 when it exists."""
    mail_base = tmp_path / "Library" / "Mail"
    v11 = mail_base / "V11"
    v11.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    result = discover_mail_path()
    assert result == v11


# ---------------------------------------------------------------------------
# open_envelope_index
# ---------------------------------------------------------------------------


def test_open_envelope_index_returns_connection(test_db: Path):
    """open_envelope_index should open the DB and return a connection."""
    # The test_db fixture creates the file at tmp_path / "Envelope Index",
    # which is exactly what open_envelope_index expects under mail_path /
    # "MailData" / "Envelope Index".  We build the fake mail_path manually.
    mail_path = test_db.parent / "mail_root"
    mail_data = mail_path / "MailData"
    mail_data.mkdir(parents=True)
    # Symlink so the reader finds it in the right place
    (mail_data / "Envelope Index").symlink_to(test_db)
    conn = open_envelope_index(mail_path)
    assert conn is not None
    conn.close()


def test_open_envelope_index_raises_when_missing(tmp_path: Path):
    """open_envelope_index should raise FileNotFoundError for non-existent DB."""
    with pytest.raises(FileNotFoundError):
        open_envelope_index(tmp_path / "nonexistent_mail_root")


# ---------------------------------------------------------------------------
# list_mailboxes
# ---------------------------------------------------------------------------


def test_list_mailboxes_returns_correct_count(test_db_conn):
    """list_mailboxes should return one row per mailbox in the seed data (2)."""
    result = list_mailboxes(test_db_conn)
    assert len(result) == 2


def test_list_mailboxes_keys(test_db_conn):
    """Each mailbox dict must include the expected keys."""
    result = list_mailboxes(test_db_conn)
    for mb in result:
        assert "mailbox_id" in mb
        assert "url" in mb
        assert "total_count" in mb
        assert "unread_count" in mb


def test_list_mailboxes_unread_count(test_db_conn):
    """INBOX should report the correct number of unread messages."""
    result = list_mailboxes(test_db_conn)
    inbox = next(mb for mb in result if "INBOX" in mb["url"])
    # Seed data: messages 1, 4, 5, 9, 10 are unread and in INBOX (flags=0)
    assert inbox["unread_count"] == 5


def test_list_mailboxes_sent_is_all_read(test_db_conn):
    """Sent mailbox should have 0 unread messages."""
    result = list_mailboxes(test_db_conn)
    sent = next(mb for mb in result if "Sent" in mb["url"])
    assert sent["unread_count"] == 0


# ---------------------------------------------------------------------------
# list_messages
# ---------------------------------------------------------------------------


def test_list_messages_default_returns_all(test_db_conn):
    """Default call should return all 10 seeded messages."""
    result = list_messages(test_db_conn)
    assert len(result) == 10


def test_list_messages_ordered_by_date_received_desc(test_db_conn):
    """Messages should arrive newest-first."""
    result = list_messages(test_db_conn)
    dates = [r["date_received"] for r in result]
    assert dates == sorted(dates, reverse=True)


def test_list_messages_unread_only(test_db_conn):
    """unread_only=True should return only messages with flags bit-0 unset."""
    result = list_messages(test_db_conn, unread_only=True)
    assert len(result) > 0
    for msg in result:
        assert msg["is_read"] is False


def test_list_messages_read_only_count(test_db_conn):
    """Unread count in list_messages should match list_mailboxes unread_count."""
    unread = list_messages(test_db_conn, unread_only=True)
    # 5 unread in INBOX + 0 in Sent = 5 total
    assert len(unread) == 5


def test_list_messages_mailbox_filter_inbox(test_db_conn):
    """Filtering by 'INBOX' should return only inbox messages."""
    result = list_messages(test_db_conn, mailbox="INBOX")
    assert len(result) == 8  # 8 messages in INBOX in seed data
    for msg in result:
        assert "INBOX" in msg["mailbox_url"]


def test_list_messages_mailbox_filter_sent(test_db_conn):
    """Filtering by 'Sent' should return only sent messages."""
    result = list_messages(test_db_conn, mailbox="Sent")
    assert len(result) == 2
    for msg in result:
        assert "Sent" in msg["mailbox_url"]


def test_list_messages_limit(test_db_conn):
    """limit parameter must cap the number of returned rows."""
    result = list_messages(test_db_conn, limit=3)
    assert len(result) == 3


def test_list_messages_offset(test_db_conn):
    """offset should skip the leading rows."""
    all_msgs = list_messages(test_db_conn)
    offset_msgs = list_messages(test_db_conn, offset=2)
    # The first item of offset_msgs should match index-2 of all_msgs
    assert offset_msgs[0]["message_id"] == all_msgs[2]["message_id"]


def test_list_messages_is_read_is_bool(test_db_conn):
    """is_read field should be a Python bool, not an int."""
    result = list_messages(test_db_conn)
    for msg in result:
        assert isinstance(msg["is_read"], bool)


# ---------------------------------------------------------------------------
# get_message
# ---------------------------------------------------------------------------


def test_get_message_found(test_db_conn):
    """get_message should return a fully populated dict for an existing ID."""
    msg = get_message(test_db_conn, 1)
    assert msg is not None
    assert msg["message_id"] == 1
    assert msg["subject"] == "Hello from Alice"
    assert msg["sender_address"] == "alice@example.com"
    assert msg["sender_name"] == "Alice Smith"
    assert msg["is_read"] is False
    assert "recipients" in msg
    assert isinstance(msg["recipients"], list)
    assert "thread_id" in msg


def test_get_message_recipients_populated(test_db_conn):
    """Recipients list should be non-empty for messages with known recipients."""
    msg = get_message(test_db_conn, 1)
    assert msg is not None
    assert len(msg["recipients"]) >= 1
    # The recipient record for msg 1 is address_id=5 (me@example.com), type=to
    to_recipients = [r for r in msg["recipients"] if r["type"] == "to"]
    assert len(to_recipients) >= 1


def test_get_message_recipient_with_cc(test_db_conn):
    """Message 4 has a cc recipient — verify it appears correctly."""
    msg = get_message(test_db_conn, 4)
    assert msg is not None
    cc_recipients = [r for r in msg["recipients"] if r["type"] == "cc"]
    assert len(cc_recipients) == 1
    assert cc_recipients[0]["address"] == "alice@example.com"


def test_get_message_not_found(test_db_conn):
    """get_message should return None for a non-existent message ID."""
    assert get_message(test_db_conn, 99999) is None


def test_get_message_thread_id(test_db_conn):
    """get_message should include conversation_id as thread_id."""
    msg = get_message(test_db_conn, 1)
    assert msg is not None
    assert msg["thread_id"] == 101  # seed data: message 1 has conversation_id=101


def test_get_message_flags_present(test_db_conn):
    """get_message should expose the raw flags bitmask."""
    msg = get_message(test_db_conn, 1)
    assert msg is not None
    assert "flags" in msg
    assert isinstance(msg["flags"], int)


# ---------------------------------------------------------------------------
# search_messages
# ---------------------------------------------------------------------------


def test_search_messages_by_subject(test_db_conn):
    """Searching 'Alice' should match subjects containing that word."""
    result = search_messages(test_db_conn, "Alice")
    assert len(result) > 0
    matched_subjects = [r["subject"] for r in result]
    assert any("Alice" in s for s in matched_subjects)


def test_search_messages_by_sender_address(test_db_conn):
    """Searching by email address substring should find messages from that sender."""
    result = search_messages(test_db_conn, "newsletter@weekly.com")
    assert len(result) == 1
    assert result[0]["sender_address"] == "newsletter@weekly.com"


def test_search_messages_by_sender_name(test_db_conn):
    """Searching by display name should also match."""
    result = search_messages(test_db_conn, "Charlie")
    assert len(result) > 0
    for msg in result:
        assert msg["sender_address"] == "charlie@example.com"


def test_search_messages_empty_query(test_db_conn):
    """Empty or whitespace-only query should return empty list."""
    assert search_messages(test_db_conn, "") == []
    assert search_messages(test_db_conn, "   ") == []


def test_search_messages_no_match(test_db_conn):
    """Query that matches nothing should return empty list."""
    result = search_messages(test_db_conn, "xyzzy_no_match_99")
    assert result == []


def test_search_messages_limit(test_db_conn):
    """limit parameter is respected in search results."""
    # 'example.com' appears in many addresses; limit to 2
    result = search_messages(test_db_conn, "example.com", limit=2)
    assert len(result) <= 2


def test_search_messages_mailbox_filter(test_db_conn):
    """mailbox filter should restrict search to that mailbox."""
    result = search_messages(test_db_conn, "example.com", mailbox="Sent")
    for msg in result:
        assert "Sent" in msg["mailbox_url"]


# ---------------------------------------------------------------------------
# get_sender_stats
# ---------------------------------------------------------------------------


def test_get_sender_stats_known_sender(test_db_conn):
    """get_sender_stats returns correct counts for alice@example.com."""
    stats = get_sender_stats(test_db_conn, "alice@example.com")
    # Messages 1, 7, 10 are from alice — 3 total
    assert stats["address"] == "alice@example.com"
    assert stats["message_count"] == 3
    # Messages 1 and 10 are unread (flags=0), message 7 is read (flags=1)
    assert stats["unread_count"] == 2


def test_get_sender_stats_reply_rate(test_db_conn):
    """Reply rate should be non-zero for a sender we replied to."""
    # alice has conversation_id=101 (msg1); we sent msg2 in Sent with same conv_id
    stats = get_sender_stats(test_db_conn, "alice@example.com")
    assert stats["replied_count"] >= 1
    assert stats["reply_rate"] > 0.0


def test_get_sender_stats_mailboxes_list(test_db_conn):
    """mailboxes list should include the mailbox URL where messages were received."""
    stats = get_sender_stats(test_db_conn, "alice@example.com")
    assert len(stats["mailboxes"]) >= 1
    assert any("INBOX" in url for url in stats["mailboxes"])


def test_get_sender_stats_timestamps(test_db_conn):
    """first_seen and last_seen should be populated for known senders."""
    stats = get_sender_stats(test_db_conn, "alice@example.com")
    assert stats["first_seen"] is not None
    assert stats["last_seen"] is not None
    assert stats["last_seen"] >= stats["first_seen"]


def test_get_sender_stats_unknown_sender(test_db_conn):
    """Unknown sender returns zeroed-out stats dict."""
    stats = get_sender_stats(test_db_conn, "nobody@nowhere.example")
    assert stats["message_count"] == 0
    assert stats["unread_count"] == 0
    assert stats["reply_rate"] == 0.0
    assert stats["mailboxes"] == []
    assert stats["first_seen"] is None
    assert stats["last_seen"] is None


def test_get_sender_stats_case_insensitive(test_db_conn):
    """Address lookup must be case-insensitive."""
    lower = get_sender_stats(test_db_conn, "alice@example.com")
    upper = get_sender_stats(test_db_conn, "ALICE@EXAMPLE.COM")
    assert lower["message_count"] == upper["message_count"]


# ---------------------------------------------------------------------------
# Empty database — all functions return graceful empty results
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_db_conn(tmp_path: Path):
    """Yield a connection to an empty in-memory DB with no tables."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def test_empty_database_list_mailboxes(empty_db_conn):
    assert list_mailboxes(empty_db_conn) == []


def test_empty_database_list_messages(empty_db_conn):
    assert list_messages(empty_db_conn) == []


def test_empty_database_get_message(empty_db_conn):
    assert get_message(empty_db_conn, 1) is None


def test_empty_database_search_messages(empty_db_conn):
    assert search_messages(empty_db_conn, "anything") == []


def test_empty_database_sender_stats(empty_db_conn):
    stats = get_sender_stats(empty_db_conn, "test@example.com")
    assert stats["message_count"] == 0


# ---------------------------------------------------------------------------
# discover_accounts
# ---------------------------------------------------------------------------


def test_discover_accounts_returns_list(tmp_path: Path):
    """discover_accounts returns a list even on an empty directory."""
    mail_path = tmp_path / "V11"
    mail_path.mkdir()
    result = discover_accounts(mail_path)
    assert isinstance(result, list)


def test_discover_accounts_finds_account_dirs(tmp_path: Path):
    """discover_accounts returns entries for non-MailData subdirectories."""
    mail_path = tmp_path / "V11"
    mail_path.mkdir()
    (mail_path / "MailData").mkdir()
    (mail_path / "IMAP-user@imap.example.com").mkdir()
    result = discover_accounts(mail_path)
    assert len(result) == 1
    assert result[0]["name"] == "IMAP-user@imap.example.com"


def test_discover_accounts_counts_emlx(tmp_path: Path):
    """discover_accounts counts .emlx files recursively."""
    mail_path = tmp_path / "V11"
    account_dir = mail_path / "IMAP-test@example.com" / "INBOX.mbox" / "Messages"
    account_dir.mkdir(parents=True)
    (account_dir / "1.emlx").write_text("fake")
    (account_dir / "2.emlx").write_text("fake")
    result = discover_accounts(mail_path)
    assert result[0]["emlx_count"] == 2
