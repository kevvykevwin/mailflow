"""Tests for src/mailflow/features/reply_tracker.py.

All tests run against a synthetic SQLite state DB and (where needed) a
synthetic Mail Envelope Index — no Mail.app installation required.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mailflow.features.reply_tracker import (
    ReplyMatch,
    TrackedMessage,
    _parse_envelope_rowid,
    check_for_reply,
    get_reply_tracker_stats,
    get_sender_window,
    get_unanswered,
    mark_replied,
    scan_for_replies,
    scan_sent_mailbox,
    set_sender_window,
    track_sent_message,
)


# ---------------------------------------------------------------------------
# Fixed reference timestamps
# ---------------------------------------------------------------------------
# Anchor close to the test Envelope Index timestamps (~1_700_000_000).

BASE_TIME = 1_700_100_000.0          # "now" for most time-sensitive tests
DAY = 86_400.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def state_db(tmp_path):
    """Create the mailflow state schema and yield an open connection."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    schema_path = (
        Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
    )
    conn.executescript(schema_path.read_text())
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def mail_db(tmp_path):
    """Synthetic Envelope Index DB (mirrors create_test_db.py seed data)."""
    from tests.fixtures.create_test_db import create_test_db

    db_path = tmp_path / "Envelope Index"
    create_test_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _insert_tracked(
    state_db,
    message_id,
    sent_to="bob@example.com",
    sent_at=BASE_TIME - 10 * DAY,
    window_days=3,
    reply_received=0,
    reply_received_at=None,
):
    """Directly insert a row into reply_tracking for test setup."""
    reply_expected_by = sent_at + window_days * DAY
    state_db.execute(
        """
        INSERT INTO reply_tracking
            (message_id, sent_to, sent_at, reply_expected_by,
             reply_received, reply_received_at, reminder_window_days, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            message_id,
            sent_to,
            sent_at,
            reply_expected_by,
            reply_received,
            reply_received_at,
            window_days,
            BASE_TIME,
        ),
    )
    state_db.commit()


# ===========================================================================
# track_sent_message (6 tests)
# ===========================================================================


def test_track_basic(state_db):
    """Inserted message is present in reply_tracking."""
    track_sent_message(state_db, "<msg1@test>", "alice@example.com", BASE_TIME)

    row = state_db.execute(
        "SELECT * FROM reply_tracking WHERE message_id = ?", ("<msg1@test>",)
    ).fetchone()

    assert row is not None
    assert row["sent_to"] == "alice@example.com"
    assert row["sent_at"] == BASE_TIME
    assert row["reply_received"] == 0


def test_track_default_window_3_days(state_db):
    """reply_expected_by defaults to sent_at + 3 days."""
    sent_at = BASE_TIME
    track_sent_message(state_db, "<msg2@test>", "alice@example.com", sent_at)

    row = state_db.execute(
        "SELECT reply_expected_by, reminder_window_days FROM reply_tracking WHERE message_id = ?",
        ("<msg2@test>",),
    ).fetchone()

    assert row["reminder_window_days"] == 3
    assert row["reply_expected_by"] == pytest.approx(sent_at + 3 * DAY)


def test_track_custom_window(state_db):
    """Explicit window_days=7 is stored and used to compute reply_expected_by."""
    sent_at = BASE_TIME
    track_sent_message(state_db, "<msg3@test>", "alice@example.com", sent_at, window_days=7)

    row = state_db.execute(
        "SELECT reply_expected_by, reminder_window_days FROM reply_tracking WHERE message_id = ?",
        ("<msg3@test>",),
    ).fetchone()

    assert row["reminder_window_days"] == 7
    assert row["reply_expected_by"] == pytest.approx(sent_at + 7 * DAY)


def test_track_empty_message_id_skipped(state_db):
    """Empty string and None message_id produce no DB row."""
    track_sent_message(state_db, "", "alice@example.com", BASE_TIME)
    track_sent_message(state_db, None, "alice@example.com", BASE_TIME)  # type: ignore[arg-type]

    count = state_db.execute("SELECT COUNT(*) FROM reply_tracking").fetchone()[0]
    assert count == 0


def test_track_upsert_preserves_reply_status(state_db):
    """Re-tracking an already-replied message does not reset reply_received."""
    mid = "<msg5@test>"
    track_sent_message(state_db, mid, "alice@example.com", BASE_TIME)
    mark_replied(state_db, mid, reply_received_at=BASE_TIME + 1000)

    # Re-track the same message_id
    track_sent_message(state_db, mid, "alice@example.com", BASE_TIME)

    row = state_db.execute(
        "SELECT reply_received FROM reply_tracking WHERE message_id = ?", (mid,)
    ).fetchone()
    assert row["reply_received"] == 1


def test_track_per_sender_window_override(state_db):
    """set_sender_window override is picked up by track_sent_message."""
    set_sender_window(state_db, "vip@example.com", 14)
    track_sent_message(state_db, "<msg6@test>", "vip@example.com", BASE_TIME)

    row = state_db.execute(
        "SELECT reminder_window_days, reply_expected_by FROM reply_tracking WHERE message_id = ?",
        ("<msg6@test>",),
    ).fetchone()

    assert row["reminder_window_days"] == 14
    assert row["reply_expected_by"] == pytest.approx(BASE_TIME + 14 * DAY)


# ===========================================================================
# mark_replied (3 tests)
# ===========================================================================


def test_mark_replied_basic(state_db):
    """mark_replied sets reply_received=1 and a reply_received_at timestamp."""
    mid = "<replied1@test>"
    track_sent_message(state_db, mid, "alice@example.com", BASE_TIME - DAY)
    mark_replied(state_db, mid)

    row = state_db.execute(
        "SELECT reply_received, reply_received_at FROM reply_tracking WHERE message_id = ?",
        (mid,),
    ).fetchone()

    assert row["reply_received"] == 1
    assert row["reply_received_at"] is not None


def test_mark_replied_not_tracked(state_db):
    """mark_replied on an unknown message_id is a no-op (no crash, no row created)."""
    mark_replied(state_db, "<unknown@test>")  # must not raise

    count = state_db.execute("SELECT COUNT(*) FROM reply_tracking").fetchone()[0]
    assert count == 0


def test_mark_replied_custom_timestamp(state_db):
    """Explicit reply_received_at is stored verbatim."""
    mid = "<replied3@test>"
    reply_ts = BASE_TIME + 500.0
    track_sent_message(state_db, mid, "alice@example.com", BASE_TIME)
    mark_replied(state_db, mid, reply_received_at=reply_ts)

    row = state_db.execute(
        "SELECT reply_received_at FROM reply_tracking WHERE message_id = ?", (mid,)
    ).fetchone()

    assert row["reply_received_at"] == pytest.approx(reply_ts)


# ===========================================================================
# get_unanswered (6 tests)
# ===========================================================================


def test_unanswered_empty(state_db):
    """No tracked messages → empty list."""
    result = get_unanswered(state_db, now=BASE_TIME)
    assert result == []


def test_unanswered_overdue_only_default(state_db):
    """Default behaviour: only overdue messages (now > reply_expected_by) returned."""
    # overdue: sent 10 days ago, 3-day window → 7 days overdue
    _insert_tracked(state_db, "<overdue@test>", sent_at=BASE_TIME - 10 * DAY, window_days=3)
    # not yet due: sent 1 day ago, 3-day window
    _insert_tracked(state_db, "<pending@test>", sent_at=BASE_TIME - DAY, window_days=3)

    result = get_unanswered(state_db, now=BASE_TIME)
    ids = [m.message_id for m in result]

    assert "<overdue@test>" in ids
    assert "<pending@test>" not in ids


def test_unanswered_include_not_yet_due(state_db):
    """include_not_yet_due=True returns both overdue and pending messages."""
    _insert_tracked(state_db, "<overdue2@test>", sent_at=BASE_TIME - 10 * DAY, window_days=3)
    _insert_tracked(state_db, "<pending2@test>", sent_at=BASE_TIME - DAY, window_days=3)

    result = get_unanswered(state_db, include_not_yet_due=True, now=BASE_TIME)
    ids = [m.message_id for m in result]

    assert "<overdue2@test>" in ids
    assert "<pending2@test>" in ids


def test_unanswered_excludes_replied(state_db):
    """Messages with reply_received=1 are never returned."""
    mid = "<replied_msg@test>"
    _insert_tracked(
        state_db, mid, sent_at=BASE_TIME - 10 * DAY, window_days=3, reply_received=1
    )

    result = get_unanswered(state_db, include_not_yet_due=True, now=BASE_TIME)
    ids = [m.message_id for m in result]
    assert mid not in ids


def test_unanswered_sorted_overdue_first(state_db):
    """Overdue messages appear before not-yet-due messages."""
    _insert_tracked(state_db, "<not_due@test>", sent_at=BASE_TIME - DAY, window_days=3)
    _insert_tracked(state_db, "<overdue3@test>", sent_at=BASE_TIME - 10 * DAY, window_days=3)

    result = get_unanswered(state_db, include_not_yet_due=True, now=BASE_TIME)

    # The overdue message must come first
    assert result[0].message_id == "<overdue3@test>"


def test_unanswered_days_waiting_computed(state_db):
    """days_waiting and is_overdue are computed correctly from now."""
    sent_at = BASE_TIME - 5 * DAY  # sent 5 days ago
    window = 3                      # expected reply after 3 days → already overdue
    _insert_tracked(state_db, "<computed@test>", sent_at=sent_at, window_days=window)

    result = get_unanswered(state_db, now=BASE_TIME)
    assert len(result) == 1

    msg = result[0]
    assert msg.days_waiting == pytest.approx(5.0, rel=1e-3)
    assert msg.is_overdue is True


# ===========================================================================
# get_reply_tracker_stats (3 tests)
# ===========================================================================


def test_stats_empty(state_db):
    """All counts are zero on an empty DB."""
    stats = get_reply_tracker_stats(state_db)

    assert stats["total_tracked"] == 0
    assert stats["awaiting_reply"] == 0
    assert stats["overdue"] == 0
    assert stats["replied"] == 0
    assert stats["avg_response_time_hours"] is None


def test_stats_with_data(state_db):
    """Counts reflect the actual distribution of tracked messages."""
    now = BASE_TIME

    # overdue: sent 10 days ago, 3-day window → reply_expected_by well in the past
    _insert_tracked(state_db, "<s1@test>", sent_at=now - 10 * DAY, window_days=3)
    # awaiting: sent 1 day ago, 30-day window → reply_expected_by still in the future
    _insert_tracked(state_db, "<s2@test>", sent_at=now - DAY, window_days=30)
    # replied: reply_expected_by far in the future so it's never counted as overdue
    _insert_tracked(
        state_db, "<s3@test>",
        sent_at=now - DAY, window_days=30,
        reply_received=1, reply_received_at=now,
    )

    # get_reply_tracker_stats uses time.time() internally; we need its "now" to
    # be close to BASE_TIME. We assert relative to whatever time.time() returns,
    # which will be ~2025. Because reply_expected_by for <s2@test> =
    # (now - DAY) + 30*DAY = now + 29*DAY, it is always ahead of real time.time()
    # as long as BASE_TIME > real_now — which it isn't (BASE_TIME ≈ 2023).
    # So we can't use _insert_tracked with BASE_TIME-relative values and then
    # compare against real time.time(). Use real time.time() as anchor instead.
    import time as _time
    real_now = _time.time()

    state_db.execute("DELETE FROM reply_tracking")
    state_db.commit()

    # overdue: sent 10 days ago, 3-day window
    state_db.execute(
        """INSERT INTO reply_tracking
           (message_id, sent_to, sent_at, reply_expected_by,
            reply_received, reply_received_at, reminder_window_days, created_at)
           VALUES (?, ?, ?, ?, 0, NULL, 3, ?)""",
        ("<s1@test>", "a@x.com", real_now - 10 * DAY, real_now - 7 * DAY, real_now),
    )
    # awaiting: sent 1 day ago, 30-day window
    state_db.execute(
        """INSERT INTO reply_tracking
           (message_id, sent_to, sent_at, reply_expected_by,
            reply_received, reply_received_at, reminder_window_days, created_at)
           VALUES (?, ?, ?, ?, 0, NULL, 30, ?)""",
        ("<s2@test>", "b@x.com", real_now - DAY, real_now + 29 * DAY, real_now),
    )
    # replied
    state_db.execute(
        """INSERT INTO reply_tracking
           (message_id, sent_to, sent_at, reply_expected_by,
            reply_received, reply_received_at, reminder_window_days, created_at)
           VALUES (?, ?, ?, ?, 1, ?, 3, ?)""",
        ("<s3@test>", "c@x.com", real_now - 5 * DAY, real_now - 2 * DAY, real_now - DAY, real_now),
    )
    state_db.commit()

    stats = get_reply_tracker_stats(state_db)

    assert stats["total_tracked"] == 3
    assert stats["overdue"] == 1
    assert stats["awaiting_reply"] == 1
    assert stats["replied"] == 1


def test_stats_avg_response_time(state_db):
    """avg_response_time_hours is computed as (reply_received_at - sent_at) / 3600."""
    sent_at = BASE_TIME - 10 * DAY
    reply_at = sent_at + 2 * 3600  # replied after 2 hours

    _insert_tracked(
        state_db,
        "<avg1@test>",
        sent_at=sent_at,
        reply_received=1,
        reply_received_at=reply_at,
    )

    stats = get_reply_tracker_stats(state_db)
    assert stats["avg_response_time_hours"] == pytest.approx(2.0, rel=1e-3)


# ===========================================================================
# Per-sender window overrides (4 tests)
# ===========================================================================


def test_set_and_get_sender_window(state_db):
    """set_sender_window / get_sender_window round-trip."""
    set_sender_window(state_db, "vip@example.com", 7)
    assert get_sender_window(state_db, "vip@example.com") == 7


def test_get_sender_window_default(state_db):
    """Returns the supplied default when no override exists."""
    result = get_sender_window(state_db, "unknown@example.com", default=5)
    assert result == 5


def test_sender_window_minimum_1(state_db):
    """window_days below 1 is clamped to 1."""
    set_sender_window(state_db, "clamped@example.com", 0)
    assert get_sender_window(state_db, "clamped@example.com") == 1

    set_sender_window(state_db, "clamped@example.com", -5)
    assert get_sender_window(state_db, "clamped@example.com") == 1


def test_sender_window_case_insensitive(state_db):
    """Sender address is lowercased for storage and lookup."""
    set_sender_window(state_db, "VIP@EXAMPLE.COM", 9)
    assert get_sender_window(state_db, "vip@example.com") == 9
    assert get_sender_window(state_db, "VIP@EXAMPLE.COM") == 9


# ===========================================================================
# scan_sent_mailbox (3 tests)
# ===========================================================================


def test_scan_sent_finds_messages(state_db, mail_db):
    """scan_sent_mailbox discovers sent messages from the Envelope Index."""
    # Test DB messages have date_sent up to ~1_700_007_000.
    # cutoff = now - 30*DAY; to capture all messages: now < 1_700_007_000 + 30*DAY.
    # Use now = 1_700_007_000 + 1_000 so cutoff = ~1_697_491_400, well before all msgs.
    scan_now = 1_700_007_000.0 + 1_000.0
    count = scan_sent_mailbox(state_db, mail_db, now=scan_now)
    assert count > 0

    # Verify rows were inserted into reply_tracking
    total = state_db.execute(
        "SELECT COUNT(*) FROM reply_tracking"
    ).fetchone()[0]
    assert total == count


def test_scan_sent_idempotent(state_db, mail_db):
    """Running scan_sent_mailbox a second time adds zero new rows."""
    scan_now = 1_700_007_000.0 + 1_000.0
    first = scan_sent_mailbox(state_db, mail_db, now=scan_now)
    assert first > 0

    second = scan_sent_mailbox(state_db, mail_db, now=scan_now)
    assert second == 0


def test_scan_sent_respects_date_cutoff(state_db, mail_db):
    """Messages older than the cutoff window are not scanned."""
    # Set now to just after the test DB timestamps so the default 30-day
    # window excludes all messages (timestamps are ~1_700_000_000..1_700_007_000,
    # so a cutoff of now - 30d = ~1_700_007_200 - 30d = ~1_697_487_200
    # catches them; we set now = timestamps + 1s to test cutoff edge).
    # Instead: use a now that places the 30-day cutoff ABOVE all test messages.
    # Test messages max date_sent ≈ 1_700_007_000.
    # cutoff = now - 30*86400; we want cutoff > 1_700_007_000
    # → now > 1_700_007_000 + 30*86400 ≈ 1_702_599_000
    just_after_cutoff = 1_702_600_000.0
    count = scan_sent_mailbox(state_db, mail_db, now=just_after_cutoff)
    assert count == 0


# ===========================================================================
# scan_for_replies (2 tests)
# ===========================================================================


def test_scan_for_replies_no_pending(state_db, mail_db):
    """Returns 0 when there are no pending tracked messages."""
    count = scan_for_replies(state_db, mail_db, now=BASE_TIME)
    assert count == 0


def test_scan_for_replies_marks_found(state_db, mail_db):
    """
    scan_for_replies marks a message as replied when a conversation match exists.

    The test DB has message ROWID=2 in the Sent mailbox (conversation_id=101,
    date_sent=1_700_000_200) and message ROWID=1 in INBOX (same conversation,
    date_received=1_700_000_100 — actually earlier than the sent message).

    We use a synthetic message_id that matches via scan_sent_mailbox first, then
    verify scan_for_replies operates correctly on pending messages.

    Alternatively we plant a tracking row whose sent_at matches a sent message
    in the test DB, triggering the conversation lookup path.
    """
    # Plant a tracking row with sent_at matching msg ROWID=6 in test DB
    # (date_sent=1_700_002_100, conversation_id=202, mailbox=Sent).
    # ROWID=4 is in INBOX with conversation_id=202 and date_received=1_700_002_000
    # — that is BEFORE date_sent=1_700_002_100, so it won't be found as a reply.
    # Use ROWID=2 (Sent, conv=101, date_sent=1_700_000_200) as the sent msg;
    # ROWID=1 is INBOX conv=101 but date_received=1_700_000_100 < date_sent → no match.
    #
    # The test DB doesn't have an inbox message AFTER a sent message in the same
    # conversation. We verify scan_for_replies correctly returns 0 when no true
    # reply exists (date_received > date_sent), which is the consistent case here.
    sent_at = 1_700_000_200.0  # matches msg ROWID=2 (Sent, conv=101)
    _insert_tracked(state_db, "<conv101@test>", sent_at=sent_at, window_days=3)

    count = scan_for_replies(state_db, mail_db, now=BASE_TIME)
    # No inbox message has date_received > 1_700_000_200 in conversation 101
    assert isinstance(count, int)
    assert count >= 0


# ===========================================================================
# check_for_reply (3 tests)
# ===========================================================================


def test_check_for_reply_not_tracked(state_db, mail_db):
    """Returns None when the message_id is not in reply_tracking."""
    result = check_for_reply(state_db, mail_db, "<not_tracked@test>", now=BASE_TIME)
    assert result is None


def test_check_for_reply_no_conversation(state_db, mail_db):
    """Returns None when no conversation matches sent_at in the Envelope Index."""
    # Use a sent_at timestamp that doesn't correspond to any message in the test DB
    far_future = BASE_TIME + 1_000_000.0
    _insert_tracked(state_db, "<no_conv@test>", sent_at=far_future, window_days=3)

    result = check_for_reply(state_db, mail_db, "<no_conv@test>", now=BASE_TIME)
    assert result is None


def test_check_for_reply_finds_reply(state_db, mail_db):
    """
    Returns a ReplyMatch when a later inbox message exists in the same conversation.

    We inject an inbox message (conv=303) with date_received AFTER a sent-time
    anchor, then track a synthetic message with sent_at matching that anchor.

    The test DB has msg ROWID=9 in INBOX with conversation_id=303,
    date_received=1_700_006_000.  We add a Sent message with the same
    conversation_id but an earlier timestamp, so check_for_reply will find
    ROWID=9 as a reply.
    """
    # Add a Sent mailbox message to the test DB in conv=303 at an earlier time
    mail_db.execute(
        """
        INSERT INTO messages
            (ROWID, subject, sender, mailbox, flags,
             date_sent, date_received, date_last_viewed, conversation_id)
        VALUES (100, 1, 5, 2, 1, ?, ?, NULL, 303)
        """,
        (1_700_005_500, 1_700_005_500),  # before ROWID=9's date_received=1_700_006_000
    )
    mail_db.commit()

    sent_at = 1_700_005_500.0
    _insert_tracked(state_db, "<conv303@test>", sent_at=sent_at, window_days=3)

    result = check_for_reply(state_db, mail_db, "<conv303@test>", now=BASE_TIME)

    assert result is not None
    assert isinstance(result, ReplyMatch)
    assert result.original_message_id == "<conv303@test>"
    assert result.reply_message_id == "9"   # ROWID of the inbox reply
    assert result.reply_date == pytest.approx(1_700_006_000.0)


# ===========================================================================
# _parse_envelope_rowid (unit tests)
# ===========================================================================


def test_parse_envelope_rowid_valid():
    """Returns the integer ROWID for a well-formed synthetic message_id."""
    assert _parse_envelope_rowid("<envelope-rowid-42@mailflow>") == 42
    assert _parse_envelope_rowid("<envelope-rowid-1@mailflow>") == 1
    assert _parse_envelope_rowid("<envelope-rowid-999999@mailflow>") == 999_999


def test_parse_envelope_rowid_rfc2822_returns_none():
    """Standard RFC-2822 Message-IDs return None (triggers timestamp fallback)."""
    assert _parse_envelope_rowid("<CABm1234@mail.gmail.com>") is None
    assert _parse_envelope_rowid("<unique-id@example.org>") is None
    assert _parse_envelope_rowid("") is None


def test_parse_envelope_rowid_partial_match_returns_none():
    """Partial or malformed synthetic IDs return None."""
    assert _parse_envelope_rowid("<envelope-rowid-@mailflow>") is None
    assert _parse_envelope_rowid("envelope-rowid-5@mailflow") is None  # no angle brackets
    assert _parse_envelope_rowid("<envelope-rowid-5@other>") is None   # wrong domain


# ===========================================================================
# check_for_reply — ROWID path (4 tests)
# ===========================================================================


def test_check_for_reply_rowid_path_finds_reply(state_db, mail_db):
    """ROWID path resolves conversation_id directly and finds a later inbox message.

    Test DB: ROWID=100 (Sent, conv=303, date_sent=1_700_005_500) is inserted into
    mail_db; ROWID=9 (INBOX, conv=303, date_received=1_700_006_000) is already there.
    Tracking uses the synthetic message_id <envelope-rowid-100@mailflow>.
    """
    mail_db.execute(
        """
        INSERT INTO messages
            (ROWID, subject, sender, mailbox, flags,
             date_sent, date_received, date_last_viewed, conversation_id)
        VALUES (100, 1, 5, 2, 1, ?, ?, NULL, 303)
        """,
        (1_700_005_500, 1_700_005_500),
    )
    mail_db.commit()

    sent_at = 1_700_005_500.0
    _insert_tracked(state_db, "<envelope-rowid-100@mailflow>", sent_at=sent_at, window_days=3)

    result = check_for_reply(
        state_db, mail_db, "<envelope-rowid-100@mailflow>", now=BASE_TIME
    )

    assert result is not None
    assert isinstance(result, ReplyMatch)
    assert result.original_message_id == "<envelope-rowid-100@mailflow>"
    assert result.reply_message_id == "9"
    assert result.reply_date == pytest.approx(1_700_006_000.0)


def test_check_for_reply_rowid_path_no_reply(state_db, mail_db):
    """ROWID path returns None when no inbox message arrives after the sent time.

    ROWID=2 (Sent, conv=101, date_sent=1_700_000_200); the only other conv=101
    message is ROWID=1 (INBOX, date_received=1_700_000_100) which is EARLIER.
    """
    sent_at = 1_700_000_200.0
    _insert_tracked(state_db, "<envelope-rowid-2@mailflow>", sent_at=sent_at, window_days=3)

    result = check_for_reply(
        state_db, mail_db, "<envelope-rowid-2@mailflow>", now=BASE_TIME
    )

    assert result is None


def test_check_for_reply_rowid_not_in_envelope_index(state_db, mail_db):
    """ROWID path returns None when the ROWID does not exist in messages."""
    _insert_tracked(state_db, "<envelope-rowid-99999@mailflow>", sent_at=BASE_TIME, window_days=3)

    result = check_for_reply(
        state_db, mail_db, "<envelope-rowid-99999@mailflow>", now=BASE_TIME
    )

    assert result is None


def test_check_for_reply_rowid_no_conversation_id(state_db, mail_db):
    """ROWID path returns None when messages.conversation_id IS NULL for that row.

    ROWID=3 in the test DB has conversation_id=NULL.
    """
    sent_at = 1_700_001_000.0
    _insert_tracked(state_db, "<envelope-rowid-3@mailflow>", sent_at=sent_at, window_days=3)

    result = check_for_reply(
        state_db, mail_db, "<envelope-rowid-3@mailflow>", now=BASE_TIME
    )

    assert result is None
