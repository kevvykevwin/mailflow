"""Reply Tracker — Superhuman-style conditional send reminders.

Monitors sent messages and surfaces unanswered threads after a configurable
window. Supports per-sender window overrides and bulk scanning of the Sent
mailbox.

State lives in mailflow's own SQLite database (reply_tracking + preferences
tables). The Envelope Index (Mail.app's database) is queried read-only to
discover sent messages and to find replies via conversation_id.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from mailflow.core.sqlite_reader import table_exists

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_WINDOW_DAYS = 3
_SECONDS_PER_DAY = 86_400

# Preferences key prefix for per-sender window overrides.
_SENDER_WINDOW_KEY_PREFIX = "reply_window:"

# Mailbox URL substrings that identify Sent mailboxes (case-insensitive).
_SENT_MAILBOX_PATTERNS = ("SENT", "Sent Messages", "Sent Items")

# Regex matching the synthetic message_id format produced for Envelope Index
# messages: "<envelope-rowid-N@mailflow>" where N is the messages.ROWID.
_ENVELOPE_ROWID_RE = re.compile(r"<envelope-rowid-(\d+)@mailflow>")


def _parse_envelope_rowid(message_id: str) -> int | None:
    """Return the Envelope Index ROWID embedded in a synthetic message_id, or None.

    Synthetic IDs have the form ``<envelope-rowid-N@mailflow>``.  For any
    other ID format (including real RFC-2822 Message-IDs) this returns None,
    causing the caller to fall back to timestamp-based matching.
    """
    m = _ENVELOPE_ROWID_RE.match(message_id)
    return int(m.group(1)) if m else None


# ─────────────────────────────────────────────────────────────────────────────
# Data types
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class TrackedMessage:
    """A sent message being watched for a reply."""

    message_id: str           # Message-ID header value
    sent_to: str              # recipient address
    sent_at: float            # Unix timestamp
    reply_expected_by: float  # sent_at + window_days * 86400
    reply_received: bool
    reply_received_at: float | None
    reminder_window_days: int
    days_waiting: float       # computed: (now - sent_at) / 86400
    is_overdue: bool          # computed: now > reply_expected_by and not reply_received


@dataclass
class ReplyMatch:
    """A reply found for a previously tracked sent message."""

    original_message_id: str  # Message-ID of the sent message
    reply_message_id: str     # ROWID (as str) of the reply in the Envelope Index
    reply_from: str           # who replied (sender address)
    reply_date: float         # Unix timestamp of the reply


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────


def _is_sent_mailbox(url: str) -> bool:
    """Return True if *url* looks like a Sent mailbox URL."""
    upper = url.upper()
    return any(pat.upper() in upper for pat in _SENT_MAILBOX_PATTERNS)


def _resolve_window(
    state_db: sqlite3.Connection,
    sent_to: str,
    window_days: int | None,
    cfg: Any | None,
) -> int:
    """Resolve the effective reminder window in days.

    Priority: explicit argument > per-sender override > global config > default.
    """
    if window_days is not None:
        return max(1, int(window_days))

    # Per-sender override takes next priority.
    sender_override = get_sender_window(state_db, sent_to)
    if sender_override is not None:
        return sender_override

    # Fall back to global config, then hard default.
    if cfg is not None:
        cfg_val = cfg.get("reminder_window_days", _DEFAULT_WINDOW_DAYS)
        return max(1, int(cfg_val))

    return _DEFAULT_WINDOW_DAYS


def _build_tracked_message(row: sqlite3.Row | dict[str, Any], now: float) -> TrackedMessage:
    """Construct a TrackedMessage from a DB row, computing derived fields."""
    if isinstance(row, sqlite3.Row):
        row = dict(row)

    sent_at: float = row["sent_at"]
    reply_expected_by: float = row["reply_expected_by"]
    reply_received: bool = bool(row["reply_received"])

    days_waiting = (now - sent_at) / _SECONDS_PER_DAY
    is_overdue = (now > reply_expected_by) and not reply_received

    return TrackedMessage(
        message_id=row["message_id"],
        sent_to=row["sent_to"],
        sent_at=sent_at,
        reply_expected_by=reply_expected_by,
        reply_received=reply_received,
        reply_received_at=row.get("reply_received_at"),
        reminder_window_days=int(row["reminder_window_days"]),
        days_waiting=days_waiting,
        is_overdue=is_overdue,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core public API
# ─────────────────────────────────────────────────────────────────────────────


def track_sent_message(
    state_db: sqlite3.Connection,
    message_id: str,
    sent_to: str,
    sent_at: float,
    window_days: int | None = None,
    cfg: Any | None = None,
) -> None:
    """Register a sent message for reply tracking.

    If the message is already tracked, updates sent_to and the window without
    resetting reply_received status. Silently skips empty/None message_ids.

    Args:
        state_db:    Open connection to mailflow's state database.
        message_id:  Message-ID header value of the sent message.
        sent_to:     Recipient email address.
        sent_at:     Unix timestamp of when the message was sent.
        window_days: Override the reminder window (days). None defers to cfg,
                     per-sender override, or the default (3 days).
        cfg:         Optional :class:`~mailflow.core.config.Config` instance.
    """
    if not message_id:
        log.debug("track_sent_message: skipping empty message_id")
        return

    effective_window = _resolve_window(state_db, sent_to, window_days, cfg)
    reply_expected_by = sent_at + effective_window * _SECONDS_PER_DAY
    now = time.time()

    sql = """
        INSERT INTO reply_tracking
            (message_id, sent_to, sent_at, reply_expected_by,
             reminder_window_days, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (message_id) DO UPDATE SET
            sent_to              = excluded.sent_to,
            reply_expected_by    = excluded.reply_expected_by,
            reminder_window_days = excluded.reminder_window_days
    """
    try:
        state_db.execute(
            sql,
            (message_id, sent_to, sent_at, reply_expected_by, effective_window, now),
        )
        state_db.commit()
        log.debug(
            "Tracked message %r → %s (window=%d days, due=%s)",
            message_id,
            sent_to,
            effective_window,
            reply_expected_by,
        )
    except sqlite3.Error as exc:
        log.warning("track_sent_message failed for %r: %s", message_id, exc)


def check_for_reply(
    state_db: sqlite3.Connection,
    mail_db: sqlite3.Connection,
    original_message_id: str,
    *,
    now: float | None = None,
) -> ReplyMatch | None:
    """Check the Envelope Index for a reply to a tracked sent message.

    Strategy: find the original message's conversation_id in the Envelope
    Index, then look for newer messages in the same conversation that are NOT
    in a Sent mailbox. The Envelope Index does not expose raw headers, so we
    cannot match on In-Reply-To/References directly.

    Args:
        state_db:            Open connection to mailflow's state database.
        mail_db:             Open (read-only) connection to the Envelope Index.
        original_message_id: Message-ID header value of the sent message.
        now:                 Override current time (seconds). Defaults to time.time().

    Returns:
        A :class:`ReplyMatch` if a reply is found, else None.
    """
    _now = now if now is not None else time.time()

    # Look up the tracked record to get sent_at for the "newer than" filter.
    row = state_db.execute(
        "SELECT sent_at FROM reply_tracking WHERE message_id = ?",
        (original_message_id,),
    ).fetchone()

    if row is None:
        log.debug("check_for_reply: %r is not tracked", original_message_id)
        return None

    sent_at: float = row["sent_at"] if isinstance(row, sqlite3.Row) else row[0]

    # Step 1: find conversation_id for the original sent message.
    #
    # Primary path (precise): if the message_id encodes an Envelope Index ROWID
    # (synthetic format "<envelope-rowid-N@mailflow>"), look up the row directly.
    # This avoids false matches when multiple messages are sent within 5 seconds.
    #
    # Fallback path (manual tracking): match on sent_at timestamp within a ±5 s
    # window — the original behaviour for real RFC-2822 Message-IDs.
    envelope_rowid = _parse_envelope_rowid(original_message_id)

    if envelope_rowid is not None:
        # ROWID-based lookup: single unambiguous row.
        try:
            rowid_row = mail_db.execute(
                "SELECT conversation_id FROM messages WHERE ROWID = ?",
                (envelope_rowid,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            log.warning("check_for_reply: ROWID lookup failed: %s", exc)
            return None

        if rowid_row is None:
            log.debug(
                "check_for_reply: ROWID %d not found in Envelope Index for %r",
                envelope_rowid,
                original_message_id,
            )
            return None

        conv_id = rowid_row["conversation_id"] if isinstance(rowid_row, sqlite3.Row) else rowid_row[0]
        if conv_id is None:
            log.debug(
                "check_for_reply: ROWID %d has no conversation_id for %r",
                envelope_rowid,
                original_message_id,
            )
            return None

        conv_ids = [conv_id]
        log.debug(
            "check_for_reply: ROWID path → conversation_id=%s for %r",
            conv_id,
            original_message_id,
        )
    else:
        # Timestamp-based fallback for manually tracked messages.
        conv_sql = """
            SELECT DISTINCT m.conversation_id
            FROM messages m
            JOIN mailboxes mb ON m.mailbox = mb.ROWID
            WHERE mb.url IS NOT NULL
              AND m.conversation_id IS NOT NULL
              AND ABS(m.date_sent - ?) < 5
            ORDER BY m.ROWID
            LIMIT 10
        """
        try:
            conv_rows = mail_db.execute(conv_sql, (sent_at,)).fetchall()
        except sqlite3.OperationalError as exc:
            log.warning("check_for_reply: conversation lookup failed: %s", exc)
            return None

        if not conv_rows:
            log.debug(
                "check_for_reply: no conversation found near sent_at=%.0f for %r",
                sent_at,
                original_message_id,
            )
            return None

        # Collect candidate conversation IDs (usually just one).
        conv_ids = [
            (r["conversation_id"] if isinstance(r, sqlite3.Row) else r[0])
            for r in conv_rows
            if (r["conversation_id"] if isinstance(r, sqlite3.Row) else r[0]) is not None
        ]

        if not conv_ids:
            return None

    # Step 2: find a newer message in the same conversation that is NOT
    # in a Sent mailbox.
    placeholders = ",".join("?" * len(conv_ids))
    reply_sql = f"""
        SELECT
            m.ROWID                 AS rowid,
            COALESCE(a.address, '') AS sender_address,
            m.date_received         AS date_received,
            COALESCE(mb.url, '')    AS mailbox_url
        FROM messages m
        LEFT JOIN addresses a  ON m.sender  = a.ROWID
        LEFT JOIN mailboxes mb ON m.mailbox = mb.ROWID
        WHERE m.conversation_id IN ({placeholders})
          AND m.date_received   > ?
          AND mb.url IS NOT NULL
        ORDER BY m.date_received ASC
        LIMIT 20
    """
    try:
        candidates = mail_db.execute(reply_sql, (*conv_ids, sent_at)).fetchall()
    except sqlite3.OperationalError as exc:
        log.warning("check_for_reply: reply search failed: %s", exc)
        return None

    for candidate in candidates:
        if isinstance(candidate, sqlite3.Row):
            mailbox_url: str = candidate["mailbox_url"] or ""
            sender_addr: str = candidate["sender_address"] or ""
            date_received: float = float(candidate["date_received"] or 0)
            rowid: int = int(candidate["rowid"])
        else:
            rowid, sender_addr, date_received, mailbox_url = candidate
            mailbox_url = mailbox_url or ""
            sender_addr = sender_addr or ""
            date_received = float(date_received or 0)

        # Skip messages that are in a Sent mailbox (those are our own).
        if _is_sent_mailbox(mailbox_url):
            continue

        log.debug(
            "check_for_reply: found reply from %r (rowid=%d) for %r",
            sender_addr,
            rowid,
            original_message_id,
        )
        return ReplyMatch(
            original_message_id=original_message_id,
            reply_message_id=str(rowid),
            reply_from=sender_addr,
            reply_date=date_received,
        )

    return None


def mark_replied(
    state_db: sqlite3.Connection,
    message_id: str,
    reply_received_at: float | None = None,
) -> None:
    """Mark a tracked message as having received a reply.

    No-op if *message_id* is not in reply_tracking.

    Args:
        state_db:          Open connection to mailflow's state database.
        message_id:        Message-ID header of the original sent message.
        reply_received_at: Unix timestamp of the reply. Defaults to time.time().
    """
    if not message_id:
        return

    at = reply_received_at if reply_received_at is not None else time.time()

    try:
        cursor = state_db.execute(
            """
            UPDATE reply_tracking
               SET reply_received    = 1,
                   reply_received_at = ?
             WHERE message_id = ?
            """,
            (at, message_id),
        )
        state_db.commit()
        if cursor.rowcount == 0:
            log.debug("mark_replied: %r not found in reply_tracking", message_id)
        else:
            log.debug("mark_replied: %r marked as replied at %.0f", message_id, at)
    except sqlite3.Error as exc:
        log.warning("mark_replied failed for %r: %s", message_id, exc)


def get_unanswered(
    state_db: sqlite3.Connection,
    limit: int = 50,
    include_not_yet_due: bool = False,
    *,
    now: float | None = None,
) -> list[TrackedMessage]:
    """Return tracked messages that have not received a reply.

    By default only overdue messages (past reply_expected_by) are returned.
    Pass ``include_not_yet_due=True`` to include all pending messages.

    Ordering: overdue messages first (most overdue first), then not-yet-due
    sorted by reply_expected_by ascending.

    Args:
        state_db:             Open connection to mailflow's state database.
        limit:                Maximum number of results.
        include_not_yet_due:  When True, include messages not yet past their
                              due date.
        now:                  Override current time (seconds). Defaults to time.time().

    Returns:
        List of :class:`TrackedMessage` instances.
    """
    _now = now if now is not None else time.time()

    if include_not_yet_due:
        sql = """
            SELECT *
              FROM reply_tracking
             WHERE reply_received = 0
             ORDER BY
               -- overdue first (largest overdue first)
               CASE WHEN reply_expected_by < ? THEN 0 ELSE 1 END ASC,
               -- within overdue: most overdue first
               CASE WHEN reply_expected_by < ? THEN reply_expected_by END ASC,
               -- within not-yet-due: soonest due first
               reply_expected_by ASC
             LIMIT ?
        """
        params: tuple[Any, ...] = (_now, _now, limit)
    else:
        sql = """
            SELECT *
              FROM reply_tracking
             WHERE reply_received    = 0
               AND reply_expected_by < ?
             ORDER BY reply_expected_by ASC
             LIMIT ?
        """
        params = (_now, limit)

    try:
        rows = state_db.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        log.warning("get_unanswered failed: %s", exc)
        return []

    result: list[TrackedMessage] = []
    for row in rows:
        try:
            result.append(_build_tracked_message(row, _now))
        except (KeyError, TypeError) as exc:
            log.warning("get_unanswered: skipping malformed row: %s", exc)

    return result


def get_reply_tracker_stats(state_db: sqlite3.Connection) -> dict[str, Any]:
    """Return aggregate statistics for the reply tracker.

    Returns:
        A dict with keys:
          - ``total_tracked``          (int)
          - ``awaiting_reply``         (int) — pending, not yet due
          - ``overdue``                (int) — pending and past due date
          - ``replied``                (int) — reply_received = 1
          - ``avg_response_time_hours`` (float | None) — average hours to reply,
                                        None if no replies recorded yet
    """
    now = time.time()

    try:
        row = state_db.execute(
            """
            SELECT
                COUNT(*)                                               AS total_tracked,
                SUM(CASE WHEN reply_received = 0
                          AND reply_expected_by >= ?  THEN 1 ELSE 0 END) AS awaiting_reply,
                SUM(CASE WHEN reply_received = 0
                          AND reply_expected_by < ?   THEN 1 ELSE 0 END) AS overdue,
                SUM(CASE WHEN reply_received = 1      THEN 1 ELSE 0 END) AS replied,
                AVG(CASE WHEN reply_received = 1
                          AND reply_received_at IS NOT NULL
                         THEN (reply_received_at - sent_at) / 3600.0
                         ELSE NULL END)                                  AS avg_response_hours
            FROM reply_tracking
            """,
            (now, now),
        ).fetchone()
    except sqlite3.Error as exc:
        log.warning("get_reply_tracker_stats failed: %s", exc)
        return {
            "total_tracked": 0,
            "awaiting_reply": 0,
            "overdue": 0,
            "replied": 0,
            "avg_response_time_hours": None,
        }

    if isinstance(row, sqlite3.Row):
        row = dict(row)

    avg_hours = row.get("avg_response_hours")
    return {
        "total_tracked": int(row.get("total_tracked") or 0),
        "awaiting_reply": int(row.get("awaiting_reply") or 0),
        "overdue": int(row.get("overdue") or 0),
        "replied": int(row.get("replied") or 0),
        "avg_response_time_hours": round(float(avg_hours), 2) if avg_hours is not None else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Bulk scan operations (called by daemon)
# ─────────────────────────────────────────────────────────────────────────────


def scan_sent_mailbox(
    state_db: sqlite3.Connection,
    mail_db: sqlite3.Connection,
    cfg: Any | None = None,
    *,
    now: float | None = None,
) -> int:
    """Bulk-import recent sent messages into reply_tracking.

    Scans the Sent mailbox in the Envelope Index for messages sent within the
    last N days (from ``progressive_index_days`` config, default 30). Messages
    already tracked are skipped; new ones are registered via
    :func:`track_sent_message`.

    Args:
        state_db: Open connection to mailflow's state database.
        mail_db:  Open (read-only) connection to the Envelope Index.
        cfg:      Optional :class:`~mailflow.core.config.Config` instance.
        now:      Override current time (seconds). Defaults to time.time().

    Returns:
        Count of newly tracked messages.
    """
    _now = now if now is not None else time.time()

    index_days: int = 30
    if cfg is not None:
        index_days = int(cfg.get("progressive_index_days", 30))

    cutoff = _now - index_days * _SECONDS_PER_DAY

    # Query the Envelope Index for recent sent messages.
    # We join recipients to get the primary To: address.
    sent_sql = """
        SELECT
            m.ROWID                 AS rowid,
            COALESCE(a.address, '') AS sender_address,
            m.date_sent             AS date_sent,
            COALESCE(mb.url, '')    AS mailbox_url
        FROM messages m
        LEFT JOIN addresses a  ON m.sender  = a.ROWID
        LEFT JOIN mailboxes mb ON m.mailbox = mb.ROWID
        WHERE m.date_sent >= ?
          AND mb.url IS NOT NULL
        ORDER BY m.date_sent DESC
    """
    try:
        sent_rows = mail_db.execute(sent_sql, (cutoff,)).fetchall()
    except sqlite3.OperationalError as exc:
        log.warning("scan_sent_mailbox: Envelope Index query failed: %s", exc)
        return 0

    # Pre-load already-tracked message IDs to avoid redundant upserts.
    try:
        tracked_rows = state_db.execute(
            "SELECT message_id FROM reply_tracking"
        ).fetchall()
        tracked_ids: set[str] = {
            (r["message_id"] if isinstance(r, sqlite3.Row) else r[0])
            for r in tracked_rows
        }
    except sqlite3.Error as exc:
        log.warning("scan_sent_mailbox: could not load tracked IDs: %s", exc)
        tracked_ids = set()

    newly_tracked = 0

    for row in sent_rows:
        if isinstance(row, sqlite3.Row):
            mailbox_url: str = row["mailbox_url"] or ""
            sender_addr: str = row["sender_address"] or ""
            date_sent: float = float(row["date_sent"] or 0)
            rowid: int = int(row["rowid"])
        else:
            rowid, sender_addr, date_sent, mailbox_url = row
            mailbox_url = mailbox_url or ""
            sender_addr = sender_addr or ""
            date_sent = float(date_sent or 0)

        # Only process messages from Sent mailboxes.
        if not _is_sent_mailbox(mailbox_url):
            continue

        # Use a synthetic message_id built from the ROWID since the Envelope
        # Index does not expose the raw Message-ID header string.
        synthetic_id = f"<envelope-rowid-{rowid}@mailflow>"

        if synthetic_id in tracked_ids:
            continue

        # Fetch the primary To: recipient for this sent message.
        recipient = _fetch_primary_recipient(mail_db, rowid) or sender_addr

        if not recipient:
            log.debug(
                "scan_sent_mailbox: no recipient found for rowid=%d, skipping",
                rowid,
            )
            continue

        track_sent_message(
            state_db,
            message_id=synthetic_id,
            sent_to=recipient,
            sent_at=date_sent,
            cfg=cfg,
        )
        tracked_ids.add(synthetic_id)
        newly_tracked += 1

    log.info(
        "scan_sent_mailbox: %d newly tracked (scanned last %d days)",
        newly_tracked,
        index_days,
    )
    return newly_tracked


def _fetch_primary_recipient(mail_db: sqlite3.Connection, message_rowid: int) -> str | None:
    """Return the primary To: recipient address for a message in the Envelope Index."""
    if not table_exists(mail_db, "recipients"):
        return None

    sql = """
        SELECT COALESCE(a.address, '') AS address
          FROM recipients r
          LEFT JOIN addresses a ON r.address_id = a.ROWID
         WHERE r.message_id = ?
           AND r.type = 0
         ORDER BY r.ROWID
         LIMIT 1
    """
    try:
        row = mail_db.execute(sql, (message_rowid,)).fetchone()
        if row is None:
            return None
        addr = (row["address"] if isinstance(row, sqlite3.Row) else row[0]) or ""
        return addr or None
    except sqlite3.OperationalError as exc:
        log.debug("_fetch_primary_recipient(%d) failed: %s", message_rowid, exc)
        return None


def scan_for_replies(
    state_db: sqlite3.Connection,
    mail_db: sqlite3.Connection,
    *,
    now: float | None = None,
) -> int:
    """Check all pending tracked messages for replies and mark them if found.

    Args:
        state_db: Open connection to mailflow's state database.
        mail_db:  Open (read-only) connection to the Envelope Index.
        now:      Override current time (seconds). Defaults to time.time().

    Returns:
        Count of messages newly marked as replied.
    """
    _now = now if now is not None else time.time()

    try:
        pending_rows = state_db.execute(
            "SELECT message_id FROM reply_tracking WHERE reply_received = 0"
        ).fetchall()
    except sqlite3.Error as exc:
        log.warning("scan_for_replies: could not load pending messages: %s", exc)
        return 0

    newly_replied = 0

    for row in pending_rows:
        message_id: str = (
            row["message_id"] if isinstance(row, sqlite3.Row) else row[0]
        )

        match = check_for_reply(state_db, mail_db, message_id, now=_now)
        if match is not None:
            mark_replied(state_db, message_id, reply_received_at=match.reply_date)
            newly_replied += 1
            log.info(
                "Reply found for %r from %s (reply_date=%.0f)",
                message_id,
                match.reply_from,
                match.reply_date,
            )

    log.info(
        "scan_for_replies: %d/%d messages newly marked as replied",
        newly_replied,
        len(pending_rows),
    )
    return newly_replied


# ─────────────────────────────────────────────────────────────────────────────
# Per-sender window overrides
# ─────────────────────────────────────────────────────────────────────────────


def set_sender_window(
    state_db: sqlite3.Connection,
    sender_address: str,
    window_days: int,
) -> None:
    """Store a per-sender reminder window override in the preferences table.

    Args:
        state_db:       Open connection to mailflow's state database.
        sender_address: Email address of the sender.
        window_days:    Number of days to wait for a reply from this sender.
    """
    if not sender_address:
        log.debug("set_sender_window: skipping empty sender_address")
        return

    window_days = max(1, int(window_days))
    key = f"{_SENDER_WINDOW_KEY_PREFIX}{sender_address.lower()}"
    now = time.time()

    try:
        state_db.execute(
            """
            INSERT INTO preferences (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT (key) DO UPDATE SET
                value      = excluded.value,
                updated_at = excluded.updated_at
            """,
            (key, str(window_days), now),
        )
        state_db.commit()
        log.debug(
            "set_sender_window: %s → %d days", sender_address, window_days
        )
    except sqlite3.Error as exc:
        log.warning(
            "set_sender_window failed for %r: %s", sender_address, exc
        )


def get_sender_window(
    state_db: sqlite3.Connection,
    sender_address: str,
    default: int | None = None,
) -> int | None:
    """Look up a per-sender reminder window override.

    Args:
        state_db:       Open connection to mailflow's state database.
        sender_address: Email address of the sender.
        default:        Value to return if no override is found.

    Returns:
        Override window in days, or *default* if not set.
    """
    if not sender_address:
        return default

    key = f"{_SENDER_WINDOW_KEY_PREFIX}{sender_address.lower()}"

    try:
        row = state_db.execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ).fetchone()
    except sqlite3.Error as exc:
        log.warning("get_sender_window failed for %r: %s", sender_address, exc)
        return default

    if row is None:
        return default

    raw: str = (row["value"] if isinstance(row, sqlite3.Row) else row[0]) or ""
    try:
        return max(1, int(raw))
    except (ValueError, TypeError):
        log.warning(
            "get_sender_window: invalid stored value %r for %r", raw, sender_address
        )
        return default
