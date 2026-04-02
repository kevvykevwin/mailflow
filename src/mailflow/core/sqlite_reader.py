"""Read-only interface to macOS Mail.app's Envelope Index SQLite database.

The Envelope Index lives at:
  ~/Library/Mail/V{11,10,9}/MailData/Envelope Index

This module discovers that path, opens it safely (WAL + busy_timeout), and
exposes query helpers that surface messages, mailboxes, and sender stats.

All functions are read-only. No writes are ever issued.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAIL_VERSIONS = ["V11", "V10", "V9"]
_ENVELOPE_INDEX_SUBPATH = "MailData/Envelope Index"

# Bit flags used in messages.flags (undocumented, reverse-engineered)
_FLAG_READ = 1 << 0  # bit 0 = read/unread


# ---------------------------------------------------------------------------
# Path discovery
# ---------------------------------------------------------------------------


def discover_mail_path() -> Path:
    """Return the first existing Mail data directory under ~/Library/Mail.

    Checks V11, V10, V9 in that order.

    Raises:
        FileNotFoundError: if no supported Mail data directory is found.
    """
    base = Path.home() / "Library" / "Mail"
    for version in _MAIL_VERSIONS:
        candidate = base / version
        if candidate.is_dir():
            log.debug("Found Mail data path: %s", candidate)
            return candidate
    raise FileNotFoundError(
        f"Could not find macOS Mail data directory under {base}. "
        f"Checked: {', '.join(_MAIL_VERSIONS)}"
    )


def _envelope_index_path(mail_path: Path) -> Path:
    """Return the full path to the Envelope Index file."""
    return mail_path / _ENVELOPE_INDEX_SUBPATH


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------


def open_envelope_index(mail_path: Path) -> sqlite3.Connection:
    """Open the Envelope Index database read-only with WAL + busy_timeout.

    Using WAL journal mode allows concurrent reads while Mail.app writes.
    busy_timeout=5000 means SQLite will retry for up to 5 seconds before
    raising OperationalError on a locked database.

    Args:
        mail_path: The Mail data directory (e.g. ~/Library/Mail/V11).

    Returns:
        An open sqlite3.Connection in read-only URI mode.

    Raises:
        FileNotFoundError: if the Envelope Index file does not exist.
        sqlite3.OperationalError: if the database cannot be opened.
    """
    db_path = _envelope_index_path(mail_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Envelope Index not found at: {db_path}")

    # Use URI syntax for read-only access — avoids any accidental write lock.
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row

    # Retry for up to 5 seconds on SQLITE_BUSY before raising.
    conn.execute("PRAGMA busy_timeout = 5000")

    # WAL allows concurrent readers alongside Mail.app's writer.
    # In read-only mode this is advisory — it won't fail if Mail uses DELETE.
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        # Read-only connections can't change journal_mode; that's fine.
        pass

    log.debug("Opened Envelope Index: %s", db_path)
    return conn


# ---------------------------------------------------------------------------
# Account discovery
# ---------------------------------------------------------------------------


def discover_accounts(mail_path: Path) -> list[dict[str, Any]]:
    """Enumerate all account directories under *mail_path*.

    Each top-level directory that is not ``MailData`` is treated as an account
    container.  The function also counts how many ``.emlx`` files exist within
    each account tree as a quick measure of message volume.

    Args:
        mail_path: The Mail data directory (e.g. ~/Library/Mail/V11).

    Returns:
        A list of dicts with keys:
          - ``name``        (str) — directory name, often ``IMAP-user@host``
          - ``path``        (Path) — absolute path to the account directory
          - ``mailbox_dirs`` (list[str]) — immediate child directory names
          - ``emlx_count``  (int) — number of .emlx files found recursively
    """
    accounts: list[dict[str, Any]] = []
    if not mail_path.is_dir():
        log.warning("Mail path does not exist: %s", mail_path)
        return accounts

    for entry in sorted(mail_path.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == "MailData":
            continue  # internal data dir, not an account

        mailbox_dirs = [
            child.name for child in sorted(entry.iterdir()) if child.is_dir()
        ]
        emlx_count = sum(1 for _ in entry.rglob("*.emlx"))

        accounts.append(
            {
                "name": entry.name,
                "path": entry,
                "mailbox_dirs": mailbox_dirs,
                "emlx_count": emlx_count,
            }
        )

    log.debug("Discovered %d accounts in %s", len(accounts), mail_path)
    return accounts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    """Return True if *table* exists in the database."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """Convert a sqlite3.Row to a plain dict, or return None."""
    if row is None:
        return None
    return dict(row)


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Convert a list of sqlite3.Row objects to plain dicts."""
    return [dict(r) for r in rows]


def _check_required_tables(conn: sqlite3.Connection, tables: list[str]) -> bool:
    """Return True only if every table in *tables* exists."""
    return all(_table_exists(conn, t) for t in tables)


# ---------------------------------------------------------------------------
# Mailbox listing
# ---------------------------------------------------------------------------


def list_mailboxes(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all mailboxes with their unread message counts.

    Args:
        conn: An open connection returned by :func:`open_envelope_index`.

    Returns:
        A list of dicts with keys:
          - ``mailbox_id``   (int)
          - ``url``          (str) — IMAP URL, e.g. ``imap://user@host/INBOX``
          - ``total_count``  (int)
          - ``unread_count`` (int)
    """
    if not _check_required_tables(conn, ["mailboxes", "messages"]):
        log.warning("Required tables missing — returning empty mailbox list")
        return []

    sql = """
        SELECT
            mb.ROWID        AS mailbox_id,
            mb.url          AS url,
            COUNT(m.ROWID)  AS total_count,
            SUM(
                CASE WHEN (m.flags & 1) = 0 THEN 1 ELSE 0 END
            )               AS unread_count
        FROM mailboxes mb
        LEFT JOIN messages m ON m.mailbox = mb.ROWID
        GROUP BY mb.ROWID
        ORDER BY mb.url
    """
    try:
        rows = conn.execute(sql).fetchall()
        return _rows_to_dicts(rows)
    except sqlite3.OperationalError as exc:
        log.warning("list_mailboxes failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Message listing
# ---------------------------------------------------------------------------


def list_messages(
    conn: sqlite3.Connection,
    mailbox: str | None = None,
    limit: int = 50,
    offset: int = 0,
    unread_only: bool = False,
) -> list[dict[str, Any]]:
    """List messages with sender, subject, date, and read status.

    Args:
        conn:        An open connection returned by :func:`open_envelope_index`.
        mailbox:     Optional IMAP URL substring to filter by.  If None all
                     mailboxes are included.
        limit:       Maximum number of rows to return (capped at 500).
        offset:      Row offset for pagination.
        unread_only: If True, only return messages where the read flag is unset.

    Returns:
        A list of dicts with keys:
          - ``message_id``       (int)
          - ``subject``          (str)
          - ``sender_address``   (str)
          - ``sender_name``      (str)
          - ``date_sent``        (int) — Unix timestamp
          - ``date_received``    (int) — Unix timestamp
          - ``date_last_viewed`` (int | None) — Unix timestamp or None
          - ``is_read``          (bool)
          - ``mailbox_url``      (str)
          - ``mailbox_id``       (int)
    """
    if not _check_required_tables(conn, ["messages", "subjects", "addresses", "mailboxes"]):
        log.warning("Required tables missing — returning empty message list")
        return []

    limit = min(limit, 500)  # safety cap

    conditions: list[str] = []
    params: list[Any] = []

    if unread_only:
        conditions.append("(m.flags & 1) = 0")

    if mailbox is not None:
        conditions.append("mb.url LIKE ?")
        params.append(f"%{mailbox}%")

    where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    sql = f"""
        SELECT
            m.ROWID                 AS message_id,
            COALESCE(s.subject, '') AS subject,
            COALESCE(a.address, '') AS sender_address,
            COALESCE(a.comment, '') AS sender_name,
            m.date_sent             AS date_sent,
            m.date_received         AS date_received,
            m.date_last_viewed      AS date_last_viewed,
            CASE WHEN (m.flags & 1) != 0 THEN 1 ELSE 0 END AS is_read,
            COALESCE(mb.url, '')    AS mailbox_url,
            m.mailbox               AS mailbox_id
        FROM messages m
        LEFT JOIN subjects  s  ON m.subject = s.ROWID
        LEFT JOIN addresses a  ON m.sender  = a.ROWID
        LEFT JOIN mailboxes mb ON m.mailbox = mb.ROWID
        {where_clause}
        ORDER BY m.date_received DESC
        LIMIT ? OFFSET ?
    """
    params += [limit, offset]

    try:
        rows = conn.execute(sql, params).fetchall()
        result = _rows_to_dicts(rows)
        # Cast is_read to bool
        for row in result:
            row["is_read"] = bool(row.get("is_read", 0))
        return result
    except sqlite3.OperationalError as exc:
        log.warning("list_messages failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Single-message fetch
# ---------------------------------------------------------------------------


def get_message(conn: sqlite3.Connection, message_id: int) -> dict[str, Any] | None:
    """Fetch full metadata for a single message.

    Args:
        conn:       An open connection returned by :func:`open_envelope_index`.
        message_id: The ``ROWID`` of the message in the ``messages`` table.

    Returns:
        A dict with all available header metadata, or None if not found.
        Keys include everything from :func:`list_messages` plus:
          - ``flags``        (int) — raw bitmask
          - ``recipients``   (list[dict]) — list of {address, name, type}
          - ``thread_id``    (int | None)
    """
    if not _check_required_tables(conn, ["messages", "subjects", "addresses", "mailboxes"]):
        log.warning("Required tables missing — cannot fetch message")
        return None

    sql = """
        SELECT
            m.ROWID                 AS message_id,
            COALESCE(s.subject, '') AS subject,
            COALESCE(a.address, '') AS sender_address,
            COALESCE(a.comment, '') AS sender_name,
            m.date_sent             AS date_sent,
            m.date_received         AS date_received,
            m.date_last_viewed      AS date_last_viewed,
            CASE WHEN (m.flags & 1) != 0 THEN 1 ELSE 0 END AS is_read,
            m.flags                 AS flags,
            COALESCE(mb.url, '')    AS mailbox_url,
            m.mailbox               AS mailbox_id,
            m.conversation_id       AS thread_id
        FROM messages m
        LEFT JOIN subjects  s  ON m.subject = s.ROWID
        LEFT JOIN addresses a  ON m.sender  = a.ROWID
        LEFT JOIN mailboxes mb ON m.mailbox = mb.ROWID
        WHERE m.ROWID = ?
        LIMIT 1
    """
    try:
        row = conn.execute(sql, (message_id,)).fetchone()
        if row is None:
            return None
        result = _row_to_dict(row)
        assert result is not None
        result["is_read"] = bool(result.get("is_read", 0))

        # Attach recipient list if the table exists
        result["recipients"] = _fetch_recipients(conn, message_id)
        return result
    except sqlite3.OperationalError as exc:
        log.warning("get_message(%d) failed: %s", message_id, exc)
        return None


def _fetch_recipients(
    conn: sqlite3.Connection, message_id: int
) -> list[dict[str, Any]]:
    """Return recipients for a message as a list of dicts.

    Returns an empty list if the recipients table is absent or the query fails.
    """
    if not _table_exists(conn, "recipients"):
        return []

    # type column: 0=to, 1=cc, 2=bcc (empirically observed)
    _TYPE_MAP = {0: "to", 1: "cc", 2: "bcc"}

    sql = """
        SELECT
            COALESCE(a.address, '') AS address,
            COALESCE(a.comment, '') AS name,
            r.type                  AS type_code
        FROM recipients r
        LEFT JOIN addresses a ON r.address_id = a.ROWID
        WHERE r.message_id = ?
    """
    try:
        rows = conn.execute(sql, (message_id,)).fetchall()
        return [
            {
                "address": row["address"],
                "name": row["name"],
                "type": _TYPE_MAP.get(row["type_code"], str(row["type_code"])),
            }
            for row in rows
        ]
    except sqlite3.OperationalError as exc:
        log.warning("_fetch_recipients(%d) failed: %s", message_id, exc)
        return []


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def search_messages(
    conn: sqlite3.Connection,
    query: str,
    mailbox: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search messages by subject or sender address/name.

    The search is case-insensitive and matches substrings.

    Args:
        conn:    An open connection returned by :func:`open_envelope_index`.
        query:   Substring to match against subject, sender address, or sender
                 display name.
        mailbox: Optional IMAP URL substring to restrict the search to one mailbox.
        limit:   Maximum number of results (capped at 200).

    Returns:
        Same shape as :func:`list_messages`.
    """
    if not _check_required_tables(conn, ["messages", "subjects", "addresses", "mailboxes"]):
        log.warning("Required tables missing — returning empty search results")
        return []

    if not query or not query.strip():
        return []

    limit = min(limit, 200)
    like_query = f"%{query.strip()}%"

    conditions = [
        "(s.subject LIKE ? OR a.address LIKE ? OR a.comment LIKE ?)"
    ]
    params: list[Any] = [like_query, like_query, like_query]

    if mailbox is not None:
        conditions.append("mb.url LIKE ?")
        params.append(f"%{mailbox}%")

    where_clause = "WHERE " + " AND ".join(conditions)

    sql = f"""
        SELECT
            m.ROWID                 AS message_id,
            COALESCE(s.subject, '') AS subject,
            COALESCE(a.address, '') AS sender_address,
            COALESCE(a.comment, '') AS sender_name,
            m.date_sent             AS date_sent,
            m.date_received         AS date_received,
            m.date_last_viewed      AS date_last_viewed,
            CASE WHEN (m.flags & 1) != 0 THEN 1 ELSE 0 END AS is_read,
            COALESCE(mb.url, '')    AS mailbox_url,
            m.mailbox               AS mailbox_id
        FROM messages m
        LEFT JOIN subjects  s  ON m.subject = s.ROWID
        LEFT JOIN addresses a  ON m.sender  = a.ROWID
        LEFT JOIN mailboxes mb ON m.mailbox = mb.ROWID
        {where_clause}
        ORDER BY m.date_received DESC
        LIMIT ?
    """
    params.append(limit)

    try:
        rows = conn.execute(sql, params).fetchall()
        result = _rows_to_dicts(rows)
        for row in result:
            row["is_read"] = bool(row.get("is_read", 0))
        return result
    except sqlite3.OperationalError as exc:
        log.warning("search_messages(%r) failed: %s", query, exc)
        return []


# ---------------------------------------------------------------------------
# Sender stats
# ---------------------------------------------------------------------------


def get_sender_stats(conn: sqlite3.Connection, address: str) -> dict[str, Any]:
    """Return engagement statistics for a sender email address.

    "Reply rate" is approximated as the proportion of received messages from
    this sender that have a corresponding message in the Sent mailbox (detected
    by mailbox URL containing ``Sent`` or ``SENT``).

    Args:
        conn:    An open connection returned by :func:`open_envelope_index`.
        address: The sender's email address (exact match, case-insensitive).

    Returns:
        A dict with keys:
          - ``address``             (str)
          - ``message_count``       (int) — total messages from this sender
          - ``unread_count``        (int) — unread messages from this sender
          - ``first_seen``          (int | None) — earliest date_received timestamp
          - ``last_seen``           (int | None) — most recent date_received timestamp
          - ``replied_count``       (int) — approximate number of threads replied to
          - ``reply_rate``          (float) — replied_count / message_count, or 0.0
          - ``mailboxes``           (list[str]) — distinct mailbox URLs seen
    """
    empty: dict[str, Any] = {
        "address": address,
        "message_count": 0,
        "unread_count": 0,
        "first_seen": None,
        "last_seen": None,
        "replied_count": 0,
        "reply_rate": 0.0,
        "mailboxes": [],
    }

    if not _check_required_tables(conn, ["messages", "addresses", "mailboxes"]):
        log.warning("Required tables missing — returning empty sender stats")
        return empty

    # Aggregate stats for all messages from this sender
    agg_sql = """
        SELECT
            COUNT(m.ROWID)  AS message_count,
            SUM(CASE WHEN (m.flags & 1) = 0 THEN 1 ELSE 0 END) AS unread_count,
            MIN(m.date_received) AS first_seen,
            MAX(m.date_received) AS last_seen
        FROM messages m
        JOIN addresses a ON m.sender = a.ROWID
        WHERE LOWER(a.address) = LOWER(?)
    """
    try:
        agg_row = conn.execute(agg_sql, (address,)).fetchone()
    except sqlite3.OperationalError as exc:
        log.warning("get_sender_stats aggregate query failed: %s", exc)
        return empty

    if agg_row is None or agg_row["message_count"] == 0:
        return empty

    message_count = agg_row["message_count"] or 0
    unread_count = agg_row["unread_count"] or 0

    # Distinct mailboxes
    mailbox_sql = """
        SELECT DISTINCT mb.url
        FROM messages m
        JOIN addresses a  ON m.sender  = a.ROWID
        JOIN mailboxes mb ON m.mailbox = mb.ROWID
        WHERE LOWER(a.address) = LOWER(?)
          AND mb.url IS NOT NULL
    """
    try:
        mb_rows = conn.execute(mailbox_sql, (address,)).fetchall()
        mailboxes = [r["url"] for r in mb_rows if r["url"]]
    except sqlite3.OperationalError as exc:
        log.warning("get_sender_stats mailbox query failed: %s", exc)
        mailboxes = []

    # Approximate reply rate: count threads where the user sent a reply.
    # We look for messages in Sent mailboxes that share a conversation_id with
    # a message from this sender.  Falls back to 0 if threads table is absent.
    replied_count = 0
    if _table_exists(conn, "messages") and message_count > 0:
        reply_sql = """
            SELECT COUNT(DISTINCT sent.conversation_id) AS replied_count
            FROM messages sent
            JOIN mailboxes sent_mb ON sent.mailbox = sent_mb.ROWID
            WHERE (
                UPPER(sent_mb.url) LIKE '%SENT%'
            )
            AND sent.conversation_id IN (
                SELECT DISTINCT m.conversation_id
                FROM messages m
                JOIN addresses a ON m.sender = a.ROWID
                WHERE LOWER(a.address) = LOWER(?)
                  AND m.conversation_id IS NOT NULL
            )
        """
        try:
            reply_row = conn.execute(reply_sql, (address,)).fetchone()
            if reply_row:
                replied_count = reply_row["replied_count"] or 0
        except sqlite3.OperationalError as exc:
            log.warning("get_sender_stats reply query failed: %s", exc)

    reply_rate = replied_count / message_count if message_count > 0 else 0.0

    return {
        "address": address,
        "message_count": message_count,
        "unread_count": unread_count,
        "first_seen": agg_row["first_seen"],
        "last_seen": agg_row["last_seen"],
        "replied_count": replied_count,
        "reply_rate": round(reply_rate, 4),
        "mailboxes": mailboxes,
    }
