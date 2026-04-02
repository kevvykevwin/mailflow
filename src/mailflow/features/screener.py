"""Screener feature — Hey.com-style first-time sender quarantine.

Detects first-time senders and holds them for user approval before messages
reach the inbox.  All classification logic is pure (returns a ScreenResult);
the caller (daemon) decides whether to act based on shadow mode.

Public API
----------
- normalize_address(address) -> str
- extract_list_id(headers) -> str | None
- is_known_sender(db, address) -> bool
- get_sender_status(db, address) -> str | None
- approve_sender(db, address, display_name) -> None
- block_sender(db, address) -> None
- get_screening_queue(db, limit) -> list[dict]
- get_screener_stats(db) -> dict
- seed_known_senders(db, mail_db) -> int
- screen_message(db, sender_address, headers) -> ScreenResult
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

# Matches noreply-style automated senders (case-insensitive applied via normalize)
_NOREPLY_RE = re.compile(r"^(no[\.\-]?reply|do[\.\-]?not[\.\-]?reply)@")

# Extracts list identifier from List-Id header values like:
#   <announcements.example.com>  or  Example List <announcements.example.com>
_LIST_ID_ANGLE_RE = re.compile(r"<([^>]+)>")

# Gmail dot normalization — only valid local part characters
_GMAIL_DOT_RE = re.compile(r"\.")

# Gmail plus-alias stripping
_GMAIL_PLUS_RE = re.compile(r"\+[^@]+")

_GMAIL_DOMAINS = frozenset({"gmail.com", "googlemail.com"})


# ---------------------------------------------------------------------------
# Address normalization
# ---------------------------------------------------------------------------


def normalize_address(address: str) -> str:
    """Return a canonical, lowercase email address.

    Transformations applied:
    - Strip surrounding whitespace
    - Lowercase everything
    - Strip Gmail ``+tag`` aliases: ``user+tag@gmail.com`` → ``user@gmail.com``
    - Remove Gmail dots in local part (dot-insensitive delivery):
      ``j.o.h.n@gmail.com`` → ``john@gmail.com``
      Only applied for @gmail.com and @googlemail.com.

    Returns an empty string for empty, whitespace-only, or structurally invalid
    input (no ``@`` after stripping).

    Args:
        address: Raw email address string.

    Returns:
        Normalized email string, or empty string on invalid input.
    """
    if not address or not address.strip():
        return ""

    addr = address.strip().lower()

    # Must contain exactly one @
    if addr.count("@") != 1:
        return ""

    local, domain = addr.split("@", 1)

    if not local or not domain:
        return ""

    # Strip Gmail plus-alias before dot normalization
    if domain in _GMAIL_DOMAINS:
        local = _GMAIL_PLUS_RE.sub("", local)
        local = _GMAIL_DOT_RE.sub("", local)

    if not local:
        return ""

    return f"{local}@{domain}"


# ---------------------------------------------------------------------------
# Mailing list detection
# ---------------------------------------------------------------------------


def extract_list_id(headers: dict[str, str]) -> str | None:
    """Extract a mailing list identifier from email headers.

    Checks for the RFC 2919 ``List-Id`` header.  If present, extracts the
    list identifier (the part inside angle brackets when present, otherwise
    the full header value stripped of whitespace).

    Args:
        headers: Dict of header name → value (case-insensitive lookup attempted
                 for both ``List-Id`` and ``list-id``).

    Returns:
        The list identifier string, or None if no List-Id header exists.
    """
    # Try both capitalizations — callers may normalise differently
    list_id_value = headers.get("List-Id") or headers.get("list-id")

    if not list_id_value:
        return None

    list_id_value = list_id_value.strip()
    if not list_id_value:
        return None

    match = _LIST_ID_ANGLE_RE.search(list_id_value)
    if match:
        return match.group(1).strip()

    # No angle brackets — use the raw value
    return list_id_value


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def _upsert_sender(
    db: sqlite3.Connection,
    address: str,
    status: str,
    display_name: str | None = None,
    source: str = "manual",
) -> None:
    """Insert or update a sender row in known_senders.

    On conflict (same normalized address) the status, display_name, source,
    last_seen, and updated_at columns are refreshed.  first_seen and created_at
    are only written on initial insert.

    Args:
        db:           Open mailflow state DB connection (read-write).
        address:      Already-normalized email address.
        status:       One of 'allowed', 'blocked', 'pending'.
        display_name: Optional human-readable display name.
        source:       One of 'contacts', 'replied', 'manual', 'discovered'.
    """
    now = time.time()
    db.execute(
        """
        INSERT INTO known_senders
            (address, display_name, status, source, first_seen, last_seen,
             created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(address) DO UPDATE SET
            status       = excluded.status,
            display_name = COALESCE(excluded.display_name, display_name),
            source       = excluded.source,
            last_seen    = excluded.last_seen,
            updated_at   = excluded.updated_at
        """,
        (address, display_name, status, source, now, now, now, now),
    )
    db.commit()


# ---------------------------------------------------------------------------
# Known sender queries
# ---------------------------------------------------------------------------


def is_known_sender(db: sqlite3.Connection, address: str) -> bool:
    """Return True if *address* has status 'allowed' in known_senders.

    Args:
        db:      Open mailflow state DB connection.
        address: Raw email address (will be normalized before lookup).

    Returns:
        True only when the normalized address exists with status='allowed'.
    """
    normalized = normalize_address(address)
    if not normalized:
        return False

    row = db.execute(
        "SELECT 1 FROM known_senders WHERE address = ? AND status = 'allowed'",
        (normalized,),
    ).fetchone()
    return row is not None


def get_sender_status(db: sqlite3.Connection, address: str) -> str | None:
    """Return the screening status for *address*, or None if unknown.

    Args:
        db:      Open mailflow state DB connection.
        address: Raw email address (will be normalized before lookup).

    Returns:
        One of 'allowed', 'blocked', 'pending', or None.
    """
    normalized = normalize_address(address)
    if not normalized:
        return None

    row = db.execute(
        "SELECT status FROM known_senders WHERE address = ?",
        (normalized,),
    ).fetchone()
    return row[0] if row else None


def approve_sender(
    db: sqlite3.Connection,
    address: str,
    display_name: str | None = None,
) -> None:
    """Mark *address* as 'allowed', upserting into known_senders.

    Args:
        db:           Open mailflow state DB connection (read-write).
        address:      Raw email address (will be normalized).
        display_name: Optional display name to store alongside the address.
    """
    normalized = normalize_address(address)
    if not normalized:
        log.warning("approve_sender: invalid address %r — skipping", address)
        return

    log.info("Approving sender: %s", normalized)
    _upsert_sender(db, normalized, status="allowed", display_name=display_name, source="manual")


def block_sender(db: sqlite3.Connection, address: str) -> None:
    """Mark *address* as 'blocked', upserting into known_senders.

    Args:
        db:      Open mailflow state DB connection (read-write).
        address: Raw email address (will be normalized).
    """
    normalized = normalize_address(address)
    if not normalized:
        log.warning("block_sender: invalid address %r — skipping", address)
        return

    log.info("Blocking sender: %s", normalized)
    _upsert_sender(db, normalized, status="blocked", source="manual")


def get_screening_queue(
    db: sqlite3.Connection,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return pending senders awaiting user review.

    Sorted by last_seen descending (most recent first) so the user sees the
    freshest unreviewed senders at the top.

    Args:
        db:    Open mailflow state DB connection.
        limit: Maximum rows to return (default 50).

    Returns:
        List of dicts with keys: address, display_name, first_seen, last_seen,
        reply_count, open_count, source.
    """
    limit = max(1, limit)
    rows = db.execute(
        """
        SELECT address, display_name, first_seen, last_seen,
               reply_count, open_count, source
        FROM known_senders
        WHERE status = 'pending'
        ORDER BY last_seen DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    return [dict(row) for row in rows]


def get_screener_stats(db: sqlite3.Connection) -> dict[str, int]:
    """Return count of known_senders grouped by status.

    Args:
        db: Open mailflow state DB connection.

    Returns:
        Dict with keys 'allowed', 'blocked', 'pending', 'total' (all ints).
    """
    rows = db.execute(
        "SELECT status, COUNT(*) AS cnt FROM known_senders GROUP BY status"
    ).fetchall()

    stats: dict[str, int] = {"allowed": 0, "blocked": 0, "pending": 0}
    for row in rows:
        status = row[0]
        count = row[1]
        if status in stats:
            stats[status] = count

    stats["total"] = sum(stats.values())
    return stats


# ---------------------------------------------------------------------------
# Seeding from Mail.app Envelope Index
# ---------------------------------------------------------------------------


def seed_known_senders(
    db: sqlite3.Connection,
    mail_db: sqlite3.Connection,
) -> int:
    """Bootstrap known_senders from addresses you've emailed or replied to.

    Scans the Mail.app Envelope Index for:
    1. All recipient addresses in Sent mailboxes.
    2. All sender addresses whose conversation thread also has a message in a
       Sent mailbox (i.e. you replied to them).

    All discovered addresses are inserted as 'allowed' with source='replied'.
    Addresses already present in known_senders are updated in-place (status
    is set to 'allowed' if not already blocked).

    Args:
        db:      Open mailflow state DB connection (read-write).
        mail_db: Open Envelope Index connection (read-only).

    Returns:
        Number of new addresses added to known_senders (upserted rows not
        previously present).
    """
    now = time.time()

    # ── 1. Collect addresses from Sent mailboxes ──────────────────────────

    # Recipient addresses in any Sent mailbox
    sent_recipients_sql = """
        SELECT DISTINCT a.address
        FROM messages m
        JOIN mailboxes mb    ON m.mailbox  = mb.ROWID
        JOIN recipients r    ON r.message_id = m.ROWID
        JOIN addresses a     ON r.address_id = a.ROWID
        WHERE UPPER(mb.url) LIKE '%SENT%'
          AND a.address IS NOT NULL
          AND a.address != ''
    """

    # ── 2. Collect senders we replied to (conversation overlap) ──────────

    replied_senders_sql = """
        SELECT DISTINCT sender_addr.address
        FROM messages sent_msg
        JOIN mailboxes sent_mb ON sent_msg.mailbox = sent_mb.ROWID
        JOIN messages recv_msg ON recv_msg.conversation_id = sent_msg.conversation_id
        JOIN addresses sender_addr ON recv_msg.sender = sender_addr.ROWID
        WHERE UPPER(sent_mb.url) LIKE '%SENT%'
          AND sent_msg.conversation_id IS NOT NULL
          AND sender_addr.address IS NOT NULL
          AND sender_addr.address != ''
    """

    raw_addresses: set[str] = set()

    for sql, label in [
        (sent_recipients_sql, "sent recipients"),
        (replied_senders_sql, "replied-to senders"),
    ]:
        try:
            rows = mail_db.execute(sql).fetchall()
            for row in rows:
                raw_addr = row[0]
                if raw_addr:
                    raw_addresses.add(raw_addr)
            log.debug("seed_known_senders: fetched %d %s", len(rows), label)
        except sqlite3.OperationalError as exc:
            log.warning("seed_known_senders: query failed for %s: %s", label, exc)

    if not raw_addresses:
        log.info("seed_known_senders: no addresses found in Envelope Index")
        return 0

    # ── 3. Normalize and upsert ──────────────────────────────────────────

    # Check which addresses are already present so we can count net-new adds
    existing = {
        row[0]
        for row in db.execute("SELECT address FROM known_senders").fetchall()
    }

    added = 0
    for raw in raw_addresses:
        normalized = normalize_address(raw)
        if not normalized:
            continue

        is_new = normalized not in existing

        # Only set to 'allowed' if not already blocked — respect prior decisions
        if normalized in existing:
            current_status = db.execute(
                "SELECT status FROM known_senders WHERE address = ?", (normalized,)
            ).fetchone()
            if current_status and current_status[0] == "blocked":
                log.debug("seed_known_senders: skipping blocked sender %s", normalized)
                continue

        db.execute(
            """
            INSERT INTO known_senders
                (address, display_name, status, source, first_seen, last_seen,
                 created_at, updated_at)
            VALUES (?, NULL, 'allowed', 'replied', ?, ?, ?, ?)
            ON CONFLICT(address) DO UPDATE SET
                status     = 'allowed',
                source     = 'replied',
                last_seen  = excluded.last_seen,
                updated_at = excluded.updated_at
            WHERE status != 'blocked'
            """,
            (normalized, now, now, now, now),
        )

        if is_new:
            added += 1

    db.commit()
    log.info(
        "seed_known_senders: processed %d addresses, %d newly added",
        len(raw_addresses),
        added,
    )
    return added


# ---------------------------------------------------------------------------
# ScreenResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class ScreenResult:
    """Result of screening a single incoming message.

    Attributes:
        is_new_sender:  True if the sender was not previously in known_senders.
        sender_status:  Current DB status ('allowed', 'blocked', 'pending') or
                        None if the sender was not known before this call.
        is_mailing_list: True if a List-Id header was detected.
        list_id:        The extracted list identifier, or None.
        action:         Recommended action for the caller to take:
                        - 'allow'  — let the message through normally
                        - 'screen' — hold for user review (new/pending sender)
                        - 'block'  — sender is blocked; discard or move to trash
                        - 'skip'   — automated sender or mailing list; no screening
    """

    is_new_sender: bool
    sender_status: str | None
    is_mailing_list: bool
    list_id: str | None
    action: str  # 'allow' | 'screen' | 'block' | 'skip'

    # Populated fields for callers that want more detail
    normalized_address: str = field(default="")


# ---------------------------------------------------------------------------
# Core screening logic
# ---------------------------------------------------------------------------


def screen_message(
    db: sqlite3.Connection,
    sender_address: str,
    headers: dict[str, str],
) -> ScreenResult:
    """Classify an incoming message through the screener pipeline.

    Decision order (first match wins):
    1. Noreply pattern  → action='skip'  (automated sender, don't screen)
    2. Mailing list     → action='skip'  (handled separately by classifier)
    3. Known 'allowed'  → action='allow'
    4. Known 'blocked'  → action='block'
    5. Unknown sender   → action='screen', add to DB as 'pending'

    Does NOT move messages — it returns the recommended action.  The daemon
    caller must check ``config.get("screener_shadow_mode")`` before acting.

    Args:
        db:             Open mailflow state DB connection (read-write for case 5).
        sender_address: Raw From address from the incoming message.
        headers:        Dict of header name → value for this message.

    Returns:
        A :class:`ScreenResult` describing the classification and recommended action.
    """
    # ── Mailing list detection (done early — doesn't need a normalized addr) ──
    list_id = extract_list_id(headers)
    is_mailing_list = list_id is not None

    # ── Normalize address ──────────────────────────────────────────────────
    normalized = normalize_address(sender_address)

    # ── 1. Noreply check ──────────────────────────────────────────────────
    # Applied to normalized address (lowercase guaranteed)
    if normalized and _NOREPLY_RE.match(normalized):
        log.debug("screener: skip noreply sender %r", normalized)
        return ScreenResult(
            is_new_sender=False,
            sender_status=None,
            is_mailing_list=is_mailing_list,
            list_id=list_id,
            action="skip",
            normalized_address=normalized,
        )

    # ── 2. Mailing list check ─────────────────────────────────────────────
    if is_mailing_list:
        log.debug("screener: skip mailing list %r (list-id: %s)", normalized, list_id)
        return ScreenResult(
            is_new_sender=False,
            sender_status=None,
            is_mailing_list=True,
            list_id=list_id,
            action="skip",
            normalized_address=normalized,
        )

    # ── Invalid address after normalization ───────────────────────────────
    if not normalized:
        log.warning(
            "screener: cannot normalize sender address %r — skipping", sender_address
        )
        return ScreenResult(
            is_new_sender=False,
            sender_status=None,
            is_mailing_list=False,
            list_id=None,
            action="skip",
            normalized_address="",
        )

    # ── Look up existing status ───────────────────────────────────────────
    existing_status = get_sender_status(db, normalized)
    is_new_sender = existing_status is None

    # ── 3. Known allowed ──────────────────────────────────────────────────
    if existing_status == "allowed":
        log.debug("screener: allow known sender %r", normalized)
        return ScreenResult(
            is_new_sender=False,
            sender_status="allowed",
            is_mailing_list=False,
            list_id=None,
            action="allow",
            normalized_address=normalized,
        )

    # ── 4. Known blocked ──────────────────────────────────────────────────
    if existing_status == "blocked":
        log.debug("screener: block known-blocked sender %r", normalized)
        return ScreenResult(
            is_new_sender=False,
            sender_status="blocked",
            is_mailing_list=False,
            list_id=None,
            action="block",
            normalized_address=normalized,
        )

    # ── 5. Unknown or pending sender → quarantine ─────────────────────────
    # Add/refresh as pending so the user sees them in the screening queue
    now = time.time()
    db.execute(
        """
        INSERT INTO known_senders
            (address, display_name, status, source, first_seen, last_seen,
             created_at, updated_at)
        VALUES (?, NULL, 'pending', 'discovered', ?, ?, ?, ?)
        ON CONFLICT(address) DO UPDATE SET
            last_seen  = excluded.last_seen,
            updated_at = excluded.updated_at
        """,
        (normalized, now, now, now, now),
    )
    db.commit()

    log.info(
        "screener: new sender %r added to screening queue (was %r)",
        normalized,
        existing_status,
    )
    return ScreenResult(
        is_new_sender=is_new_sender,
        sender_status=existing_status,  # None (new) or 'pending' (re-seen)
        is_mailing_list=False,
        list_id=None,
        action="screen",
        normalized_address=normalized,
    )
