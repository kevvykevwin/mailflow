"""FastMCP server for mailflow — the MCP interface Claude Code uses to interact with email.

Entry point: python -m mailflow.server

Exposes all mailflow features as MCP tools grouped into:
  - READ tools   (list, get, search, stats, AI summaries)
  - WRITE tools  (approve, block, classify, move, mark replied, reclassify)
  - CONFIG tools (reminder window)
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.types import ToolAnnotations

from fastmcp import Context, FastMCP

from mailflow.core.config import Config
from mailflow.core.sqlite_reader import (
    discover_mail_path,
    get_message,
    list_mailboxes,
    list_messages,
    open_envelope_index,
    search_messages,
)
from mailflow.features.classifier import (
    VALID_CATEGORIES,
    ClassificationResult,
    classify_message,
    get_classification_stats,
    record_correction,
    save_classification,
)
from mailflow.features.llm import extract_action_items, get_backend, summarize_email
from mailflow.features.reply_tracker import (
    get_reply_tracker_stats,
    get_unanswered,
    mark_replied,
    set_sender_window,
)
from mailflow.features.screener import (
    approve_sender,
    block_sender,
    get_screener_stats,
    get_screening_queue,
)
from mailflow.features.search import get_index_stats, init_search_index, search_keyword
from mailflow.protocol import DaemonClient

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output formatting helpers
# ---------------------------------------------------------------------------

_PIPE = "|"


def _fmt_timestamp(ts: float | int | None) -> str:
    """Convert a Unix timestamp to a human-readable local datetime string."""
    if ts is None or ts == 0:
        return "—"
    try:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone()
        return dt.strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return str(ts)


def _csv_row(*fields: Any) -> str:
    """Return a pipe-delimited row, escaping any embedded pipes."""
    return _PIPE.join(str(f).replace(_PIPE, "/") for f in fields)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

_STATE_DB_PATH = (
    Path.home() / "Library" / "Application Support" / "mailflow" / "state.db"
)
_SCHEMA_PATH = Path(__file__).parent / "db" / "schema.sql"


@asynccontextmanager
async def lifespan(server: FastMCP):  # type: ignore[type-arg]
    """Open mail DB + state DB connections and yield them to all tools."""
    # ── Mail.app Envelope Index ───────────────────────────────────────────
    mail_db: sqlite3.Connection | None = None
    mail_path: Path | None = None
    mail_error: str | None = None

    try:
        mail_path = discover_mail_path()
        mail_db = open_envelope_index(mail_path)
        log.info("Opened Envelope Index at %s", mail_path)
    except FileNotFoundError as exc:
        mail_error = str(exc)
        log.warning("Mail.app data not found: %s", exc)

    # ── mailflow state DB ─────────────────────────────────────────────────
    _STATE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    state_db = sqlite3.connect(str(_STATE_DB_PATH), check_same_thread=False)
    state_db.row_factory = sqlite3.Row

    # Apply schema (idempotent — all CREATE TABLE IF NOT EXISTS)
    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    state_db.executescript(schema)
    state_db.commit()

    # ── Search index ──────────────────────────────────────────────────────
    try:
        init_search_index(state_db)
    except Exception as exc:
        log.warning("init_search_index failed: %s", exc)

    cfg = Config.load_default()
    daemon = DaemonClient()

    yield {
        "mail_db": mail_db,
        "state_db": state_db,
        "mail_path": mail_path,
        "mail_error": mail_error,
        "cfg": cfg,
        "daemon": daemon,
    }

    state_db.close()
    if mail_db is not None:
        mail_db.close()


# ---------------------------------------------------------------------------
# Server instance
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="mailflow",
    instructions=(
        "Email power tools for macOS Mail.app. "
        "Provides screening, classification, reply tracking, search, and AI triage. "
        "Use list_emails to browse, search to find messages, get_email to read one, "
        "get_priority_inbox for a triage overview, and get_stats for system health."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Internal: dependency helpers
# ---------------------------------------------------------------------------

def _ctx_get(ctx: Context, key: str) -> Any:
    """Retrieve a value from the lifespan context."""
    return ctx.lifespan_context[key]


def _require_mail_db(ctx: Context) -> sqlite3.Connection:
    """Return mail_db or raise a clear error if Mail.app data was not found."""
    mail_db = _ctx_get(ctx, "mail_db")
    if mail_db is None:
        mail_error = _ctx_get(ctx, "mail_error") or "Mail.app data directory not found."
        raise RuntimeError(
            f"Cannot access Mail.app database: {mail_error} "
            "Ensure macOS Mail.app has been opened at least once."
        )
    return mail_db


def _require_daemon(ctx: Context) -> DaemonClient:
    """Return daemon client. Callers must handle connection errors gracefully."""
    return _ctx_get(ctx, "daemon")


# ---------------------------------------------------------------------------
# READ tools
# ---------------------------------------------------------------------------

_READ = ToolAnnotations(readOnlyHint=True)
_WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False)
_WRITE_DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)


@mcp.tool(annotations=_READ)
def list_emails(
    ctx: Context,
    mailbox: str | None = None,
    limit: int = 20,
    unread_only: bool = False,
) -> str:
    """List emails from Mail.app. Returns pipe-delimited CSV.

    Args:
        mailbox: Optional IMAP URL substring to filter (e.g. 'INBOX', 'Sent').
        limit: Max messages to return (default 20, max 100).
        unread_only: If true, only return unread messages.
    """
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return str(exc)

    rows = list_messages(
        mail_db,
        mailbox=mailbox,
        limit=min(limit, 100),
        unread_only=unread_only,
    )

    if not rows:
        return "No messages found."

    lines = [_csv_row("message_id", "subject", "sender", "date", "read")]
    for r in rows:
        lines.append(
            _csv_row(
                r["message_id"],
                r.get("subject") or "(no subject)",
                r.get("sender_address") or r.get("sender_name") or "unknown",
                _fmt_timestamp(r.get("date_received")),
                "yes" if r.get("is_read") else "no",
            )
        )
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def get_email(ctx: Context, message_id: int) -> str:
    """Fetch full metadata for a single email by its message_id.

    Args:
        message_id: The integer message ID from list_emails or search results.
    """
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return str(exc)

    msg = get_message(mail_db, message_id)
    if msg is None:
        return f"Message #{message_id} not found."

    recipients = msg.get("recipients") or []
    to_list = ", ".join(
        r["address"] for r in recipients if r.get("type") == "to"
    ) or "—"
    cc_list = ", ".join(
        r["address"] for r in recipients if r.get("type") == "cc"
    ) or "—"

    lines = [
        f"Message #{message_id}",
        f"Subject: {msg.get('subject') or '(no subject)'}",
        f"From: {msg.get('sender_name') or ''} <{msg.get('sender_address') or ''}>".strip(),
        f"To: {to_list}",
        f"Cc: {cc_list}",
        f"Date: {_fmt_timestamp(msg.get('date_received'))}",
        f"Read: {'yes' if msg.get('is_read') else 'no'}",
        f"Mailbox: {msg.get('mailbox_url') or '—'}",
        f"Thread ID: {msg.get('thread_id') or '—'}",
    ]
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def search(
    ctx: Context,
    query: str,
    limit: int = 20,
    sender: str | None = None,
) -> str:
    """Search emails by keyword. Uses FTS5 index when available, else substring match.

    Args:
        query: Search terms (subject, body, sender).
        limit: Max results (default 20).
        sender: Optional sender address substring filter.
    """
    state_db = _ctx_get(ctx, "state_db")
    limit = min(limit, 100)

    # Try FTS5 first
    fts_results = search_keyword(state_db, query, limit=limit, sender=sender)
    if fts_results:
        lines = [_csv_row("message_id", "subject", "sender", "snippet")]
        for r in fts_results:
            snippet = (r.get("snippet") or "").replace("\n", " ")[:100]
            lines.append(
                _csv_row(
                    r["message_id"],
                    r.get("subject") or "(no subject)",
                    r.get("sender") or "unknown",
                    snippet,
                )
            )
        return "\n".join(lines)

    # Fall back to Envelope Index substring search
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return f"FTS index empty and Mail.app unavailable: {exc}"

    rows = search_messages(mail_db, query, limit=limit)
    if not rows:
        return f"No results for '{query}'."

    lines = [_csv_row("message_id", "subject", "sender", "date")]
    for r in rows:
        lines.append(
            _csv_row(
                r["message_id"],
                r.get("subject") or "(no subject)",
                r.get("sender_address") or "unknown",
                _fmt_timestamp(r.get("date_received")),
            )
        )
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def get_screening_queue_tool(ctx: Context, limit: int = 20) -> str:
    """Show first-time senders waiting for approval or blocking.

    Returns pipe-delimited CSV with address, display name, first/last seen.

    Args:
        limit: Max senders to return (default 20).
    """
    state_db = _ctx_get(ctx, "state_db")
    queue = get_screening_queue(state_db, limit=limit)

    if not queue:
        return "Screening queue is empty."

    lines = [_csv_row("address", "display_name", "first_seen", "last_seen")]
    for row in queue:
        lines.append(
            _csv_row(
                row["address"],
                row.get("display_name") or "—",
                _fmt_timestamp(row.get("first_seen")),
                _fmt_timestamp(row.get("last_seen")),
            )
        )
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def get_unanswered_tool(ctx: Context, limit: int = 20, include_all: bool = False) -> str:
    """Show sent emails that haven't received a reply yet.

    By default returns only overdue messages (past the reminder window).

    Args:
        limit: Max messages to return (default 20).
        include_all: If true, include messages not yet past due date.
    """
    state_db = _ctx_get(ctx, "state_db")
    messages = get_unanswered(state_db, limit=limit, include_not_yet_due=include_all)

    if not messages:
        due_str = "" if include_all else " overdue"
        return f"No{due_str} unanswered messages."

    lines = [_csv_row("message_id", "sent_to", "sent_at", "days_waiting", "overdue")]
    for m in messages:
        lines.append(
            _csv_row(
                m.message_id,
                m.sent_to,
                _fmt_timestamp(m.sent_at),
                f"{m.days_waiting:.1f}",
                "yes" if m.is_overdue else "no",
            )
        )
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def get_priority_inbox(ctx: Context, limit: int = 20) -> str:
    """Triage overview: unread VIP emails + overdue follow-ups + screening queue size.

    Args:
        limit: Max messages per section (default 20).
    """
    state_db = _ctx_get(ctx, "state_db")
    sections: list[str] = []

    # ── VIP unread ────────────────────────────────────────────────────────
    try:
        mail_db = _require_mail_db(ctx)
        vip_rows = list_messages(mail_db, limit=limit, unread_only=True)
        # Filter to messages classified as VIP in state_db
        if vip_rows:
            vip_ids = {r["message_id"] for r in vip_rows}
            vip_classifications = state_db.execute(
                "SELECT message_id FROM classifications WHERE category = 'vip'"
            ).fetchall()
            classified_vip_ids = {r["message_id"] for r in vip_classifications}
            vip_unread = [r for r in vip_rows if r["message_id"] in classified_vip_ids]
        else:
            vip_unread = []

        if vip_unread:
            vip_lines = ["=== Unread VIP ==="]
            for r in vip_unread[:limit]:
                vip_lines.append(
                    f"  #{r['message_id']} | {r.get('subject') or '(no subject)'} "
                    f"| from {r.get('sender_address') or 'unknown'}"
                )
            sections.append("\n".join(vip_lines))
    except Exception as exc:
        sections.append(f"=== Unread VIP ===\n  (unavailable: {exc})")

    # ── Overdue unanswered ────────────────────────────────────────────────
    overdue = get_unanswered(state_db, limit=limit, include_not_yet_due=False)
    if overdue:
        od_lines = ["=== Overdue Follow-ups ==="]
        for m in overdue:
            od_lines.append(
                f"  {m.message_id} | to {m.sent_to} "
                f"| {m.days_waiting:.1f} days ago"
            )
        sections.append("\n".join(od_lines))
    else:
        sections.append("=== Overdue Follow-ups ===\n  None")

    # ── Screening queue ───────────────────────────────────────────────────
    screener_stats = get_screener_stats(state_db)
    pending = screener_stats.get("pending", 0)
    sections.append(
        f"=== Screening Queue ===\n  {pending} sender(s) awaiting review "
        f"(use get_screening_queue_tool to inspect)"
    )

    return "\n\n".join(sections)


@mcp.tool(annotations=_READ)
def get_stats(ctx: Context) -> str:
    """Show aggregate statistics: screener, classifier, reply tracker, search index."""
    state_db = _ctx_get(ctx, "state_db")

    screener = get_screener_stats(state_db)
    classifier = get_classification_stats(state_db)
    tracker = get_reply_tracker_stats(state_db)
    index = get_index_stats(state_db)

    avg_resp = tracker.get("avg_response_time_hours")
    avg_resp_str = f"{avg_resp:.1f}h" if avg_resp is not None else "—"

    lines = [
        "=== Screener ===",
        f"  Allowed: {screener.get('allowed', 0)}",
        f"  Blocked: {screener.get('blocked', 0)}",
        f"  Pending: {screener.get('pending', 0)}",
        f"  Total:   {screener.get('total', 0)}",
        "",
        "=== Classifier ===",
        f"  Total classified: {classifier.get('total', 0)}",
        f"  By category: {classifier.get('by_category', {})}",
        f"  Corrections: {classifier.get('corrections', 0)}",
        f"  Shadow mode: {classifier.get('shadow_count', 0)} / Active: {classifier.get('active_count', 0)}",
        "",
        "=== Reply Tracker ===",
        f"  Tracked: {tracker.get('total_tracked', 0)}",
        f"  Awaiting reply: {tracker.get('awaiting_reply', 0)}",
        f"  Overdue: {tracker.get('overdue', 0)}",
        f"  Replied: {tracker.get('replied', 0)}",
        f"  Avg response time: {avg_resp_str}",
        "",
        "=== Search Index ===",
        f"  Indexed: {index.get('total_indexed', 0)}",
        f"  With embeddings: {index.get('with_embeddings', 0)}",
        f"  Oldest: {_fmt_timestamp(index.get('oldest_indexed'))}",
        f"  Newest: {_fmt_timestamp(index.get('newest_indexed'))}",
    ]
    return "\n".join(lines)


@mcp.tool(annotations=_READ)
def summarize_thread(ctx: Context, message_id: int) -> str:
    """Summarize an email using the local LLM backend (Ollama/MLX).

    Falls back to returning the raw email metadata if no LLM is available.

    Args:
        message_id: The integer message ID to summarize.
    """
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return str(exc)

    msg = get_message(mail_db, message_id)
    if msg is None:
        return f"Message #{message_id} not found."

    subject = msg.get("subject") or "(no subject)"
    sender = msg.get("sender_address") or "unknown"

    backend = get_backend()
    if backend is None:
        return (
            f"No LLM backend available. Raw metadata for Claude to summarize:\n\n"
            f"Message #{message_id}\n"
            f"Subject: {subject}\n"
            f"From: {sender}\n"
            f"Date: {_fmt_timestamp(msg.get('date_received'))}\n"
            f"Mailbox: {msg.get('mailbox_url') or '—'}\n\n"
            "(Body text not available from Envelope Index — use search to find full content)"
        )

    summary = summarize_email(backend, subject=subject, body="", sender=sender)
    if not summary:
        return f"Summary unavailable for message #{message_id}."
    return f"Summary of #{message_id}:\n{summary}"


@mcp.tool(annotations=_READ)
def get_action_items(ctx: Context, message_id: int) -> str:
    """Extract action items from an email using the local LLM backend.

    Returns the raw metadata for Claude to parse if no LLM is available.

    Args:
        message_id: The integer message ID to analyze.
    """
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return str(exc)

    msg = get_message(mail_db, message_id)
    if msg is None:
        return f"Message #{message_id} not found."

    subject = msg.get("subject") or "(no subject)"

    backend = get_backend()
    if backend is None:
        return (
            f"No LLM backend available. Metadata for Claude to parse:\n\n"
            f"Subject: {subject}\n"
            f"From: {msg.get('sender_address') or 'unknown'}\n"
            f"Date: {_fmt_timestamp(msg.get('date_received'))}\n\n"
            "Please identify any action items from the subject line above."
        )

    items = extract_action_items(backend, subject=subject, body="")
    if not items:
        return f"No action items found in message #{message_id}."
    lines = [f"Action items for #{message_id}:"]
    for i, item in enumerate(items, 1):
        lines.append(f"  {i}. {item}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# WRITE tools
# ---------------------------------------------------------------------------

@mcp.tool(annotations=_WRITE)
def approve_sender_tool(ctx: Context, address: str) -> str:
    """Allow a sender through the screener — messages from them will reach the inbox.

    Args:
        address: Email address to approve.
    """
    state_db = _ctx_get(ctx, "state_db")
    try:
        approve_sender(state_db, address)
        return f"Approved: {address}"
    except Exception as exc:
        return f"Failed to approve {address}: {exc}"


@mcp.tool(annotations=_WRITE_DESTRUCTIVE)
def block_sender_tool(ctx: Context, address: str) -> str:
    """Block a sender — future messages from them will be filtered out.

    Args:
        address: Email address to block.
    """
    state_db = _ctx_get(ctx, "state_db")
    try:
        block_sender(state_db, address)
        return f"Blocked: {address}"
    except Exception as exc:
        return f"Failed to block {address}: {exc}"


@mcp.tool(annotations=_WRITE)
async def move_message(ctx: Context, message_id: int, to_mailbox: str) -> str:
    """Move a message to a different mailbox via the mailflow daemon.

    Requires the mailflow daemon to be running (mailflow-daemon).

    Args:
        message_id: The integer message ID to move.
        to_mailbox: Target mailbox name (e.g. 'VIP', 'Archive').
    """
    daemon = _require_daemon(ctx)
    response = await daemon.move_message(message_id, to_mailbox)
    if response.get("ok"):
        return f"Moved message #{message_id} to '{to_mailbox}'."
    error = response.get("error", "unknown error")
    if "daemon not running" in error.lower():
        return (
            f"Cannot move message: daemon not running. "
            f"Start it with: mailflow-daemon"
        )
    return f"Failed to move message #{message_id}: {error}"


@mcp.tool(annotations=_WRITE)
def classify_message_tool(ctx: Context, message_id: int) -> str:
    """Classify an email through the 3-tier pipeline and save the result.

    Tiers: 1=header rules, 2=behavioral scoring, 3=ML stub.

    Args:
        message_id: The integer message ID to classify.
    """
    try:
        mail_db = _require_mail_db(ctx)
    except RuntimeError as exc:
        return str(exc)

    state_db = _ctx_get(ctx, "state_db")
    cfg = _ctx_get(ctx, "cfg")

    msg = get_message(mail_db, message_id)
    if msg is None:
        return f"Message #{message_id} not found."

    subject = msg.get("subject") or ""
    sender = msg.get("sender_address") or ""

    result: ClassificationResult = classify_message(
        headers={},
        subject=subject,
        sender=sender,
        body="",
        mail_db=mail_db,
        state_db=state_db,
        cfg=cfg,
    )
    save_classification(state_db, message_id, result)

    signals_str = "; ".join(result.signals) if result.signals else "none"
    return (
        f"Classified #{message_id}: category={result.category} "
        f"confidence={result.confidence:.2f} tier={result.tier}\n"
        f"Signals: {signals_str}"
    )


@mcp.tool(annotations=_WRITE)
def mark_replied_tool(ctx: Context, message_id: str) -> str:
    """Mark a tracked sent message as having received a reply.

    Args:
        message_id: The Message-ID string (from reply_tracking) or synthetic envelope ID.
    """
    state_db = _ctx_get(ctx, "state_db")
    mark_replied(state_db, message_id)
    return f"Marked as replied: {message_id}"


@mcp.tool(annotations=_WRITE)
def reclassify(ctx: Context, message_id: int, new_category: str) -> str:
    """Correct the classification of a message (feeds ML training data).

    Valid categories: vip, newsletter, receipt, notification, personal, work, unknown.

    Args:
        message_id: The integer message ID to reclassify.
        new_category: The correct category string.
    """
    if new_category not in VALID_CATEGORIES:
        return (
            f"Invalid category '{new_category}'. "
            f"Valid options: {', '.join(sorted(VALID_CATEGORIES))}"
        )

    state_db = _ctx_get(ctx, "state_db")

    # Look up existing classification
    row = state_db.execute(
        "SELECT category FROM classifications WHERE message_id = ?",
        (message_id,),
    ).fetchone()

    old_category = row["category"] if row else "unknown"

    if old_category == new_category:
        return f"Message #{message_id} is already classified as '{new_category}'."

    try:
        record_correction(state_db, message_id, old_category, new_category)
    except Exception as exc:
        return f"Failed to record correction: {exc}"

    # Persist the new classification
    new_result = ClassificationResult(
        category=new_category,
        confidence=1.0,
        tier=1,
        signals=["user correction"],
    )
    try:
        save_classification(state_db, message_id, new_result, shadow_only=False)
    except Exception as exc:
        return f"Correction recorded but save failed: {exc}"

    return (
        f"Reclassified #{message_id}: '{old_category}' → '{new_category}' "
        f"(correction recorded for ML training)"
    )


# ---------------------------------------------------------------------------
# CONFIG tools
# ---------------------------------------------------------------------------

@mcp.tool(annotations=_WRITE)
def set_reminder_window(
    ctx: Context,
    days: int,
    sender: str | None = None,
) -> str:
    """Set the reply reminder window — how many days before a sent email is flagged.

    If sender is provided, sets a per-sender override. Otherwise updates the
    global default in the config file.

    Args:
        days: Number of days to wait before flagging as unanswered (minimum 1).
        sender: Optional email address for a per-sender override.
    """
    if days < 1:
        return "days must be >= 1."

    state_db = _ctx_get(ctx, "state_db")
    cfg = _ctx_get(ctx, "cfg")

    if sender:
        set_sender_window(state_db, sender, days)
        return f"Per-sender reminder window set: {sender} → {days} day(s)"

    cfg.set("reminder_window_days", days)
    cfg.save()
    return f"Global reminder window updated to {days} day(s)."


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
