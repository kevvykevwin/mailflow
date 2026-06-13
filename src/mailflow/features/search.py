"""Dual search engine for mailflow: FTS5 keyword + sqlite-vec semantic search.

FTS5 is the primary search path and always works (no optional dependencies).
sqlite-vec and sentence-transformers are optional enhancements that degrade
gracefully when unavailable.

Index tables live in mailflow's own state DB (not Mail.app's Envelope Index).

Public API
----------
- init_search_index(state_db) -> None
- index_message(state_db, message_id, subject, body, sender, date_sent) -> None
- index_batch(state_db, messages) -> int
- build_index(state_db, mail_db, mail_path, cfg, progress_callback) -> dict
- search_keyword(state_db, query, limit, sender, date_from, date_to) -> list[dict]
- search_semantic(state_db, query_embedding, limit) -> list[dict]
- search_combined(state_db, keyword_query, semantic_embedding, limit, sender, date_from, date_to) -> list[dict]
- get_index_stats(state_db) -> dict
- generate_embedding(text) -> list[float] | None
- index_embeddings_batch(state_db, messages, batch_size) -> int
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Optional dependency: sqlite-vec
# ---------------------------------------------------------------------------

try:
    import sqlite_vec  # type: ignore[import-untyped]
    _SQLITE_VEC_AVAILABLE = True
except ImportError:
    _SQLITE_VEC_AVAILABLE = False

# ---------------------------------------------------------------------------
# Optional dependency: sentence-transformers
# ---------------------------------------------------------------------------

try:
    from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"
_EMBEDDING_DIM = 768  # nomic-embed-text-v1.5 output dimension
_MAX_EMBED_CHARS = 32768  # generous char cap approximating 8192 tokens

# Lazy-loaded model singleton — loaded on first call to generate_embedding()
_embedding_model: Any = None


# ---------------------------------------------------------------------------
# Schema initialization
# ---------------------------------------------------------------------------


def init_search_index(state_db: sqlite3.Connection) -> None:
    """Create FTS5 and search_index_meta tables if they don't exist.

    Also attempts to load the sqlite-vec extension and create the vector
    table.  Logs a warning (but does not raise) if sqlite-vec is unavailable.

    Args:
        state_db: An open connection to mailflow's state database.
    """
    # FTS5 keyword index
    state_db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS email_fts USING fts5(
            message_id,
            subject,
            body,
            sender,
            date_sent UNINDEXED
        )
    """)

    # Metadata table tracks what has been indexed and whether it has embeddings
    state_db.execute("""
        CREATE TABLE IF NOT EXISTS search_index_meta (
            message_id   INTEGER PRIMARY KEY,
            indexed_at   REAL NOT NULL,
            has_embedding INTEGER DEFAULT 0
        )
    """)

    state_db.commit()
    log.debug("FTS5 index and search_index_meta tables ready")

    # Attempt to wire up sqlite-vec for semantic search
    if _SQLITE_VEC_AVAILABLE:
        try:
            state_db.enable_load_extension(True)
            sqlite_vec.load(state_db)
            state_db.enable_load_extension(False)

            state_db.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS email_vectors USING vec0(
                    message_id INTEGER PRIMARY KEY,
                    embedding  FLOAT[{_EMBEDDING_DIM}]
                )
            """)
            state_db.commit()
            log.info("sqlite-vec loaded — vector search available")
        except Exception as exc:
            log.warning("sqlite-vec found but failed to load: %s", exc)
    else:
        log.info(
            "sqlite-vec not installed — semantic search unavailable. "
            "Install with: pip install sqlite-vec"
        )


# ---------------------------------------------------------------------------
# Index writes
# ---------------------------------------------------------------------------


def index_message(
    state_db: sqlite3.Connection,
    message_id: int,
    subject: str,
    body: str,
    sender: str,
    date_sent: float,
) -> None:
    """Index a single message into the FTS5 table and track it in search_index_meta.

    FTS5 does not support ON CONFLICT, so we use a delete-then-insert upsert.

    Args:
        state_db:   Open connection to the state DB.
        message_id: Envelope Index ROWID (integer) used as the primary key.
        subject:    Email subject line.
        body:       Plain-text body.
        sender:     Sender email address (or "Name <addr>" string).
        date_sent:  Unix timestamp (float).
    """
    try:
        # Delete any existing FTS row first (upsert workaround for FTS5)
        state_db.execute(
            "DELETE FROM email_fts WHERE message_id = ?", (str(message_id),)
        )
        state_db.execute(
            "INSERT INTO email_fts (message_id, subject, body, sender, date_sent) "
            "VALUES (?, ?, ?, ?, ?)",
            (str(message_id), subject or "", body or "", sender or "", str(date_sent)),
        )

        now = time.time()
        state_db.execute(
            """
            INSERT INTO search_index_meta (message_id, indexed_at, has_embedding)
            VALUES (?, ?, 0)
            ON CONFLICT (message_id) DO UPDATE SET indexed_at = excluded.indexed_at
            """,
            (message_id, now),
        )
        state_db.commit()
    except sqlite3.OperationalError as exc:
        log.warning("index_message(%d) failed: %s", message_id, exc)


def index_batch(state_db: sqlite3.Connection, messages: list[dict[str, Any]]) -> int:
    """Bulk-index a list of messages.

    Each dict must have keys: message_id, subject, body, sender, date_sent.

    Args:
        state_db: Open connection to the state DB.
        messages: List of message dicts to index.

    Returns:
        Number of messages successfully indexed.
    """
    if not messages:
        return 0

    indexed = 0
    now = time.time()

    try:
        for msg in messages:
            mid = msg["message_id"]
            state_db.execute(
                "DELETE FROM email_fts WHERE message_id = ?", (str(mid),)
            )
            state_db.execute(
                "INSERT INTO email_fts (message_id, subject, body, sender, date_sent) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(mid),
                    msg.get("subject") or "",
                    msg.get("body") or "",
                    msg.get("sender") or "",
                    str(msg.get("date_sent", 0.0)),
                ),
            )
            state_db.execute(
                """
                INSERT INTO search_index_meta (message_id, indexed_at, has_embedding)
                VALUES (?, ?, 0)
                ON CONFLICT (message_id) DO UPDATE SET indexed_at = excluded.indexed_at
                """,
                (mid, now),
            )
            indexed += 1

        state_db.commit()
        log.debug("index_batch: indexed %d messages", indexed)
    except sqlite3.OperationalError as exc:
        log.warning("index_batch failed after %d messages: %s", indexed, exc)
        try:
            state_db.rollback()
        except Exception:
            pass

    return indexed


# ---------------------------------------------------------------------------
# Progressive index builder
# ---------------------------------------------------------------------------


def build_index(
    state_db: sqlite3.Connection,
    mail_db: sqlite3.Connection,
    mail_path: Path,
    cfg: Any = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Build (or resume) the search index from the Envelope Index.

    Strategy:
    1. Query Envelope Index for messages NOT already in search_index_meta.
    2. Sort by date_received DESC so recent mail gets indexed first.
    3. For each message, read subject/sender from Envelope Index metadata
       and body from the corresponding .emlx file.
    4. Index in batches of 100.

    The ``progressive_index_days`` config key limits the initial pass to
    recent messages (default 30 days).  Subsequent calls are resumable —
    only unindexed messages are processed.

    Args:
        state_db:          Open connection to mailflow's state DB.
        mail_db:           Open read-only connection to the Envelope Index.
        mail_path:         Root Mail data directory (e.g. ~/Library/Mail/V11).
        cfg:               Optional Config instance.  If None, defaults are used.
        progress_callback: Optional callable(indexed_so_far, total) for progress.

    Returns:
        Dict with keys:
          - indexed_count (int)
          - skipped_count (int)
          - total_in_mailbox (int)
          - duration_seconds (float)
    """
    from mailflow.core.emlx_parser import parse_emlx

    start_time = time.monotonic()

    # Determine the oldest date we'll index on this pass
    progressive_days: int = 30
    if cfg is not None:
        progressive_days = int(cfg.get("progressive_index_days", 30))
    cutoff_ts = time.time() - (progressive_days * 86400)

    # Fetch candidate messages from Envelope Index (not yet in our meta table)
    try:
        rows = mail_db.execute(
            """
            SELECT
                m.ROWID                  AS message_id,
                COALESCE(s.subject, '')  AS subject,
                COALESCE(a.address, '')  AS sender_address,
                COALESCE(a.comment, '')  AS sender_name,
                m.date_sent              AS date_sent,
                m.date_received          AS date_received
            FROM messages m
            LEFT JOIN subjects  s  ON m.subject = s.ROWID
            LEFT JOIN addresses a  ON m.sender  = a.ROWID
            WHERE m.date_received >= ?
              AND m.ROWID NOT IN (
                  SELECT message_id FROM search_index_meta
              )
            ORDER BY m.date_received DESC
            """,
            (cutoff_ts,),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        log.error("build_index: could not query Envelope Index: %s", exc)
        return {
            "indexed_count": 0,
            "skipped_count": 0,
            "total_in_mailbox": 0,
            "duration_seconds": time.monotonic() - start_time,
        }

    total = len(rows)
    log.info("build_index: %d messages to index (last %d days)", total, progressive_days)

    # Build .emlx path lookup table once (avoids per-message rglob)
    emlx_lookup = _build_emlx_lookup(mail_path)

    indexed_count = 0
    skipped_count = 0
    batch: list[dict[str, Any]] = []
    BATCH_SIZE = 100

    for i, row in enumerate(rows):
        message_id = row["message_id"]
        subject = row["subject"] or ""
        sender_addr = row["sender_address"] or ""
        sender_name = row["sender_name"] or ""
        sender = f"{sender_name} <{sender_addr}>" if sender_name else sender_addr
        date_sent = float(row["date_sent"] or 0.0)

        # Try to read body from .emlx file
        body = _read_emlx_body_fast(emlx_lookup, message_id, parse_emlx)

        if body is None:
            # .emlx not found or parse error — index without body
            body = ""
            skipped_count += 1

        batch.append(
            {
                "message_id": message_id,
                "subject": subject,
                "body": body,
                "sender": sender,
                "date_sent": date_sent,
            }
        )

        if len(batch) >= BATCH_SIZE:
            indexed_count += index_batch(state_db, batch)
            batch = []
            if progress_callback is not None:
                progress_callback(indexed_count, total)

    # Flush remaining
    if batch:
        indexed_count += index_batch(state_db, batch)
        if progress_callback is not None:
            progress_callback(indexed_count, total)

    duration = time.monotonic() - start_time
    log.info(
        "build_index complete: indexed=%d skipped=%d total=%d duration=%.2fs",
        indexed_count, skipped_count, total, duration,
    )

    return {
        "indexed_count": indexed_count,
        "skipped_count": skipped_count,
        "total_in_mailbox": total,
        "duration_seconds": round(duration, 3),
    }


def _build_emlx_lookup(mail_path: Path) -> dict[str, Path]:
    """Scan all .emlx files once and return a {stem: Path} lookup table.

    This replaces per-message rglob calls, making index building O(1) per
    message lookup instead of O(filesystem_size).
    """
    lookup: dict[str, Path] = {}
    try:
        for p in mail_path.rglob("*.emlx"):
            if any(part.endswith(".partial.emlx") for part in p.parts):
                continue
            lookup[p.stem] = p
    except Exception as exc:
        log.warning("_build_emlx_lookup: scan failed: %s", exc)
    log.debug("_build_emlx_lookup: %d .emlx files indexed", len(lookup))
    return lookup


def _read_emlx_body_fast(
    lookup: dict[str, Path],
    message_id: int,
    parse_emlx_fn: Any,
) -> str | None:
    """Look up and parse the .emlx file for *message_id* using pre-built lookup."""
    emlx_path = lookup.get(str(message_id))
    if emlx_path is None:
        return None
    try:
        msg = parse_emlx_fn(emlx_path)
        return msg.body_text or ""
    except Exception as exc:
        log.debug("_read_emlx_body_fast: parse error for %s: %s", emlx_path, exc)
        return None


def _read_emlx_body(
    mail_path: Path,
    message_id: int,
    parse_emlx_fn: Any,
) -> str | None:
    """Locate and parse the .emlx file for *message_id* via rglob (fallback).

    Prefer _read_emlx_body_fast with a pre-built lookup table for bulk operations.
    """
    pattern = f"{message_id}.emlx"
    matches = list(mail_path.rglob(pattern))
    matches = [
        p for p in matches
        if not any(part.endswith(".partial.emlx") for part in p.parts)
    ]
    if not matches:
        return None
    try:
        msg = parse_emlx_fn(matches[0])
        return msg.body_text or ""
    except Exception as exc:
        log.debug("_read_emlx_body: parse error for %s: %s", matches[0], exc)
        return None


# ---------------------------------------------------------------------------
# Keyword search
# ---------------------------------------------------------------------------


def search_keyword(
    state_db: sqlite3.Connection,
    query: str,
    limit: int = 20,
    sender: str | None = None,
    date_from: float | None = None,
    date_to: float | None = None,
) -> list[dict[str, Any]]:
    """Full-text keyword search using FTS5 MATCH.

    Handles FTS5 syntax errors gracefully — if the query contains special
    characters that confuse the FTS5 parser, it falls back to a plain
    substring LIKE search on subject and sender.

    Args:
        state_db:  Open connection to the state DB.
        query:     Search string.  May be a natural-language phrase.
        limit:     Maximum results to return (capped at 200).
        sender:    Optional sender substring filter.
        date_from: Optional lower bound on date_sent (Unix timestamp).
        date_to:   Optional upper bound on date_sent (Unix timestamp).

    Returns:
        List of dicts with keys: message_id, subject, sender, snippet, rank.
        message_id is returned as int.
    """
    if not query or not query.strip():
        return []

    if limit <= 0:
        return []
    limit = min(limit, 200)

    # Build the WHERE clause for optional filters.
    # date_sent in FTS5 is stored as a string, so we cast back to REAL.
    extra_conditions: list[str] = []
    params: list[Any] = []

    if sender is not None:
        extra_conditions.append("fts.sender LIKE ?")
        params.append(f"%{sender}%")
    if date_from is not None:
        extra_conditions.append("CAST(fts.date_sent AS REAL) >= ?")
        params.append(date_from)
    if date_to is not None:
        extra_conditions.append("CAST(fts.date_sent AS REAL) <= ?")
        params.append(date_to)

    extra_where = (" AND " + " AND ".join(extra_conditions)) if extra_conditions else ""

    sql = f"""
        SELECT
            CAST(fts.message_id AS INTEGER)         AS message_id,
            fts.subject                             AS subject,
            fts.sender                              AS sender,
            snippet(email_fts, 2, '<b>', '</b>', '…', 32) AS snippet,
            fts.rank                                AS rank
        FROM email_fts AS fts
        WHERE email_fts MATCH ?
        {extra_where}
        ORDER BY rank
        LIMIT ?
    """

    fts_params = [query, *params, limit]

    try:
        rows = state_db.execute(sql, fts_params).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError as exc:
        # FTS5 syntax error — fall back to LIKE search on subject + sender
        log.debug(
            "search_keyword: FTS5 MATCH failed (%s), falling back to LIKE", exc
        )
        return _search_keyword_fallback(
            state_db, query, limit, sender, date_from, date_to
        )


def _search_keyword_fallback(
    state_db: sqlite3.Connection,
    query: str,
    limit: int,
    sender: str | None,
    date_from: float | None,
    date_to: float | None,
) -> list[dict[str, Any]]:
    """LIKE-based fallback when FTS5 MATCH receives an invalid query string."""
    like_q = f"%{query.strip()}%"
    conditions = ["(fts.subject LIKE ? OR fts.sender LIKE ?)"]
    params: list[Any] = [like_q, like_q]

    if sender is not None:
        conditions.append("fts.sender LIKE ?")
        params.append(f"%{sender}%")
    if date_from is not None:
        conditions.append("CAST(fts.date_sent AS REAL) >= ?")
        params.append(date_from)
    if date_to is not None:
        conditions.append("CAST(fts.date_sent AS REAL) <= ?")
        params.append(date_to)

    where = "WHERE " + " AND ".join(conditions)
    sql = f"""
        SELECT
            CAST(fts.message_id AS INTEGER) AS message_id,
            fts.subject                     AS subject,
            fts.sender                      AS sender,
            SUBSTR(fts.body, 1, 200)        AS snippet,
            0.0                             AS rank
        FROM email_fts AS fts
        {where}
        LIMIT ?
    """
    params.append(limit)

    try:
        rows = state_db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError as exc:
        log.warning("search_keyword fallback failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Semantic (vector) search
# ---------------------------------------------------------------------------


def search_semantic(
    state_db: sqlite3.Connection,
    query_embedding: list[float],
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Semantic search using sqlite-vec cosine distance.

    Returns an empty list if sqlite-vec is not available or was not loaded
    into this connection.

    Args:
        state_db:        Open connection to the state DB (must have sqlite-vec loaded).
        query_embedding: Query vector as list of floats.
        limit:           Maximum results.

    Returns:
        List of dicts with keys: message_id, distance, subject, sender.
    """
    if not _SQLITE_VEC_AVAILABLE:
        log.debug("search_semantic: sqlite-vec not available, returning empty")
        return []

    if limit <= 0:
        return []
    limit = min(limit, 200)

    try:
        import struct
        # sqlite-vec expects a BLOB of packed 32-bit floats
        embedding_blob = struct.pack(f"{len(query_embedding)}f", *query_embedding)

        sql = """
            SELECT
                v.message_id                        AS message_id,
                v.distance                          AS distance,
                COALESCE(fts.subject, '')           AS subject,
                COALESCE(fts.sender, '')            AS sender
            FROM (
                SELECT message_id, distance
                FROM email_vectors
                WHERE embedding MATCH ?
                  AND k = ?
            ) v
            LEFT JOIN email_fts fts ON CAST(fts.message_id AS INTEGER) = v.message_id
            ORDER BY v.distance ASC
        """
        rows = state_db.execute(sql, (embedding_blob, limit)).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError as exc:
        log.warning("search_semantic failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Combined search
# ---------------------------------------------------------------------------


def search_combined(
    state_db: sqlite3.Connection,
    keyword_query: str | None = None,
    semantic_embedding: list[float] | None = None,
    limit: int = 20,
    sender: str | None = None,
    date_from: float | None = None,
    date_to: float | None = None,
) -> list[dict[str, Any]]:
    """Merge keyword and semantic search results with combined ranking.

    If both sources are provided, results are merged and re-ranked using a
    reciprocal rank fusion (RRF) approach: ``score = 1/(k + rank)`` where
    k=60 is the standard RRF constant.  Higher score = better match.

    If only one source is provided, it delegates directly to that search.

    Args:
        state_db:          Open connection to the state DB.
        keyword_query:     Optional FTS5 / natural-language query string.
        semantic_embedding: Optional query embedding vector.
        limit:             Maximum results to return.
        sender:            Optional sender filter (applied to keyword search).
        date_from:         Optional lower date bound.
        date_to:           Optional upper date bound.

    Returns:
        List of dicts.  Keys vary by source but always include:
        message_id, subject, sender, score (float).
    """
    if limit <= 0 or (not keyword_query and not semantic_embedding):
        return []

    if keyword_query and not semantic_embedding:
        results = search_keyword(
            state_db, keyword_query, limit=limit,
            sender=sender, date_from=date_from, date_to=date_to,
        )
        # Add a normalized score field for API consistency
        for i, r in enumerate(results):
            r["score"] = 1.0 / (60.0 + i + 1)
        return results

    if semantic_embedding and not keyword_query:
        results = search_semantic(state_db, semantic_embedding, limit=limit)
        for i, r in enumerate(results):
            r["score"] = 1.0 / (60.0 + i + 1)
        return results

    # Both provided — reciprocal rank fusion
    assert keyword_query is not None
    assert semantic_embedding is not None

    kw_results = search_keyword(
        state_db, keyword_query, limit=limit,
        sender=sender, date_from=date_from, date_to=date_to,
    )
    sem_results = search_semantic(state_db, semantic_embedding, limit=limit)

    _RRF_K = 60.0
    scores: dict[int, float] = {}
    metadata: dict[int, dict[str, Any]] = {}

    for rank, r in enumerate(kw_results):
        mid = int(r["message_id"])
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        metadata[mid] = {
            "message_id": mid,
            "subject": r.get("subject", ""),
            "sender": r.get("sender", ""),
            "snippet": r.get("snippet", ""),
        }

    for rank, r in enumerate(sem_results):
        mid = int(r["message_id"])
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        if mid not in metadata:
            metadata[mid] = {
                "message_id": mid,
                "subject": r.get("subject", ""),
                "sender": r.get("sender", ""),
                "snippet": "",
            }

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [
        {**metadata[mid], "score": score}
        for mid, score in ranked
    ]


# ---------------------------------------------------------------------------
# Index statistics
# ---------------------------------------------------------------------------


def get_index_stats(state_db: sqlite3.Connection) -> dict[str, Any]:
    """Return statistics about the current search index.

    Returns:
        Dict with keys:
          - total_indexed (int)
          - with_embeddings (int)
          - oldest_indexed (float | None) — Unix timestamp
          - newest_indexed (float | None) — Unix timestamp
    """
    empty: dict[str, Any] = {
        "total_indexed": 0,
        "with_embeddings": 0,
        "oldest_indexed": None,
        "newest_indexed": None,
    }

    try:
        row = state_db.execute(
            """
            SELECT
                COUNT(*)                AS total_indexed,
                SUM(has_embedding)      AS with_embeddings,
                MIN(indexed_at)         AS oldest_indexed,
                MAX(indexed_at)         AS newest_indexed
            FROM search_index_meta
            """
        ).fetchone()
        if row is None:
            return empty
        return {
            "total_indexed": row[0] or 0,
            "with_embeddings": row[1] or 0,
            "oldest_indexed": row[2],
            "newest_indexed": row[3],
        }
    except sqlite3.OperationalError as exc:
        log.warning("get_index_stats failed: %s", exc)
        return empty


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------


def generate_embedding(text: str) -> list[float] | None:
    """Generate a semantic embedding for *text* using nomic-embed-text-v1.5.

    Uses lazy model loading — the first call loads the model into memory;
    subsequent calls reuse the cached instance.

    Args:
        text: Input text to embed.  Truncated to ~8192 tokens (via char proxy).

    Returns:
        Embedding as a list of floats, or None if sentence_transformers is
        not installed.
    """
    global _embedding_model

    if not _SENTENCE_TRANSFORMERS_AVAILABLE:
        log.debug(
            "generate_embedding: sentence-transformers not installed, returning None. "
            "Install with: pip install sentence-transformers"
        )
        return None

    # Lazy load
    if _embedding_model is None:
        log.info("Loading embedding model: %s", _EMBEDDING_MODEL)
        try:
            _embedding_model = SentenceTransformer(
                _EMBEDDING_MODEL, trust_remote_code=True
            )
            log.info("Embedding model loaded")
        except Exception as exc:
            log.warning("Failed to load embedding model %s: %s", _EMBEDDING_MODEL, exc)
            return None

    # Truncate to approximate token limit via character proxy
    text = text[:_MAX_EMBED_CHARS]

    try:
        # nomic-embed-text-v1.5 expects a "search_document:" or "search_query:" prefix
        # for asymmetric search.  For indexing use "search_document:", for queries
        # the caller should prepend "search_query:" before calling this function.
        # We don't enforce this here so the caller has full control.
        embedding = _embedding_model.encode(text, normalize_embeddings=True)
        return embedding.tolist()
    except Exception as exc:
        log.warning("generate_embedding failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Batch embedding indexer
# ---------------------------------------------------------------------------


def index_embeddings_batch(
    state_db: sqlite3.Connection,
    messages: list[dict[str, Any]],
    batch_size: int = 32,
) -> int:
    """Generate and store embeddings for messages that haven't been embedded yet.

    Silently skips if sentence_transformers or sqlite-vec is unavailable.

    Each dict in *messages* must have keys: message_id, subject, body.

    Args:
        state_db:   Open connection to the state DB (must have sqlite-vec loaded).
        messages:   Messages to embed.  Only those with has_embedding=0 are processed.
        batch_size: Number of embeddings to generate per inference call.

    Returns:
        Count of newly embedded messages, or 0 if dependencies are missing.
    """
    if not _SENTENCE_TRANSFORMERS_AVAILABLE:
        log.debug("index_embeddings_batch: sentence-transformers not available")
        return 0
    if not _SQLITE_VEC_AVAILABLE:
        log.debug("index_embeddings_batch: sqlite-vec not available")
        return 0

    # Filter to messages that don't have embeddings yet
    unembedded_ids: set[int] = set()
    try:
        rows = state_db.execute(
            "SELECT message_id FROM search_index_meta WHERE has_embedding = 0"
        ).fetchall()
        unembedded_ids = {r[0] for r in rows}
    except sqlite3.OperationalError as exc:
        log.warning("index_embeddings_batch: could not query meta table: %s", exc)
        return 0

    candidates = [m for m in messages if int(m["message_id"]) in unembedded_ids]
    if not candidates:
        return 0

    import struct

    embedded_count = 0

    for i in range(0, len(candidates), batch_size):
        chunk = candidates[i : i + batch_size]

        texts: list[str] = []
        for msg in chunk:
            # Combine subject + body for a richer embedding signal
            subject = msg.get("subject") or ""
            body = msg.get("body") or ""
            combined = f"search_document: {subject}\n\n{body}"
            texts.append(combined[:_MAX_EMBED_CHARS])

        try:
            if _embedding_model is None:
                # Trigger lazy load via single-item call
                generate_embedding(texts[0])
            if _embedding_model is None:
                break

            embeddings = _embedding_model.encode(
                texts, normalize_embeddings=True, batch_size=batch_size
            )
        except Exception as exc:
            log.warning("index_embeddings_batch: encode failed: %s", exc)
            break

        for msg, embedding in zip(chunk, embeddings):
            mid = int(msg["message_id"])
            embedding_blob = struct.pack(f"{len(embedding)}f", *embedding.tolist())
            try:
                state_db.execute(
                    """
                    INSERT OR REPLACE INTO email_vectors (message_id, embedding)
                    VALUES (?, ?)
                    """,
                    (mid, embedding_blob),
                )
                state_db.execute(
                    """
                    UPDATE search_index_meta SET has_embedding = 1
                    WHERE message_id = ?
                    """,
                    (mid,),
                )
                embedded_count += 1
            except sqlite3.OperationalError as exc:
                log.warning(
                    "index_embeddings_batch: insert failed for message_id=%d: %s",
                    mid, exc,
                )

        try:
            state_db.commit()
        except sqlite3.OperationalError as exc:
            log.warning("index_embeddings_batch: commit failed: %s", exc)

        log.debug(
            "index_embeddings_batch: batch %d/%d embedded %d",
            i // batch_size + 1,
            (len(candidates) + batch_size - 1) // batch_size,
            len(chunk),
        )

    log.info("index_embeddings_batch: total embedded = %d", embedded_count)
    return embedded_count
