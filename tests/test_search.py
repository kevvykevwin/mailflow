"""Tests for src/mailflow/features/search.py.

All tests run against an in-memory state DB with the FTS5 index initialised.
No sentence-transformers or sqlite-vec installation is required.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from mailflow.features.search import (
    generate_embedding,
    get_index_stats,
    index_batch,
    index_message,
    init_search_index,
    search_combined,
    search_keyword,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def search_db(tmp_path):
    """Create the mailflow state schema and initialise the FTS5 search index."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    schema_path = Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
    conn.executescript(schema_path.read_text())
    conn.commit()
    init_search_index(conn)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _index_sample(db, *, message_id=1, subject="Hello World", body="Test body",
                   sender="alice@example.com", date_sent=1_700_000_000.0):
    index_message(db, message_id, subject, body, sender, date_sent)


# ---------------------------------------------------------------------------
# init_search_index (2 tests)
# ---------------------------------------------------------------------------


def test_init_creates_fts_table(search_db):
    """email_fts virtual table must exist after init."""
    row = search_db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='email_fts'"
    ).fetchone()
    assert row is not None, "email_fts table was not created"


def test_init_creates_meta_table(search_db):
    """search_index_meta table must exist after init."""
    row = search_db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='search_index_meta'"
    ).fetchone()
    assert row is not None, "search_index_meta table was not created"


# ---------------------------------------------------------------------------
# index_message (3 tests)
# ---------------------------------------------------------------------------


def test_index_single_message(search_db):
    """Indexing a message writes one row to FTS and one to meta."""
    _index_sample(search_db, message_id=42)

    fts_row = search_db.execute(
        "SELECT message_id FROM email_fts WHERE message_id = '42'"
    ).fetchone()
    assert fts_row is not None, "FTS row not found for message_id=42"

    meta_row = search_db.execute(
        "SELECT message_id FROM search_index_meta WHERE message_id = 42"
    ).fetchone()
    assert meta_row is not None, "Meta row not found for message_id=42"


def test_index_upsert(search_db):
    """Indexing the same message_id twice does not create duplicate FTS rows."""
    _index_sample(search_db, message_id=7, subject="First subject")
    _index_sample(search_db, message_id=7, subject="Updated subject")

    count = search_db.execute(
        "SELECT COUNT(*) FROM email_fts WHERE message_id = '7'"
    ).fetchone()[0]
    assert count == 1, f"Expected 1 FTS row, got {count}"

    # Subject should be the updated one
    row = search_db.execute(
        "SELECT subject FROM email_fts WHERE message_id = '7'"
    ).fetchone()
    assert row["subject"] == "Updated subject"


def test_index_with_empty_body(search_db):
    """Indexing with empty body should not raise."""
    index_message(search_db, 99, "No body email", "", "sender@example.com", 0.0)

    row = search_db.execute(
        "SELECT message_id FROM email_fts WHERE message_id = '99'"
    ).fetchone()
    assert row is not None


# ---------------------------------------------------------------------------
# index_batch (3 tests)
# ---------------------------------------------------------------------------


def test_batch_multiple_messages(search_db):
    """index_batch returns the number of messages indexed."""
    messages = [
        {"message_id": i, "subject": f"Subject {i}", "body": "body",
         "sender": "a@b.com", "date_sent": float(i)}
        for i in range(1, 6)
    ]
    count = index_batch(search_db, messages)
    assert count == 5


def test_batch_empty_list(search_db):
    """index_batch on an empty list returns 0 without error."""
    count = index_batch(search_db, [])
    assert count == 0


def test_batch_updates_meta(search_db):
    """All batched message_ids appear in search_index_meta."""
    ids = [10, 20, 30]
    messages = [
        {"message_id": mid, "subject": "s", "body": "b",
         "sender": "x@y.com", "date_sent": 0.0}
        for mid in ids
    ]
    index_batch(search_db, messages)

    for mid in ids:
        row = search_db.execute(
            "SELECT message_id FROM search_index_meta WHERE message_id = ?", (mid,)
        ).fetchone()
        assert row is not None, f"message_id={mid} missing from search_index_meta"


# ---------------------------------------------------------------------------
# search_keyword (8 tests)
# ---------------------------------------------------------------------------


def test_keyword_match_subject(search_db):
    """A query matching a word in the subject returns that message."""
    _index_sample(search_db, message_id=1, subject="Invoice from ACME", body="Please pay.")
    results = search_keyword(search_db, "Invoice")
    ids = [r["message_id"] for r in results]
    assert 1 in ids


def test_keyword_match_body(search_db):
    """A query matching a word in the body returns that message."""
    _index_sample(search_db, message_id=2, subject="Meeting notes", body="retrospective details")
    results = search_keyword(search_db, "retrospective")
    ids = [r["message_id"] for r in results]
    assert 2 in ids


def test_keyword_match_sender(search_db):
    """A query matching the sender field returns that message."""
    index_message(search_db, 3, "Hello", "body", "boss@corp.com", 0.0)
    results = search_keyword(search_db, "boss")
    ids = [r["message_id"] for r in results]
    assert 3 in ids


def test_keyword_no_results(search_db):
    """A query that matches nothing returns an empty list."""
    _index_sample(search_db, message_id=4, subject="Coffee break", body="see you at 3pm")
    results = search_keyword(search_db, "xyzzynonexistent")
    assert results == []


def test_keyword_empty_query(search_db):
    """An empty or whitespace-only query returns an empty list without error."""
    _index_sample(search_db, message_id=5)
    assert search_keyword(search_db, "") == []
    assert search_keyword(search_db, "   ") == []


def test_keyword_non_positive_limit_returns_empty(search_db):
    """A non-positive limit must not become an unbounded SQLite LIMIT."""
    _index_sample(search_db, message_id=12, subject="Bounded result test")
    assert search_keyword(search_db, "Bounded", limit=0) == []
    assert search_keyword(search_db, "Bounded", limit=-1) == []


def test_keyword_sender_filter(search_db):
    """The sender parameter restricts results to matching senders."""
    index_message(search_db, 6, "Report", "quarterly figures", "alice@example.com", 0.0)
    index_message(search_db, 7, "Report", "quarterly figures", "bob@example.com", 0.0)

    results = search_keyword(search_db, "Report", sender="alice")
    ids = [r["message_id"] for r in results]
    assert 6 in ids
    assert 7 not in ids


def test_keyword_date_range_filter(search_db):
    """date_from / date_to correctly restrict results by date_sent."""
    early = 1_000_000.0
    mid   = 2_000_000.0
    late  = 3_000_000.0

    index_message(search_db, 8, "Early report", "content", "a@b.com", early)
    index_message(search_db, 9, "Mid report",   "content", "a@b.com", mid)
    index_message(search_db, 10, "Late report", "content", "a@b.com", late)

    results = search_keyword(search_db, "report", date_from=mid, date_to=mid)
    ids = [r["message_id"] for r in results]
    assert 9 in ids
    assert 8 not in ids
    assert 10 not in ids


def test_keyword_fts5_syntax_error_fallback(search_db):
    """An FTS5-invalid query string falls back to LIKE search without raising."""
    index_message(search_db, 11, "Budget Q3", "numbers here", "finance@corp.com", 0.0)

    # FTS5 treats an unmatched quote as a syntax error — should fall back gracefully
    results = search_keyword(search_db, 'Budget "unclosed')
    # The fallback LIKE search on subject/sender should still find something or return []
    # Either way, no exception should be raised.
    assert isinstance(results, list)


# ---------------------------------------------------------------------------
# search_combined (3 tests)
# ---------------------------------------------------------------------------


def test_combined_keyword_only(search_db):
    """search_combined with only keyword_query delegates to keyword search."""
    _index_sample(search_db, message_id=20, subject="Keyword only test")
    results = search_combined(search_db, keyword_query="Keyword")
    assert isinstance(results, list)
    # There should be at least one hit
    assert len(results) > 0


def test_combined_no_query(search_db):
    """search_combined with neither query returns empty list."""
    _index_sample(search_db, message_id=21)
    results = search_combined(search_db)
    assert results == []


def test_combined_non_positive_limit_returns_empty(search_db):
    """search_combined should preserve max-results semantics for bad limits."""
    _index_sample(search_db, message_id=23, subject="Combined bounded result")
    assert search_combined(search_db, keyword_query="Combined", limit=0) == []
    assert search_combined(search_db, keyword_query="Combined", limit=-1) == []


def test_combined_score_field_present(search_db):
    """Every result from search_combined has a 'score' key."""
    _index_sample(search_db, message_id=22, subject="Score field test")
    results = search_combined(search_db, keyword_query="Score")
    assert len(results) > 0
    for r in results:
        assert "score" in r, "Result missing 'score' key"
        assert isinstance(r["score"], float)


# ---------------------------------------------------------------------------
# get_index_stats (3 tests)
# ---------------------------------------------------------------------------


def test_stats_empty(search_db):
    """Stats on an empty index return all zeros and None timestamps."""
    stats = get_index_stats(search_db)
    assert stats["total_indexed"] == 0
    assert stats["with_embeddings"] == 0
    assert stats["oldest_indexed"] is None
    assert stats["newest_indexed"] is None


def test_stats_after_indexing(search_db):
    """total_indexed reflects the number of indexed messages."""
    for i in range(5):
        _index_sample(search_db, message_id=100 + i, subject=f"Msg {i}")

    stats = get_index_stats(search_db)
    assert stats["total_indexed"] == 5


def test_stats_timestamps(search_db):
    """oldest_indexed and newest_indexed are set after indexing."""
    _index_sample(search_db, message_id=200)
    time.sleep(0.01)
    _index_sample(search_db, message_id=201)

    stats = get_index_stats(search_db)
    assert stats["oldest_indexed"] is not None
    assert stats["newest_indexed"] is not None
    assert stats["newest_indexed"] >= stats["oldest_indexed"]


# ---------------------------------------------------------------------------
# generate_embedding (2 tests)
# ---------------------------------------------------------------------------


def test_generate_embedding_no_deps():
    """Returns None when sentence-transformers is not installed (standard CI env)."""
    import mailflow.features.search as _search_mod

    original = _search_mod._SENTENCE_TRANSFORMERS_AVAILABLE
    try:
        _search_mod._SENTENCE_TRANSFORMERS_AVAILABLE = False
        result = generate_embedding("hello world")
        assert result is None
    finally:
        _search_mod._SENTENCE_TRANSFORMERS_AVAILABLE = original


def test_generate_embedding_with_deps_returns_floats():
    """If sentence-transformers IS available AND the model can load, returns floats."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
        has_st = True
    except ImportError:
        has_st = False

    if not has_st:
        pytest.skip("sentence-transformers not installed")

    # Attempt a lightweight probe to confirm the model dependencies are satisfied.
    # nomic-embed-text-v1.5 requires `einops`; skip gracefully if it's absent.
    try:
        import einops  # noqa: F401
    except ImportError:
        pytest.skip("einops not installed — cannot load nomic-embed-text-v1.5")

    result = generate_embedding("hello world")
    assert result is not None, "generate_embedding returned None with deps installed"
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(v, float) for v in result)
