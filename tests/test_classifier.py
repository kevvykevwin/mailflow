"""Tests for src/mailflow/features/classifier.py.

All tests run against synthetic data — no Mail.app installation required.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from mailflow.core.config import Config
from mailflow.features.classifier import (
    ClassificationResult,
    classify_by_behavior,
    classify_by_ml,
    classify_by_rules,
    classify_message,
    get_classification_stats,
    record_correction,
    save_classification,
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


@pytest.fixture
def cfg_high_threshold():
    """Config with a confidence_threshold above Tier-1 results (forces fallthrough)."""
    cfg = Config()
    cfg.set("confidence_threshold", 0.99)
    return cfg


@pytest.fixture
def cfg_low_threshold():
    """Config with confidence_threshold low enough for all Tier-1 results to pass."""
    cfg = Config()
    cfg.set("confidence_threshold", 0.0)
    return cfg


@pytest.fixture
def vip_mail_db(tmp_path):
    """Envelope Index containing a VIP sender (reply_rate > 0.5, message_count > 5)."""
    from tests.fixtures.create_test_db import create_test_db

    db_path = tmp_path / "vip_envelope_index"
    create_test_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # Inject a mailbox URL for Sent if not already present under that ID
    # (test DB already has mailbox 2 = Sent; we just add more messages)
    now = 1_700_100_000

    # Addresses: ROWID 10 = vip sender
    conn.execute("INSERT OR IGNORE INTO addresses (ROWID, address, comment) VALUES (10, 'vip@example.com', 'VIP Person')")
    conn.execute("INSERT OR IGNORE INTO addresses (ROWID, address, comment) VALUES (11, 'me@example.com', 'Me')")

    # Add 7 received messages from vip@example.com (INBOX, mailbox 1)
    # with 5 distinct conversation_ids so that the Sent replies can match them
    for i in range(7):
        conv_id = 900 + i
        conn.execute(
            """INSERT INTO messages
               (ROWID, subject, sender, mailbox, flags, date_sent, date_received, date_last_viewed, conversation_id)
               VALUES (?, 1, 10, 1, 0, ?, ?, NULL, ?)""",
            (200 + i, now + i * 100, now + i * 100, conv_id),
        )

    # Add 6 Sent replies (mailbox 2) for 6 of those conversation_ids
    for i in range(6):
        conv_id = 900 + i
        conn.execute(
            """INSERT INTO messages
               (ROWID, subject, sender, mailbox, flags, date_sent, date_received, date_last_viewed, conversation_id)
               VALUES (?, 1, 11, 2, 1, ?, ?, ?, ?)""",
            (300 + i, now + i * 100 + 50, now + i * 100 + 50, now + i * 100 + 60, conv_id),
        )

    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def sparse_mail_db(tmp_path):
    """Envelope Index with fewer than 3 messages for the target sender."""
    from tests.fixtures.create_test_db import create_test_db

    db_path = tmp_path / "sparse_envelope_index"
    create_test_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# ClassificationResult validation (3 tests)
# ---------------------------------------------------------------------------


def test_result_valid_construction():
    result = ClassificationResult(
        category="newsletter",
        confidence=0.95,
        tier=1,
        signals=["List-Unsubscribe header present"],
    )
    assert result.category == "newsletter"
    assert result.confidence == 0.95
    assert result.tier == 1
    assert len(result.signals) == 1


def test_result_invalid_category_raises():
    with pytest.raises(ValueError, match="Invalid category"):
        ClassificationResult(category="garbage", confidence=0.5, tier=1, signals=[])


def test_result_invalid_confidence_raises():
    with pytest.raises(ValueError, match="confidence must be between"):
        ClassificationResult(category="newsletter", confidence=1.5, tier=1, signals=[])


# ---------------------------------------------------------------------------
# Tier 1: Header rules (12 tests)
# ---------------------------------------------------------------------------


def test_rules_newsletter_list_unsubscribe():
    headers = {"List-Unsubscribe": "<mailto:unsub@example.com>"}
    result = classify_by_rules(headers, "Weekly Update", "sender@example.com")
    assert result is not None
    assert result.category == "newsletter"


def test_rules_newsletter_precedence_bulk():
    headers = {"Precedence": "bulk"}
    result = classify_by_rules(headers, "Digest", "sender@example.com")
    assert result is not None
    assert result.category == "newsletter"


def test_rules_newsletter_esp_header():
    headers = {"X-Mailchimp-Id": "abc123"}
    result = classify_by_rules(headers, "Our latest news", "sender@example.com")
    assert result is not None
    assert result.category == "newsletter"


def test_rules_newsletter_esp_domain():
    # sendgrid.net is in esp_domains in transactional_domains.yaml
    result = classify_by_rules({}, "Campaign update", "campaign@sendgrid.net")
    assert result is not None
    assert result.category == "newsletter"


def test_rules_receipt_subject_and_noreply():
    result = classify_by_rules(
        {}, "Your order confirmation #1234", "noreply@shop.com"
    )
    assert result is not None
    assert result.category == "receipt"


def test_rules_receipt_subject_and_transactional_domain():
    # stripe.com is in transactional_domains (ecommerce section)
    result = classify_by_rules(
        {}, "Payment receipt", "noreply@stripe.com"
    )
    assert result is not None
    assert result.category == "receipt"


def test_rules_receipt_subject_only_no_match():
    # Receipt-like subject but sender is a normal person — should NOT match receipt
    result = classify_by_rules(
        {}, "Your order confirmation from me", "alice@example.com"
    )
    # Either None or non-receipt (alice is not noreply and not a transactional domain)
    assert result is None or result.category != "receipt"


def test_rules_notification_noreply_with_keyword():
    result = classify_by_rules(
        {}, "Security alert: new login detected", "noreply@accounts.example.com"
    )
    assert result is not None
    assert result.category == "notification"
    assert result.confidence == 0.85


def test_rules_notification_noreply_no_keyword():
    # noreply sender but no notification keyword in subject
    result = classify_by_rules(
        {}, "Hello from us", "noreply@service.example.com"
    )
    assert result is not None
    assert result.category == "notification"
    assert result.confidence == 0.75


def test_rules_no_match():
    # Plain personal email with no automated signals
    result = classify_by_rules(
        {}, "Lunch tomorrow?", "friend@example.com"
    )
    assert result is None


def test_rules_confidence_newsletter():
    headers = {"List-Unsubscribe": "<mailto:u@e.com>"}
    result = classify_by_rules(headers, "News", "sender@example.com")
    assert result is not None
    assert result.confidence == 0.95


def test_rules_signals_populated():
    headers = {"List-Unsubscribe": "<mailto:u@e.com>"}
    result = classify_by_rules(headers, "News", "sender@example.com")
    assert result is not None
    assert len(result.signals) > 0


# ---------------------------------------------------------------------------
# Tier 2: Behavioral (5 tests)
# ---------------------------------------------------------------------------


def test_behavior_vip_high_reply_rate(vip_mail_db):
    result = classify_by_behavior(vip_mail_db, "vip@example.com")
    assert result is not None
    assert result.category == "vip"
    assert result.tier == 2


def test_behavior_insufficient_data(sparse_mail_db):
    # newsletter@weekly.com has only 1 message in the test DB
    result = classify_by_behavior(sparse_mail_db, "newsletter@weekly.com")
    assert result is None


def test_behavior_returns_none_no_strong_signal(test_db_conn):
    # alice has reply_rate ~0.33 and message_count 3 — no threshold crossed
    result = classify_by_behavior(test_db_conn, "alice@example.com")
    assert result is None


def test_behavior_confidence_is_valid(vip_mail_db):
    result = classify_by_behavior(vip_mail_db, "vip@example.com")
    assert result is not None
    assert 0.0 <= result.confidence <= 1.0


def test_behavior_signals_populated(vip_mail_db):
    result = classify_by_behavior(vip_mail_db, "vip@example.com")
    assert result is not None
    assert len(result.signals) > 0


# ---------------------------------------------------------------------------
# Tier 3: ML stub (3 tests)
# ---------------------------------------------------------------------------


def test_ml_inactive_below_threshold(state_db):
    # Default threshold is 50; no corrections in a fresh DB → None
    result = classify_by_ml("Hello", "Body text", {}, state_db)
    assert result is None


def test_ml_inactive_above_threshold_returns_none(state_db):
    # Even with many corrections the stub always returns None (model not trained yet)
    now = time.time()
    for i in range(60):
        state_db.execute(
            "INSERT INTO corrections (message_id, old_category, new_category, created_at) VALUES (?, ?, ?, ?)",
            (i, "unknown", "newsletter", now),
        )
    state_db.commit()

    result = classify_by_ml("Hello", "Body text", {}, state_db)
    assert result is None


def test_ml_handles_missing_corrections_table(tmp_path):
    # DB with no corrections table — should return None gracefully
    db_path = tmp_path / "bare.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # Only create the minimal schema — no corrections table
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    conn.commit()

    result = classify_by_ml("Hello", "Body text", {}, conn)
    assert result is None
    conn.close()


# ---------------------------------------------------------------------------
# Full pipeline (4 tests)
# ---------------------------------------------------------------------------


def test_classify_message_newsletter(state_db, test_db_conn, cfg_low_threshold):
    headers = {"List-Unsubscribe": "<mailto:u@example.com>"}
    result = classify_message(
        headers=headers,
        subject="Weekly digest",
        sender="news@example.com",
        body="Newsletter body",
        mail_db=test_db_conn,
        state_db=state_db,
        cfg=cfg_low_threshold,
    )
    assert result.category == "newsletter"
    assert result.tier == 1


def test_classify_message_unknown_fallback(state_db, test_db_conn, cfg_low_threshold):
    # Plain personal email — no rules match and no behavioral data for new sender
    result = classify_message(
        headers={},
        subject="Lunch tomorrow?",
        sender="newperson@example.com",
        body="Are you free?",
        mail_db=test_db_conn,
        state_db=state_db,
        cfg=cfg_low_threshold,
    )
    assert result.category == "unknown"


def test_classify_message_respects_confidence_threshold(
    state_db, test_db_conn, vip_mail_db, cfg_high_threshold
):
    # With threshold=0.99, Tier-1 newsletter (confidence=0.95) falls through.
    # Tier-2 kicks in if sender has behavioral data; otherwise falls to unknown.
    headers = {"List-Unsubscribe": "<mailto:u@example.com>"}
    result = classify_message(
        headers=headers,
        subject="Weekly digest",
        sender="nobody_new@example.com",
        body="",
        mail_db=test_db_conn,  # no behavioral data for this sender
        state_db=state_db,
        cfg=cfg_high_threshold,
    )
    # Tier 1 result confidence (0.95) < threshold (0.99) → falls through to tier 2/fallback
    assert result.category != "newsletter" or result.tier != 1


def test_classify_message_returns_result_never_none(state_db, test_db_conn):
    # Classifier must always return a ClassificationResult, never None
    result = classify_message(
        headers={},
        subject="",
        sender="anyone@example.com",
        body="",
        mail_db=test_db_conn,
        state_db=state_db,
    )
    assert isinstance(result, ClassificationResult)


# ---------------------------------------------------------------------------
# Persistence (6 tests)
# ---------------------------------------------------------------------------


def test_save_classification(state_db):
    result = ClassificationResult(
        category="newsletter", confidence=0.95, tier=1, signals=["List-Unsubscribe header present"]
    )
    save_classification(state_db, message_id=42, result=result)

    row = state_db.execute(
        "SELECT category, confidence, tier, shadow_only FROM classifications WHERE message_id = 42"
    ).fetchone()
    assert row is not None
    assert row["category"] == "newsletter"
    assert abs(row["confidence"] - 0.95) < 0.001
    assert row["tier"] == 1


def test_save_classification_upsert(state_db):
    # First save
    r1 = ClassificationResult(category="newsletter", confidence=0.95, tier=1, signals=[])
    save_classification(state_db, message_id=99, result=r1)

    # Second save with different category — should update
    r2 = ClassificationResult(category="receipt", confidence=0.90, tier=1, signals=[])
    save_classification(state_db, message_id=99, result=r2)

    rows = state_db.execute(
        "SELECT COUNT(*) as cnt FROM classifications WHERE message_id = 99"
    ).fetchone()
    assert rows["cnt"] == 1

    row = state_db.execute(
        "SELECT category FROM classifications WHERE message_id = 99"
    ).fetchone()
    assert row["category"] == "receipt"


def test_save_classification_shadow_flag(state_db):
    result = ClassificationResult(category="vip", confidence=0.85, tier=2, signals=[])

    # shadow_only=True
    save_classification(state_db, message_id=10, result=result, shadow_only=True)
    row = state_db.execute(
        "SELECT shadow_only FROM classifications WHERE message_id = 10"
    ).fetchone()
    assert row["shadow_only"] == 1

    # shadow_only=False (active routing)
    save_classification(state_db, message_id=10, result=result, shadow_only=False)
    row = state_db.execute(
        "SELECT shadow_only FROM classifications WHERE message_id = 10"
    ).fetchone()
    assert row["shadow_only"] == 0


def test_record_correction(state_db):
    record_correction(state_db, message_id=5, old_category="unknown", new_category="newsletter")

    row = state_db.execute(
        "SELECT old_category, new_category FROM corrections WHERE message_id = 5"
    ).fetchone()
    assert row is not None
    assert row["old_category"] == "unknown"
    assert row["new_category"] == "newsletter"


def test_record_correction_invalid_category(state_db):
    with pytest.raises(ValueError):
        record_correction(state_db, message_id=1, old_category="bad_cat", new_category="newsletter")

    with pytest.raises(ValueError):
        record_correction(state_db, message_id=1, old_category="newsletter", new_category="not_valid")


def test_get_classification_stats(state_db):
    r_news = ClassificationResult(category="newsletter", confidence=0.95, tier=1, signals=[])
    r_vip = ClassificationResult(category="vip", confidence=0.85, tier=2, signals=[])
    r_rcpt = ClassificationResult(category="receipt", confidence=0.90, tier=1, signals=[])

    save_classification(state_db, message_id=1, result=r_news, shadow_only=True)
    save_classification(state_db, message_id=2, result=r_vip, shadow_only=False)
    save_classification(state_db, message_id=3, result=r_rcpt, shadow_only=True)

    record_correction(state_db, message_id=3, old_category="receipt", new_category="newsletter")

    stats = get_classification_stats(state_db)

    assert stats["total"] == 3
    assert stats["by_category"].get("newsletter") == 1
    assert stats["by_category"].get("vip") == 1
    assert stats["by_category"].get("receipt") == 1
    assert stats["shadow_count"] == 2
    assert stats["active_count"] == 1
    assert stats["corrections"] == 1
    assert 1 in stats["by_tier"]
    assert 2 in stats["by_tier"]
