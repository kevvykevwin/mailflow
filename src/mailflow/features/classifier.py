"""3-tier email classifier for mailflow.

Classification pipeline:
  Tier 1 — Header rules (deterministic, fast)
  Tier 2 — Behavioral scoring (sender engagement stats from mail DB)
  Tier 3 — ML stub (scikit-learn, inactive until 50+ corrections)

If all tiers return None, a fallback 'unknown' result is returned.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mailflow.core.config import Config
from mailflow.core.sqlite_reader import get_sender_stats

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).parent.parent.parent.parent / "data"
_TRANSACTIONAL_DOMAINS_PATH = _DATA_DIR / "transactional_domains.yaml"

# Known ESP (Email Service Provider) fingerprint header names.
_ESP_HEADERS: frozenset[str] = frozenset(
    {
        "X-Mailgun-Sid",
        "X-Mailchimp-Id",
        "X-Campaign-Id",
        "X-Mailer",
        "X-SES-Message-Id",
        "X-Sendgrid-Eid",
        "X-Klaviyo-Id",
        "X-CampaignMonitor-Id",
        "X-Postmark-Tag",
        "X-Brevo-Campaign-Id",
        "X-ConvertKit-Subscriber-Id",
        "X-Drip-Tags",
        "X-ActiveCampaign-Id",
        "X-HubSpot-Message-Id",
        "X-Intercom-Message-Id",
        "X-Mandrill-Id",
        "X-Sparkpost-Id",
    }
)

# Subject keywords that suggest a transactional/receipt email.
_RECEIPT_SUBJECT_RE = re.compile(
    r"\b(order|receipt|invoice|confirmation|shipped|delivery|tracking|"
    r"booking|reservation|statement|payment|refund)\b",
    re.IGNORECASE,
)

# Notification subject keywords.
_NOTIFICATION_KEYWORDS_RE = re.compile(
    r"\b(alert|notification|update|reminder|verify|security|confirm|"
    r"action required|two.factor|login|sign.in)\b",
    re.IGNORECASE,
)

# Categories supported by the schema (matches CHECK constraint).
VALID_CATEGORIES: frozenset[str] = frozenset(
    {"vip", "newsletter", "receipt", "notification", "personal", "work", "unknown"}
)

# Exponential decay constant λ for recency weighting (per day).
_RECENCY_LAMBDA: float = 0.97


# ---------------------------------------------------------------------------
# Module-level lazy domain loader
# ---------------------------------------------------------------------------

_domain_data: dict[str, Any] | None = None
_cached_transactional: frozenset[str] | None = None
_cached_esp: frozenset[str] | None = None
_cached_noreply: list[re.Pattern[str]] | None = None


def _load_domain_data() -> dict[str, Any]:
    """Lazily load and cache transactional_domains.yaml and derived structures."""
    global _domain_data, _cached_transactional, _cached_esp, _cached_noreply
    if _domain_data is not None:
        return _domain_data

    try:
        with _TRANSACTIONAL_DOMAINS_PATH.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError("Top-level YAML value must be a mapping")
        _domain_data = raw
        log.debug("Loaded transactional domains from %s", _TRANSACTIONAL_DOMAINS_PATH)
    except FileNotFoundError:
        log.warning(
            "transactional_domains.yaml not found at %s — domain rules disabled",
            _TRANSACTIONAL_DOMAINS_PATH,
        )
        _domain_data = {}
    except Exception as exc:
        log.warning("Failed to load transactional_domains.yaml: %s", exc)
        _domain_data = {}

    # Pre-cache derived structures so they aren't rebuilt on every classify call
    domains: set[str] = set()
    for key in ("ecommerce", "travel", "finance", "food_delivery", "services", "social"):
        for d in _domain_data.get(key, []):
            if isinstance(d, str):
                domains.add(d.lower())
    _cached_transactional = frozenset(domains)

    _cached_esp = frozenset(
        d.lower() for d in _domain_data.get("esp_domains", []) if isinstance(d, str)
    )

    compiled: list[re.Pattern[str]] = []
    for pattern_str in _domain_data.get("noreply_patterns", []):
        try:
            compiled.append(re.compile(pattern_str, re.IGNORECASE))
        except re.error as exc:
            log.warning("Invalid noreply pattern %r: %s", pattern_str, exc)
    _cached_noreply = compiled

    return _domain_data


def _transactional_domains() -> frozenset[str]:
    """Return cached frozenset of all transactional sender domains."""
    _load_domain_data()
    return _cached_transactional or frozenset()


def _esp_domains() -> frozenset[str]:
    """Return cached frozenset of known ESP sender domains."""
    _load_domain_data()
    return _cached_esp or frozenset()


def _noreply_patterns() -> list[re.Pattern[str]]:
    """Return cached compiled noreply regex patterns."""
    _load_domain_data()
    return _cached_noreply or []


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ClassificationResult:
    """Result of classifying an email message.

    Attributes:
        category:   One of the valid category strings (vip, newsletter, receipt,
                    notification, personal, work, unknown).
        confidence: Float in [0.0, 1.0] expressing certainty of the classification.
        tier:       Which tier produced the result (1=rules, 2=behavioral, 3=ml, 4=llm).
        signals:    Human-readable list of reasons supporting the classification,
                    e.g. ["List-Unsubscribe header present", "sender domain: mailchimp.com"].
    """

    category: str
    confidence: float
    tier: int
    signals: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category {self.category!r}; must be one of {sorted(VALID_CATEGORIES)}"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"confidence must be between 0.0 and 1.0, got {self.confidence}"
            )
        if self.tier not in (1, 2, 3, 4):
            raise ValueError(f"tier must be 1, 2, 3, or 4; got {self.tier}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_domain(address: str) -> str:
    """Return the lowercase domain portion of an email address.

    Returns an empty string if the address has no '@'.
    """
    if "@" in address:
        return address.split("@", 1)[1].strip().lower()
    return ""


def _is_noreply(address: str) -> bool:
    """Return True if *address* matches any known noreply sender pattern."""
    for pattern in _noreply_patterns():
        if pattern.search(address):
            return True
    # Fallback hardcoded check in case YAML didn't load
    local = address.split("@")[0].lower() if "@" in address else address.lower()
    return bool(re.match(r"no.?reply|do.?not.?reply|mailer-daemon|postmaster", local))


def _header_present(headers: dict[str, str], name: str) -> bool:
    """Case-insensitive header existence check."""
    name_lower = name.lower()
    return any(k.lower() == name_lower for k in headers)


def _header_value(headers: dict[str, str], name: str) -> str | None:
    """Return the value of *name* header (case-insensitive), or None."""
    name_lower = name.lower()
    for k, v in headers.items():
        if k.lower() == name_lower:
            return v
    return None


# ---------------------------------------------------------------------------
# Tier 1: Header rules
# ---------------------------------------------------------------------------


def classify_by_rules(
    headers: dict[str, str],
    subject: str,
    sender: str,
) -> ClassificationResult | None:
    """Apply deterministic header rules to classify a message.

    Args:
        headers: Dict of header name → value for the message.
        subject: Decoded subject line.
        sender:  Sender email address (bare address, not "Name <addr>").

    Returns:
        A ClassificationResult if a rule matched, otherwise None.
    """
    signals: list[str] = []
    sender_domain = _extract_domain(sender)

    # ── Newsletter detection ──────────────────────────────────────────────
    # Check for bulk/list signals — any single signal is sufficient.
    newsletter_signals: list[str] = []

    if _header_present(headers, "List-Unsubscribe"):
        newsletter_signals.append("List-Unsubscribe header present")

    precedence = _header_value(headers, "Precedence")
    if precedence and precedence.strip().lower() in ("bulk", "list"):
        newsletter_signals.append(f"Precedence: {precedence.strip()}")

    for esp_header in _ESP_HEADERS:
        if _header_present(headers, esp_header):
            newsletter_signals.append(f"ESP fingerprint header: {esp_header}")
            break  # one ESP signal is enough

    if sender_domain and sender_domain in _esp_domains():
        newsletter_signals.append(f"sender domain: {sender_domain} (known ESP)")

    if newsletter_signals:
        log.debug("Tier 1 newsletter match for %s: %s", sender, newsletter_signals)
        return ClassificationResult(
            category="newsletter",
            confidence=0.95,
            tier=1,
            signals=newsletter_signals,
        )

    # ── Receipt / transactional detection ────────────────────────────────
    subject_matches_receipt = bool(_RECEIPT_SUBJECT_RE.search(subject))
    sender_is_noreply = _is_noreply(sender)
    sender_is_transactional = sender_domain in _transactional_domains()

    if subject_matches_receipt and (sender_is_noreply or sender_is_transactional):
        receipt_signals: list[str] = []
        match = _RECEIPT_SUBJECT_RE.search(subject)
        if match:
            receipt_signals.append(f"subject keyword: {match.group(0)!r}")
        if sender_is_noreply:
            receipt_signals.append("sender matches noreply pattern")
        if sender_is_transactional:
            receipt_signals.append(f"sender domain: {sender_domain} (transactional)")
        log.debug("Tier 1 receipt match for %s: %s", sender, receipt_signals)
        return ClassificationResult(
            category="receipt",
            confidence=0.90,
            tier=1,
            signals=receipt_signals,
        )

    # ── Notification detection ────────────────────────────────────────────
    if sender_is_noreply:
        if _NOTIFICATION_KEYWORDS_RE.search(subject):
            notification_signals: list[str] = [
                "sender matches noreply pattern",
                f"subject keyword: {_NOTIFICATION_KEYWORDS_RE.search(subject).group(0)!r}",  # type: ignore[union-attr]
            ]
            log.debug("Tier 1 notification match for %s: %s", sender, notification_signals)
            return ClassificationResult(
                category="notification",
                confidence=0.85,
                tier=1,
                signals=notification_signals,
            )
        # noreply without notification keywords → still a notification, lower confidence
        log.debug("Tier 1 notification (noreply, no keyword) for %s", sender)
        return ClassificationResult(
            category="notification",
            confidence=0.75,
            tier=1,
            signals=["sender matches noreply pattern"],
        )

    log.debug("Tier 1 no rule matched for sender %s", sender)
    return None


# ---------------------------------------------------------------------------
# Tier 2: Behavioral scoring
# ---------------------------------------------------------------------------


def _recency_weighted_frequency(
    message_count: int,
    last_seen_ts: int | None,
    now_ts: float | None = None,
) -> float:
    """Compute an exponential-decay recency weight for a sender.

    Weight = message_count * λ^(days_since_last_seen)
    where λ = _RECENCY_LAMBDA (0.97/day).

    Args:
        message_count: Total messages received from this sender.
        last_seen_ts:  Unix timestamp of most recent message; None → 0.0.
        now_ts:        Current time as Unix float (injectable for tests).

    Returns:
        A float in [0.0, ∞) expressing recency-weighted frequency.
    """
    if not last_seen_ts:
        return 0.0
    if now_ts is None:
        now_ts = time.time()
    days_elapsed = max(0.0, (now_ts - last_seen_ts) / 86400.0)
    return message_count * math.pow(_RECENCY_LAMBDA, days_elapsed)


def classify_by_behavior(
    mail_db: sqlite3.Connection,
    sender: str,
) -> ClassificationResult | None:
    """Score a sender's engagement behavior to infer category.

    Uses ``get_sender_stats()`` from sqlite_reader.

    Args:
        mail_db: Open read-only connection to the macOS Mail Envelope Index.
        sender:  Sender email address.

    Returns:
        A ClassificationResult if behavioral signals are sufficient (>= 3 messages),
        otherwise None.
    """
    try:
        stats = get_sender_stats(mail_db, sender)
    except Exception as exc:
        log.warning("Tier 2 get_sender_stats failed for %s: %s", sender, exc)
        return None

    message_count: int = stats.get("message_count", 0)
    reply_rate: float = stats.get("reply_rate", 0.0)
    last_seen: int | None = stats.get("last_seen")

    # Require at least 3 messages for meaningful behavioral signal.
    if message_count < 3:
        log.debug("Tier 2 insufficient data for %s (count=%d)", sender, message_count)
        return None

    recency_weight = _recency_weighted_frequency(message_count, last_seen)

    signals: list[str] = [
        f"message_count: {message_count}",
        f"reply_rate: {reply_rate:.2f}",
        f"recency_weight: {recency_weight:.2f}",
    ]

    # ── VIP: high reply rate + established sender ─────────────────────────
    if reply_rate > 0.5 and message_count > 5:
        log.debug("Tier 2 VIP for %s (reply_rate=%.2f, count=%d)", sender, reply_rate, message_count)
        return ClassificationResult(
            category="vip",
            confidence=0.85,
            tier=2,
            signals=signals + ["reply_rate > 0.5 and message_count > 5"],
        )

    # ── Personal: moderate engagement ─────────────────────────────────────
    if reply_rate > 0.3 and message_count > 10:
        log.debug("Tier 2 personal for %s", sender)
        return ClassificationResult(
            category="personal",
            confidence=0.75,
            tier=2,
            signals=signals + ["reply_rate > 0.3 and message_count > 10"],
        )

    # ── Never replied, high volume → newsletter / notification ────────────
    # Tier 1 should have caught true newsletters; this is a safety net.
    if reply_rate == 0.0 and message_count > 20:
        log.debug("Tier 2 newsletter/notification (no replies, high volume) for %s", sender)
        return ClassificationResult(
            category="newsletter",
            confidence=0.60,
            tier=2,
            signals=signals + ["reply_rate == 0 and message_count > 20 (tier 1 miss)"],
        )

    log.debug("Tier 2 no strong signal for %s (reply_rate=%.2f, count=%d)", sender, reply_rate, message_count)
    return None


# ---------------------------------------------------------------------------
# Tier 3: ML stub
# ---------------------------------------------------------------------------


def classify_by_ml(
    subject: str,
    body: str,
    headers: dict[str, str],
    state_db: sqlite3.Connection,
    cfg: Config | None = None,
) -> ClassificationResult | None:
    """Scikit-learn classifier stub (inactive until correction threshold met).

    The model activates when the corrections table has >= ml_activation_threshold
    rows (default: 50).  Until then this function always returns None.

    Args:
        subject:  Decoded subject line.
        body:     Plain-text body of the message.
        headers:  Dict of header name → value.
        state_db: Open connection to the mailflow state database.
        cfg:      Config instance; uses Config.load_default() if None.

    Returns:
        None always (actual scikit-learn training will be added later).
    """
    if cfg is None:
        cfg = Config.load_default()

    threshold: int = cfg.get("ml_activation_threshold")

    try:
        row = state_db.execute("SELECT COUNT(*) FROM corrections").fetchone()
        corrections_count: int = row[0] if row else 0
    except sqlite3.OperationalError as exc:
        log.warning("Tier 3 could not query corrections: %s", exc)
        return None

    if corrections_count < threshold:
        log.debug(
            "Tier 3 ML inactive: %d corrections < threshold %d",
            corrections_count,
            threshold,
        )
        return None

    # ML model is active — placeholder until scikit-learn training is wired up.
    log.debug(
        "Tier 3 ML active (%d corrections) but model not yet trained — returning None",
        corrections_count,
    )
    return None


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------


def classify_message(
    headers: dict[str, str],
    subject: str,
    sender: str,
    body: str,
    mail_db: sqlite3.Connection,
    state_db: sqlite3.Connection,
    cfg: Config | None = None,
) -> ClassificationResult:
    """Classify an email message through the 3-tier pipeline.

    Pipeline:
      1. Tier 1 (header rules) — if result and confidence >= threshold → return
      2. Tier 2 (behavioral scoring) — if result → return
      3. Tier 3 (ML stub) — if result → return
      4. Fallback: category='unknown', confidence=0.0

    Args:
        headers:  Dict of header name → value for the message.
        subject:  Decoded subject line.
        sender:   Bare sender email address (no display name).
        body:     Plain-text body of the message.
        mail_db:  Open connection to the macOS Mail Envelope Index (read-only).
        state_db: Open connection to the mailflow state database.
        cfg:      Config instance; uses Config.load_default() if None.

    Returns:
        A ClassificationResult — never None.
    """
    if cfg is None:
        cfg = Config.load_default()

    confidence_threshold: float = cfg.get("confidence_threshold")

    # ── Tier 1: header rules ──────────────────────────────────────────────
    tier1 = classify_by_rules(headers, subject, sender)
    if tier1 is not None and tier1.confidence >= confidence_threshold:
        log.info(
            "Tier 1 classified %s as %r (confidence=%.2f)",
            sender,
            tier1.category,
            tier1.confidence,
        )
        return tier1

    # ── Tier 2: behavioral scoring ────────────────────────────────────────
    tier2 = classify_by_behavior(mail_db, sender)
    if tier2 is not None:
        log.info(
            "Tier 2 classified %s as %r (confidence=%.2f)",
            sender,
            tier2.category,
            tier2.confidence,
        )
        return tier2

    # ── Tier 3: ML stub ───────────────────────────────────────────────────
    tier3 = classify_by_ml(subject, body, headers, state_db, cfg)
    if tier3 is not None:
        log.info(
            "Tier 3 classified %s as %r (confidence=%.2f)",
            sender,
            tier3.category,
            tier3.confidence,
        )
        return tier3

    # ── Fallback ──────────────────────────────────────────────────────────
    log.info("No tier matched for sender %s — returning unknown", sender)
    return ClassificationResult(
        category="unknown",
        confidence=0.0,
        tier=1,
        signals=["no classification matched"],
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_classification(
    state_db: sqlite3.Connection,
    message_id: int,
    result: ClassificationResult,
    shadow_only: bool = True,
) -> None:
    """Persist a ClassificationResult to the classifications table.

    Uses INSERT OR REPLACE so repeated calls for the same message_id are
    idempotent (updated_at will reflect the most recent call).

    Args:
        state_db:    Open connection to the mailflow state database (writable).
        message_id:  Integer row ID of the message in the Mail Envelope Index.
        result:      The ClassificationResult to persist.
        shadow_only: If True (default), marks the row as shadow-mode (logged but
                     not acted upon).  Set to False when actively routing.
    """
    now = time.time()
    try:
        state_db.execute(
            """
            INSERT INTO classifications
                (message_id, category, confidence, tier, shadow_only, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(message_id) DO UPDATE SET
                category    = excluded.category,
                confidence  = excluded.confidence,
                tier        = excluded.tier,
                shadow_only = excluded.shadow_only,
                updated_at  = excluded.updated_at
            """,
            (
                message_id,
                result.category,
                result.confidence,
                result.tier,
                1 if shadow_only else 0,
                now,
                now,
            ),
        )
        state_db.commit()
        log.debug(
            "Saved classification for message_id=%d: %s (shadow=%s)",
            message_id,
            result.category,
            shadow_only,
        )
    except sqlite3.Error as exc:
        log.error("Failed to save classification for message_id=%d: %s", message_id, exc)
        raise


# ---------------------------------------------------------------------------
# Correction (ML bootstrap)
# ---------------------------------------------------------------------------


def record_correction(
    state_db: sqlite3.Connection,
    message_id: int,
    old_category: str,
    new_category: str,
) -> None:
    """Record a user correction to feed the ML training bootstrap.

    Inserts a row into the corrections table.  Each correction is a separate
    row (not upserted), so multiple corrections on the same message are all
    preserved for audit purposes.

    Args:
        state_db:     Open connection to the mailflow state database (writable).
        message_id:   Integer row ID of the corrected message.
        old_category: The previously assigned category.
        new_category: The user-specified correct category.

    Raises:
        ValueError: if either category string is not in VALID_CATEGORIES.
        sqlite3.Error: on database write failure.
    """
    if old_category not in VALID_CATEGORIES:
        raise ValueError(
            f"old_category {old_category!r} is not a valid category; "
            f"must be one of {sorted(VALID_CATEGORIES)}"
        )
    if new_category not in VALID_CATEGORIES:
        raise ValueError(
            f"new_category {new_category!r} is not a valid category; "
            f"must be one of {sorted(VALID_CATEGORIES)}"
        )

    now = time.time()
    try:
        state_db.execute(
            """
            INSERT INTO corrections (message_id, old_category, new_category, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (message_id, old_category, new_category, now),
        )
        state_db.commit()
        log.info(
            "Recorded correction: message_id=%d %r → %r",
            message_id,
            old_category,
            new_category,
        )
    except sqlite3.Error as exc:
        log.error(
            "Failed to record correction for message_id=%d: %s", message_id, exc
        )
        raise


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def get_classification_stats(state_db: sqlite3.Connection) -> dict[str, Any]:
    """Return aggregate classification statistics from the state database.

    Returns:
        A dict with keys:
          - ``by_category``    (dict[str, int]) — message count per category
          - ``by_tier``        (dict[int, int]) — message count per tier
          - ``total``          (int) — total classified messages
          - ``corrections``    (int) — total corrections recorded
          - ``shadow_count``   (int) — classifications in shadow-only mode
          - ``active_count``   (int) — classifications in active routing mode
    """
    stats: dict[str, Any] = {
        "by_category": {},
        "by_tier": {},
        "total": 0,
        "corrections": 0,
        "shadow_count": 0,
        "active_count": 0,
    }

    try:
        # Counts per category
        rows = state_db.execute(
            "SELECT category, COUNT(*) AS cnt FROM classifications GROUP BY category"
        ).fetchall()
        stats["by_category"] = {row[0]: row[1] for row in rows}
        stats["total"] = sum(stats["by_category"].values())

        # Counts per tier
        rows = state_db.execute(
            "SELECT tier, COUNT(*) AS cnt FROM classifications GROUP BY tier"
        ).fetchall()
        stats["by_tier"] = {row[0]: row[1] for row in rows}

        # Shadow vs active
        shadow_row = state_db.execute(
            "SELECT COUNT(*) FROM classifications WHERE shadow_only = 1"
        ).fetchone()
        stats["shadow_count"] = shadow_row[0] if shadow_row else 0

        active_row = state_db.execute(
            "SELECT COUNT(*) FROM classifications WHERE shadow_only = 0"
        ).fetchone()
        stats["active_count"] = active_row[0] if active_row else 0

        # Total corrections
        corr_row = state_db.execute("SELECT COUNT(*) FROM corrections").fetchone()
        stats["corrections"] = corr_row[0] if corr_row else 0

    except sqlite3.OperationalError as exc:
        log.warning("get_classification_stats failed: %s", exc)

    return stats


def get_message_ids_by_category(
    state_db: sqlite3.Connection,
    category: str,
    limit: int = 500,
) -> set[int]:
    """Return message IDs classified under *category*."""
    if category not in VALID_CATEGORIES:
        return set()
    try:
        rows = state_db.execute(
            "SELECT message_id FROM classifications WHERE category = ? LIMIT ?",
            (category, limit),
        ).fetchall()
        return {row[0] for row in rows}
    except sqlite3.OperationalError:
        return set()
