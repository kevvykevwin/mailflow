-- mailflow state database schema
-- This is mailflow's own SQLite DB — NOT Mail.app's database.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ─────────────────────────────────────────────
-- Schema versioning
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER PRIMARY KEY,
    applied_at  REAL NOT NULL,
    description TEXT NOT NULL
);

INSERT OR IGNORE INTO schema_version (version, applied_at, description)
VALUES (1, unixepoch('now'), 'initial schema');

-- ─────────────────────────────────────────────
-- Known senders (Screener feature)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS known_senders (
    address      TEXT PRIMARY KEY,           -- normalized email address
    display_name TEXT,
    first_seen   REAL NOT NULL,              -- Unix timestamp
    last_seen    REAL NOT NULL,              -- Unix timestamp
    reply_count  INTEGER DEFAULT 0,
    open_count   INTEGER DEFAULT 0,
    status       TEXT DEFAULT 'pending'      -- 'allowed' | 'blocked' | 'pending'
                 CHECK (status IN ('allowed', 'blocked', 'pending')),
    source       TEXT DEFAULT 'discovered'   -- 'contacts' | 'replied' | 'manual' | 'discovered'
                 CHECK (source IN ('contacts', 'replied', 'manual', 'discovered')),
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_known_senders_status
    ON known_senders (status);

CREATE INDEX IF NOT EXISTS idx_known_senders_last_seen
    ON known_senders (last_seen DESC);

CREATE INDEX IF NOT EXISTS idx_known_senders_source
    ON known_senders (source);

-- ─────────────────────────────────────────────
-- Message classifications (Split Inbox / AI Triage)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS classifications (
    message_id  INTEGER PRIMARY KEY,
    category    TEXT NOT NULL               -- 'vip' | 'newsletter' | 'receipt' | 'notification' | 'personal' | 'work' | 'unknown'
                CHECK (category IN ('vip', 'newsletter', 'receipt', 'notification', 'personal', 'work', 'unknown')),
    confidence  REAL NOT NULL               -- 0.0 to 1.0
                CHECK (confidence >= 0.0 AND confidence <= 1.0),
    tier        INTEGER NOT NULL            -- 1=rules, 2=behavioral, 3=ml, 4=llm
                CHECK (tier IN (1, 2, 3, 4)),
    shadow_only INTEGER DEFAULT 1           -- 1=logged but not moved, 0=actively routing
                CHECK (shadow_only IN (0, 1)),
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_classifications_category
    ON classifications (category);

CREATE INDEX IF NOT EXISTS idx_classifications_tier_confidence
    ON classifications (tier, confidence DESC);

CREATE INDEX IF NOT EXISTS idx_classifications_shadow_only
    ON classifications (shadow_only);

-- ─────────────────────────────────────────────
-- Reply tracking (unanswered email reminders)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS reply_tracking (
    message_id           TEXT PRIMARY KEY,   -- Message-ID header value
    sent_to              TEXT NOT NULL,       -- recipient address
    sent_at              REAL NOT NULL,       -- Unix timestamp
    reply_expected_by    REAL NOT NULL,       -- sent_at + window
    reply_received       INTEGER DEFAULT 0
                         CHECK (reply_received IN (0, 1)),
    reply_received_at    REAL,
    reminder_window_days INTEGER DEFAULT 3
                         CHECK (reminder_window_days > 0),
    created_at           REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reply_tracking_sent_to
    ON reply_tracking (sent_to);

CREATE INDEX IF NOT EXISTS idx_reply_tracking_pending
    ON reply_tracking (reply_received, reply_expected_by)
    WHERE reply_received = 0;

-- ─────────────────────────────────────────────
-- User preferences (JSON-encoded values)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS preferences (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,               -- JSON-encoded value
    updated_at REAL NOT NULL
);

-- ─────────────────────────────────────────────
-- ML training corrections (scikit-learn bootstrap)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS corrections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id   INTEGER NOT NULL,
    old_category TEXT NOT NULL,
    new_category TEXT NOT NULL,
    created_at   REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_corrections_message_id
    ON corrections (message_id);

CREATE INDEX IF NOT EXISTS idx_corrections_categories
    ON corrections (old_category, new_category);

CREATE INDEX IF NOT EXISTS idx_corrections_created_at
    ON corrections (created_at DESC);
