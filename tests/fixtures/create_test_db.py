"""
Helper module that creates a synthetic SQLite database mimicking Mail.app's
Envelope Index schema for use in tests.

Tables created:
  - mailboxes
  - subjects
  - addresses
  - messages
  - recipients
  - threads  (stub — present so _table_exists checks pass)

The database is populated with ~10 messages across INBOX and Sent mailboxes,
4 distinct senders, a mix of read/unread, and some messages with
conversation_id set for reply-rate testing.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_DDL = """\
CREATE TABLE IF NOT EXISTS mailboxes (
    ROWID   INTEGER PRIMARY KEY,
    url     TEXT
);

CREATE TABLE IF NOT EXISTS subjects (
    ROWID   INTEGER PRIMARY KEY,
    subject TEXT
);

CREATE TABLE IF NOT EXISTS addresses (
    ROWID   INTEGER PRIMARY KEY,
    address TEXT,
    comment TEXT        -- display name / "comment" field in Mail schema
);

CREATE TABLE IF NOT EXISTS messages (
    ROWID               INTEGER PRIMARY KEY,
    subject             INTEGER REFERENCES subjects(ROWID),
    sender              INTEGER REFERENCES addresses(ROWID),
    mailbox             INTEGER REFERENCES mailboxes(ROWID),
    flags               INTEGER DEFAULT 0,
    date_sent           INTEGER,
    date_received       INTEGER,
    date_last_viewed    INTEGER,
    conversation_id     INTEGER
);

CREATE TABLE IF NOT EXISTS recipients (
    ROWID       INTEGER PRIMARY KEY,
    message_id  INTEGER REFERENCES messages(ROWID),
    address_id  INTEGER REFERENCES addresses(ROWID),
    type        INTEGER DEFAULT 0   -- 0=to, 1=cc, 2=bcc
);

CREATE TABLE IF NOT EXISTS threads (
    ROWID           INTEGER PRIMARY KEY,
    conversation_id INTEGER
);
"""

# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------

_MAILBOXES = [
    (1, "imap://user@example.com/INBOX"),
    (2, "imap://user@example.com/Sent"),
]

_SUBJECTS = [
    (1, "Hello from Alice"),
    (2, "Re: Hello from Alice"),
    (3, "Newsletter: Weekly Digest"),
    (4, "Project Update"),
    (5, "Urgent: Server Down"),
    (6, "Re: Project Update"),
    (7, "Meeting Tomorrow"),
    (8, "FW: Quarterly Report"),
    (9, "Invoice #1042"),
    (10, "Lunch plans?"),
]

# (ROWID, address, display_name)
_ADDRESSES = [
    (1, "alice@example.com",      "Alice Smith"),
    (2, "bob@example.com",        "Bob Jones"),
    (3, "newsletter@weekly.com",  "Weekly Digest"),
    (4, "charlie@example.com",    "Charlie Brown"),
    (5, "me@example.com",         "Me"),         # "outgoing" sender for Sent
]

# flags: bit 0 = read (1=read, 0=unread)
# conversation_id: shared across a thread
_MESSAGES = [
    # ROWID, subject_id, sender_id, mailbox_id, flags, date_sent, date_received, date_last_viewed, conversation_id
    (1,  1, 1, 1, 0,         1_700_000_100, 1_700_000_100, None,          101),  # unread, inbox, alice
    (2,  2, 5, 2, 1,         1_700_000_200, 1_700_000_200, 1_700_000_205, 101),  # read, sent, me (reply)
    (3,  3, 3, 1, 1,         1_700_001_000, 1_700_001_000, 1_700_001_010, None), # read, inbox, newsletter
    (4,  4, 2, 1, 0,         1_700_002_000, 1_700_002_000, None,          202),  # unread, inbox, bob
    (5,  5, 4, 1, 0,         1_700_003_000, 1_700_003_000, None,          None), # unread, inbox, charlie
    (6,  6, 5, 2, 1,         1_700_002_100, 1_700_002_100, 1_700_002_105, 202),  # read, sent, me (reply to bob)
    (7,  7, 1, 1, 1,         1_700_004_000, 1_700_004_000, 1_700_004_010, None), # read, inbox, alice
    (8,  8, 2, 1, 1,         1_700_005_000, 1_700_005_000, 1_700_005_010, None), # read, inbox, bob
    (9,  9, 4, 1, 0,         1_700_006_000, 1_700_006_000, None,          303),  # unread, inbox, charlie
    (10, 10, 1, 1, 0,        1_700_007_000, 1_700_007_000, None,          None), # unread, inbox, alice
]

# (ROWID, message_id, address_id, type)  type: 0=to, 1=cc
_RECIPIENTS = [
    (1, 1,  5, 0),   # msg1 to: me
    (2, 2,  1, 0),   # msg2 (sent) to: alice
    (3, 3,  5, 0),   # msg3 to: me
    (4, 4,  5, 0),   # msg4 to: me
    (5, 4,  1, 1),   # msg4 cc: alice
    (6, 5,  5, 0),   # msg5 to: me
    (7, 6,  2, 0),   # msg6 (sent) to: bob
    (8, 7,  5, 0),   # msg7 to: me
    (9, 8,  5, 0),   # msg8 to: me
    (10, 9, 5, 0),   # msg9 to: me
    (11, 10, 5, 0),  # msg10 to: me
]


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def create_test_db(db_path: Path) -> Path:
    """Populate *db_path* with the synthetic Envelope Index and return it.

    Args:
        db_path: Path where the SQLite file should be written.

    Returns:
        The same *db_path*, for convenience in fixtures.
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    conn.executescript(_DDL)

    conn.executemany(
        "INSERT INTO mailboxes (ROWID, url) VALUES (?, ?)",
        _MAILBOXES,
    )
    conn.executemany(
        "INSERT INTO subjects (ROWID, subject) VALUES (?, ?)",
        _SUBJECTS,
    )
    conn.executemany(
        "INSERT INTO addresses (ROWID, address, comment) VALUES (?, ?, ?)",
        _ADDRESSES,
    )
    conn.executemany(
        """INSERT INTO messages
           (ROWID, subject, sender, mailbox, flags,
            date_sent, date_received, date_last_viewed, conversation_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        _MESSAGES,
    )
    conn.executemany(
        "INSERT INTO recipients (ROWID, message_id, address_id, type) VALUES (?, ?, ?, ?)",
        _RECIPIENTS,
    )

    conn.commit()
    conn.close()
    return db_path
