"""Configuration manager for mailflow.

Config file lives at ~/Library/Application Support/mailflow/config.json.
All reads are unsynchronized (safe for concurrent reads of immutable values).
All writes are protected by a threading.Lock.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────
# Shared paths
# ─────────────────────────────────────────────

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "mailflow"
STATE_DB_PATH = APP_SUPPORT_DIR / "state.db"
SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"

# ─────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────

_APP_SUPPORT = APP_SUPPORT_DIR  # kept for internal use
_CONFIG_PATH = APP_SUPPORT_DIR / "config.json"

DEFAULTS: dict[str, Any] = {
    # Screener: log only, don't move messages yet
    "screener_shadow_mode": True,
    # Reply Tracker: days before a reminder fires
    "reminder_window_days": 3,
    # Classifier: minimum confidence to act on a classification
    "confidence_threshold": 0.7,
    # ML tier: minimum corrections before scikit-learn model activates
    "ml_activation_threshold": 50,
    # Indexer: how many days of history to index on first run
    "progressive_index_days": 30,
}


# ─────────────────────────────────────────────
# Config class
# ─────────────────────────────────────────────

class Config:
    """Persistent JSON config with thread-safe writes.

    Usage::

        cfg = Config()
        cfg.load()          # populate from disk (no-op if file absent)
        val = cfg.get("screener_shadow_mode")
        cfg.set("screener_shadow_mode", False)
        cfg.save()          # explicit flush; set() does NOT auto-save
    """

    def __init__(self, path: Path = _CONFIG_PATH) -> None:
        self._path = path
        self._data: dict[str, Any] = dict(DEFAULTS)
        self._lock = threading.Lock()

    # ── public API ──────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """Return config value for *key*, falling back to *default*.

        Falls back to ``DEFAULTS`` before the caller-supplied *default*.
        """
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        """Update an in-memory config value.  Call :meth:`save` to persist."""
        with self._lock:
            self._data[key] = value

    def save(self) -> None:
        """Flush the current config to disk (atomic write via temp file)."""
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            tmp.replace(self._path)

    def load(self) -> None:
        """Load config from disk, merging with defaults for missing keys."""
        try:
            on_disk = json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            # Missing, corrupted, or unreadable — start from defaults
            return
        if not isinstance(on_disk, dict):
            return
        with self._lock:
            # Defaults fill in any key not present on disk (forward-compat)
            merged = dict(DEFAULTS)
            merged.update(on_disk)
            self._data = merged

    # ── convenience ─────────────────────────

    @classmethod
    def load_default(cls) -> "Config":
        """Return a loaded :class:`Config` using the default path."""
        cfg = cls()
        cfg.load()
        return cfg

    def __repr__(self) -> str:
        return f"Config(path={self._path!r}, data={self._data!r})"


# ─────────────────────────────────────────────
# State DB initializer
# ─────────────────────────────────────────────


def init_state_db(path: Path | None = None) -> sqlite3.Connection:
    """Open the state DB, apply schema, set WAL mode.

    Args:
        path: Override the default :data:`STATE_DB_PATH`. Primarily used in
              tests to point at a temporary directory.

    Returns:
        An open :class:`sqlite3.Connection` with WAL journal mode and foreign
        keys enabled.  The schema is applied idempotently
        (``CREATE TABLE IF NOT EXISTS``).
    """
    db_path = path or STATE_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema)
    conn.commit()
    return conn
