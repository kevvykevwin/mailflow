"""mailflow background daemon.

Responsibilities
----------------
1. Watch ~/Library/Mail/V{N}/ for new .emlx files (FSEvents via watchdog).
2. On new mail: classify (when classifier is available) and persist to state DB.
3. Listen on a Unix domain socket for commands from the MCP server.
4. Act as the *sole writer* to the state DB (WAL mode).
5. Shut down gracefully on SIGTERM / SIGINT.

Entry point: ``main()`` — wired up via pyproject.toml scripts.
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import signal
import sqlite3
from pathlib import Path
from typing import Any

from watchdog.events import FileCreatedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from mailflow.core.config import Config
from mailflow.protocol import (
    SOCKET_PATH,
    CommandDispatcher,
    handle_connection,
    ok,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────

_SCHEMA_SQL = Path(__file__).parent / "db" / "schema.sql"
_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "mailflow"
_STATE_DB = _APP_SUPPORT / "state.db"


def _mail_root() -> Path | None:
    """Return ~/Library/Mail/V{N}/ for the highest available version, or None."""
    mail_base = Path.home() / "Library" / "Mail"
    candidates = sorted(mail_base.glob("V*"), reverse=True)
    return candidates[0] if candidates else None


# ─────────────────────────────────────────────
# State DB
# ─────────────────────────────────────────────

def init_db(path: Path = _STATE_DB) -> sqlite3.Connection:
    """Open (or create) the state DB and apply the schema SQL.

    WAL mode is set in the schema itself; this also enforces it here for
    safety in case the connection is opened before the PRAGMA runs.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")

    schema = _SCHEMA_SQL.read_text(encoding="utf-8")
    conn.executescript(schema)
    conn.commit()
    logger.info("state DB ready: %s", path)
    return conn


# ─────────────────────────────────────────────
# FSEvents watcher
# ─────────────────────────────────────────────

class EmlxHandler(FileSystemEventHandler):
    """Watchdog handler: fires on every new .emlx file in the Mail directory."""

    def __init__(self, loop: asyncio.AbstractEventLoop, db: sqlite3.Connection) -> None:
        super().__init__()
        self._loop = loop
        self._db = db

    def on_created(self, event: FileCreatedEvent) -> None:  # type: ignore[override]
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix != ".emlx":
            return
        logger.debug("new emlx: %s", path)
        # Schedule processing on the asyncio event loop (watchdog runs in a thread)
        self._loop.call_soon_threadsafe(
            lambda: asyncio.ensure_future(self._process_emlx(path))
        )

    async def _process_emlx(self, path: Path) -> None:
        """Stub: read → classify → persist.  Fleshed out when features land."""
        logger.debug("processing: %s", path)
        # Phase 1 skeleton — feature modules will hook in here:
        #   message = await sqlite_reader.read(path)
        #   category, confidence, tier = await classifier.classify(message)
        #   _persist_classification(self._db, message.id, category, confidence, tier)


def _start_watcher(
    loop: asyncio.AbstractEventLoop,
    db: sqlite3.Connection,
) -> Observer | None:
    """Start the watchdog FSEvents observer for ~/Library/Mail/V{N}/."""
    mail_root = _mail_root()
    if mail_root is None:
        logger.warning("Mail directory not found — file watcher disabled")
        return None

    handler = EmlxHandler(loop, db)
    observer = Observer()
    observer.schedule(handler, str(mail_root), recursive=True)
    observer.start()
    logger.info("watching %s", mail_root)
    return observer


# ─────────────────────────────────────────────
# Command handlers
# ─────────────────────────────────────────────

def _build_dispatcher(db: sqlite3.Connection) -> CommandDispatcher:
    """Register all command handlers and return the dispatcher."""
    dispatcher = CommandDispatcher()

    @dispatcher.register("move_message")
    async def _move_message(args: dict[str, Any]) -> dict[str, Any]:
        message_id: int = args["message_id"]
        to_mailbox: str = args["to_mailbox"]
        # Stub: actual AppleScript / JMAP move will go here
        logger.info("move_message %d → %s (stub)", message_id, to_mailbox)
        return {"message_id": message_id, "to_mailbox": to_mailbox, "moved": False}

    @dispatcher.register("approve_sender")
    async def _approve_sender(args: dict[str, Any]) -> dict[str, Any]:
        address: str = args["address"]
        import time
        now = time.time()
        db.execute(
            """
            INSERT INTO known_senders (address, first_seen, last_seen, status, source, created_at, updated_at)
            VALUES (?, ?, ?, 'allowed', 'manual', ?, ?)
            ON CONFLICT(address) DO UPDATE SET
                status     = 'allowed',
                last_seen  = excluded.last_seen,
                updated_at = excluded.updated_at
            """,
            (address.lower().strip(), now, now, now, now),
        )
        db.commit()
        logger.info("approved sender: %s", address)
        return {"address": address, "status": "allowed"}

    @dispatcher.register("block_sender")
    async def _block_sender(args: dict[str, Any]) -> dict[str, Any]:
        address: str = args["address"]
        import time
        now = time.time()
        db.execute(
            """
            INSERT INTO known_senders (address, first_seen, last_seen, status, source, created_at, updated_at)
            VALUES (?, ?, ?, 'blocked', 'manual', ?, ?)
            ON CONFLICT(address) DO UPDATE SET
                status     = 'blocked',
                last_seen  = excluded.last_seen,
                updated_at = excluded.updated_at
            """,
            (address.lower().strip(), now, now, now, now),
        )
        db.commit()
        logger.info("blocked sender: %s", address)
        return {"address": address, "status": "blocked"}

    @dispatcher.register("classify_message")
    async def _classify_message(args: dict[str, Any]) -> dict[str, Any]:
        message_id: int = args["message_id"]
        # Stub: classifier will be wired in when ml feature lands
        logger.info("classify_message %d (stub)", message_id)
        return {"message_id": message_id, "classified": False}

    return dispatcher


# ─────────────────────────────────────────────
# Unix socket server
# ─────────────────────────────────────────────

async def _run_socket_server(
    dispatcher: CommandDispatcher,
    socket_path: str = SOCKET_PATH,
) -> None:
    """Listen on *socket_path* and dispatch incoming commands."""
    # Remove stale socket from a previous run
    try:
        os.unlink(socket_path)
    except FileNotFoundError:
        pass

    server = await asyncio.start_unix_server(
        lambda r, w: handle_connection(r, w, dispatcher),
        path=socket_path,
    )
    logger.info("listening on %s", socket_path)
    async with server:
        await server.serve_forever()


# ─────────────────────────────────────────────
# Signal handling
# ─────────────────────────────────────────────

def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
    observer: Observer | None,
) -> None:
    def _shutdown() -> None:
        logger.info("shutdown signal received")
        if observer is not None:
            observer.stop()
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _shutdown)


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

async def _run(cfg: Config) -> None:
    loop = asyncio.get_running_loop()
    db = init_db()
    observer = _start_watcher(loop, db)
    dispatcher = _build_dispatcher(db)
    stop_event = asyncio.Event()

    _install_signal_handlers(loop, stop_event, observer)

    socket_task = asyncio.create_task(
        _run_socket_server(dispatcher),
        name="socket-server",
    )

    logger.info("mailflow daemon started (pid=%d)", os.getpid())
    await stop_event.wait()

    logger.info("shutting down…")
    socket_task.cancel()
    try:
        await socket_task
    except asyncio.CancelledError:
        pass

    if observer is not None:
        observer.join(timeout=5)

    db.close()

    # Clean up socket file
    try:
        os.unlink(SOCKET_PATH)
    except FileNotFoundError:
        pass

    logger.info("mailflow daemon stopped")


def main() -> None:
    """Entry point wired via pyproject.toml: ``mailflow-daemon``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    cfg = Config.load_default()
    asyncio.run(_run(cfg))


if __name__ == "__main__":
    main()
