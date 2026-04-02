"""mailflow background daemon.

Responsibilities
----------------
1. Watch ~/Library/Mail/V{N}/ for new .emlx files (FSEvents via watchdog).
2. On new mail: parse → screen → classify → persist to state DB.
3. Listen on a Unix domain socket for commands from the MCP server.
4. Act as the *sole writer* to the state DB (WAL mode).
5. Shut down gracefully on SIGTERM / SIGINT.

Entry point: ``main()`` — wired up via pyproject.toml scripts.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sqlite3
import time
from pathlib import Path
from typing import Any

from watchdog.events import FileCreatedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from mailflow.core.config import Config
from mailflow.core.emlx_parser import parse_emlx
from mailflow.features import screener
from mailflow.features.classifier import (
    classify_message,
    save_classification,
)
from mailflow.features.reply_tracker import track_sent_message
from mailflow.protocol import (
    SOCKET_PATH,
    CommandDispatcher,
    handle_connection,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────

_SCHEMA_SQL = Path(__file__).parent / "db" / "schema.sql"
_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "mailflow"
_STATE_DB = _APP_SUPPORT / "state.db"
_PID_FILE = _APP_SUPPORT / "daemon.pid"

_RETRY_DELAY = 0.2  # seconds to wait before retrying a partial .emlx parse


def _mail_root() -> Path | None:
    """Return ~/Library/Mail/V{N}/ for the highest available version, or None."""
    mail_base = Path.home() / "Library" / "Mail"
    candidates = sorted(mail_base.glob("V*"), reverse=True)
    return candidates[0] if candidates else None


# ─────────────────────────────────────────────
# PID lock
# ─────────────────────────────────────────────

def _acquire_pid_lock() -> bool:
    """Write PID file. Return False if another daemon is already running."""
    _PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    if _PID_FILE.exists():
        try:
            old_pid = int(_PID_FILE.read_text().strip())
            # Check if process is still running
            os.kill(old_pid, 0)
            logger.error(
                "Another mailflow daemon is running (pid=%d). "
                "Stop it first or remove %s",
                old_pid,
                _PID_FILE,
            )
            return False
        except (ProcessLookupError, ValueError):
            # Stale PID file — previous daemon crashed
            logger.info("Removing stale PID file (pid=%s)", _PID_FILE.read_text().strip())
        except PermissionError:
            logger.error("Cannot check PID %s — permission denied", _PID_FILE)
            return False

    _PID_FILE.write_text(str(os.getpid()))
    return True


def _release_pid_lock() -> None:
    """Remove the PID file."""
    try:
        _PID_FILE.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not remove PID file: %s", exc)


# ─────────────────────────────────────────────
# State DB
# ─────────────────────────────────────────────

def init_db(path: Path = _STATE_DB) -> sqlite3.Connection:
    """Open (or create) the state DB and apply the schema SQL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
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

def _is_sent_path(path: Path) -> bool:
    """Return True if the .emlx path looks like it's in a Sent mailbox."""
    parts_upper = [p.upper() for p in path.parts]
    return any("SENT" in p for p in parts_upper)


class EmlxHandler(FileSystemEventHandler):
    """Watchdog handler: fires on every new .emlx file in the Mail directory."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        db: sqlite3.Connection,
        mail_db: sqlite3.Connection | None,
        cfg: Config,
    ) -> None:
        super().__init__()
        self._loop = loop
        self._db = db
        self._mail_db = mail_db
        self._cfg = cfg

    def on_created(self, event: FileCreatedEvent) -> None:  # type: ignore[override]
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix != ".emlx":
            return
        # Skip files inside .partial.emlx bundles
        if any(part.endswith(".partial.emlx") for part in path.parts):
            return
        logger.debug("new emlx: %s", path)
        self._loop.call_soon_threadsafe(
            lambda p=path: asyncio.ensure_future(self._process_emlx(p))
        )

    async def _process_emlx(self, path: Path) -> None:
        """Parse → screen → classify → persist."""
        # Parse with retry (Mail.app may still be writing)
        msg = await self._parse_with_retry(path)
        if msg is None:
            return

        # Extract Envelope Index ROWID from filename (e.g., "12345.emlx" → 12345)
        try:
            message_id = int(path.stem)
        except ValueError:
            logger.warning("Cannot extract ROWID from filename: %s", path.name)
            return

        # ── Screener ─────────────────────────────────────────────
        try:
            screen_result = screener.screen_message(
                self._db, msg.from_address, msg.headers
            )
            logger.debug(
                "screener: %s → %s", msg.from_address, screen_result.action
            )
        except Exception as exc:
            logger.warning("screener failed for %s: %s", path.name, exc)

        # ── Classifier ───────────────────────────────────────────
        try:
            result = await asyncio.to_thread(
                classify_message,
                msg.headers,
                msg.subject,
                msg.from_address,
                msg.body_text,
                self._mail_db,  # can be None — Tier 2 skips gracefully
                self._db,
                self._cfg,
            )
            shadow = self._cfg.get("screener_shadow_mode", True)
            save_classification(self._db, message_id, result, shadow_only=shadow)
            logger.info(
                "classified %s: %s (%.2f, tier=%d, shadow=%s)",
                path.name,
                result.category,
                result.confidence,
                result.tier,
                shadow,
            )
        except Exception as exc:
            logger.warning("classifier failed for %s: %s", path.name, exc)

        # ── Reply Tracker (Sent messages only) ───────────────────
        if _is_sent_path(path) and msg.to:
            try:
                track_sent_message(
                    self._db,
                    message_id=msg.message_id or f"<envelope-rowid-{message_id}@mailflow>",
                    sent_to=msg.to[0],
                    sent_at=msg.date.timestamp() if msg.date else time.time(),
                    cfg=self._cfg,
                )
                logger.debug("reply_tracker: tracking sent message %s", path.name)
            except Exception as exc:
                logger.warning("reply_tracker failed for %s: %s", path.name, exc)

    async def _parse_with_retry(self, path: Path) -> Any:
        """Parse .emlx, retrying once on failure (partial write race)."""
        for attempt in range(2):
            try:
                return await asyncio.to_thread(parse_emlx, path)
            except Exception as exc:
                if attempt == 0:
                    logger.debug(
                        "parse failed (attempt 1, retrying in %.1fs): %s",
                        _RETRY_DELAY,
                        exc,
                    )
                    await asyncio.sleep(_RETRY_DELAY)
                else:
                    logger.warning("parse failed after retry: %s — %s", path.name, exc)
        return None


def _start_watcher(
    loop: asyncio.AbstractEventLoop,
    db: sqlite3.Connection,
    mail_db: sqlite3.Connection | None,
    cfg: Config,
) -> Observer | None:
    """Start the watchdog FSEvents observer for ~/Library/Mail/V{N}/."""
    mail_root = _mail_root()
    if mail_root is None:
        logger.warning("Mail directory not found — file watcher disabled")
        return None

    handler = EmlxHandler(loop, db, mail_db, cfg)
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
        from mailflow.core.applescript import move_message as as_move
        try:
            await asyncio.to_thread(as_move, message_id, to_mailbox)
            return {"message_id": message_id, "to_mailbox": to_mailbox, "moved": True}
        except Exception as exc:
            logger.warning("move_message %d failed: %s", message_id, exc)
            return {"message_id": message_id, "to_mailbox": to_mailbox, "moved": False, "error": str(exc)}

    @dispatcher.register("approve_sender")
    async def _approve_sender(args: dict[str, Any]) -> dict[str, Any]:
        address: str = args["address"]
        screener.approve_sender(db, address)
        return {"address": address, "status": "allowed"}

    @dispatcher.register("block_sender")
    async def _block_sender(args: dict[str, Any]) -> dict[str, Any]:
        address: str = args["address"]
        screener.block_sender(db, address)
        return {"address": address, "status": "blocked"}

    @dispatcher.register("classify_message")
    async def _classify_message(args: dict[str, Any]) -> dict[str, Any]:
        message_id: int = args["message_id"]
        logger.info("classify_message %d (stub — use MCP tool for full pipeline)", message_id)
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

    # Open Envelope Index (read-only, may be None if Mail.app not configured)
    mail_db: sqlite3.Connection | None = None
    try:
        from mailflow.core.sqlite_reader import discover_mail_path, open_envelope_index
        mail_path = discover_mail_path()
        mail_db = open_envelope_index(mail_path)
        logger.info("Opened Envelope Index at %s", mail_path)
    except FileNotFoundError as exc:
        logger.warning("Mail.app data not found: %s — Tier 2 behavioral scoring disabled", exc)

    observer = _start_watcher(loop, db, mail_db, cfg)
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

    if mail_db is not None:
        mail_db.close()
    db.close()

    try:
        os.unlink(SOCKET_PATH)
    except FileNotFoundError:
        pass

    _release_pid_lock()
    logger.info("mailflow daemon stopped")


def main() -> None:
    """Entry point wired via pyproject.toml: ``mailflow-daemon``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    if not _acquire_pid_lock():
        raise SystemExit(1)

    cfg = Config.load_default()
    try:
        asyncio.run(_run(cfg))
    finally:
        _release_pid_lock()


if __name__ == "__main__":
    main()
