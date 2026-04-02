"""Tests for mailflow.daemon — PID lock, _is_sent_path, _parse_with_retry,
_process_emlx pipeline, and init_db.

All tests run without Mail.app or a live daemon process.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mailflow.core.config import Config
from mailflow.core.emlx_parser import EmlxMessage
from mailflow.daemon import (
    EmlxHandler,
    _acquire_pid_lock,
    _is_sent_path,
    _release_pid_lock,
    init_db,
)
from mailflow.features.classifier import ClassificationResult
from mailflow.features.screener import ScreenResult


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def state_db(tmp_path: Path) -> sqlite3.Connection:
    """Create an in-process state DB from the real schema and yield it."""
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    schema_path = (
        Path(__file__).parent.parent / "src" / "mailflow" / "db" / "schema.sql"
    )
    conn.executescript(schema_path.read_text())
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def cfg() -> Config:
    """Return a Config instance with all defaults (no disk I/O)."""
    return Config.__new__(Config)


def _make_cfg() -> Config:
    """Instantiate a Config without reading from disk."""
    import threading

    cfg = Config.__new__(Config)
    cfg._path = Path("/nonexistent/config.json")
    cfg._data = {
        "screener_shadow_mode": True,
        "reminder_window_days": 3,
        "confidence_threshold": 0.7,
        "ml_activation_threshold": 50,
        "progressive_index_days": 30,
    }
    cfg._lock = threading.Lock()
    return cfg


def _make_fake_message(
    *,
    from_address: str = "alice@example.com",
    subject: str = "Hello",
    body_text: str = "Test body",
    to: list[str] | None = None,
    message_id: str = "<abc123@example.com>",
    date: datetime | None = None,
) -> EmlxMessage:
    """Build a minimal EmlxMessage for mocking parse_emlx."""
    return EmlxMessage(
        subject=subject,
        from_address=from_address,
        from_name="Alice",
        to=to if to is not None else ["me@example.com"],
        cc=[],
        date=date or datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        message_id=message_id,
        in_reply_to=None,
        references=[],
        body_text=body_text,
        body_html=None,
        headers={"From": from_address, "Subject": subject},
        has_attachments=False,
        attachment_names=[],
        plist_metadata={},
        list_unsubscribe=None,
        precedence=None,
    )


def _make_screen_result(action: str = "allow") -> ScreenResult:
    return ScreenResult(
        is_new_sender=False,
        sender_status="allowed",
        is_mailing_list=False,
        list_id=None,
        action=action,
        normalized_address="alice@example.com",
    )


def _make_classification_result() -> ClassificationResult:
    return ClassificationResult(
        category="personal",
        confidence=0.85,
        tier=1,
        signals=["no list headers"],
    )


def _make_handler(
    state_db: sqlite3.Connection,
    cfg: Config | None = None,
) -> EmlxHandler:
    """Create an EmlxHandler wired to a real event loop."""
    loop = asyncio.new_event_loop()
    return EmlxHandler(
        loop=loop,
        db=state_db,
        mail_db=None,
        cfg=cfg or _make_cfg(),
    )


# ---------------------------------------------------------------------------
# _is_sent_path (3 tests)
# ---------------------------------------------------------------------------


def test_is_sent_path_inbox():
    path = Path("/Users/me/Library/Mail/V10/INBOX/Messages/12345.emlx")
    assert _is_sent_path(path) is False


def test_is_sent_path_sent_messages():
    path = Path(
        "/Users/me/Library/Mail/V10/[Gmail]/Sent Messages/Messages/99.emlx"
    )
    assert _is_sent_path(path) is True


def test_is_sent_path_sent_items():
    path = Path(
        "/Users/me/Library/Mail/V10/[Outlook]/Sent Items/Messages/42.emlx"
    )
    assert _is_sent_path(path) is True


# ---------------------------------------------------------------------------
# PID lock (4 tests)
# ---------------------------------------------------------------------------


def test_acquire_pid_lock_fresh(tmp_path: Path):
    """No existing PID file → lock acquired, PID written."""
    pid_file = tmp_path / "daemon.pid"
    with (
        patch("mailflow.daemon._PID_FILE", pid_file),
        patch("mailflow.daemon._APP_SUPPORT", tmp_path),
    ):
        result = _acquire_pid_lock()

    assert result is True
    assert pid_file.exists()
    assert int(pid_file.read_text().strip()) == os.getpid()


def test_acquire_pid_lock_stale(tmp_path: Path):
    """PID file references a dead process → stale file removed, lock acquired."""
    pid_file = tmp_path / "daemon.pid"
    # Use PID 1 which always exists but we'll mock os.kill to raise
    # ProcessLookupError so the code treats it as stale.
    pid_file.write_text("99999999")

    def fake_kill(pid: int, sig: int) -> None:
        raise ProcessLookupError

    with (
        patch("mailflow.daemon._PID_FILE", pid_file),
        patch("mailflow.daemon._APP_SUPPORT", tmp_path),
        patch("os.kill", side_effect=fake_kill),
    ):
        result = _acquire_pid_lock()

    assert result is True
    assert pid_file.exists()
    assert int(pid_file.read_text().strip()) == os.getpid()


def test_acquire_pid_lock_running(tmp_path: Path):
    """PID file references a live process → returns False."""
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text(str(os.getpid()))  # our own PID is definitely live

    # os.kill(pid, 0) returns None (no exception) → process is running
    with (
        patch("mailflow.daemon._PID_FILE", pid_file),
        patch("mailflow.daemon._APP_SUPPORT", tmp_path),
        patch("os.kill", return_value=None),
    ):
        result = _acquire_pid_lock()

    assert result is False


def test_release_pid_lock(tmp_path: Path):
    """_release_pid_lock removes the PID file."""
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text(str(os.getpid()))

    with patch("mailflow.daemon._PID_FILE", pid_file):
        _release_pid_lock()

    assert not pid_file.exists()


# ---------------------------------------------------------------------------
# _parse_with_retry (3 tests)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parse_success_first_try(state_db: sqlite3.Connection, tmp_path: Path):
    """parse_emlx succeeds on first attempt → message returned."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message()
    path = tmp_path / "12345.emlx"
    path.touch()

    with patch(
        "mailflow.daemon.parse_emlx", return_value=fake_msg
    ) as mock_parse:
        result = await handler._parse_with_retry(path)

    assert result is fake_msg
    assert mock_parse.call_count == 1


@pytest.mark.asyncio
async def test_parse_retry_on_failure(state_db: sqlite3.Connection, tmp_path: Path):
    """First attempt raises, second succeeds → returns message, called twice."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message()
    path = tmp_path / "12345.emlx"
    path.touch()

    call_count = 0

    def parse_side_effect(p: Path) -> EmlxMessage:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("partial write")
        return fake_msg

    with (
        patch("mailflow.daemon.parse_emlx", side_effect=parse_side_effect),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        result = await handler._parse_with_retry(path)

    assert result is fake_msg
    assert call_count == 2


@pytest.mark.asyncio
async def test_parse_fails_both_attempts(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """Both parse attempts fail → returns None."""
    handler = _make_handler(state_db)
    path = tmp_path / "12345.emlx"
    path.touch()

    with (
        patch(
            "mailflow.daemon.parse_emlx",
            side_effect=ValueError("corrupt emlx"),
        ),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        result = await handler._parse_with_retry(path)

    assert result is None


# ---------------------------------------------------------------------------
# _process_emlx pipeline (7 tests)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pipeline_calls_screener(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """screen_message is called with from_address and headers from the parsed message."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message(from_address="alice@example.com")
    emlx_path = tmp_path / "1001.emlx"
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ) as mock_screen,
        patch(
            "mailflow.daemon.classify_message",
            return_value=_make_classification_result(),
        ),
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message"),
    ):
        await handler._process_emlx(emlx_path)

    mock_screen.assert_called_once_with(
        state_db, "alice@example.com", fake_msg.headers
    )


@pytest.mark.asyncio
async def test_pipeline_calls_classifier(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """classify_message is called with headers, subject, from_address, body_text."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message(
        subject="Invoice #42",
        from_address="billing@shop.com",
        body_text="Your invoice.",
    )
    emlx_path = tmp_path / "1002.emlx"
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ),
        patch(
            "mailflow.daemon.classify_message",
            return_value=_make_classification_result(),
        ) as mock_classify,
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message"),
    ):
        await handler._process_emlx(emlx_path)

    mock_classify.assert_called_once()
    args = mock_classify.call_args[0]
    assert args[0] == fake_msg.headers       # headers
    assert args[1] == fake_msg.subject       # subject
    assert args[2] == fake_msg.from_address  # from_address
    assert args[3] == fake_msg.body_text     # body_text


@pytest.mark.asyncio
async def test_pipeline_saves_classification(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """save_classification is called after classify_message."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message()
    emlx_path = tmp_path / "2001.emlx"
    emlx_path.touch()
    cls_result = _make_classification_result()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ),
        patch("mailflow.daemon.classify_message", return_value=cls_result),
        patch("mailflow.daemon.save_classification") as mock_save,
        patch("mailflow.daemon.track_sent_message"),
    ):
        await handler._process_emlx(emlx_path)

    mock_save.assert_called_once_with(
        state_db, 2001, cls_result, shadow_only=True
    )


@pytest.mark.asyncio
async def test_pipeline_sent_tracks_reply(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """Sent-mailbox path → track_sent_message is called."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message(
        to=["bob@example.com"],
        message_id="<sent001@example.com>",
    )
    # Place the emlx in a Sent Messages directory
    sent_dir = tmp_path / "Sent Messages" / "Messages"
    sent_dir.mkdir(parents=True)
    emlx_path = sent_dir / "3001.emlx"
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ),
        patch("mailflow.daemon.classify_message", return_value=_make_classification_result()),
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message") as mock_track,
    ):
        await handler._process_emlx(emlx_path)

    mock_track.assert_called_once()
    kwargs = mock_track.call_args[1]
    assert kwargs["message_id"] == "<sent001@example.com>"
    assert kwargs["sent_to"] == "bob@example.com"


@pytest.mark.asyncio
async def test_pipeline_inbox_no_reply_tracking(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """INBOX path → track_sent_message is NOT called."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message(to=["me@example.com"])
    emlx_path = tmp_path / "INBOX" / "Messages" / "4001.emlx"
    emlx_path.parent.mkdir(parents=True)
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ),
        patch("mailflow.daemon.classify_message", return_value=_make_classification_result()),
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message") as mock_track,
    ):
        await handler._process_emlx(emlx_path)

    mock_track.assert_not_called()


@pytest.mark.asyncio
async def test_pipeline_screener_failure_continues(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """A screener exception does not block the classifier from running."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message()
    emlx_path = tmp_path / "5001.emlx"
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            side_effect=RuntimeError("screener boom"),
        ),
        patch(
            "mailflow.daemon.classify_message",
            return_value=_make_classification_result(),
        ) as mock_classify,
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message"),
    ):
        # Should not raise
        await handler._process_emlx(emlx_path)

    # Classifier must still have been called despite screener failure
    mock_classify.assert_called_once()


@pytest.mark.asyncio
async def test_pipeline_invalid_filename_skips(
    state_db: sqlite3.Connection, tmp_path: Path
):
    """Non-numeric .emlx filename → pipeline exits early, classifier not called."""
    handler = _make_handler(state_db)
    fake_msg = _make_fake_message()
    emlx_path = tmp_path / "not_a_number.emlx"
    emlx_path.touch()

    with (
        patch("mailflow.daemon.parse_emlx", return_value=fake_msg),
        patch(
            "mailflow.daemon.screener.screen_message",
            return_value=_make_screen_result(),
        ),
        patch("mailflow.daemon.classify_message") as mock_classify,
        patch("mailflow.daemon.save_classification"),
        patch("mailflow.daemon.track_sent_message"),
    ):
        await handler._process_emlx(emlx_path)

    mock_classify.assert_not_called()


# ---------------------------------------------------------------------------
# init_db (2 tests)
# ---------------------------------------------------------------------------


def test_init_db_creates_tables(tmp_path: Path):
    """init_db creates the known_senders table (and other schema tables)."""
    db_path = tmp_path / "state.db"
    conn = init_db(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "known_senders" in tables
        assert "classifications" in tables
        assert "reply_tracking" in tables
    finally:
        conn.close()


def test_init_db_wal_mode(tmp_path: Path):
    """init_db sets journal_mode to WAL."""
    db_path = tmp_path / "state.db"
    conn = init_db(db_path)
    try:
        row = conn.execute("PRAGMA journal_mode").fetchone()
        assert row[0] == "wal"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# on_created → _process_emlx bridge (2 tests)
# ---------------------------------------------------------------------------


def test_on_created_schedules_process_for_emlx(state_db: sqlite3.Connection, tmp_path: Path):
    """on_created fires _process_emlx for .emlx files via the asyncio event loop."""
    loop = MagicMock()
    handler = EmlxHandler(loop, state_db, mail_db=None, cfg=_make_cfg())

    emlx_path = tmp_path / "12345.emlx"
    emlx_path.touch()

    event = MagicMock()
    event.is_directory = False
    event.src_path = str(emlx_path)

    handler.on_created(event)

    # call_soon_threadsafe should have been called once (schedules async work)
    assert loop.call_soon_threadsafe.call_count == 1


def test_on_created_ignores_non_emlx(state_db: sqlite3.Connection, tmp_path: Path):
    """on_created ignores .txt, .partial.emlx, directories."""
    loop = MagicMock()
    handler = EmlxHandler(loop, state_db, mail_db=None, cfg=_make_cfg())

    # Non-emlx file
    event = MagicMock()
    event.is_directory = False
    event.src_path = str(tmp_path / "notes.txt")
    handler.on_created(event)
    assert loop.call_soon_threadsafe.call_count == 0

    # Directory
    event.is_directory = True
    event.src_path = str(tmp_path / "somedir")
    handler.on_created(event)
    assert loop.call_soon_threadsafe.call_count == 0

    # .partial.emlx bundle
    event.is_directory = False
    partial_dir = tmp_path / "msg.partial.emlx"
    partial_dir.mkdir()
    event.src_path = str(partial_dir / "12345.emlx")
    handler.on_created(event)
    assert loop.call_soon_threadsafe.call_count == 0


# ---------------------------------------------------------------------------
# Integration: real file write → full pipeline (1 test)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_file_triggers_pipeline(state_db: sqlite3.Connection, tmp_path: Path):
    """Write a real .emlx file into a watched directory, verify pipeline runs.

    Uses a real watchdog Observer on a temp dir. The pipeline functions are
    mocked so we only test the FSEvents→on_created→_process_emlx chain.
    """
    from watchdog.observers.polling import PollingObserver

    loop = asyncio.get_running_loop()
    handler = EmlxHandler(loop, state_db, mail_db=None, cfg=_make_cfg())

    # Track whether _process_emlx was called
    processed = asyncio.Event()
    original_process = handler._process_emlx

    async def tracking_process(path: Path) -> None:
        try:
            await original_process(path)
        finally:
            processed.set()

    handler._process_emlx = tracking_process

    # Start watching tmp_path
    observer = PollingObserver()
    observer.schedule(handler, str(tmp_path), recursive=True)
    observer.start()

    try:
        # Copy the sample .emlx fixture into the watched directory
        sample_src = Path(__file__).parent / "fixtures" / "sample.emlx"
        sample_content = sample_src.read_bytes()

        # Write as "99999.emlx" (numeric stem = valid ROWID)
        target = tmp_path / "99999.emlx"

        # Mock the pipeline functions so we don't need real Mail.app data
        with (
            patch("mailflow.daemon.parse_emlx") as mock_parse,
            patch("mailflow.daemon.screener.screen_message", return_value=_make_screen_result()),
            patch("mailflow.daemon.classify_message", return_value=_make_classification_result()),
            patch("mailflow.daemon.save_classification"),
            patch("mailflow.daemon.track_sent_message"),
        ):
            mock_parse.return_value = _make_fake_message()

            # Write the file — this should trigger FSEvents → on_created → _process_emlx
            target.write_bytes(sample_content)

            # Wait for pipeline to fire (up to 5s for FSEvents latency)
            try:
                await asyncio.wait_for(processed.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pytest.fail(
                    "Daemon did not process .emlx within 5s — pipeline is sleeping"
                )

            # Verify parse_emlx was called with the written file
            mock_parse.assert_called_once()
            actual_path = mock_parse.call_args[0][0]
            assert actual_path.name == "99999.emlx"
    finally:
        observer.stop()
        observer.join(timeout=3)
