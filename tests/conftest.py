"""Pytest fixtures shared across the mailflow test suite.

All fixtures produce purely synthetic data — no Mail.app installation is
required.
"""

from __future__ import annotations

import sqlite3
import textwrap
from pathlib import Path

import pytest

from tests.fixtures.create_test_db import create_test_db


# ---------------------------------------------------------------------------
# SQLite / Envelope Index fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def test_db(tmp_path: Path) -> Path:
    """Create a synthetic Envelope Index DB and yield its path.

    The database is deleted automatically when the test finishes.
    """
    db_path = tmp_path / "Envelope Index"
    create_test_db(db_path)
    yield db_path


@pytest.fixture
def test_db_conn(test_db: Path):
    """Open the synthetic Envelope Index and yield the connection.

    Uses the same read-only URI pattern as the production code so that
    query helpers behave identically.
    """
    conn = sqlite3.connect(str(test_db))
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# .emlx fixtures
# ---------------------------------------------------------------------------

# Byte-accurate multipart message for the basic sample fixture.
# We pre-compute the byte count so that parse_emlx can split it correctly.
_BASIC_MESSAGE_BODY = textwrap.dedent("""\
    From: Alice Smith <alice@example.com>
    To: Me <me@example.com>
    Cc: Bob Jones <bob@example.com>
    Subject: Hello from Alice
    Date: Mon, 01 Jan 2024 10:00:00 +0000
    Message-ID: <abc123@example.com>
    In-Reply-To: <prev456@example.com>
    References: <prev456@example.com>
    List-Unsubscribe: <mailto:unsub@example.com?subject=unsubscribe>
    Precedence: bulk
    MIME-Version: 1.0
    Content-Type: multipart/alternative; boundary="boundary42"

    --boundary42
    Content-Type: text/plain; charset="utf-8"
    Content-Transfer-Encoding: 7bit

    Hello,

    This is a plain text test email from Alice.
    It has two lines of body content.

    --boundary42
    Content-Type: text/html; charset="utf-8"
    Content-Transfer-Encoding: 7bit

    <html><body><p>Hello,</p><p>This is a <b>HTML</b> version.</p></body></html>

    --boundary42--
    """)

_BASIC_PLIST = textwrap.dedent("""\
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
        <key>flags</key>
        <integer>0</integer>
        <key>conversation-id</key>
        <integer>101</integer>
    </dict>
    </plist>
    """)


def _write_emlx(path: Path, message_body: str, plist_footer: str | None) -> Path:
    """Write a valid .emlx file to *path* and return it."""
    msg_bytes = message_body.encode("utf-8")
    byte_count = len(msg_bytes)
    parts = [f"{byte_count}\n".encode("utf-8"), msg_bytes]
    if plist_footer is not None:
        parts.append(plist_footer.encode("utf-8"))
    path.write_bytes(b"".join(parts))
    return path


@pytest.fixture
def sample_emlx_path(tmp_path: Path) -> Path:
    """Yield the path to the pre-made sample.emlx from the fixtures directory."""
    # Use the checked-in fixture file so tests stay in sync with its content.
    fixtures_dir = Path(__file__).parent / "fixtures"
    return fixtures_dir / "sample.emlx"


_MULTIPART_ALT_BODY = textwrap.dedent("""\
    From: Alice Smith <alice@example.com>
    To: me@example.com
    Cc: bob@example.com
    Subject: Multipart Test
    Date: Mon, 01 Jan 2024 10:00:00 +0000
    Message-ID: <mp001@example.com>
    In-Reply-To: <prev001@example.com>
    References: <prev001@example.com>
    List-Unsubscribe: <mailto:unsub@example.com>
    Precedence: list
    MIME-Version: 1.0
    Content-Type: multipart/alternative; boundary="b42"

    --b42
    Content-Type: text/plain; charset="utf-8"

    Plain body text here.

    --b42
    Content-Type: text/html; charset="utf-8"

    <html><body><p>HTML body here.</p></body></html>

    --b42--
    """)


@pytest.fixture
def sample_emlx_multipart(tmp_path: Path) -> Path:
    """Yield path to an .emlx with a multipart/alternative body."""
    return _write_emlx(tmp_path / "multipart.emlx", _MULTIPART_ALT_BODY, _BASIC_PLIST)


@pytest.fixture
def sample_emlx_no_plist(tmp_path: Path) -> Path:
    """Yield path to an .emlx that has no plist footer (edge case)."""
    return _write_emlx(tmp_path / "no_plist.emlx", _BASIC_MESSAGE_BODY, plist_footer=None)
