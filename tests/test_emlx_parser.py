"""Tests for src/mailflow/core/emlx_parser.py.

Uses synthetic .emlx files written to tmp_path — no real Mail.app data needed.
"""

from __future__ import annotations

import email
import email.message
import email.policy
import textwrap
from pathlib import Path

import pytest

from mailflow.core.emlx_parser import (
    EmlxMessage,
    extract_body_text,
    find_emlx_files,
    parse_emlx,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_emlx(tmp_path: Path, filename: str, message_body: str, plist: str | None) -> Path:
    """Write a valid .emlx file and return its path."""
    msg_bytes = message_body.encode("utf-8")
    byte_count = len(msg_bytes)
    parts: list[bytes] = [f"{byte_count}\n".encode("utf-8"), msg_bytes]
    if plist is not None:
        parts.append(plist.encode("utf-8"))
    path = tmp_path / filename
    path.write_bytes(b"".join(parts))
    return path


_PLIST = textwrap.dedent("""\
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

_MULTIPART_BODY = textwrap.dedent("""\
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

_HTML_ONLY_BODY = textwrap.dedent("""\
    From: sender@example.com
    To: me@example.com
    Subject: HTML only message
    Date: Tue, 02 Jan 2024 09:00:00 +0000
    Message-ID: <html001@example.com>
    MIME-Version: 1.0
    Content-Type: text/html; charset="utf-8"

    <html><body><p>This is <b>HTML only</b>.</p></body></html>
    """)

_PLAIN_ONLY_BODY = textwrap.dedent("""\
    From: sender@example.com
    To: me@example.com
    Subject: Plain only message
    Date: Wed, 03 Jan 2024 08:00:00 +0000
    Message-ID: <plain001@example.com>
    MIME-Version: 1.0
    Content-Type: text/plain; charset="utf-8"

    Just plain text here.
    """)


# ---------------------------------------------------------------------------
# test_parse_emlx_basic — uses the checked-in sample.emlx
# ---------------------------------------------------------------------------


def test_parse_emlx_basic(sample_emlx_path: Path):
    """parse_emlx should populate all core fields correctly."""
    msg = parse_emlx(sample_emlx_path)

    assert isinstance(msg, EmlxMessage)
    assert msg.subject == "Hello from Alice"
    assert msg.from_address == "alice@example.com"
    assert msg.from_name == "Alice Smith"
    assert "me@example.com" in msg.to
    assert "bob@example.com" in msg.cc
    assert msg.message_id == "<abc123@example.com>"
    assert msg.in_reply_to == "<prev456@example.com>"
    assert "<prev456@example.com>" in msg.references
    assert "Hello" in msg.body_text
    assert msg.body_html is not None
    assert isinstance(msg.headers, dict)
    assert isinstance(msg.has_attachments, bool)
    assert isinstance(msg.attachment_names, list)


def test_parse_emlx_date(sample_emlx_path: Path):
    """date field should be a timezone-aware datetime."""
    from datetime import timezone
    msg = parse_emlx(sample_emlx_path)
    assert msg.date is not None
    assert msg.date.year == 2024
    assert msg.date.tzinfo is not None


def test_parse_emlx_plist_metadata(sample_emlx_path: Path):
    """plist_metadata should be populated from the Apple plist footer."""
    msg = parse_emlx(sample_emlx_path)
    assert isinstance(msg.plist_metadata, dict)
    assert "flags" in msg.plist_metadata
    assert msg.plist_metadata["conversation-id"] == 101


# ---------------------------------------------------------------------------
# test_parse_emlx_list_unsubscribe
# ---------------------------------------------------------------------------


def test_parse_emlx_list_unsubscribe(sample_emlx_path: Path):
    """list_unsubscribe field should capture the List-Unsubscribe header."""
    msg = parse_emlx(sample_emlx_path)
    assert msg.list_unsubscribe is not None
    assert "unsub@example.com" in msg.list_unsubscribe


def test_parse_emlx_precedence(sample_emlx_path: Path):
    """precedence field should be populated when Precedence header is present."""
    msg = parse_emlx(sample_emlx_path)
    assert msg.precedence == "bulk"


def test_parse_emlx_no_list_unsubscribe(tmp_path: Path):
    """list_unsubscribe should be None when header is absent."""
    body = textwrap.dedent("""\
        From: sender@example.com
        To: me@example.com
        Subject: No unsub header
        Date: Mon, 01 Jan 2024 10:00:00 +0000
        Message-ID: <nounsubid@example.com>
        Content-Type: text/plain

        Hello.
        """)
    path = _make_emlx(tmp_path, "no_unsub.emlx", body, None)
    msg = parse_emlx(path)
    assert msg.list_unsubscribe is None


# ---------------------------------------------------------------------------
# test_parse_emlx_no_plist
# ---------------------------------------------------------------------------


def test_parse_emlx_no_plist(sample_emlx_no_plist: Path):
    """parse_emlx should gracefully handle a missing plist footer."""
    msg = parse_emlx(sample_emlx_no_plist)
    assert isinstance(msg, EmlxMessage)
    # plist_metadata should be an empty dict, not raise
    assert msg.plist_metadata == {}


# ---------------------------------------------------------------------------
# test_parse_emlx_multipart
# ---------------------------------------------------------------------------


def test_parse_emlx_multipart(sample_emlx_multipart: Path):
    """parse_emlx should extract text/plain from a multipart/alternative message."""
    msg = parse_emlx(sample_emlx_multipart)
    assert "Plain body text" in msg.body_text
    assert msg.body_html is not None
    assert "HTML body" in msg.body_html


def test_parse_emlx_multipart_prefers_plain(sample_emlx_multipart: Path):
    """body_text should come from text/plain, not stripped HTML."""
    msg = parse_emlx(sample_emlx_multipart)
    # text/plain contains "Plain body text" without any HTML tags
    assert "<" not in msg.body_text


# ---------------------------------------------------------------------------
# test_parse_emlx_html_only
# ---------------------------------------------------------------------------


def test_parse_emlx_html_only(tmp_path: Path):
    """body_text should fall back to stripped HTML when no text/plain is present."""
    path = _make_emlx(tmp_path, "html_only.emlx", _HTML_ONLY_BODY, None)
    msg = parse_emlx(path)
    # Stripped HTML should not contain tags
    assert "<" not in msg.body_text
    assert "HTML only" in msg.body_text


# ---------------------------------------------------------------------------
# extract_body_text
# ---------------------------------------------------------------------------


def test_extract_body_text_plain():
    """extract_body_text should return the plain-text payload for simple messages."""
    raw = b"Content-Type: text/plain\n\nHello world."
    message = email.message_from_bytes(raw, policy=email.policy.compat32)
    result = extract_body_text(message)
    assert "Hello world." in result


def test_extract_body_text_html_strip():
    """extract_body_text should strip HTML tags and decode entities."""
    raw = b"Content-Type: text/html\n\n<p>Hello &amp; world.</p>"
    message = email.message_from_bytes(raw, policy=email.policy.compat32)
    result = extract_body_text(message)
    assert "<" not in result
    assert "Hello & world." in result


def test_extract_body_text_prefers_plain_over_html():
    """When both plain and html parts exist, plain text wins."""
    body = textwrap.dedent("""\
        MIME-Version: 1.0
        Content-Type: multipart/alternative; boundary="sep"

        --sep
        Content-Type: text/plain

        Plain wins.

        --sep
        Content-Type: text/html

        <p>HTML loses.</p>

        --sep--
        """)
    message = email.message_from_bytes(body.encode(), policy=email.policy.compat32)
    result = extract_body_text(message)
    assert "Plain wins." in result


def test_extract_body_text_skips_attachment():
    """extract_body_text should skip parts with Content-Disposition: attachment."""
    body = textwrap.dedent("""\
        MIME-Version: 1.0
        Content-Type: multipart/mixed; boundary="sep"

        --sep
        Content-Type: text/plain

        Readable body.

        --sep
        Content-Type: text/plain
        Content-Disposition: attachment; filename="attached.txt"

        Attachment content should be skipped.

        --sep--
        """)
    message = email.message_from_bytes(body.encode(), policy=email.policy.compat32)
    result = extract_body_text(message)
    assert "Readable body." in result
    assert "Attachment content" not in result


def test_extract_body_text_empty():
    """extract_body_text should return empty string for messages with no usable body."""
    raw = b"Content-Type: application/octet-stream\n\n\x00\x01\x02"
    message = email.message_from_bytes(raw, policy=email.policy.compat32)
    result = extract_body_text(message)
    assert result == ""


# ---------------------------------------------------------------------------
# test_parse_emlx_invalid
# ---------------------------------------------------------------------------


def test_parse_emlx_invalid_no_byte_count(tmp_path: Path):
    """parse_emlx should raise ValueError if first line is not an integer."""
    path = tmp_path / "bad.emlx"
    path.write_bytes(b"NOT_AN_INT\nFrom: x@x.com\nSubject: test\n\nbody\n")
    with pytest.raises(ValueError, match="first line is not an integer byte count"):
        parse_emlx(path)


def test_parse_emlx_missing_file():
    """parse_emlx should raise FileNotFoundError for non-existent path."""
    with pytest.raises(FileNotFoundError):
        parse_emlx(Path("/nonexistent/path/that/does/not/exist.emlx"))


def test_parse_emlx_wrong_extension(tmp_path: Path):
    """parse_emlx should still attempt to parse any path (extension not validated)."""
    # The function does not validate the extension, only the content format.
    # A file with a valid emlx structure but .txt extension should parse fine.
    body = "From: x@x.com\nSubject: hi\n\nBody.\n"
    msg_bytes = body.encode()
    path = tmp_path / "actually_valid.txt"
    path.write_bytes(f"{len(msg_bytes)}\n".encode() + msg_bytes)
    msg = parse_emlx(path)
    assert msg.subject == "hi"


# ---------------------------------------------------------------------------
# find_emlx_files
# ---------------------------------------------------------------------------


def test_find_emlx_files_discovers_files(tmp_path: Path):
    """find_emlx_files should return all .emlx files under the root."""
    mbox = tmp_path / "INBOX.mbox" / "Messages"
    mbox.mkdir(parents=True)
    (mbox / "1.emlx").write_text("1\n \n")
    (mbox / "2.emlx").write_text("1\n \n")

    result = find_emlx_files(tmp_path)
    assert len(result) == 2
    assert all(p.suffix == ".emlx" for p in result)


def test_find_emlx_files_sorted(tmp_path: Path):
    """find_emlx_files returns a sorted list."""
    mbox = tmp_path / "Messages"
    mbox.mkdir(parents=True)
    (mbox / "b.emlx").write_text("1\n \n")
    (mbox / "a.emlx").write_text("1\n \n")

    result = find_emlx_files(tmp_path)
    names = [p.name for p in result]
    assert names == sorted(names)


def test_find_emlx_files_excludes_partial_bundles(tmp_path: Path):
    """find_emlx_files should exclude files inside .partial.emlx directories."""
    normal = tmp_path / "Messages"
    normal.mkdir(parents=True)
    (normal / "1.emlx").write_text("1\n \n")

    partial_bundle = tmp_path / "2.partial.emlx"
    partial_bundle.mkdir()
    (partial_bundle / "2.emlx").write_text("1\n \n")

    result = find_emlx_files(tmp_path)
    paths_str = [str(p) for p in result]
    assert not any(".partial.emlx" in s for s in paths_str)
    assert len(result) == 1


def test_find_emlx_files_mailbox_filter(tmp_path: Path):
    """mailbox filter should restrict results to matching directory names."""
    inbox = tmp_path / "INBOX.mbox" / "Messages"
    sent = tmp_path / "Sent.mbox" / "Messages"
    inbox.mkdir(parents=True)
    sent.mkdir(parents=True)
    (inbox / "1.emlx").write_text("1\n \n")
    (inbox / "2.emlx").write_text("1\n \n")
    (sent / "3.emlx").write_text("1\n \n")

    inbox_result = find_emlx_files(tmp_path, mailbox="INBOX")
    assert len(inbox_result) == 2
    for p in inbox_result:
        assert "INBOX" in str(p)

    sent_result = find_emlx_files(tmp_path, mailbox="Sent")
    assert len(sent_result) == 1


def test_find_emlx_files_missing_root():
    """find_emlx_files should raise FileNotFoundError for a non-existent root."""
    with pytest.raises(FileNotFoundError):
        find_emlx_files(Path("/no/such/mail/path"))


def test_find_emlx_files_empty_directory(tmp_path: Path):
    """find_emlx_files returns an empty list when no .emlx files exist."""
    result = find_emlx_files(tmp_path)
    assert result == []
