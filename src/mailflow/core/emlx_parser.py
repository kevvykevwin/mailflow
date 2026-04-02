"""Parser for macOS Mail.app .emlx file format.

An .emlx file consists of:
  1. First line: byte count of the message data (integer)
  2. RFC 2822 email message bytes
  3. Apple plist XML footer with metadata
"""

from __future__ import annotations

import email
import email.header
import email.message
import email.policy
import html
import logging
import plistlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class EmlxMessage:
    subject: str
    from_address: str
    from_name: str
    to: list[str]
    cc: list[str]
    date: datetime
    message_id: str
    in_reply_to: Optional[str]
    references: list[str]
    body_text: str
    body_html: Optional[str]
    headers: dict[str, str]
    has_attachments: bool
    attachment_names: list[str]
    plist_metadata: dict
    list_unsubscribe: Optional[str]
    precedence: Optional[str]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_header_value(raw: Optional[str]) -> str:
    """Decode an RFC 2047-encoded header value to a plain string."""
    if not raw:
        return ""
    parts = email.header.decode_header(raw)
    decoded: list[str] = []
    for part, charset in parts:
        if isinstance(part, bytes):
            for enc in (charset or "utf-8", "utf-8", "latin-1", "iso-8859-1"):
                try:
                    decoded.append(part.decode(enc))
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            else:
                decoded.append(part.decode("utf-8", errors="replace"))
        else:
            decoded.append(part)
    return "".join(decoded)


def _parse_address_list(raw: Optional[str]) -> list[str]:
    """Return a list of bare email addresses from a header like To/Cc."""
    if not raw:
        return []
    # email.utils.getaddresses handles comma-separated lists
    from email.utils import getaddresses
    decoded = _decode_header_value(raw)
    pairs = getaddresses([decoded])
    return [addr for _, addr in pairs if addr]


def _strip_html(html_text: str) -> str:
    """Very lightweight HTML → plain text stripper (no external deps)."""
    # Replace block-level tags with newlines before stripping
    block_tags = re.compile(
        r"<(?:br|p|div|tr|li|h[1-6]|blockquote|pre)[^>]*>",
        re.IGNORECASE,
    )
    text = block_tags.sub("\n", html_text)
    # Strip remaining tags
    text = re.sub(r"<[^>]+>", "", text)
    # Decode HTML entities
    text = html.unescape(text)
    # Collapse excessive whitespace while preserving paragraph breaks
    lines = [line.strip() for line in text.splitlines()]
    # Collapse runs of blank lines to a single blank
    result: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                result.append("")
            prev_blank = True
        else:
            result.append(line)
            prev_blank = False
    return "\n".join(result).strip()


def _decode_payload(part: email.message.Message) -> str:
    """Decode a MIME part payload to a string, trying common charsets."""
    charset = part.get_content_charset() or "utf-8"
    raw = part.get_payload(decode=True)
    if raw is None:
        return ""
    for enc in (charset, "utf-8", "latin-1", "iso-8859-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def extract_body_text(message: email.message.Message) -> str:
    """Walk MIME parts and return a plain-text body.

    Preference order:
      1. text/plain parts (concatenated)
      2. text/html parts (stripped) if no plain text found
    """
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if message.is_multipart():
        for part in message.walk():
            ct = part.get_content_type()
            disp = part.get_content_disposition() or ""
            # Skip attachments
            if disp.lower() == "attachment":
                continue
            if ct == "text/plain":
                plain_parts.append(_decode_payload(part))
            elif ct == "text/html":
                html_parts.append(_decode_payload(part))
    else:
        ct = message.get_content_type()
        if ct == "text/plain":
            plain_parts.append(_decode_payload(message))
        elif ct == "text/html":
            html_parts.append(_decode_payload(message))

    if plain_parts:
        return "\n\n".join(plain_parts).strip()
    if html_parts:
        return _strip_html("\n\n".join(html_parts))
    return ""


def _extract_body_html(message: email.message.Message) -> Optional[str]:
    """Return the first text/html body part, or None."""
    if message.is_multipart():
        for part in message.walk():
            ct = part.get_content_type()
            disp = part.get_content_disposition() or ""
            if ct == "text/html" and disp.lower() != "attachment":
                return _decode_payload(part)
        return None
    if message.get_content_type() == "text/html":
        return _decode_payload(message)
    return None


def _collect_attachments(message: email.message.Message) -> tuple[bool, list[str]]:
    """Return (has_attachments, [filename, ...])."""
    names: list[str] = []
    if not message.is_multipart():
        return False, names

    for part in message.walk():
        disp = part.get_content_disposition() or ""
        filename = part.get_filename()
        if disp.lower() == "attachment" or filename:
            fname = _decode_header_value(filename) if filename else "(unnamed)"
            names.append(fname)

    return bool(names), names


def _collect_headers(message: email.message.Message) -> dict[str, str]:
    """Collect all headers; last value wins for duplicates."""
    headers: dict[str, str] = {}
    for key, val in message.items():
        headers[key] = _decode_header_value(val)
    return headers


def _parse_date(message: email.message.Message) -> datetime:
    """Parse the Date header; fall back to epoch if unparseable."""
    raw = message.get("Date")
    if not raw:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    try:
        return parsedate_to_datetime(raw)
    except Exception:
        logger.debug("Could not parse Date header: %r", raw)
        return datetime.fromtimestamp(0, tz=timezone.utc)


def _parse_references(raw: Optional[str]) -> list[str]:
    """Parse a References or In-Reply-To header into a list of message IDs."""
    if not raw:
        return []
    # Message IDs are enclosed in angle brackets
    return re.findall(r"<[^>]+>", raw)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_emlx(path: Path) -> EmlxMessage:
    """Parse a single .emlx file and return an EmlxMessage.

    Raises:
        FileNotFoundError: if *path* does not exist.
        ValueError: if the file cannot be parsed as a valid .emlx.
    """
    raw_bytes = path.read_bytes()

    # --- Split the first line (byte count) from the rest ---
    newline_idx = raw_bytes.index(b"\n")
    first_line = raw_bytes[:newline_idx].strip()
    try:
        msg_byte_count = int(first_line)
    except ValueError as exc:
        raise ValueError(
            f"Invalid .emlx file {path}: first line is not an integer byte count"
        ) from exc

    remainder = raw_bytes[newline_idx + 1 :]

    # --- Extract message bytes and plist bytes ---
    message_bytes = remainder[:msg_byte_count]
    plist_bytes = remainder[msg_byte_count:].strip()

    # --- Parse the RFC 2822 message ---
    try:
        message = email.message_from_bytes(
            message_bytes,
            policy=email.policy.compat32,
        )
    except Exception as exc:
        raise ValueError(f"Could not parse RFC 2822 message in {path}") from exc

    # --- Parse the Apple plist footer ---
    plist_metadata: dict = {}
    if plist_bytes:
        try:
            plist_metadata = plistlib.loads(plist_bytes)
        except Exception:
            logger.debug("Could not parse plist footer in %s", path)

    # --- Extract structured fields ---
    headers = _collect_headers(message)

    raw_from = message.get("From", "")
    from_name_raw, from_address = parseaddr(_decode_header_value(raw_from))
    from_name = _decode_header_value(from_name_raw) if from_name_raw else from_name_raw

    to_addresses = _parse_address_list(message.get("To"))
    cc_addresses = _parse_address_list(message.get("Cc"))

    raw_in_reply_to = message.get("In-Reply-To")
    in_reply_to_ids = _parse_references(raw_in_reply_to)
    in_reply_to: Optional[str] = in_reply_to_ids[0] if in_reply_to_ids else None

    references = _parse_references(message.get("References"))

    has_attachments, attachment_names = _collect_attachments(message)

    return EmlxMessage(
        subject=_decode_header_value(message.get("Subject")),
        from_address=from_address,
        from_name=from_name,
        to=to_addresses,
        cc=cc_addresses,
        date=_parse_date(message),
        message_id=_decode_header_value(message.get("Message-ID", "")),
        in_reply_to=in_reply_to,
        references=references,
        body_text=extract_body_text(message),
        body_html=_extract_body_html(message),
        headers=headers,
        has_attachments=has_attachments,
        attachment_names=attachment_names,
        plist_metadata=plist_metadata,
        list_unsubscribe=_decode_header_value(message.get("List-Unsubscribe")) or None,
        precedence=_decode_header_value(message.get("Precedence")) or None,
    )


def find_emlx_files(
    mail_path: Path,
    mailbox: Optional[str] = None,
) -> list[Path]:
    """Find all .emlx files under *mail_path*.

    Args:
        mail_path: Root of the macOS Mail data directory, typically
            ``~/Library/Mail/V10/``.
        mailbox: Optional mailbox name fragment to filter by (case-insensitive
            substring match against the .mbox directory name).

    Returns:
        Sorted list of .emlx file paths. Partial (.emlx within .partial.emlx
        bundle directories) are excluded — only top-level ``*.emlx`` files are
        returned.
    """
    if not mail_path.exists():
        raise FileNotFoundError(f"Mail directory not found: {mail_path}")

    all_emlx = sorted(mail_path.rglob("*.emlx"))

    # Exclude files inside .partial.emlx bundle directories
    all_emlx = [
        p for p in all_emlx
        if not any(part.endswith(".partial.emlx") for part in p.parts)
    ]

    if mailbox is None:
        return all_emlx

    mailbox_lower = mailbox.lower()
    return [
        p for p in all_emlx
        if any(mailbox_lower in part.lower() for part in p.parts)
    ]
