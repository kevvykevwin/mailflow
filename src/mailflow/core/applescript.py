"""
AppleScript bridge for macOS Mail.app.

Uses the osascript stdin pipe pattern to execute AppleScript commands.
All string inputs are escaped to prevent AppleScript injection.
"""

from __future__ import annotations

import re
import subprocess
from typing import Optional


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class AppleScriptError(Exception):
    """Raised when osascript exits with a non-zero return code."""

    def __init__(self, stderr: str) -> None:
        self.stderr = stderr
        super().__init__(f"AppleScript execution failed: {stderr.strip()}")


class AppleScriptTimeout(Exception):
    """Raised when an osascript invocation exceeds the allowed timeout."""

    def __init__(self, timeout: int) -> None:
        self.timeout = timeout
        super().__init__(f"AppleScript timed out after {timeout}s")


# ---------------------------------------------------------------------------
# Control-character regex (strips everything except \n and \t)
# ---------------------------------------------------------------------------

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]")


def _sanitize_output(raw: str) -> str:
    """Remove control characters unsafe for JSON transport, keeping newlines."""
    return _CONTROL_CHAR_RE.sub("", raw)


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------


def run_applescript(script: str, timeout: int = 30) -> str:
    """Execute *script* via ``osascript -`` and return sanitized stdout.

    Args:
        script:  The AppleScript source to run.
        timeout: Maximum seconds to wait (default 30).

    Returns:
        Sanitized stdout string from osascript.

    Raises:
        AppleScriptError:   osascript returned a non-zero exit code.
        AppleScriptTimeout: The subprocess exceeded *timeout* seconds.
    """
    try:
        result = subprocess.run(
            ["osascript", "-"],
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise AppleScriptTimeout(timeout)

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise AppleScriptError(stderr)

    stdout = result.stdout.decode("utf-8", errors="replace")
    return _sanitize_output(stdout).strip()


# ---------------------------------------------------------------------------
# Input escaping — SECURITY CRITICAL
# ---------------------------------------------------------------------------


def escape_applescript_string(value: str) -> str:
    """Escape *value* so it is safe to embed inside an AppleScript string literal.

    The returned string does NOT include the surrounding quotes; the caller is
    responsible for wrapping in ``"…"``.

    Escaping rules:
    - Backslash  → ``\\``
    - Double-quote → ``\\"``
    - Carriage return → ``\\r`` (AppleScript line ending)
    - Newline → ``\\n``  (where supported)
    - Null byte → stripped entirely (AppleScript strings are not null-safe)
    - All other control characters → stripped

    Args:
        value: Arbitrary Python string.

    Returns:
        Escaped string safe for injection between AppleScript double-quotes.
    """
    # Process character by character for maximum explicitness.
    out: list[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\0":
            # Null bytes are silently dropped — AppleScript cannot handle them.
            pass
        elif ord(ch) < 0x20:
            # Strip remaining control characters.
            pass
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_MAIL_RUNNING_CHECK = """\
if application "Mail" is not running then
    error "Mail.app is not running"
end if
"""


def _ensure_mail_running_preamble() -> str:
    """Return an AppleScript snippet that errors if Mail is not running."""
    return _MAIL_RUNNING_CHECK


def _build_message_finder(message_id: int) -> str:
    """Return AppleScript that binds ``theMessage`` to the message with *message_id*.

    Searches across all mailboxes in all accounts so the caller does not need
    to know the containing mailbox up-front.
    """
    return f"""\
set theMessage to missing value
tell application "Mail"
    repeat with theAccount in every account
        repeat with theMailbox in every mailbox of theAccount
            try
                set msgs to (every message of theMailbox whose id is {message_id})
                if (count of msgs) > 0 then
                    set theMessage to item 1 of msgs
                    exit repeat
                end if
            end try
        end repeat
        if theMessage is not missing value then exit repeat
    end repeat
end tell
if theMessage is missing value then
    error "No message found with id {message_id}"
end if
"""


# ---------------------------------------------------------------------------
# Mail operations
# ---------------------------------------------------------------------------


def move_message(
    message_id: int,
    to_mailbox: str,
    account: Optional[str] = None,
) -> bool:
    """Move a message to a named mailbox.

    Args:
        message_id: The ``id`` property of the target message.
        to_mailbox: Destination mailbox name.
        account:    Optional account name; when supplied the destination
                    mailbox is resolved within that account only.

    Returns:
        ``True`` on success.

    Raises:
        AppleScriptError:   If the message is not found or the move fails.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    safe_mailbox = escape_applescript_string(to_mailbox)

    if account is not None:
        safe_account = escape_applescript_string(account)
        destination_snippet = (
            f'mailbox "{safe_mailbox}" of account "{safe_account}"'
        )
    else:
        destination_snippet = f'mailbox "{safe_mailbox}"'

    script = f"""\
{_ensure_mail_running_preamble()}
{_build_message_finder(message_id)}
tell application "Mail"
    move theMessage to {destination_snippet}
end tell
return true
"""
    run_applescript(script)
    return True


def flag_message(message_id: int, flag_index: int = 0) -> bool:
    """Set the flag color on a message.

    Args:
        message_id:  The ``id`` property of the target message.
        flag_index:  Integer 0–7.  0 = no flag, 1–7 = color flags
                     (orange, red, yellow, blue, purple, green, grey in
                     macOS Mail's UI order).

    Returns:
        ``True`` on success.

    Raises:
        ValueError:         If *flag_index* is outside 0–7.
        AppleScriptError:   If the message is not found or the update fails.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    if not (0 <= flag_index <= 7):
        raise ValueError(f"flag_index must be 0–7, got {flag_index!r}")

    script = f"""\
{_ensure_mail_running_preamble()}
{_build_message_finder(message_id)}
tell application "Mail"
    set flag index of theMessage to {flag_index}
end tell
return true
"""
    run_applescript(script)
    return True


def mark_read(message_id: int, read: bool = True) -> bool:
    """Set the read/unread status of a message.

    Args:
        message_id: The ``id`` property of the target message.
        read:       ``True`` to mark as read, ``False`` for unread.

    Returns:
        ``True`` on success.

    Raises:
        AppleScriptError:   If the message is not found or the update fails.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    as_bool = "true" if read else "false"

    script = f"""\
{_ensure_mail_running_preamble()}
{_build_message_finder(message_id)}
tell application "Mail"
    set read status of theMessage to {as_bool}
end tell
return true
"""
    run_applescript(script)
    return True


def delete_message(message_id: int) -> bool:
    """Move a message to the Trash.

    Args:
        message_id: The ``id`` property of the target message.

    Returns:
        ``True`` on success.

    Raises:
        AppleScriptError:   If the message is not found or the delete fails.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    script = f"""\
{_ensure_mail_running_preamble()}
{_build_message_finder(message_id)}
tell application "Mail"
    delete theMessage
end tell
return true
"""
    run_applescript(script)
    return True


def send_message(
    to: str,
    subject: str,
    body: str,
    cc: Optional[str] = None,
) -> bool:
    """Compose and send an email via Mail.app.

    Args:
        to:      Recipient address (e.g. ``"Alice <alice@example.com>"``).
        subject: Message subject line.
        body:    Plain-text message body.
        cc:      Optional CC address string.

    Returns:
        ``True`` on success.

    Raises:
        AppleScriptError:   If Mail.app rejects the send.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    safe_to = escape_applescript_string(to)
    safe_subject = escape_applescript_string(subject)
    safe_body = escape_applescript_string(body)

    cc_snippet = ""
    if cc is not None:
        safe_cc = escape_applescript_string(cc)
        cc_snippet = (
            f'\n    make new to recipient at end of cc recipients of newMsg'
            f' with properties {{address:"{safe_cc}"}}'
        )

    script = f"""\
{_ensure_mail_running_preamble()}
tell application "Mail"
    set newMsg to make new outgoing message with properties {{\\
        subject:"{safe_subject}", \\
        content:"{safe_body}", \\
        visible:false}}
    tell newMsg
        make new to recipient at end of to recipients \\
            with properties {{address:"{safe_to}"}}
    end tell{cc_snippet}
    send newMsg
end tell
return true
"""
    run_applescript(script)
    return True


def create_mailbox(name: str) -> bool:
    """Create a new local mailbox in Mail.app.

    If the mailbox already exists the operation is a no-op (Mail.app will
    silently succeed or raise; the error is swallowed in that case).

    Args:
        name: Mailbox name (may include ``/`` for nested mailboxes on some
              accounts).

    Returns:
        ``True`` on success.

    Raises:
        AppleScriptError:   If Mail.app rejects the creation.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    safe_name = escape_applescript_string(name)

    script = f"""\
{_ensure_mail_running_preamble()}
tell application "Mail"
    try
        make new mailbox with properties {{name:"{safe_name}"}}
    on error errMsg number errNum
        -- Mailbox may already exist; ignore duplicate-creation errors.
        if errNum is not -1728 then
            error errMsg number errNum
        end if
    end try
end tell
return true
"""
    run_applescript(script)
    return True


def list_mailboxes() -> list[str]:
    """Return the names of all mailboxes across all accounts.

    Returns:
        List of mailbox name strings (may contain duplicates when the same
        logical name exists in multiple accounts).

    Raises:
        AppleScriptError:   If Mail.app cannot be queried.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    script = f"""\
{_ensure_mail_running_preamble()}
set mailboxNames to {{}}
tell application "Mail"
    repeat with theAccount in every account
        repeat with theMailbox in every mailbox of theAccount
            set end of mailboxNames to name of theMailbox
        end repeat
    end repeat
end tell
set AppleScript's text item delimiters to "\\n"
return mailboxNames as text
"""
    raw = run_applescript(script)
    if not raw:
        return []
    return [line for line in raw.splitlines() if line]


def get_selected_messages() -> list[int]:
    """Return the IDs of messages currently selected in the Mail.app UI.

    Returns:
        List of integer message IDs.  Empty list if nothing is selected.

    Raises:
        AppleScriptError:   If Mail.app cannot be queried.
        AppleScriptTimeout: If the operation exceeds the timeout.
    """
    script = f"""\
{_ensure_mail_running_preamble()}
set selectedIDs to {{}}
tell application "Mail"
    set sel to selection
    repeat with theMsg in sel
        set end of selectedIDs to id of theMsg
    end repeat
end tell
set AppleScript's text item delimiters to "\\n"
return selectedIDs as text
"""
    raw = run_applescript(script)
    if not raw:
        return []
    ids: list[int] = []
    for token in raw.splitlines():
        token = token.strip()
        if token:
            try:
                ids.append(int(token))
            except ValueError:
                # Ignore non-integer tokens (shouldn't happen, but be safe).
                pass
    return ids
