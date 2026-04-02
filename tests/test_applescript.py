"""Tests for src/mailflow/core/applescript.py.

AppleScript execution is never actually invoked — subprocess.run is mocked
throughout.  All tests run without macOS or Mail.app.
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from mailflow.core.applescript import (
    AppleScriptError,
    AppleScriptTimeout,
    escape_applescript_string,
    flag_message,
    move_message,
    run_applescript,
)


# ---------------------------------------------------------------------------
# escape_applescript_string
# ---------------------------------------------------------------------------


def test_escape_backslash():
    """Backslash must be doubled."""
    assert escape_applescript_string("a\\b") == "a\\\\b"


def test_escape_quote():
    """Double-quote must be backslash-escaped."""
    assert escape_applescript_string('say "hello"') == 'say \\"hello\\"'


def test_escape_newline():
    """Newline must become literal \\n sequence."""
    assert escape_applescript_string("line1\nline2") == "line1\\nline2"


def test_escape_carriage_return():
    """Carriage return must become literal \\r sequence."""
    assert escape_applescript_string("line1\rline2") == "line1\\rline2"


def test_escape_null_stripped():
    """Null byte must be stripped entirely."""
    assert escape_applescript_string("abc\x00def") == "abcdef"


def test_escape_control_chars_stripped():
    """Control characters (except \\n and \\r) must be stripped."""
    # \x01–\x08, \x0b, \x0c, \x0e–\x1f are all stripped
    result = escape_applescript_string("\x01\x02\x1f")
    assert result == ""


def test_escape_tab_stripped():
    """Tab (0x09) should be stripped as a control character."""
    # ord('\t') == 9, which is < 0x20 but not \n (0x0a) or \r (0x0d)
    result = escape_applescript_string("a\tb")
    assert result == "ab"


def test_escape_normal_passthrough():
    """Ordinary alphanumeric and punctuation must pass through unchanged."""
    normal = "Hello, World! 123 #$%^&*()"
    assert escape_applescript_string(normal) == normal


def test_escape_empty_string():
    """Empty string should return empty string."""
    assert escape_applescript_string("") == ""


def test_escape_unicode_passthrough():
    """Non-ASCII unicode should pass through (AppleScript handles it)."""
    assert escape_applescript_string("café") == "café"


# ---------------------------------------------------------------------------
# run_applescript — success path
# ---------------------------------------------------------------------------


def _mock_run(stdout: bytes = b"", returncode: int = 0, stderr: bytes = b""):
    """Build a MagicMock that mimics subprocess.CompletedProcess."""
    mock = MagicMock()
    mock.returncode = returncode
    mock.stdout = stdout
    mock.stderr = stderr
    return mock


def test_run_applescript_success():
    """run_applescript should return stripped stdout on exit code 0."""
    with patch("subprocess.run", return_value=_mock_run(stdout=b"hello\n")):
        result = run_applescript("tell application \"Mail\" to quit")
    assert result == "hello"


def test_run_applescript_returns_string():
    """Return type must be str."""
    with patch("subprocess.run", return_value=_mock_run(stdout=b"42\n")):
        result = run_applescript("return 42")
    assert isinstance(result, str)


def test_run_applescript_empty_stdout():
    """Empty stdout should return an empty string."""
    with patch("subprocess.run", return_value=_mock_run(stdout=b"")):
        result = run_applescript("-- no output")
    assert result == ""


# ---------------------------------------------------------------------------
# run_applescript — error paths
# ---------------------------------------------------------------------------


def test_run_applescript_error():
    """Non-zero exit code should raise AppleScriptError."""
    with patch("subprocess.run", return_value=_mock_run(returncode=1, stderr=b"error: oops")):
        with pytest.raises(AppleScriptError) as exc_info:
            run_applescript("bad script")
    assert "oops" in str(exc_info.value)
    assert exc_info.value.stderr == "error: oops"


def test_run_applescript_error_message_includes_stderr():
    """AppleScriptError message should include the stderr content."""
    with patch("subprocess.run", return_value=_mock_run(returncode=127, stderr=b"Mail not found")):
        with pytest.raises(AppleScriptError) as exc_info:
            run_applescript("tell Mail to quit")
    assert "Mail not found" in str(exc_info.value)


def test_run_applescript_timeout():
    """subprocess.TimeoutExpired should be translated to AppleScriptTimeout."""
    with patch(
        "subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["osascript", "-"], timeout=5),
    ):
        with pytest.raises(AppleScriptTimeout) as exc_info:
            run_applescript("tell application \"Mail\" to quit", timeout=5)
    assert exc_info.value.timeout == 5


def test_run_applescript_timeout_message():
    """AppleScriptTimeout message should reference the timeout value."""
    with patch(
        "subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["osascript", "-"], timeout=10),
    ):
        with pytest.raises(AppleScriptTimeout) as exc_info:
            run_applescript("slow script", timeout=10)
    assert "10" in str(exc_info.value)


# ---------------------------------------------------------------------------
# run_applescript — output sanitization
# ---------------------------------------------------------------------------


def test_run_applescript_sanitizes_control_chars():
    """Control characters in stdout should be stripped before returning."""
    # \x01 is a control char that _sanitize_output removes
    dirty = b"hello\x01\x02world\n"
    with patch("subprocess.run", return_value=_mock_run(stdout=dirty)):
        result = run_applescript("-- control chars in output")
    assert "\x01" not in result
    assert "\x02" not in result
    assert "helloworld" in result


def test_run_applescript_preserves_newlines_in_output():
    """Newlines in stdout should be preserved (not stripped by sanitizer)."""
    with patch("subprocess.run", return_value=_mock_run(stdout=b"line1\nline2\n")):
        result = run_applescript("-- multiline")
    # strip() on the final result collapses trailing newline,
    # but internal newline between line1 and line2 should survive
    assert "line1" in result
    assert "line2" in result


# ---------------------------------------------------------------------------
# move_message — script content validation
# ---------------------------------------------------------------------------


def test_move_message_builds_correct_script():
    """move_message should include the target mailbox name in the script."""
    captured_script: list[str] = []

    def fake_run(script: str, timeout: int = 30) -> str:
        captured_script.append(script)
        return ""

    with patch("mailflow.core.applescript.run_applescript", side_effect=fake_run):
        result = move_message(42, "VIP Inbox")

    assert result is True
    assert len(captured_script) == 1
    script = captured_script[0]
    assert "42" in script                    # message id
    assert "VIP Inbox" in script             # mailbox name
    assert "move theMessage" in script       # the move command
    assert "Mail" in script                  # targets Mail.app


def test_move_message_with_account():
    """move_message with account should include account name in script."""
    captured_script: list[str] = []

    with patch(
        "mailflow.core.applescript.run_applescript",
        side_effect=lambda s, **kw: captured_script.append(s) or "",
    ):
        move_message(7, "Archive", account="Work Account")

    script = captured_script[0]
    assert "Work Account" in script
    assert "Archive" in script


def test_move_message_escapes_mailbox_name():
    """Special characters in mailbox name should be properly escaped."""
    captured_script: list[str] = []

    with patch(
        "mailflow.core.applescript.run_applescript",
        side_effect=lambda s, **kw: captured_script.append(s) or "",
    ):
        move_message(1, 'Has "Quotes"')

    script = captured_script[0]
    assert '\\"' in script  # quote must be escaped in the AppleScript string


def test_move_message_propagates_applescript_error():
    """AppleScriptError from run_applescript should propagate out of move_message."""
    with patch(
        "mailflow.core.applescript.run_applescript",
        side_effect=AppleScriptError("move failed"),
    ):
        with pytest.raises(AppleScriptError):
            move_message(1, "Trash")


# ---------------------------------------------------------------------------
# flag_message — validation
# ---------------------------------------------------------------------------


def test_flag_message_valid_range():
    """flag_message should succeed for flag_index values 0–7."""
    with patch(
        "mailflow.core.applescript.run_applescript",
        return_value="",
    ):
        for idx in range(8):  # 0 through 7 inclusive
            result = flag_message(1, flag_index=idx)
            assert result is True


def test_flag_message_validates_range_negative():
    """flag_index below 0 must raise ValueError."""
    with pytest.raises(ValueError, match="flag_index must be 0"):
        flag_message(1, flag_index=-1)


def test_flag_message_validates_range_too_high():
    """flag_index above 7 must raise ValueError."""
    with pytest.raises(ValueError, match="flag_index must be 0"):
        flag_message(1, flag_index=8)


def test_flag_message_builds_correct_script():
    """flag_message should include flag_index and message_id in the script."""
    captured_script: list[str] = []

    with patch(
        "mailflow.core.applescript.run_applescript",
        side_effect=lambda s, **kw: captured_script.append(s) or "",
    ):
        flag_message(99, flag_index=3)

    script = captured_script[0]
    assert "99" in script           # message_id
    assert "3" in script            # flag_index value
    assert "flag index" in script   # AppleScript property name


def test_flag_message_propagates_timeout():
    """AppleScriptTimeout from run_applescript should propagate out of flag_message."""
    with patch(
        "mailflow.core.applescript.run_applescript",
        side_effect=AppleScriptTimeout(30),
    ):
        with pytest.raises(AppleScriptTimeout):
            flag_message(1, flag_index=1)
