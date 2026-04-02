"""Tests for src/mailflow/protocol.py.

Covers framing helpers, CommandDispatcher, and the ok/err response builders.
DaemonClient socket I/O is NOT tested here (requires a live Unix socket).
"""

from __future__ import annotations

import json

import pytest

from mailflow.protocol import (
    CommandDispatcher,
    DaemonClient,
    KNOWN_COMMANDS,
    decode,
    encode,
    err,
    ok,
)


# ---------------------------------------------------------------------------
# encode / decode framing
# ---------------------------------------------------------------------------


def test_encode_returns_bytes():
    """encode() must return bytes."""
    result = encode({"cmd": "ping"})
    assert isinstance(result, bytes)


def test_encode_newline_terminated():
    """encode() must append a newline at the end of the frame."""
    result = encode({"ok": True})
    assert result.endswith(b"\n")


def test_encode_valid_json():
    """encode() must produce valid JSON content."""
    obj = {"cmd": "move_message", "args": {"message_id": 1, "to_mailbox": "VIP"}}
    frame = encode(obj)
    parsed = json.loads(frame)
    assert parsed == obj


def test_decode_returns_dict():
    """decode() must return a dict for a valid JSON bytes frame."""
    frame = b'{"ok": true, "result": null}\n'
    result = decode(frame)
    assert isinstance(result, dict)
    assert result["ok"] is True


def test_encode_decode_roundtrip():
    """A dict encoded and then decoded must equal the original."""
    obj = {"cmd": "approve_sender", "args": {"address": "boss@example.com"}}
    assert decode(encode(obj)) == obj


def test_encode_decode_roundtrip_nested():
    """Round-trip works for nested structures."""
    obj = {"ok": False, "error": "something went wrong: \u2019"}
    assert decode(encode(obj)) == obj


def test_decode_invalid_json():
    """decode() must raise json.JSONDecodeError for invalid bytes."""
    with pytest.raises(json.JSONDecodeError):
        decode(b"this is not json\n")


def test_decode_empty_bytes():
    """decode() must raise for empty input."""
    with pytest.raises((json.JSONDecodeError, ValueError)):
        decode(b"")


def test_encode_compact_no_spaces():
    """encode() should use compact separators (no extra spaces)."""
    frame = encode({"a": 1, "b": 2}).rstrip(b"\n")
    assert b" " not in frame  # compact separators: (",", ":")


# ---------------------------------------------------------------------------
# ok / err helpers
# ---------------------------------------------------------------------------


def test_ok_default():
    """ok() with no args should return {ok: True, result: None}."""
    response = ok()
    assert response == {"ok": True, "result": None}


def test_ok_with_result():
    """ok(result) should embed the value under 'result'."""
    response = ok({"moved": True})
    assert response["ok"] is True
    assert response["result"] == {"moved": True}


def test_err_structure():
    """err() should return {ok: False, error: <message>}."""
    response = err("something failed")
    assert response == {"ok": False, "error": "something failed"}


def test_err_message_is_string():
    """err() error field must be a string."""
    response = err("bad input")
    assert isinstance(response["error"], str)


# ---------------------------------------------------------------------------
# CommandDispatcher — registration and dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def dispatcher() -> CommandDispatcher:
    return CommandDispatcher()


@pytest.mark.asyncio
async def test_dispatcher_register_and_dispatch(dispatcher: CommandDispatcher):
    """A registered handler should be called and its return value wrapped in ok()."""
    @dispatcher.register("move_message")
    async def handle_move(args: dict):
        return {"moved": True, "mailbox": args.get("to_mailbox")}

    request = {"cmd": "move_message", "args": {"message_id": 1, "to_mailbox": "VIP"}}
    response = await dispatcher.dispatch(request)

    assert response["ok"] is True
    assert response["result"]["moved"] is True
    assert response["result"]["mailbox"] == "VIP"


@pytest.mark.asyncio
async def test_dispatcher_unknown_command(dispatcher: CommandDispatcher):
    """Dispatching an unknown command should return an error response."""
    response = await dispatcher.dispatch({"cmd": "no_such_command", "args": {}})
    assert response["ok"] is False
    assert "unknown" in response["error"].lower()


@pytest.mark.asyncio
async def test_dispatcher_missing_cmd_field(dispatcher: CommandDispatcher):
    """A request with no 'cmd' field should return an error."""
    response = await dispatcher.dispatch({"args": {}})
    assert response["ok"] is False
    assert "cmd" in response["error"].lower()


@pytest.mark.asyncio
async def test_dispatcher_empty_cmd_string(dispatcher: CommandDispatcher):
    """An empty 'cmd' string should return an error (not raise)."""
    response = await dispatcher.dispatch({"cmd": "", "args": {}})
    assert response["ok"] is False


@pytest.mark.asyncio
async def test_dispatcher_unregistered_known_command(dispatcher: CommandDispatcher):
    """A known command that has no handler yet should return 'not implemented'."""
    # 'approve_sender' is in KNOWN_COMMANDS but we haven't registered a handler.
    response = await dispatcher.dispatch({"cmd": "approve_sender", "args": {}})
    assert response["ok"] is False
    assert "not yet implemented" in response["error"] or "implemented" in response["error"]


@pytest.mark.asyncio
async def test_dispatcher_handler_exception_returns_error(dispatcher: CommandDispatcher):
    """If a handler raises, dispatch should return an error response, not propagate."""
    @dispatcher.register("block_sender")
    async def bad_handler(args: dict):
        raise RuntimeError("unexpected crash")

    response = await dispatcher.dispatch({"cmd": "block_sender", "args": {}})
    assert response["ok"] is False
    assert "internal error" in response["error"].lower()


@pytest.mark.asyncio
async def test_dispatcher_handler_receives_args(dispatcher: CommandDispatcher):
    """Handler must receive the args dict from the request."""
    received: list[dict] = []

    @dispatcher.register("classify_message")
    async def capture_args(args: dict):
        received.append(args)
        return "ok"

    await dispatcher.dispatch({"cmd": "classify_message", "args": {"message_id": 42}})
    assert received == [{"message_id": 42}]


@pytest.mark.asyncio
async def test_dispatcher_missing_args_defaults_to_empty_dict(dispatcher: CommandDispatcher):
    """Requests without an 'args' key should pass an empty dict to the handler."""
    received: list[dict] = []

    @dispatcher.register("classify_message")
    async def capture_args(args: dict):
        received.append(args)
        return "done"

    await dispatcher.dispatch({"cmd": "classify_message"})
    assert received == [{}]


# ---------------------------------------------------------------------------
# CommandDispatcher — register validation
# ---------------------------------------------------------------------------


def test_dispatcher_register_unknown_command_raises(dispatcher: CommandDispatcher):
    """Registering a handler for an unknown command should raise ValueError."""
    with pytest.raises(ValueError, match="Unknown command"):
        @dispatcher.register("not_a_real_command")
        async def bad(args: dict):
            return None


def test_dispatcher_register_all_known_commands(dispatcher: CommandDispatcher):
    """All KNOWN_COMMANDS should be registerable without error."""
    for cmd in KNOWN_COMMANDS:
        @dispatcher.register(cmd)
        async def handler(args: dict):
            return None


# ---------------------------------------------------------------------------
# DaemonClient — unit-level (no real socket)
# ---------------------------------------------------------------------------


def test_daemon_client_default_socket_path():
    """DaemonClient should default to SOCKET_PATH."""
    from mailflow.protocol import SOCKET_PATH
    client = DaemonClient()
    assert client.socket_path == SOCKET_PATH


def test_daemon_client_custom_socket_path():
    """DaemonClient should accept a custom socket path."""
    client = DaemonClient(socket_path="/tmp/custom.sock")
    assert client.socket_path == "/tmp/custom.sock"


@pytest.mark.asyncio
async def test_daemon_client_returns_err_when_daemon_not_running():
    """send() should return an error response (not raise) when daemon is absent."""
    # Use a short, guaranteed-absent socket path (Unix socket paths have a 104-char limit)
    sock = "/tmp/mailflow_test_absent.sock"
    client = DaemonClient(socket_path=sock, timeout=0.1)
    response = await client.send("approve_sender", {"address": "test@example.com"})
    assert response["ok"] is False
    assert (
        "daemon" in response["error"].lower()
        or "connect" in response["error"].lower()
        or "timeout" in response["error"].lower()
    )
