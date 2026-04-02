"""IPC protocol for mailflow daemon ↔ MCP server communication.

Transport: Unix domain socket at /tmp/mailflow.sock
Framing:   newline-delimited JSON (one JSON object per line)

Request format::

    {"cmd": "move_message", "args": {"message_id": 123, "to_mailbox": "VIP"}}

Success response::

    {"ok": true, "result": <any>}

Error response::

    {"ok": false, "error": "<human-readable message>"}

Supported commands
------------------
- move_message    args: message_id (int), to_mailbox (str)
- approve_sender  args: address (str)
- block_sender    args: address (str)
- classify_message args: message_id (int)
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)

SOCKET_PATH = "/tmp/mailflow.sock"

# ─────────────────────────────────────────────
# Wire types
# ─────────────────────────────────────────────

Request = dict[str, Any]   # {"cmd": str, "args": dict}
Response = dict[str, Any]  # {"ok": bool, "result"|"error": ...}

KNOWN_COMMANDS = frozenset(
    {"move_message", "approve_sender", "block_sender", "classify_message"}
)

# ─────────────────────────────────────────────
# Framing helpers
# ─────────────────────────────────────────────

def encode(obj: dict[str, Any]) -> bytes:
    """Serialize *obj* to a newline-terminated JSON bytes frame."""
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


def decode(line: bytes) -> dict[str, Any]:
    """Deserialize one newline-delimited JSON frame."""
    return json.loads(line)


def ok(result: Any = None) -> Response:
    return {"ok": True, "result": result}


def err(message: str) -> Response:
    return {"ok": False, "error": message}


# ─────────────────────────────────────────────
# DaemonClient — used by MCP server
# ─────────────────────────────────────────────

class DaemonClient:
    """Async client for the mailflow daemon.

    Each :meth:`send` call opens a fresh connection so the MCP server
    (which itself may be multi-threaded) never shares a socket handle.

    Usage::

        client = DaemonClient()
        response = await client.send("approve_sender", {"address": "boss@example.com"})
        if response["ok"]:
            print(response["result"])
    """

    def __init__(self, socket_path: str = SOCKET_PATH, timeout: float = 5.0) -> None:
        self.socket_path = socket_path
        self.timeout = timeout

    async def send(self, cmd: str, args: dict[str, Any] | None = None) -> Response:
        """Send *cmd* with *args* to the daemon and return its response."""
        request: Request = {"cmd": cmd, "args": args or {}}
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.socket_path),
                timeout=self.timeout,
            )
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            return err(f"daemon not running: {exc}")
        except asyncio.TimeoutError:
            return err("connection to daemon timed out")

        try:
            writer.write(encode(request))
            await asyncio.wait_for(writer.drain(), timeout=self.timeout)

            raw = await asyncio.wait_for(reader.readline(), timeout=self.timeout)
            if not raw:
                return err("daemon closed connection without response")
            return decode(raw)
        except asyncio.TimeoutError:
            return err("daemon response timed out")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return err(f"malformed response from daemon: {exc}")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    # ── convenience wrappers ──────────────────

    async def move_message(self, message_id: int, to_mailbox: str) -> Response:
        return await self.send(
            "move_message", {"message_id": message_id, "to_mailbox": to_mailbox}
        )

    async def approve_sender(self, address: str) -> Response:
        return await self.send("approve_sender", {"address": address})

    async def block_sender(self, address: str) -> Response:
        return await self.send("block_sender", {"address": address})

    async def classify_message(self, message_id: int) -> Response:
        return await self.send("classify_message", {"message_id": message_id})


# ─────────────────────────────────────────────
# Command dispatcher — used by daemon
# ─────────────────────────────────────────────

# Handler signature: async (args: dict) -> Any (the "result" payload)
Handler = Callable[[dict[str, Any]], Awaitable[Any]]


class CommandDispatcher:
    """Registry that maps command names to async handler coroutines.

    The daemon registers handlers at startup; the socket listener calls
    :meth:`dispatch` for each incoming request.

    Usage (daemon side)::

        dispatcher = CommandDispatcher()

        @dispatcher.register("move_message")
        async def _move(args):
            ...
            return {"moved": True}

        response = await dispatcher.dispatch(request)
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Handler] = {}

    def register(self, cmd: str) -> Callable[[Handler], Handler]:
        """Decorator to register an async handler for *cmd*."""
        def decorator(fn: Handler) -> Handler:
            if cmd not in KNOWN_COMMANDS:
                raise ValueError(
                    f"Unknown command {cmd!r}. Known: {sorted(KNOWN_COMMANDS)}"
                )
            self._handlers[cmd] = fn
            return fn
        return decorator

    async def dispatch(self, request: Request) -> Response:
        """Route *request* to the registered handler and return a response."""
        cmd = request.get("cmd", "")
        args = request.get("args", {})

        if not isinstance(cmd, str) or not cmd:
            return err("missing or invalid 'cmd' field")

        if cmd not in KNOWN_COMMANDS:
            return err(f"unknown command: {cmd!r}")

        handler = self._handlers.get(cmd)
        if handler is None:
            return err(f"command {cmd!r} not yet implemented")

        try:
            result = await handler(args)
            return ok(result)
        except TypeError as exc:
            logger.warning("bad args for %r: %s", cmd, exc)
            return err(f"invalid arguments: {exc}")
        except Exception as exc:
            logger.exception("handler for %r raised", cmd)
            return err(f"internal error: {exc}")


async def handle_connection(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    dispatcher: CommandDispatcher,
) -> None:
    """Read one request from *reader*, dispatch it, write the response to *writer*.

    Called per-connection from the daemon's socket server.
    """
    peer = writer.get_extra_info("peername", "<unknown>")
    try:
        raw = await asyncio.wait_for(reader.readline(), timeout=10.0)
        if not raw:
            return
        try:
            request = decode(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            response = err(f"malformed JSON: {exc}")
        else:
            logger.debug("← %s  %s", peer, request)
            response = await dispatcher.dispatch(request)

        logger.debug("→ %s  %s", peer, response)
        writer.write(encode(response))
        await writer.drain()
    except asyncio.TimeoutError:
        logger.warning("connection from %s timed out waiting for request", peer)
    except Exception:
        logger.exception("unexpected error handling connection from %s", peer)
    finally:
        writer.close()
