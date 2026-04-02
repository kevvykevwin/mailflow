"""End-to-end tests for the mailflow MCP server.

Verifies that tools are correctly registered on the ``mcp`` object and that
their metadata (name, description, annotations) meets the expected contract.
These tests exercise the FastMCP registration layer — not individual tool
logic — so no Mail.app data or lifespan is required.
"""

from __future__ import annotations

import asyncio
from typing import Sequence

import pytest

from fastmcp.tools.base import Tool

from mailflow.server import mcp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_tools() -> Sequence[Tool]:
    """Synchronously fetch the registered tool list."""
    return asyncio.run(mcp.list_tools())


@pytest.fixture(scope="module")
def tools() -> Sequence[Tool]:
    """Module-scoped fixture: fetch the tool list once for all E2E tests."""
    return _get_tools()


# ---------------------------------------------------------------------------
# Server-level metadata
# ---------------------------------------------------------------------------


def test_server_has_name():
    """The MCP server must be named 'mailflow'."""
    assert mcp.name == "mailflow"


def test_server_has_instructions():
    """The server instructions string must be present and non-empty."""
    assert mcp.instructions and len(mcp.instructions.strip()) > 0


# ---------------------------------------------------------------------------
# Tool registration counts & uniqueness
# ---------------------------------------------------------------------------


def test_tool_count(tools: Sequence[Tool]):
    """Exactly 16 tools must be registered — one per @mcp.tool decorator."""
    assert len(tools) == 16, (
        f"Expected 16 tools, got {len(tools)}: {[t.name for t in tools]}"
    )


def test_tool_names_unique(tools: Sequence[Tool]):
    """No two tools may share the same name."""
    names = [t.name for t in tools]
    assert len(names) == len(set(names)), (
        f"Duplicate tool names found: {[n for n in names if names.count(n) > 1]}"
    )


# ---------------------------------------------------------------------------
# Annotations — READ tools
# ---------------------------------------------------------------------------

_EXPECTED_READ_TOOLS = {
    "list_emails",
    "get_email",
    "search",
    "get_screening_queue_tool",
    "get_unanswered_tool",
    "get_priority_inbox",
    "get_stats",
    "summarize_thread",
    "get_action_items",
}

_EXPECTED_WRITE_TOOLS = {
    "approve_sender_tool",
    "block_sender_tool",
    "move_message",
    "classify_message_tool",
    "mark_replied_tool",
    "reclassify",
    "set_reminder_window",
}


def test_read_tools_have_annotations(tools: Sequence[Tool]):
    """All READ tools must have readOnlyHint=True."""
    tool_map = {t.name: t for t in tools}
    failures = []
    for name in _EXPECTED_READ_TOOLS:
        tool = tool_map.get(name)
        if tool is None:
            failures.append(f"{name}: not registered")
        elif tool.annotations is None or tool.annotations.readOnlyHint is not True:
            hint = getattr(tool.annotations, "readOnlyHint", None)
            failures.append(f"{name}: readOnlyHint={hint!r}")
    assert not failures, "READ tools with wrong annotations:\n" + "\n".join(failures)


def test_write_tools_have_annotations(tools: Sequence[Tool]):
    """All WRITE tools must have readOnlyHint=False."""
    tool_map = {t.name: t for t in tools}
    failures = []
    for name in _EXPECTED_WRITE_TOOLS:
        tool = tool_map.get(name)
        if tool is None:
            failures.append(f"{name}: not registered")
        elif tool.annotations is None or tool.annotations.readOnlyHint is not False:
            hint = getattr(tool.annotations, "readOnlyHint", None)
            failures.append(f"{name}: readOnlyHint={hint!r}")
    assert not failures, "WRITE tools with wrong annotations:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------


def test_all_tools_have_descriptions(tools: Sequence[Tool]):
    """Every tool must have a non-empty description (no bare function names)."""
    empty = [t.name for t in tools if not (t.description or "").strip()]
    assert not empty, f"Tools missing descriptions: {empty}"


# ---------------------------------------------------------------------------
# Spot-check: a specific key tool is registered
# ---------------------------------------------------------------------------


def test_list_emails_tool_exists(tools: Sequence[Tool]):
    """The primary browsing tool 'list_emails' must be registered."""
    names = {t.name for t in tools}
    assert "list_emails" in names, (
        "'list_emails' not found in registered tools — check @mcp.tool decorator"
    )
