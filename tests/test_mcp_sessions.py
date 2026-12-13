"""Session-bound tool state survives calls without leaking across conversations."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp.shared.exceptions import McpError


@pytest.mark.asyncio
async def test_tools_share_state_only_inside_the_same_scope() -> None:
    from octop_harness import MCPToolSessions

    sessions = MCPToolSessions()
    tools = await sessions.get_tools(
        "test",
        {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).parent / "fixtures" / "stateful_mcp.py")],
        },
    )
    collect, confirm = {t.name: t for t in tools}["test_collect"], {t.name: t for t in tools}["test_confirm"]
    try:
        with sessions.scope(("agent", "user", "conversation-a")):
            await asyncio.create_task(collect.ainvoke({"title": "first"}))
        with sessions.scope(("agent", "user", "conversation-b")):
            await collect.ainvoke({"title": "second"})
            assert json.loads((await confirm.ainvoke({}))[0]["text"]) == {"title": "second"}
        with sessions.scope(("agent", "user", "conversation-a")):
            assert json.loads((await asyncio.create_task(confirm.ainvoke({})))[0]["text"]) == {"title": "first"}
    finally:
        await sessions.aclose()


@pytest.mark.asyncio
async def test_scope_is_required_and_retired_connector_cannot_reopen() -> None:
    from octop_harness import MCPToolSessions

    sessions = MCPToolSessions()
    tools = await sessions.get_tools(
        "test",
        {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).parent / "fixtures" / "stateful_mcp.py")],
        },
        namespace=("owner", "test", "revision-one"),
    )
    try:
        with pytest.raises(RuntimeError, match="conversation scope"):
            await tools[0].ainvoke({"title": "outside"})
        await sessions.aclose(namespace_prefix=("owner",))
        with sessions.scope(("agent", "user", "conversation")), pytest.raises(RuntimeError, match="invalidated"):
            await tools[0].ainvoke({"title": "retired"})
    finally:
        await sessions.aclose()


@pytest.mark.asyncio
async def test_closing_a_conversation_releases_its_server_state() -> None:
    from octop_harness import MCPToolSessions

    sessions = MCPToolSessions()
    tools = await sessions.get_tools(
        "test",
        {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).parent / "fixtures" / "stateful_mcp.py")],
        },
    )
    lookup = {t.name: t for t in tools}
    try:
        with sessions.scope(("agent", "conversation", "user")):
            await lookup["test_collect"].ainvoke({"title": "old state"})
        await sessions.aclose(scope_prefix=("agent", "conversation"))
        with sessions.scope(("agent", "conversation", "user")):
            result = await lookup["test_confirm"].ainvoke({})
            assert "Error" in result[0]["text"]
    finally:
        await sessions.aclose()


@pytest.mark.asyncio
async def test_disconnected_conversation_is_not_silently_reopened() -> None:
    from octop_harness import MCPToolSessions

    sessions = MCPToolSessions()
    tools = await sessions.get_tools(
        "test",
        {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).parent / "fixtures" / "stateful_mcp.py")],
        },
    )
    lookup = {t.name: t for t in tools}
    try:
        with sessions.scope(("agent", "conversation", "user")):
            await lookup["test_collect"].ainvoke({"title": "before disconnect"})
            with pytest.raises(McpError, match="Connection closed"):
                await asyncio.wait_for(lookup["test_disconnect"].ainvoke({}), timeout=10)
            with pytest.raises(RuntimeError, match=r"closed|disconnected"):
                await lookup["test_collect"].ainvoke({"title": "must not be sent"})
    finally:
        await sessions.aclose()


@pytest.mark.asyncio
async def test_closing_scope_invalidates_an_invocation_already_in_progress() -> None:
    from octop_harness import MCPToolSessions

    sessions = MCPToolSessions()
    tools = await sessions.get_tools(
        "test",
        {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(Path(__file__).parent / "fixtures" / "stateful_mcp.py")],
        },
    )
    try:
        with sessions.scope(("agent", "conversation", "user")):
            await tools[0].ainvoke({"title": "before closing"})
            await sessions.aclose(scope_prefix=("agent", "conversation"))
            with pytest.raises(RuntimeError, match=r"conversation.*closed"):
                await tools[0].ainvoke({"title": "must not be sent"})
        with sessions.scope(("agent", "conversation", "user")):
            await tools[0].ainvoke({"title": "explicit new invocation"})
    finally:
        await sessions.aclose()
