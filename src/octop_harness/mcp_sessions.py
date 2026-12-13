"""Conversation-scoped MCP tools with task-owned transport lifetimes."""

from __future__ import annotations

import asyncio
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
from mcp import ClientSession

from octop_harness.mcp import _MCP_SPEC_META_KEYS, _postprocess_mcp_tools
from octop_harness.mcp_client import ManagedMCPClient

Scope = tuple[Hashable, ...]


class MCPToolSessions:
    """Bind tools once, reuse connections inside an explicit host-defined scope.

    Hosts enter ``scope((agent, user, conversation))`` around every invocation,
    and await ``aclose`` when scopes or connector configurations are removed.
    Calls outside a scope fail. Failed calls are never automatically replayed.
    Use a separate namespace for each connector owner/configuration revision.
    """

    def __init__(self) -> None:
        self._scope: ContextVar[tuple[Scope, int] | None] = ContextVar("mcp_tool_scope", default=None)
        self._generations: dict[Scope, int] = {}
        self._clients: dict[tuple[Scope, Scope], ManagedMCPClient] = {}
        self._namespaces: set[Scope] = set()
        self._closed = False

    @contextmanager
    def scope(self, scope: Scope) -> Iterator[None]:
        """Select a conversation; child tool tasks inherit this context."""
        if not scope:
            raise ValueError("MCP conversation scope must not be empty")
        generation = self._generations.setdefault(scope, 0)
        token = self._scope.set((scope, generation))
        try:
            yield
        finally:
            self._scope.reset(token)

    async def get_tools(
        self, server_name: str, spec: dict[str, Any], *, namespace: Scope | None = None
    ) -> list[BaseTool]:
        """Discover tools and bind calls to a scoped, lazily opened session."""
        if self._closed:
            raise RuntimeError("MCP tool sessions are closed")
        key = namespace if namespace is not None else (server_name,)
        connection = {k: v for k, v in spec.items() if k not in _MCP_SPEC_META_KEYS}
        async with ManagedMCPClient(connection) as discovery:
            definitions = await discovery.get_tools()
        self._namespaces.add(key)
        proxy = _ScopedSession(self, key, connection)
        allowed = spec.get("allowed_tools")
        tools = [
            convert_mcp_tool_to_langchain_tool(
                cast(ClientSession, proxy), tool, server_name=server_name, tool_name_prefix=True
            )
            for tool in definitions.tools
            if allowed is None or tool.name in allowed
        ]
        _postprocess_mcp_tools(
            tools,
            server_name=server_name,
            tool_arg_aliases=spec.get("tool_arg_aliases") or {},
            description_prefix=str(spec.get("tool_description_prefix") or ""),
        )
        return tools

    async def _call(self, namespace: Scope, connection: dict[str, Any], name: str, **kwargs: Any) -> Any:
        selected_scope = self._scope.get()
        if selected_scope is None:
            raise RuntimeError("Persistent MCP tools require a conversation scope")
        scope, generation = selected_scope
        if self._generations.get(scope) != generation:
            raise RuntimeError("MCP conversation was closed; begin a new invocation")
        if self._closed or namespace not in self._namespaces:
            raise RuntimeError("MCP connector session has been invalidated; reload its tools")
        key = (scope, namespace)
        client = self._clients.get(key)
        if client is None:
            # The SDK's configured read timeout governs calls. Opening/closing
            # AnyIO transports stays inside ManagedMCPClient's owner task.
            client = ManagedMCPClient(connection, request_timeout=None)
            self._clients[key] = client
        try:
            return await client.call_tool(name, **kwargs)
        except BaseException:
            # Keep the failed client: a later call must not silently establish a
            # different session and reuse business context from the old one.
            await client.aclose()
            raise

    async def aclose(self, *, scope_prefix: Scope | None = None, namespace_prefix: Scope | None = None) -> None:
        """Close all sessions, or those belonging to an agent/thread/connector."""
        if scope_prefix is None and namespace_prefix is None:
            self._closed = True
        if scope_prefix is not None:
            for scope in self._generations:
                if scope[: len(scope_prefix)] == scope_prefix:
                    self._generations[scope] += 1
        if namespace_prefix is not None:
            self._namespaces.difference_update(
                key for key in tuple(self._namespaces) if key[: len(namespace_prefix)] == namespace_prefix
            )
        selected = [
            key
            for key in self._clients
            if (scope_prefix is None or key[0][: len(scope_prefix)] == scope_prefix)
            and (namespace_prefix is None or key[1][: len(namespace_prefix)] == namespace_prefix)
        ]
        clients = [self._clients.pop(key) for key in selected]
        if clients:
            await asyncio.gather(*(client.aclose() for client in clients))


class _ScopedSession:
    """The call_tool subset consumed by langchain-mcp-adapters."""

    def __init__(self, pool: MCPToolSessions, namespace: Scope, connection: dict[str, Any]) -> None:
        self._pool = pool
        self._namespace = namespace
        self._connection = connection

    async def call_tool(self, name: str, arguments: dict[str, Any], **kwargs: Any) -> Any:
        return await self._pool._call(self._namespace, self._connection, name, arguments=arguments, **kwargs)
