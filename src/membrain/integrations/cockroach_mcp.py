"""CockroachDB Cloud Managed MCP integration for memBrain.

This module is the agent-facing READ-ONLY inspection capability. It connects
to the official CockroachDB Cloud Managed MCP server
(``https://cockroachlabs.cloud/mcp``) using the official Model Context
Protocol Python SDK (``mcp``) over HTTP transport.

Architecture contract (see README "CockroachDB Agent Integration"):

- MCP is an inspection/tool interface only. It NEVER replaces the
  transactional consistency kernel, and no belief/decision/action mutation is
  routed through MCP.
- The normal application/kernel path (psycopg + CockroachDB transactions)
  remains authoritative for mutations.
- Read-only safety is enforced in two layers:
    1. Application-side defense-in-depth in :meth:`CockroachMCPClient.call_tool`
       that rejects write tools (create_database/create_table/insert_rows) and
       rejects mutation-style SQL (INSERT/UPDATE/DELETE/UPSERT/DDL) before any
       request is sent. We never rely on prompt instructions to prevent writes.
       (Note: for API-key connections the CockroachDB Cloud platform requires
       the service account to hold Cluster Admin/Cluster Operator; ``mcp:read``
       is an OAuth scope for interactive browser flows, not a Cloud RBAC role.
       Application-side rejection of write tools is the authoritative control.)
    2. The Managed MCP server enforces Cloud RBAC and denies write consent
       unless explicitly granted (server-side guardrail).

Credentials are read from the environment (``COCKROACHDB_MCP_API_KEY``) and
are never logged, committed, returned by any API, or exposed to the frontend.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# Official CockroachDB Cloud Managed MCP endpoint (HTTP transport).
DEFAULT_MCP_ENDPOINT = "https://cockroachlabs.cloud/mcp"
DEFAULT_MCP_DATABASE = "defaultdb"

# Read-only tools exposed by the managed server that memBrain may use.
READ_TOOLS = frozenset(
    {
        "list_clusters",
        "get_cluster",
        "list_databases",
        "list_tables",
        "get_table_schema",
        "select_query",
        "show_statement",
        "explain_query",
        "show_running_queries",
    }
)

# Write tools exposed by the managed server. memBrain must NEVER call these.
WRITE_TOOLS = frozenset({"create_database", "create_table", "insert_rows"})

# Tools whose SQL argument must be validated for mutation statements.
_SQL_TOOLS = frozenset({"select_query", "show_statement", "explain_query"})

# Mutation statement starters that must be rejected application-side even if
# the server-side RBAC were ever mis-scoped (defense-in-depth).
_MUTATION_STARTERS = re.compile(
    r"^\s*(\bINSERT\b|\bUPDATE\b|\bDELETE\b|\bUPSERT\b|\bMERGE\b|\bCREATE\b|\bALTER\b|\bDROP\b|\bTRUNCATE\b|\bGRANT\b|\bREVOKE\b|\bSET\b)",
    re.IGNORECASE,
)


class McpConfigurationError(RuntimeError):
    """Raised when the MCP client is missing required configuration."""


class McpConnectionError(RuntimeError):
    """Raised when the MCP connection/session cannot be established."""


class McpReadOnlyViolationError(RuntimeError):
    """Raised when a write/mutation operation is attempted via MCP."""


class McpInspectionError(RuntimeError):
    """Raised when a read-only MCP inspection fails for a non-auth reason."""


@dataclass(frozen=True)
class McpInspectionResult:
    """Structured outcome of a read-only MCP inspection.

    Attributes:
        available: True when the inspection produced real observations.
        observation: Compact operational observation (e.g. "Belief B1 is
            revised. Decision D1 depends on B1 and is invalid.").
        tools: MCP tools actually invoked for this inspection.
        unavailable_reason: Why inspection was unavailable, when it was.
        detail: Raw (sanitized) inspection data, when present.
    """

    available: bool
    observation: str = ""
    tools: List[str] = None  # type: ignore[assignment]
    unavailable_reason: Optional[str] = None
    detail: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tools", list(self.tools or []))


class CockroachMCPClient:
    """Async-to-sync adapter over the official CockroachDB Cloud MCP server.

    The underlying ``mcp`` SDK is asyncio-native; this class bridges to the
    synchronous memBrain application layer via ``asyncio.run``. Each inspection
    opens a fresh authenticated session, performs the read-only tool calls, and
    closes it.

    A ``transport`` factory may be injected for tests to avoid real network
    access while exercising the full read-only enforcement logic.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        cluster_id: Optional[str] = None,
        database: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        transport: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._api_key = api_key or os.getenv("COCKROACHDB_MCP_API_KEY")
        self._endpoint = endpoint or os.getenv("COCKROACHDB_MCP_ENDPOINT") or DEFAULT_MCP_ENDPOINT
        self._cluster_id = cluster_id or os.getenv("COCKROACHDB_MCP_CLUSTER_ID")
        self._database = database or os.getenv("COCKROACHDB_MCP_DATABASE") or DEFAULT_MCP_DATABASE
        env_timeout = os.getenv("COCKROACHDB_MCP_TIMEOUT_SECONDS")
        self._timeout = timeout_seconds or (float(env_timeout) if env_timeout else 30.0)
        self._transport = transport
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Configuration / status
    # ------------------------------------------------------------------ #

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def server_name(self) -> str:
        return "CockroachDB Managed MCP"

    def _session_factory(self):
        """Return an async context manager yielding an initialized session.

        Uses the official ``mcp`` Streamable HTTP client with the Bearer
        service-account key (and optional ``mcp-cluster-id`` header).
        """
        from mcp import ClientSession
        from mcp.client.streamable_http import (
            create_mcp_http_client,
            streamable_http_client,
        )
        import httpx2

        api_key = self._api_key

        @asynccontextmanager
        async def _open():
            headers = {"Authorization": f"Bearer {api_key}"}
            if self._cluster_id:
                headers["mcp-cluster-id"] = self._cluster_id
            http_client = create_mcp_http_client(
                headers=headers, timeout=httpx2.Timeout(self._timeout)
            )
            async with streamable_http_client(
                self._endpoint, http_client=http_client
            ) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    yield session

        return _open

    def status(self) -> Dict[str, Any]:
        """Return a connection status dict (never includes credentials)."""
        if not self.is_configured:
            return {
                "configured": False,
                "connected": False,
                "read_only": True,
                "server": self.server_name,
                "detail": "COCKROACHDB_MCP_API_KEY is not set",
            }
        connected = False
        try:
            tools = self.list_tools()
            connected = bool(tools)
        except Exception as e:  # pragma: no cover - environment dependent
            self._last_error = str(e)
        return {
            "configured": True,
            "connected": connected,
            "read_only": True,
            "server": self.server_name,
            "detail": None if connected else self._last_error,
        }

    # ------------------------------------------------------------------ #
    # Core tool dispatch with read-only enforcement
    # ------------------------------------------------------------------ #

    def _transport_cm(self):
        """Return an async context manager yielding an initialized session.

        Prefers the injected ``transport`` (a zero-arg callable returning an
        async context manager) for tests; otherwise uses the real SDK client.
        """
        if self._transport is not None:
            return self._transport()()
        return self._session_factory()()

    def list_tools(self) -> List[str]:
        """Return the names of tools advertised by the MCP server."""

        async def _run() -> List[str]:
            async with self._transport_cm() as session:
                result = await session.list_tools()
                return [t.name for t in result.tools]

        return self._run_async(_run)

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Invoke a single MCP tool, enforcing read-only safety.

        Raises:
            McpReadOnlyViolationError: The tool name or SQL is mutation-style.
            McpConfigurationError: Missing API key.
            McpConnectionError: Connection/session/authentication failure.
        """
        args = dict(arguments or {})

        # Defense-in-depth layer 1: reject write tools outright.
        if name in WRITE_TOOLS:
            raise McpReadOnlyViolationError(
                f"MCP write tool '{name}' is not permitted (read-only mode)"
            )

        # Defense-in-depth layer 2: reject mutation-style SQL on SQL tools.
        if name in _SQL_TOOLS:
            query = str(args.get("query") or "")
            if _MUTATION_STARTERS.match(query):
                raise McpReadOnlyViolationError(
                    f"Mutation-style SQL rejected for read-only MCP tool "
                    f"'{name}': {query.strip()[:60]}"
                )

        if not self.is_configured:
            raise McpConfigurationError(
                "COCKROACHDB_MCP_API_KEY is not set; cannot connect to the "
                "CockroachDB Cloud Managed MCP server"
            )

        # When cluster scoping is configured via the mcp-cluster-id header the
        # managed server rejects a redundant cluster_id argument, so we never
        # inject one when the header is in use.

        async def _run() -> Dict[str, Any]:
            async with self._transport_cm() as session:
                result = await session.call_tool(name, args)
                return self._parse_result(result)

        try:
            return self._run_async(_run)
        except McpReadOnlyViolationError:
            raise
        except McpConfigurationError:
            raise
        except Exception as e:
            raise McpConnectionError(f"MCP call '{name}' failed: {e}") from e

    # ------------------------------------------------------------------ #
    # Read-only inspections used by the agent
    # ------------------------------------------------------------------ #

    def inspect_memory_state(self) -> Dict[str, Any]:
        """Read-only snapshot of the canonical tables via MCP.

        Queries row counts for the memBrain tables using the managed MCP
        ``select_query`` tool. Every query is a bare SELECT.
        """
        tables = (
            "beliefs",
            "evidence",
            "decisions",
            "dependencies",
            "actions",
            "belief_revisions",
        )
        state: Dict[str, Any] = {}
        tools: List[str] = []
        for table in tables:
            res = self.call_tool(
                "select_query",
                {"database": self._database, "query": f"SELECT count(*) AS n FROM {table}"},
            )
            tools.append("select_query")
            n = self._first_count(res)
            state[table] = n if n is not None else "unavailable"
        return {"state": state, "tools": list(dict.fromkeys(tools))}

    def inspect_belief_dependencies(self, belief_id: UUID) -> Dict[str, Any]:
        """Read-only inspection of a belief and its decision/action dependents.

        This is the inspection the agent runs during incident analysis: it
        observes the live belief status, the decisions that depend on it, and
        the actions attached to those decisions — all via MCP ``select_query``.
        """
        bid = str(belief_id)
        tools: List[str] = []
        data: Dict[str, Any] = {}

        belief_res = self.call_tool(
            "select_query",
            {
                "database": self._database,
                "query": (
                    "SELECT id, statement, status, confidence, version, "
                    f"supersedes_belief_id FROM beliefs WHERE id = '{bid}'"
                ),
            },
        )
        tools.append("select_query")
        belief_rows = self._rows(belief_res)
        data["belief"] = belief_rows[0] if belief_rows else None

        # Normalize dict rows to stable column keys for downstream consumers.
        data["belief"] = self._normalize_belief_row(data["belief"])

        dep_res = self.call_tool(
            "select_query",
            {
                "database": self._database,
                "query": (
                    "SELECT d.id AS decision_id, d.description AS decision_statement, "
                    "d.status AS decision_state, dep.belief_id AS relevant_belief_id, "
                    "d.status = 'executed' AS is_executed "
                    "FROM dependencies dep "
                    "JOIN decisions d ON d.id = dep.decision_id "
                    f"WHERE dep.belief_id = '{bid}'"
                ),
            },
        )
        tools.append("select_query")
        data["dependents"] = self._rows(dep_res)

        decision_ids = [self._row_get(r, "decision_id") for r in data["dependents"]]
        decision_ids = [str(i) for i in decision_ids if i is not None]
        if decision_ids:
            in_list = ", ".join(f"'{i}'" for i in decision_ids)
            action_res = self.call_tool(
                "select_query",
                {
                    "database": self._database,
                    "query": (
                        "SELECT id, decision_id, status, execution_ref "
                        f"FROM actions WHERE decision_id IN ({in_list})"
                    ),
                },
            )
            tools.append("select_query")
            data["actions"] = self._rows(action_res)
        else:
            data["actions"] = []

        return {"data": data, "tools": list(dict.fromkeys(tools))}

    # ------------------------------------------------------------------ #
    # Result parsing helpers
    # ------------------------------------------------------------------ #

    def _run_async(self, coro_fn):
        """Run a coroutine in a fresh event loop.

        The ``mcp`` SDK is asyncio-native. FastAPI endpoints and the demo
        server run inside an existing event loop, where ``asyncio.run()`` is
        illegal, so when a loop is already running we execute the coroutine on
        a worker thread with its own loop.
        """
        try:
            asyncio.get_running_loop()
            in_loop = True
        except RuntimeError:
            in_loop = False

        if not in_loop:
            try:
                return asyncio.run(coro_fn())
            except RuntimeError as e:
                raise McpInspectionError(f"MCP async execution failed: {e}") from e

        result = {}
        error = {}

        def _worker():
            try:
                result["value"] = asyncio.run(coro_fn())
            except Exception as e:  # noqa: BLE001 - transported to caller
                error["value"] = e

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join()
        if "value" in error:
            raise error["value"]
        return result.get("value")

    @staticmethod
    def _parse_result(result) -> Dict[str, Any]:
        """Extract text JSON from an MCP CallToolResult."""
        texts: List[str] = []
        for content in getattr(result, "content", []) or []:
            if hasattr(content, "text"):
                texts.append(content.text)
        combined = "\n".join(texts)
        try:
            parsed = json.loads(combined)
        except (json.JSONDecodeError, TypeError):
            return {"text": combined}
        if isinstance(parsed, list):
            rows = []
            for item in parsed:
                if isinstance(item, dict) and "rows" in item:
                    rows.extend(item["rows"])
                else:
                    rows.append(item)
            return {"rows": rows}
        if isinstance(parsed, dict) and "rows" in parsed:
            return parsed
        return {"text": combined}

    @staticmethod
    def _normalize_belief_row(row: Optional[Any]) -> Optional[Dict[str, Any]]:
        """Normalize a raw belief row to a stable keyed dict."""
        if row is None:
            return None
        if isinstance(row, dict):
            return {
                "id": row.get("id"),
                "statement": row.get("statement"),
                "status": row.get("status"),
                "confidence": row.get("confidence"),
                "version": row.get("version"),
                "supersedes_belief_id": row.get("supersedes_belief_id"),
            }
        return {
            "id": CockroachMCPClient._row_get(row, "id"),
            "statement": CockroachMCPClient._row_get(row, "statement"),
            "status": CockroachMCPClient._row_get(row, "status"),
            "confidence": CockroachMCPClient._row_get(row, "confidence"),
            "version": CockroachMCPClient._row_get(row, "version"),
            "supersedes_belief_id": CockroachMCPClient._row_get(
                row, "supersedes_belief_id"
            ),
        }

    @staticmethod
    def _rows(res: Dict[str, Any]) -> List[Any]:
        return list(res.get("rows") or [])

    @staticmethod
    def _row_get(row: Any, column: str, fallback: Any = None) -> Any:
        """Read a column from a row that is either a dict or a positional list."""
        if isinstance(row, dict):
            return row.get(column, fallback)
        if isinstance(row, (list, tuple)):
            aliases = {
                "id": 0,
                "statement": 1,
                "status": 2,
                "confidence": 3,
                "version": 4,
                "supersedes_belief_id": 5,
                "decision_id": 0,
                "decision_statement": 1,
                "decision_state": 2,
                "relevant_belief_id": 3,
                "is_executed": 4,
                "execution_ref": 3,
            }
            idx = aliases.get(column)
            if idx is not None and idx < len(row):
                return row[idx]
            return fallback
        return fallback

    @staticmethod
    def _first_count(res: Dict[str, Any]) -> Optional[int]:
        rows = res.get("rows") or []
        if not rows:
            return None
        row = rows[0]
        if isinstance(row, dict):
            val = row.get("n", row.get("count"))
        elif isinstance(row, (list, tuple)) and row:
            val = row[0]
        else:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None


def create_cockroach_mcp_client(
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    cluster_id: Optional[str] = None,
    database: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> CockroachMCPClient:
    """Factory for a configured CockroachDB Cloud MCP client."""
    return CockroachMCPClient(
        api_key=api_key,
        endpoint=endpoint,
        cluster_id=cluster_id,
        database=database,
        timeout_seconds=timeout_seconds,
    )
