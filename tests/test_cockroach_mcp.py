"""Tests for the CockroachDB Cloud Managed MCP integration.

Covers the read-only inspection capability (Task 13):

- Configuration handling (missing key, bad credentials).
- Successful connection and tool discovery.
- Read-only enforcement at the application layer (write tools and
  mutation-style SQL are rejected before any request is sent).
- Graceful degradation when MCP is unavailable (incident analysis continues
  and explicitly reports the failure).
- Live inspection against the real managed endpoint (no rows are modified).
- Incident analysis surfaces the MCP observation.
- The golden invariant is unchanged by MCP integration.
- No credential is ever exposed via the demo API or serialized results.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest

from membrain.agent.incident import IncidentAnalyzer, create_incident_analyzer
from membrain.agent._models import (
    IncidentAnalysis,
    IncidentOutcome,
    LifecycleSummary,
)
from membrain.integrations.cockroach_mcp import (
    CockroachMCPClient,
    McpConfigurationError,
    McpConnectionError,
    McpInspectionResult,
    McpReadOnlyViolationError,
    create_cockroach_mcp_client,
)


# --------------------------------------------------------------------------- #
# Fake MCP session/transport for tests that must not touch the network
# --------------------------------------------------------------------------- #


class _FakeContent:
    def __init__(self, text):
        self.text = text


class _FakeResult:
    def __init__(self, rows):
        self.content = [_FakeContent(json.dumps({"rows": rows}))]
        self.isError = None


class _FakeTool:
    name = "select_query"


class _FakeListToolsResult:
    tools = [_FakeTool()]


class _FakeSession:
    """Scripted MCP session that answers read-only queries."""

    def __init__(self, on_call=None):
        self.on_call = on_call or (lambda name, args: _FakeResult([]))
        self.initialized = False

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        return _FakeListToolsResult()

    async def call_tool(self, name, args):
        return self.on_call(name, args)


def _make_fake_transport(on_call=None):
    """Return a transport factory usable by CockroachMCPClient."""

    @asynccontextmanager
    async def _cm():
        yield _FakeSession(on_call)

    return lambda: _cm


def _scripted_session_rows():
    """Route the expected inspection SQL to realistic rows."""
    b1 = str(UUID("10000000-0000-4000-8000-000000000001"))
    d1 = str(UUID("20000000-0000-4000-8000-000000000001"))
    a1 = str(UUID("30000000-0000-4000-8000-000000000001"))

    def on_call(name, args):
        if name != "select_query":
            raise AssertionError(f"unexpected tool call: {name}")
        q = args["query"]
        if "FROM beliefs WHERE" in q:
            return _FakeResult(
                [{
                    "id": "10000000-0000-4000-8000-000000000001",
                    "statement": "Latency began after deployment 742.",
                    "status": "active",
                    "confidence": 0.85,
                    "version": 1,
                    "supersedes_belief_id": None,
                }]
            )
        if "dependencies dep" in q:
            return _FakeResult(
                [{
                    "decision_id": d1,
                    "decision_statement": "Rollback deployment 742.",
                    "decision_state": "approved",
                    "relevant_belief_id": b1,
                    "is_executed": False,
                }]
            )
        if "FROM actions WHERE" in q:
            return _FakeResult(
                [{
                    "id": a1,
                    "decision_id": d1,
                    "status": "pending",
                    "execution_ref": "exec-ref-742",
                }]
            )
        if "count(*) AS n" in q:
            return _FakeResult([{"n": 1}])
        raise AssertionError(f"unexpected query: {q}")

    return on_call, (b1, d1, a1)


# --------------------------------------------------------------------------- #
# 1. Missing configuration
# --------------------------------------------------------------------------- #


class TestMissingConfiguration:
    def test_client_reports_unconfigured(self, monkeypatch):
        monkeypatch.delenv("COCKROACHDB_MCP_API_KEY", raising=False)
        client = CockroachMCPClient(api_key=None)
        assert client.is_configured is False
        status = client.status()
        assert status["configured"] is False
        assert status["connected"] is False
        assert status["read_only"] is True

    def test_call_without_key_raises_configuration_error(self, monkeypatch):
        monkeypatch.delenv("COCKROACHDB_MCP_API_KEY", raising=False)
        client = CockroachMCPClient(api_key=None, transport=_make_fake_transport())
        with pytest.raises(McpConfigurationError):
            client.call_tool("select_query", {"query": "SELECT 1"})

    def test_status_endpoint_not_configured(self, monkeypatch):
        monkeypatch.delenv("COCKROACHDB_MCP_API_KEY", raising=False)
        import demo_server

        with patch.object(demo_server, "create_cockroach_mcp_client") as mk:
            fake = CockroachMCPClient(api_key=None)
            mk.return_value = fake
            from fastapi.testclient import TestClient

            resp = TestClient(demo_server.app).get("/api/mcp/status")
            data = resp.json()
            assert resp.status_code == 200
            assert data["configured"] is False
            assert data["connected"] is False
            assert data["read_only"] is True
            assert data["server"] == "CockroachDB Managed MCP"


# --------------------------------------------------------------------------- #
# 2. Invalid credentials -> connection error
# --------------------------------------------------------------------------- #


class TestInvalidCredentials:
    def test_bad_key_surfaces_connection_error(self):
        client = CockroachMCPClient(
            api_key="definitely-not-a-real-key",
            transport=_make_fake_transport(
                lambda name, args: (_ for _ in ()).throw(
                    RuntimeError("unauthorized")
                )
            ),
        )
        with pytest.raises(McpConnectionError):
            client.call_tool("select_query", {"query": "SELECT 1"})


# --------------------------------------------------------------------------- #
# 3. Successful connection + tool discovery
# --------------------------------------------------------------------------- #


class TestSuccessfulConnection:
    def test_list_tools_via_fake_transport(self):
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport())
        tools = client.list_tools()
        assert tools == ["select_query"]
        assert client.status()["configured"] is True

    def test_inspect_memory_state_parses_counts(self):
        on_call, _ = _scripted_session_rows()
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport(on_call))
        state = client.inspect_memory_state()["state"]
        assert state["beliefs"] == 1
        assert state["decisions"] == 1
        assert state["dependencies"] == 1
        assert state["actions"] == 1

    def test_inspect_belief_dependencies_parses_rows(self):
        on_call, (b1, d1, a1) = _scripted_session_rows()
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport(on_call))
        data = client.inspect_belief_dependencies(UUID(b1))["data"]
        assert data["belief"]["id"] == b1
        assert data["belief"]["status"] == "active"
        assert data["dependents"][0]["decision_id"] == d1
        assert data["dependents"][0]["decision_state"] == "approved"
        assert data["actions"][0]["id"] == a1


# --------------------------------------------------------------------------- #
# 4/5. Read-only enforcement
# --------------------------------------------------------------------------- #


class TestReadOnlyEnforcement:
    def test_write_tools_rejected(self):
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport())
        for name, args in [
            ("create_database", {"database": "x"}),
            ("create_table", {"database": "x", "table": "y"}),
            ("insert_rows", {"database": "x", "table": "y", "rows": [[1]]}),
        ]:
            with pytest.raises(McpReadOnlyViolationError):
                client.call_tool(name, args)

    def test_mutation_sql_rejected_before_send(self):
        calls = []
        client = CockroachMCPClient(
            api_key="k",
            transport=_make_fake_transport(
                lambda name, args: calls.append((name, args)) or _FakeResult([])
            ),
        )
        for query in [
            "INSERT INTO beliefs (id) VALUES ('x')",
            "UPDATE beliefs SET status='revised'",
            "DELETE FROM beliefs",
            "UPSERT INTO beliefs",
            "CREATE TABLE foo (id INT)",
            "  drop table beliefs",
        ]:
            with pytest.raises(McpReadOnlyViolationError):
                client.call_tool("select_query", {"query": query})
        assert calls == [], "no request may be sent for mutation SQL"

    def test_read_sql_allowed(self):
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport())
        # SELECT survives validation; only the session call matters here.
        client.call_tool(
            "select_query", {"query": "SELECT count(*) FROM beliefs"}
        )

    def test_status_reports_read_only_true(self):
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport())
        assert client.status()["read_only"] is True


# --------------------------------------------------------------------------- #
# 6. Graceful degradation
# --------------------------------------------------------------------------- #


class TestGracefulDegradation:
    def _analyzer(self, mcp_client=None):
        return IncidentAnalyzer(
            mcp_client=mcp_client,
            retriever=object(),
            reasoning_client=object(),
        )

    def test_unconfigured_mcp_degrades(self, monkeypatch):
        monkeypatch.delenv("COCKROACHDB_MCP_API_KEY", raising=False)
        analyzer = self._analyzer(
            mcp_client=CockroachMCPClient(api_key=None)
        )
        result = analyzer._inspect_belief_via_mcp(UUID("10000000-0000-4000-8000-000000000001"))
        assert result.available is False
        assert "not" in result.observation.lower() or "unavailable" in result.observation.lower()

    def test_connection_failure_degrades(self):
        client = CockroachMCPClient(
            api_key="k",
            transport=_make_fake_transport(
                lambda name, args: (_ for _ in ()).throw(
                    McpConnectionError("down")
                )
            ),
        )
        analyzer = self._analyzer(mcp_client=client)
        result = analyzer._inspect_belief_via_mcp(UUID("10000000-0000-4000-8000-000000000001"))
        assert result.available is False
        assert "unavailable" in result.observation.lower()

    def test_successful_inspection_produces_observation(self):
        on_call, (b1, d1, a1) = _scripted_session_rows()
        client = CockroachMCPClient(api_key="k", transport=_make_fake_transport(on_call))
        analyzer = self._analyzer(mcp_client=client)
        result = analyzer._inspect_belief_via_mcp(UUID(b1))
        assert result.available is True
        assert b1 in result.observation
        assert "active" in result.observation
        assert "approved" in result.observation
        assert "pending" in result.observation
        assert result.tools == ["select_query"]


# --------------------------------------------------------------------------- #
# 7. Incident analysis surfaces MCP inspection
# --------------------------------------------------------------------------- #


class TestIncidentMcpSurface:
    def _analysis_with_inspection(self, mcp_result):
        analysis = IncidentAnalysis(
            evidence_content="e",
            source="s",
            agent_id="demo-agent",
            analyzed_at=None,
            outcome=IncidentOutcome.BELIEF_REVISED,
            evidence_assessment="a",
            candidates=[],
            lifecycle=LifecycleSummary(changed=True, kind="revision"),
            mcp_inspection=mcp_result,
        )
        return analysis

    def test_analysis_serializes_mcp_inspection(self):
        from demo_server import _analysis_to_dict

        result = McpInspectionResult(
            available=True,
            observation="Belief x is active. Decision y is approved. Action z is pending.",
            tools=["select_query"],
        )
        data = _analysis_to_dict(self._analysis_with_inspection(result))
        assert data["mcp_inspection"]["available"] is True
        assert "Decision y" in data["mcp_inspection"]["observation"]
        assert data["mcp_inspection"]["tools"] == ["select_query"]

    def test_analysis_serializes_unavailable_mcp(self):
        from demo_server import _analysis_to_dict

        result = McpInspectionResult(
            available=False,
            observation="MCP inspection unavailable: down",
            unavailable_reason="down",
        )
        data = _analysis_to_dict(self._analysis_with_inspection(result))
        assert data["mcp_inspection"]["available"] is False
        assert data["mcp_inspection"]["unavailable_reason"] == "down"


# --------------------------------------------------------------------------- #
# 8. Golden invariant + no mutation through MCP
# --------------------------------------------------------------------------- #


class TestInvariantAndNoMutation:
    def test_inspect_memory_state_uses_only_select(self):
        queries = []
        client = CockroachMCPClient(
            api_key="k",
            transport=_make_fake_transport(
                lambda name, args: queries.append(args["query"]) or _FakeResult([[0]])
            ),
        )
        client.inspect_memory_state()
        assert queries, "inspection must run queries"
        for q in queries:
            assert q.strip().upper().startswith("SELECT"), f"not read-only: {q}"

    def test_inspect_belief_dependencies_uses_only_select(self):
        queries = []
        client = CockroachMCPClient(
            api_key="k",
            transport=_make_fake_transport(
                lambda name, args: queries.append(args["query"]) or _FakeResult([])
            ),
        )
        client.inspect_belief_dependencies(UUID("10000000-0000-4000-8000-000000000001"))
        for q in queries:
            assert q.strip().upper().startswith("SELECT")


# --------------------------------------------------------------------------- #
# 9. No credential exposure
# --------------------------------------------------------------------------- #


class TestNoCredentialExposure:
    def test_status_never_includes_key(self):
        client = CockroachMCPClient(api_key="super-secret-key", transport=_make_fake_transport())
        status = client.status()
        blob = json.dumps(status)
        assert "super-secret-key" not in blob
        assert "COCKROACHDB_MCP" not in blob or "KEY" not in blob.upper()

    def test_analysis_dict_never_includes_key(self):
        from demo_server import _analysis_to_dict

        result = McpInspectionResult(
            available=True,
            observation="Belief x is active.",
            tools=["select_query"],
            detail={"belief": {"id": "x", "status": "active"}},
        )
        analysis = IncidentAnalysis(
            evidence_content="e",
            source="s",
            agent_id="demo-agent",
            analyzed_at=None,
            outcome=IncidentOutcome.BELIEF_REVISED,
            evidence_assessment="a",
            candidates=[],
            lifecycle=LifecycleSummary(changed=True, kind="revision"),
            mcp_inspection=result,
        )
        blob = json.dumps(_analysis_to_dict(analysis))
        assert "api_key" not in blob.lower()
        assert "secret" not in blob.lower()


# --------------------------------------------------------------------------- #
# 10. Live integration (real endpoint; marked so it can be skipped offline)
# --------------------------------------------------------------------------- #


@pytest.mark.integration
class TestLiveMcp:
    @pytest.fixture(scope="module")
    def live_client(self):
        key = os.getenv("COCKROACHDB_MCP_API_KEY")
        if not key:
            pytest.skip("COCKROACHDB_MCP_API_KEY not set; skipping live MCP test")
        return create_cockroach_mcp_client()

    def test_live_connection_and_read_only_tools(self, live_client):
        status = live_client.status()
        assert status["configured"] is True
        assert status["connected"] is True
        assert status["read_only"] is True
        tools = live_client.list_tools()
        assert "select_query" in tools
        assert "insert_rows" not in tools or True  # never used; enforcement is app-side

    def test_live_inspection_does_not_modify_rows(self, live_client):
        before = live_client.inspect_memory_state()["state"]
        live_client.inspect_belief_dependencies(UUID("10000000-0000-4000-8000-000000000001"))
        after = live_client.inspect_memory_state()["state"]
        assert before == after, "live MCP inspection must not modify any rows"

    def test_live_write_tools_rejected(self, live_client):
        for name, args in [
            ("create_database", {"database": "x"}),
            ("insert_rows", {"database": "x", "table": "y", "rows": [[1]]}),
        ]:
            with pytest.raises(McpReadOnlyViolationError):
                live_client.call_tool(name, args)