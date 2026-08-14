"""Focused tests for the demo HTTP/application surface.

These verify the new demo API surface without redesigning any internal
architecture. They reuse the existing memBrain kernels by mocking at the
boundary, so the tests run without a live CockroachDB cluster.

Golden invariant: a revised belief must never leave a stale dependent
decision silently actionable.
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from demo_server import (
    _analysis_to_dict,
    _blast_radius_to_dict,
    _ensure_demo_seeded,
    app,
    IncidentRequest,
)

from membrain.agent._models import (
    ActionSafety,
    AffectedDecision,
    BeliefChange,
    IncidentAnalysis,
    IncidentCandidate,
    IncidentOutcome,
    LifecycleSummary,
)
from membrain.decisions._models import (
    BeliefGeneration,
    BlastRadiusReport,
    BlastRadiusResult,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_db_seed(monkeypatch):
    """Never touch a real database during unit tests."""
    monkeypatch.setattr(
        "demo_server._ensure_demo_seeded", lambda: None
    )
    yield


def _make_analysis(outcome: IncidentOutcome = IncidentOutcome.BELIEF_REVISED) -> IncidentAnalysis:
    b1 = uuid4()
    d1 = uuid4()
    a1 = uuid4()
    return IncidentAnalysis(
        evidence_content="Latency began before deployment 742 was deployed.",
        source="monitoring-system",
        agent_id="demo-agent",
        analyzed_at=datetime.now(),
        outcome=outcome,
        candidates=[
            IncidentCandidate(
                belief_id=b1,
                statement="Latency began after deployment 742.",
                contradicts=True,
                reasoning="Evidence places latency before deployment 742.",
                similarity=0.91,
            )
        ],
        evidence_assessment="Confirmed contradiction for belief.",
        lifecycle=LifecycleSummary(
            changed=True,
            kind="revision",
            affected_belief_id=b1,
            confidence=0.15,
        ),
        beliefs=[
            BeliefChange(
                belief_id=b1,
                statement="Latency began after deployment 742.",
                change_type="revision",
                previous_status="active",
                new_status="revised",
                previous_confidence=0.85,
                new_confidence=0.15,
            )
        ],
        decisions=[
            AffectedDecision(
                decision_id=d1,
                description="Rollback deployment 742.",
                status="invalid",
                relevant_belief_id=b1,
                is_historically_affected=True,
            )
        ],
        actions=[
            ActionSafety(
                action_id=a1,
                decision_id=d1,
                action_status="pending",
                can_execute=False,
                execution_ref="exec-ref-742",
                blocked_reason=(
                    f"Decision {d1} is not approved (status: 'invalid'); "
                    "execution denied"
                ),
                execution_verified=True,
            )
        ],
        blast_radius=BlastRadiusReport(
            belief_id=b1,
            belief_status="revised",
            superseding_generations=[],
            dependents=[
                BlastRadiusResult(
                    decision_id=d1,
                    decision_statement="Rollback deployment 742.",
                    decision_state="invalid",
                    dependency_relationship=f"depends_on belief {b1}",
                    relevant_belief_id=b1,
                    is_operationally_affected=False,
                    is_historically_affected=True,
                    is_executed=False,
                )
            ],
        ),
    )


class TestIncidentSubmission:
    """A: incident submission invokes the existing workflow."""

    def test_incident_endpoint_invokes_analyze_incident(self, monkeypatch):
        captured = {}

        def fake_analyze(**kwargs):
            captured.update(kwargs)
            return _make_analysis()

        monkeypatch.setattr("demo_server.analyze_incident", fake_analyze)
        resp = client.post(
            "/api/incidents",
            json={
                "evidence_content": "Latency began before deployment 742 was deployed.",
                "source": "monitoring-system",
                "agent_id": "demo-agent",
            },
        )
        assert resp.status_code == 200
        assert captured["evidence_content"] == "Latency began before deployment 742 was deployed."
        assert captured["source"] == "monitoring-system"
        assert captured["agent_id"] == "demo-agent"

    def test_incident_endpoint_returns_structured_result(self, monkeypatch):
        monkeypatch.setattr(
            "demo_server.analyze_incident", lambda **kw: _make_analysis()
        )
        resp = client.post(
            "/api/incidents",
            json={
                "evidence_content": "Latency began before deployment 742.",
                "source": "monitoring-system",
            },
        )
        data = resp.json()
        assert resp.status_code == 200
        assert data["outcome"] == "belief_revised"
        assert "evidence_assessment" in data
        assert "lifecycle" in data
        assert data["lifecycle"]["kind"] == "revision"
        assert len(data["beliefs"]) == 1
        assert data["beliefs"][0]["new_status"] == "revised"
        assert len(data["decisions"]) == 1
        assert data["decisions"][0]["status"] == "invalid"
        assert len(data["actions"]) == 1
        assert data["actions"][0]["can_execute"] is False
        assert "blast_radius" in data
        assert len(data["candidates"]) == 1

    def test_incident_endpoint_validation(self):
        resp = client.post(
            "/api/incidents",
            json={"evidence_content": "", "source": "monitoring-system"},
        )
        assert resp.status_code == 400

    def test_incident_supersession_path(self, monkeypatch):
        """revised_belief_id routes to the supersession path."""
        captured = {}

        def fake_analyze(**kwargs):
            captured.update(kwargs)
            b2 = uuid4()
            b1 = uuid4()
            return _make_analysis(outcome=IncidentOutcome.NEW_GENERATION_ESTABLISHED)

        monkeypatch.setattr("demo_server.analyze_incident", fake_analyze)
        resp = client.post(
            "/api/incidents",
            json={
                "evidence_content": "Post-incident review confirms correlation with deployment 742.",
                "source": "post-incident-review",
                "agent_id": "demo-agent",
                "revised_belief_id": str(uuid4()),
                "statement": "Latency began after deployment 742 was confirmed.",
            },
        )
        assert resp.status_code == 200
        assert captured["revised_belief_id"] is not None
        assert captured["statement"] is not None


class TestMemoryInspection:
    """B: memory inspection comes from the query layer."""

    def test_active_beliefs_endpoint(self, monkeypatch):
        class FakeCursor:
            def __init__(self):
                self._rows = [
                    (
                        str(uuid4()),
                        "Latency began after deployment 742.",
                        "active",
                        0.85,
                        datetime.now(),
                    )
                ]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                return None

            def fetchall(self):
                return self._rows

        class FakeConn:
            def __init__(self):
                self._cursor = FakeCursor()

            def cursor(self):
                return self._cursor

            def close(self):
                return None

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(
            "membrain.db.connection.get_connection", lambda: FakeConn()
        )
        resp = client.get("/api/beliefs")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["active_beliefs"]) == 1
        assert data["active_beliefs"][0]["status"] == "active"


class TestBlastRadius:
    """C: blast radius correctly represented."""

    def test_blast_radius_serialization(self):
        report = _make_analysis().blast_radius
        d = _blast_radius_to_dict(report)
        assert d["belief_status"] == "revised"
        assert len(d["dependents"]) == 1
        dep = d["dependents"][0]
        assert dep["decision_state"] == "invalid"
        assert dep["is_operationally_affected"] is False
        assert dep["is_historically_affected"] is True

    def test_superseding_generation_displayed(self):
        b1 = uuid4()
        b2 = uuid4()
        report = BlastRadiusReport(
            belief_id=b1,
            belief_status="revised",
            superseding_generations=[
                BeliefGeneration(
                    belief_id=b2,
                    statement="Latency began after deployment 742 was confirmed.",
                    confidence=0.85,
                    status="active",
                    supersedes_belief_id=b1,
                    created_at=str(datetime.now()),
                )
            ],
            dependents=[],
        )
        d = _blast_radius_to_dict(report)
        assert len(d["superseding_generations"]) == 1
        assert d["superseding_generations"][0]["status"] == "active"
        assert str(d["superseding_generations"][0]["supersedes_belief_id"]) == str(b1)

    def test_b1_dependents_stay_on_b1(self):
        """Dependencies never transfer to the superseding generation."""
        b1 = uuid4()
        b2 = uuid4()
        d1 = uuid4()
        report = BlastRadiusReport(
            belief_id=b1,
            belief_status="revised",
            superseding_generations=[
                BeliefGeneration(
                    belief_id=b2,
                    statement="Latency began after deployment 742 was confirmed.",
                    confidence=0.85,
                    status="active",
                    supersedes_belief_id=b1,
                    created_at=str(datetime.now()),
                )
            ],
            dependents=[
                BlastRadiusResult(
                    decision_id=d1,
                    decision_statement="Rollback deployment 742.",
                    decision_state="invalid",
                    dependency_relationship=f"depends_on belief {b1}",
                    relevant_belief_id=b1,
                    is_operationally_affected=False,
                    is_historically_affected=True,
                    is_executed=False,
                )
            ],
        )
        d = _blast_radius_to_dict(report)
        assert d["dependents"][0]["relevant_belief_id"] == str(b1)


class TestActionSafety:
    """D: invalid decision blocks action execution."""

    def test_execute_action_guard_blocks_invalid_decision(self, monkeypatch):
        from membrain.actions._exceptions import DecisionNotApprovedError

        def fake_execute_action(action_id, execution_ref=None):
            raise DecisionNotApprovedError(
                f"Decision {uuid4()} is not approved (status: 'invalid'); "
                "execution denied"
            )

        monkeypatch.setattr("demo_server.execute_action", fake_execute_action)
        resp = client.post(f"/api/actions/{uuid4()}/execute")
        data = resp.json()
        assert resp.status_code == 200
        assert data["can_execute"] is False
        assert data["status"] == "pending"
        assert "not approved" in data["blocked_reason"]

    def test_execute_action_allows_valid(self, monkeypatch):
        from membrain.actions._models import Action

        fake_action = Action(
            id=uuid4(),
            decision_id=uuid4(),
            status="executed",
            execution_ref="exec-ref-demo",
            executed_at=str(datetime.now()),
            created_at=str(datetime.now()),
            updated_at=str(datetime.now()),
        )

        def fake_execute_action(action_id, execution_ref=None):
            return fake_action

        monkeypatch.setattr("demo_server.execute_action", fake_execute_action)
        resp = client.post(f"/api/actions/{fake_action.id}/execute")
        data = resp.json()
        assert resp.status_code == 200
        assert data["can_execute"] is True
        assert data["status"] == "executed"


class TestSerialization:
    """F: agent explanation is factual, generated from domain results."""

    def test_analysis_to_dict_full(self):
        d = _analysis_to_dict(_make_analysis())
        assert d["outcome"] == "belief_revised"
        assert d["lifecycle"]["affected_belief_id"] is not None
        assert d["decisions"][0]["is_historically_affected"] is True
        assert d["actions"][0]["execution_verified"] is True
        assert d["blast_radius"]["belief_status"] == "revised"

    def test_no_direct_sql_mutation_path(self):
        """The demo layer must not import any mutation cursor logic."""
        import demo_server

        source = open("demo_server.py", encoding="utf-8").read()
        assert "UPDATE beliefs" not in source
        assert "UPDATE decisions" not in source
        assert "UPDATE actions" not in source

    def test_errors_surfaced_cleanly(self, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("embedding provider unavailable")

        monkeypatch.setattr("demo_server.analyze_incident", boom)
        resp = client.post(
            "/api/incidents",
            json={"evidence_content": "x", "source": "s"},
        )
        assert resp.status_code == 500
        assert "Incident analysis failed" in resp.json()["detail"]
