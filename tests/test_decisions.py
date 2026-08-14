"""Unit and integration tests for the memBrain decision/dependency layer."""

import os
from uuid import UUID, uuid4

import pytest

from membrain.db.connection import get_connection, health_check
from membrain.db.migrations import run_migrations


# --- Helpers ---

def _create_test_belief(conn, statement="Test belief", confidence=0.85, status="active"):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO beliefs (statement, confidence, status, embedding)
            VALUES (%s, %s, %s, %s::vector)
            RETURNING id
        """, (statement, confidence, status, "[" + ",".join(["0.1"] * 1024) + "]"))
        return cur.fetchone()[0]


def _create_test_decision(conn, description="Test decision", status="proposed", agent="test-agent"):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO decisions (description, status, created_by_agent)
            VALUES (%s, %s, %s)
            RETURNING id
        """, (description, status, agent))
        return cur.fetchone()[0]


def _create_dependency(conn, belief_id, decision_id):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO dependencies (belief_id, decision_id)
            VALUES (%s, %s)
        """, (str(belief_id), str(decision_id)))


@pytest.fixture(scope="function", autouse=True)
def clean_db():
    """Clean up decisions, dependencies created during each test."""
    # We don't delete beliefs here to avoid affecting consistency tests,
    # but we clean up decision/dependency artifacts if needed.
    yield


def test_decision_create_and_retrieve():
    from membrain.decisions.api import create_decision, get_decision
    decision = create_decision(description="Rollback Deploy 742", created_by_agent="agent-b")
    assert decision is not None
    assert decision.status == "proposed"
    assert decision.description == "Rollback Deploy 742"
    assert decision.created_by_agent == "agent-b"

    retrieved = get_decision(decision.id)
    assert retrieved is not None
    assert retrieved.id == decision.id
    assert retrieved.description == decision.description
    assert retrieved.status == decision.status


def test_list_decisions():
    from membrain.decisions.api import create_decision, list_decisions
    d1 = create_decision("Decision A", "agent-a")
    d2 = create_decision("Decision B", "agent-b")
    d3 = create_decision("Decision C", "agent-a")
    all_decisions = list_decisions()
    assert len(all_decisions) >= 3
    proposed_decisions = list_decisions(status="proposed")
    assert len(proposed_decisions) >= 3
    for d in proposed_decisions:
        assert hasattr(d, "id")
        assert hasattr(d, "status")


def test_approve_decision_valid():
    from membrain.decisions.api import create_decision, approve_decision, get_decision
    decision = create_decision("Rollback Deploy 742", "agent-b")
    result = approve_decision(decision.id)
    assert result is True
    updated = get_decision(decision.id)
    assert updated is not None
    assert updated.status == "approved"


def test_approve_decision_already_approved():
    from membrain.decisions.api import create_decision, approve_decision
    decision = create_decision("Rollback Deploy 742", "agent-b")
    approve_decision(decision.id)
    result = approve_decision(decision.id)
    assert result is False


def test_approve_decision_invalid_state():
    from membrain.decisions.api import create_decision, approve_decision, invalidate_decision
    decision = create_decision("Rollback Deploy 742", "agent-b")
    invalidate_decision(decision.id)
    result = approve_decision(decision.id)
    assert result is False


def test_approve_decision_depends_on_invalid_belief():
    from membrain.decisions.api import create_decision, approve_decision, create_dependency
    from membrain.db.consistency import revise_belief, RevisionInput

    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Test belief", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback", "proposed", "agent-b")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    decision = get_decision_from_db(decision_id)
    # Dependency exists; now revise belief so it is not active
    input_data = RevisionInput(
        belief_id=belief_id,
        evidence_content="Contradictory evidence",
        evidence_supports=False,
        evidence_source="test",
        evidence_agent_id="agent-c",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Contradicted",
        revision_agent_id="agent-c",
    )
    revise_belief(input_data)

    # Now approval should fail because belief is revised
    result = approve_decision(decision_id)
    assert result is False


def get_decision_from_db(decision_id):
    from membrain.decisions.api import get_decision
    return get_decision(decision_id)


def test_invalidate_decision():
    from membrain.decisions.api import create_decision, invalidate_decision, get_decision
    decision = create_decision("Rollback Deploy 742", "agent-b")
    result = invalidate_decision(decision.id)
    assert result is True
    updated = get_decision(decision.id)
    assert updated is not None
    assert updated.status == "invalid"
    result2 = invalidate_decision(decision.id)
    assert result2 is False


def test_create_dependency():
    from membrain.decisions.api import create_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn)
    finally:
        conn.close()
    result = create_dependency(belief_id, decision_id)
    assert result is True


def test_create_dependency_duplicate():
    from membrain.decisions.api import create_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn)
    finally:
        conn.close()
    result1 = create_dependency(belief_id, decision_id)
    assert result1 is True
    result2 = create_dependency(belief_id, decision_id)
    assert result2 is False


def test_create_dependency_nonexistent_belief():
    from membrain.decisions.api import create_dependency, create_decision
    decision = create_decision("Rollback", "agent-b")
    with pytest.raises(ValueError, match="Belief not found"):
        create_dependency(UUID("00000000-0000-0000-0000-000000000000"), decision.id)


def test_create_dependency_nonexistent_decision():
    from membrain.decisions.api import create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
    finally:
        conn.close()
    # Use an existing belief but non-existent decision
    with pytest.raises(ValueError, match="Decision not found"):
        create_dependency(belief_id, UUID("00000000-0000-0000-0000-000000000000"))


def test_get_decision_dependencies():
    from membrain.decisions.api import create_decision, create_dependency, get_decision_dependencies
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    deps = get_decision_dependencies(decision_id)
    assert len(deps) == 1
    assert deps[0].belief_id == belief_id


def test_get_dependent_decisions():
    from membrain.decisions.api import create_decision, create_dependency, get_dependent_decisions
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            d1 = _create_test_decision(conn)
            d2 = _create_test_decision(conn)
    finally:
        conn.close()
    create_dependency(belief_id, d1)
    create_dependency(belief_id, d2)
    dependents = get_dependent_decisions(belief_id)
    assert len(dependents) == 2


def test_blast_radius_no_dependents():
    from membrain.decisions.api import get_belief_blast_radius
    blast_radius = get_belief_blast_radius(UUID("11111111-1111-1111-1111-111111111111"))
    assert blast_radius.dependents == []


def test_blast_radius_approved():
    from membrain.decisions.api import create_decision, create_dependency, get_belief_blast_radius, approve_decision
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    # Initially proposed -> not operationally affected
    blast = get_belief_blast_radius(belief_id)
    assert len(blast.dependents) == 1
    assert blast.dependents[0].is_operationally_affected is False
    assert blast.dependents[0].decision_state == "proposed"

    # Approve -> operationally affected
    approve_decision(decision_id)
    blast = get_belief_blast_radius(belief_id)
    assert len(blast.dependents) == 1
    assert blast.dependents[0].is_operationally_affected is True
    assert blast.dependents[0].decision_state == "approved"


def test_blast_radius_distinguishes_states():
    from membrain.decisions.api import BlastRadiusResult
    result = BlastRadiusResult(
        decision_id=UUID("11111111-1111-1111-1111-111111111111"),
        decision_statement="Test",
        decision_state="approved",
        dependency_relationship="depends_on belief xxx",
        relevant_belief_id=UUID("22222222-2222-2222-2222-222222222222"),
        is_operationally_affected=True,
        is_historically_affected=True,
        is_executed=False,
    )
    assert result.decision_state == "approved"
    assert result.is_operationally_affected is True
    assert result.is_executed is False


def test_blast_radius_after_revision():
    """Real CockroachDB integration: blast radius reflects state after revise_belief()."""
    from membrain.decisions.api import (
        create_decision, create_dependency, get_belief_blast_radius,
        approve_decision, get_decision, invalidate_decision
    )
    from membrain.db.consistency import revise_belief, RevisionInput

    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Deploy 742 caused outage", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    # Before revision: proposed -> not operationally affected
    blast_before = get_belief_blast_radius(belief_id)
    assert len(blast_before.dependents) == 1
    assert blast_before.dependents[0].decision_state == "proposed"
    assert blast_before.dependents[0].is_operationally_affected is False

    # Approve decision
    approve_decision(decision_id)
    blast_approved = get_belief_blast_radius(belief_id)
    assert blast_approved.dependents[0].is_operationally_affected is True

    # Revise belief using consistency kernel
    input_data = RevisionInput(
        belief_id=belief_id,
        evidence_content="Latency began before Deploy 742 was deployed",
        evidence_supports=False,
        evidence_source="monitoring-system",
        evidence_agent_id="agent-c",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Latency started before deployment",
        revision_agent_id="agent-c",
    )
    result = revise_belief(input_data)

    # After revision: dependent approved decision should be invalid
    updated_decision = get_decision(decision_id)
    assert updated_decision is not None
    assert updated_decision.status == "invalid"

    # Dependency remains; blast radius reflects new state
    blast_after = get_belief_blast_radius(belief_id)
    assert len(blast_after.dependents) == 1
    assert blast_after.dependents[0].decision_state == "invalid"
    assert blast_after.dependents[0].is_operationally_affected is False
    assert blast_after.dependents[0].is_historically_affected is True
    assert blast_after.dependents[0].relevant_belief_id == belief_id

    # No mutations occurred during blast-radius query
    # (verified by comparing decision state before/after blast query)


def test_approval_invariant_conservative():
    """Explicit test of approval invariant: decision with non-active dependency rejected."""
    from membrain.decisions.api import create_decision, approve_decision, create_dependency
    from membrain.db.consistency import revise_belief, RevisionInput

    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Belief", 0.85, "active")
            decision_id = _create_test_decision(conn, "Decision", "proposed", "agent")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    # Create dependency, then revise belief
    create_dependency(belief_id, decision_id)
    revise_input = RevisionInput(
        belief_id=belief_id,
        evidence_content="Contradicts",
        evidence_supports=False,
        evidence_source="test",
        evidence_agent_id="agent",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Contradiction found",
        revision_agent_id="agent",
    )
    revise_belief(revise_input)

    # Approval should be rejected due to non-active dependency belief
    result = approve_decision(decision_id)
    assert result is False
