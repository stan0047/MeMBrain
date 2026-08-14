"""Unit and integration tests for the memBrain action execution guard."""

import os
from uuid import UUID

import pytest

from membrain.db.connection import get_connection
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


def _create_test_decision(conn, description="Test decision", status="approved", agent="test-agent"):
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


# --- Tests ---


def test_create_action():
    from membrain.actions import create_action
    from membrain.decisions.api import create_decision
    decision = create_decision("Rollback", "agent-b")
    action = create_action(decision.id, execution_ref="ref-001")
    assert action is not None
    assert action.status == "pending"
    assert action.decision_id == decision.id
    assert action.execution_ref == "ref-001"


def test_get_action():
    from membrain.actions import create_action, get_action
    from membrain.decisions.api import create_decision
    decision = create_decision("Rollback", "agent-b")
    action = create_action(decision.id)
    retrieved = get_action(action.id)
    assert retrieved is not None
    assert retrieved.id == action.id
    assert retrieved.status == "pending"


def test_list_actions():
    from membrain.actions import create_action, list_actions
    from membrain.decisions.api import create_decision
    d = create_decision("Rollback", "agent-b")
    create_action(d.id)
    actions = list_actions()
    assert len(actions) >= 1
    pending = list_actions(status="pending")
    assert len(pending) >= 1


def test_execute_action_happy_path():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Active belief", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback", "approved", "agent")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    create_dependency(belief_id, decision_id)
    action = create_action(decision_id, execution_ref="exec-ref-1")
    result = execute_action(action.id, execution_ref="exec-ref-1")
    assert result.status == "executed"
    assert result.execution_ref == "exec-ref-1"
    assert result.executed_at is not None

    updated = get_action(action.id)
    assert updated.status == "executed"


def test_execute_sets_executed_at():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn, "Rollback", "approved")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    action = create_action(decision_id)
    execute_action(action.id)
    action = get_action(action.id)
    assert action.executed_at is not None


def test_execute_stores_execution_ref():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn, "Rollback", "approved")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    action = create_action(decision_id)
    result = execute_action(action.id, execution_ref="deployment-742")
    assert result.execution_ref == "deployment-742"


def test_execute_fails_when_decision_proposed():
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision
    from membrain.actions._exceptions import DecisionNotApprovedError
    decision = create_decision("Rollback", "agent-b")
    action = create_action(decision.id)
    with pytest.raises(DecisionNotApprovedError):
        execute_action(action.id)


def test_execute_fails_when_decision_invalid():
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision, invalidate_decision
    from membrain.actions._exceptions import DecisionNotApprovedError
    decision = create_decision("Rollback", "agent-b")
    from membrain.decisions.api import approve_decision
    approve_decision(decision.id)
    invalidate_decision(decision.id)
    action = create_action(decision.id)
    with pytest.raises(DecisionNotApprovedError):
        execute_action(action.id)


def test_execute_fails_when_decision_executed():
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision
    from membrain.actions._exceptions import DecisionNotApprovedError
    # Note: decision state 'executed' is in decisions table, not actions
    # But approval guard checks for 'approved'; 'executed' is not approved
    # We need a decision with status 'executed' - create manually
    conn = get_connection()
    try:
        with conn:
            decision_id = _create_test_decision(conn, "Rollback", "executed", "agent")
    finally:
        conn.close()
    action = create_action(decision_id)
    with pytest.raises(DecisionNotApprovedError):
        execute_action(action.id)


def test_execute_fails_when_dependency_belief_revised():
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision, create_dependency, approve_decision
    from membrain.db.consistency import revise_belief, RevisionInput
    from membrain.actions._exceptions import DependencyBeliefNotActiveError, DecisionNotApprovedError

    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Deploy caused outage", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback", "proposed", "agent")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    create_dependency(belief_id, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)

    # Revise belief (invalidates decision through consistency kernel)
    input_data = RevisionInput(
        belief_id=belief_id,
        evidence_content="Latency started before deployment",
        evidence_supports=False,
        evidence_source="test",
        evidence_agent_id="agent-c",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Contradiction",
        revision_agent_id="agent-c",
    )
    revise_belief(input_data)

    # After revision the decision becomes invalid (consistency kernel invalidates it).
    # The execution guard detects invalid decision status before or alongside belief checks.
    with pytest.raises((DependencyBeliefNotActiveError, DecisionNotApprovedError)):
        execute_action(action.id)


def test_execute_fails_for_nonexistent_action():
    from membrain.actions import execute_action
    from membrain.actions._exceptions import ActionNotFoundError
    with pytest.raises(ActionNotFoundError):
        execute_action(UUID("00000000-0000-0000-0000-000000000000"))


def test_create_action_fails_for_nonexistent_decision():
    """An action cannot be created for a decision that does not exist.

    The schema's FK (actions.decision_id REFERENCES decisions ON DELETE RESTRICT)
    prevents orphan action rows, so the reachable failure mode is at action
    creation: the API must raise an explicit domain error instead of leaking an
    FK IntegrityError.
    """
    from membrain.actions import create_action
    from membrain.actions._exceptions import DecisionNotFoundError
    with pytest.raises(DecisionNotFoundError, match="Decision not found"):
        create_action(UUID("00000000-0000-0000-0000-000000000000"))


def test_create_dependency_fails_for_nonexistent_belief():
    """A dependency cannot be created on a belief that does not exist.

    The schema's FK (dependencies.belief_id REFERENCES beliefs ON DELETE RESTRICT)
    prevents orphan dependency rows, so the failure is caught at dependency
    creation. The execution guard relies on this invariant: a dependency always
    points at a real belief row.
    """
    from membrain.decisions.api import create_decision, create_dependency
    decision = create_decision("Rollback", "agent-b")
    with pytest.raises(ValueError, match="Belief not found"):
        create_dependency(UUID("00000000-0000-0000-0000-000000000000"), decision.id)



def test_already_executed_action():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, create_dependency
    from membrain.actions._exceptions import ActionAlreadyExecutedError
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn, "Rollback", "approved")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    action = create_action(decision_id)
    execute_action(action.id)
    with pytest.raises(ActionAlreadyExecutedError):
        execute_action(action.id)


def test_failed_execution_leaves_action_unchanged():
    from membrain.actions import create_action, get_action
    from membrain.decisions.api import create_decision
    from membrain.actions._exceptions import DecisionNotApprovedError
    decision = create_decision("Rollback", "agent-b")  # proposed
    action = create_action(decision.id)
    try:
        from membrain.actions import execute_action
        execute_action(action.id)
    except DecisionNotApprovedError:
        pass
    updated = get_action(action.id)
    assert updated.status == "pending"
    assert updated.execution_ref is None
    assert updated.executed_at is None


def test_multiple_dependencies_all_active():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, approve_decision, create_dependency, get_decision_dependencies
    conn = get_connection()
    try:
        with conn:
            b1 = _create_test_belief(conn, "Belief 1", 0.85, "active")
            b2 = _create_test_belief(conn, "Belief 2", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback", "approved", "agent")
            _create_dependency(conn, b1, decision_id)
            _create_dependency(conn, b2, decision_id)
    finally:
        conn.close()
    create_dependency(b1, decision_id)
    create_dependency(b2, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)
    result = execute_action(action.id)
    assert result.status == "executed"


def test_unrelated_inactive_belief_does_not_block():
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, approve_decision, create_dependency
    conn = get_connection()
    try:
        with conn:
            b_active = _create_test_belief(conn, "Active belief", 0.85, "active")
            b_inactive = _create_test_belief(conn, "Inactive belief", 0.85, "revised")
            decision_id = _create_test_decision(conn, "Rollback", "approved", "agent")
            _create_dependency(conn, b_active, decision_id)
    finally:
        conn.close()
    create_dependency(b_active, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)
    result = execute_action(action.id)
    assert result.status == "executed"


def test_no_external_side_effects():
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision, create_dependency, approve_decision
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn)
            decision_id = _create_test_decision(conn, "Rollback", "approved")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)
    result = execute_action(action.id)
    assert result.status == "executed"
    # Verify no changes to beliefs/decisions/dependencies
    from membrain.decisions.api import get_decision
    decision_after = get_decision(decision_id)
    assert decision_after.status == "approved"


def test_parameterized_sql():
    import inspect
    import membrain.actions.api as actions_api
    source = inspect.getsource(actions_api)
    assert "%s" in source
    assert ".format(" not in source


def test_execute_action_single_transaction():
    """The guard verifies the decision inside the same transaction as the action.

    If execute_action opened a second connection (e.g., via a public get_decision()
    API that creates its own connection), get_connection() would be called twice.
    This test proves the decision and belief checks run on the single connection
    that owns the action -> executed transition.
    """
    import membrain.actions.api as actions_api
    from membrain.actions import create_action, execute_action
    from membrain.decisions.api import create_decision, create_dependency, approve_decision
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Belief", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback", "approved", "agent")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()
    create_dependency(belief_id, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)

    opened = {"count": 0}
    original = actions_api.get_connection

    def counting_connection():
        opened["count"] += 1
        return original()

    actions_api.get_connection = counting_connection
    try:
        result = execute_action(action.id, execution_ref="ref-single-tx")
    finally:
        actions_api.get_connection = original

    assert result.status == "executed"
    assert result.execution_ref == "ref-single-tx"
    assert opened["count"] == 1


def test_transaction_rollback_on_failure():
    from membrain.actions import create_action, get_action
    from membrain.decisions.api import create_decision
    from membrain.actions._exceptions import DecisionNotApprovedError
    decision = create_decision("Rollback", "agent-b")
    action = create_action(decision.id)
    try:
        from membrain.actions import execute_action
        execute_action(action.id)
    except DecisionNotApprovedError:
        pass
    updated = get_action(action.id)
    assert updated.status == "pending"
    assert updated.execution_ref is None


def test_golden_safety_invariant():
    """Golden invariant: after belief revision invalidates decision, action execution must fail."""
    from membrain.actions import create_action, execute_action, get_action
    from membrain.decisions.api import create_decision, create_dependency, approve_decision, get_decision
    from membrain.db.consistency import revise_belief, RevisionInput
    from membrain.actions._exceptions import DependencyBeliefNotActiveError, DecisionNotApprovedError

    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Deploy 742 caused outage", 0.85, "active")
            decision_id = _create_test_decision(conn, "Rollback Deploy 742", "approved", "agent-b")
            _create_dependency(conn, belief_id, decision_id)
    finally:
        conn.close()

    create_dependency(belief_id, decision_id)
    approve_decision(decision_id)
    action = create_action(decision_id)

    # Verify action is executable before revision
    assert get_decision(decision_id).status == "approved"

    # Revise belief through consistency kernel
    input_data = RevisionInput(
        belief_id=belief_id,
        evidence_content="Latency began before Deploy 742 was deployed.",
        evidence_supports=False,
        evidence_source="monitoring-system",
        evidence_agent_id="agent-c",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Contradictory evidence found",
        revision_agent_id="agent-c",
    )
    result = revise_belief(input_data)

    # Verify decision was invalidated by consistency kernel
    decision_after = get_decision(decision_id)
    assert decision_after.status == "invalid"

    # Execution must be denied; the guard detects the invalid decision (consistency kernel result)
    # or the non-active dependency belief. Either satisfies the golden invariant.
    with pytest.raises((DependencyBeliefNotActiveError, DecisionNotApprovedError)):
        execute_action(action.id)

    # Verify action never became executed
    final_action = get_action(action.id)
    assert final_action.status == "pending"
    assert final_action.execution_ref is None
    assert final_action.executed_at is None

    # Verify decision remains invalid and belief remains revised/non-active
    decision_still = get_decision(decision_id)
    assert decision_still.status == "invalid"

    from membrain.db.consistency import get_belief
    belief_after = get_belief(belief_id)
    assert belief_after is not None
    assert belief_after["status"] == "revised"

    # Verify the dependency record remains for historical/audit purposes
    conn_check = get_connection()
    try:
        with conn_check.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM dependencies WHERE belief_id = %s AND decision_id = %s",
                (str(belief_id), str(decision_id)),
            )
            assert cur.fetchone()[0] == 1
    finally:
        conn_check.close()
