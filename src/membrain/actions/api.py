from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from membrain.db.connection import get_connection
from membrain.actions._models import Action
from membrain.actions._exceptions import (
    ActionNotFoundError,
    ActionAlreadyExecutedError,
    ActionNotPendingError,
    DecisionNotFoundError,
    DecisionNotApprovedError,
    DependencyBeliefNotActiveError,
    BeliefNotFoundError,
    ActionExecutionTransactionError,
)


def _to_uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def create_action(decision_id: UUID, execution_ref: Optional[str] = None) -> Action:
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # Validate the decision exists so an action can never be created
                # against a nonexistent decision (the FK also enforces this).
                cur.execute("""
                    SELECT id
                    FROM decisions
                    WHERE id = %s
                """, (str(decision_id),))
                if cur.fetchone() is None:
                    raise DecisionNotFoundError(f"Decision not found: {decision_id}")

                cur.execute("""
                    INSERT INTO actions (decision_id, status, execution_ref)
                    VALUES (%s, 'pending', %s)
                    RETURNING id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                """, (str(decision_id), execution_ref))
                row = cur.fetchone()
                return Action(
                    id=_to_uuid(row[0]),
                    decision_id=_to_uuid(row[1]),
                    status=row[2],
                    execution_ref=row[3],
                    executed_at=str(row[4]) if row[4] else None,
                    created_at=str(row[5]) if row[5] else str(datetime.now()),
                    updated_at=str(row[6]) if row[6] else None,
                )
    finally:
        conn.close()


def get_action(action_id: UUID) -> Optional[Action]:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                FROM actions
                WHERE id = %s
            """, (str(action_id),))
            row = cur.fetchone()
            if row is None:
                return None
            return Action(
                id=_to_uuid(row[0]),
                decision_id=_to_uuid(row[1]),
                status=row[2],
                execution_ref=row[3],
                executed_at=str(row[4]) if row[4] else None,
                created_at=str(row[5]) if row[5] else str(datetime.now()),
                updated_at=str(row[6]) if row[6] else None,
            )
    finally:
        conn.close()


def list_actions(status: Optional[str] = None) -> List[Action]:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if status:
                cur.execute("""
                    SELECT id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                    FROM actions
                    WHERE status = %s
                    ORDER BY created_at DESC
                """, (status,))
            else:
                cur.execute("""
                    SELECT id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                    FROM actions
                    ORDER BY created_at DESC
                """)
            rows = cur.fetchall()
            return [
                Action(
                    id=_to_uuid(row[0]),
                    decision_id=_to_uuid(row[1]),
                    status=row[2],
                    execution_ref=row[3],
                    executed_at=str(row[4]) if row[4] else None,
                    created_at=str(row[5]) if row[5] else str(datetime.now()),
                    updated_at=str(row[6]) if row[6] else None,
                )
                for row in rows
            ]
    finally:
        conn.close()


def execute_action(action_id: UUID, execution_ref: Optional[str] = None) -> Action:
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # Lock/read action
                cur.execute("""
                    SELECT id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                    FROM actions
                    WHERE id = %s
                    FOR UPDATE
                """, (str(action_id),))
                row = cur.fetchone()
                if row is None:
                    raise ActionNotFoundError(f"Action not found: {action_id}")

                action_status = row[2]
                action_decision_id = _to_uuid(row[1])

                if action_status == "executed":
                    raise ActionAlreadyExecutedError(f"Action {action_id} is already executed")

                if action_status == "failed":
                    raise ActionNotPendingError(f"Action {action_id} is in failed state and cannot be executed")

                if action_status != "pending":
                    raise ActionNotPendingError(f"Action {action_id} is in '{action_status}' state, not 'pending'")

                # Lock/read the associated decision within this same transaction.
                # The guard must observe the canonical decision state that the
                # action transition is being serialized against.
                cur.execute("""
                    SELECT id, description, status, created_by_agent, created_at, updated_at
                    FROM decisions
                    WHERE id = %s
                    FOR UPDATE
                """, (str(action_decision_id),))
                decision_row = cur.fetchone()
                if decision_row is None:
                    raise DecisionNotFoundError(f"Decision not found: {action_decision_id}")

                decision_status = decision_row[2]
                if decision_status != "approved":
                    raise DecisionNotApprovedError(
                        f"Decision {action_decision_id} is not approved (status: '{decision_status}'); execution denied"
                    )

                # Find all dependency beliefs for this decision and verify active
                # Read directly inside this transaction
                cur.execute("""
                    SELECT dep.belief_id
                    FROM dependencies dep
                    WHERE dep.decision_id = %s
                """, (str(action_decision_id),))
                dependency_belief_ids = [_to_uuid(row[0]) for row in cur.fetchall()]

                for belief_id in dependency_belief_ids:
                    cur.execute("""
                        SELECT id, statement, confidence, status, version, embedding, created_at, updated_at
                        FROM beliefs
                        WHERE id = %s
                        FOR UPDATE
                    """, (str(belief_id),))
                    belief_row = cur.fetchone()
                    if belief_row is None:
                        raise BeliefNotFoundError(f"Belief not found: {belief_id}")
                    belief_status = belief_row[3]
                    if belief_status != "active":
                        raise DependencyBeliefNotActiveError(
                            f"Dependency belief {belief_id} is not active (status: '{belief_status}'); execution denied"
                        )

                # All checks passed: transition action to executed
                new_ref = execution_ref if execution_ref is not None else row[3]
                cur.execute("""
                    UPDATE actions
                    SET status = 'executed',
                        execution_ref = %s,
                        executed_at = now(),
                        updated_at = now()
                    WHERE id = %s
                    RETURNING id, decision_id, status, execution_ref, executed_at, created_at, updated_at
                """, (new_ref, str(action_id)))
                updated_row = cur.fetchone()
                return Action(
                    id=_to_uuid(updated_row[0]),
                    decision_id=_to_uuid(updated_row[1]),
                    status=updated_row[2],
                    execution_ref=updated_row[3],
                    executed_at=str(updated_row[4]) if updated_row[4] else None,
                    created_at=str(updated_row[5]) if updated_row[5] else str(datetime.now()),
                    updated_at=str(updated_row[6]) if updated_row[6] else None,
                )
    except (ActionNotFoundError, ActionAlreadyExecutedError, ActionNotPendingError,
            DecisionNotFoundError, DecisionNotApprovedError, DependencyBeliefNotActiveError,
            BeliefNotFoundError):
        # Re-raise domain errors; transaction rolls back on exception
        raise
    except Exception as exc:
        # Wrap unexpected DB errors
        raise ActionExecutionTransactionError(f"Transaction failure during execution: {exc}") from exc
    finally:
        conn.close()
