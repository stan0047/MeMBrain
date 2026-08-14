from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from uuid import UUID

import psycopg
from psycopg import sql

from membrain.db.connection import get_connection
from membrain.db.consistency import (
    get_belief as get_belief_from_consistency,
    get_decision as get_decision_from_consistency,
)
from membrain.decisions._models import (
    Decision,
    Dependency,
    BlastRadiusResult,
    BlastRadiusReport,
    BeliefGeneration,
)


def _to_uuid(value) -> UUID:
    """Convert a database row value to UUID, handling psycopg's UUID return type."""
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def create_decision(description: str, created_by_agent: str) -> Decision:
    """Create a new decision with status 'proposed'."""
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO decisions (description, status, created_by_agent)
                    VALUES (%s, 'proposed', %s)
                    RETURNING id, description, status, created_by_agent, created_at
                    """,
                    (description, created_by_agent),
                )
                row = cur.fetchone()
                decision_id = _to_uuid(row[0])
                return Decision(
                    id=decision_id,
                    description=row[1],
                    status=row[2],
                    created_by_agent=row[3],
                    created_at=row[4] if row[4] else str(datetime.now()),
                )
    finally:
        conn.close()


def get_decision(decision_id: UUID) -> Optional[Decision]:
    """Retrieve a decision by ID."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, description, status, created_by_agent, created_at
                FROM decisions
                WHERE id = %s
                """,
                (str(decision_id),),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return Decision(
                id=_to_uuid(row[0]),
                description=row[1],
                status=row[2],
                created_by_agent=row[3],
                created_at=row[4] if row[4] else str(datetime.now()),
            )
    finally:
        conn.close()


def list_decisions(status: Optional[str] = None) -> List[Decision]:
    """List decisions, optionally filtered by status."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if status:
                cur.execute(
                    """
                    SELECT id, description, status, created_by_agent, created_at
                    FROM decisions
                    WHERE status = %s
                    ORDER BY created_at DESC
                    """,
                    (status,),
                )
            else:
                cur.execute(
                    """
                    SELECT id, description, status, created_by_agent, created_at
                    FROM decisions
                    ORDER BY created_at DESC
                    """
                )
            rows = cur.fetchall()
            return [
                Decision(
                    id=_to_uuid(row[0]),
                    description=row[1],
                    status=row[2],
                    created_by_agent=row[3],
                    created_at=row[4] if row[4] else str(datetime.now()),
                )
                for row in rows
            ]
    finally:
        conn.close()


def approve_decision(decision_id: UUID) -> bool:
    """Approve a proposed decision.

    A decision can only be approved if none of its dependencies
    refer to a belief whose current status is not 'active'.

    This enforces the conservative invariant:
    "A decision cannot be approved if any of its dependencies refer
    to a belief whose current status is not active."
    """
    decision = get_decision(decision_id)
    if decision is None:
        raise ValueError(f"Decision not found: {decision_id}")
    if decision.status != "proposed":
        return False

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                # Check if any dependent beliefs are not active
                cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM dependencies dep
                    JOIN beliefs b ON b.id = dep.belief_id
                    WHERE dep.decision_id = %s
                      AND b.status <> 'active'
                    """,
                    (str(decision_id),),
                )
                non_active_count = cur.fetchone()[0]
                if non_active_count > 0:
                    return False

                # Approve the decision
                cur.execute(
                    """
                    UPDATE decisions
                    SET status = 'approved', updated_at = now()
                    WHERE id = %s
                      AND status = 'proposed'
                    RETURNING id, status
                    """,
                    (str(decision_id),),
                )
                row = cur.fetchone()
                return row is not None
    finally:
        conn.close()


def invalidate_decision(decision_id: UUID) -> bool:
    """Mark a decision as invalid."""
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE decisions
                    SET status = 'invalid', updated_at = now()
                    WHERE id = %s
                      AND status IN ('proposed', 'approved')
                    RETURNING id, status
                    """,
                    (str(decision_id),),
                )
                row = cur.fetchone()
                return row is not None
    finally:
        conn.close()


def create_dependency(belief_id: UUID, decision_id: UUID, dependency_type: str = "depends_on") -> bool:
    """Create a dependency linking a belief to a decision.

    Enforces database-level uniqueness via the composite primary key
    (belief_id, decision_id), preventing duplicate dependencies.

    Also validates that both the belief and decision exist before
    creating the dependency.
    """
    # Validate belief exists
    belief = get_belief_from_consistency(belief_id)
    if belief is None:
        raise ValueError(f"Belief not found: {belief_id}")

    # Validate decision exists
    decision = get_decision(decision_id)
    if decision is None:
        raise ValueError(f"Decision not found: {decision_id}")

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(
                        """
                        INSERT INTO dependencies (belief_id, decision_id, dependency_type)
                        VALUES (%s, %s, %s)
                        """,
                        (str(belief_id), str(decision_id), dependency_type),
                    )
                    return True
                except psycopg.IntegrityError:
                    # Duplicate dependency (composite PK violation)
                    return False
    finally:
        conn.close()


def get_decision_dependencies(decision_id: UUID) -> List[Dependency]:
    """Get all dependencies for a decision."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT belief_id, decision_id, dependency_type, created_at
                FROM dependencies
                WHERE decision_id = %s
            """, (str(decision_id),))
            rows = cur.fetchall()
            return [
                Dependency(
                    belief_id=_to_uuid(row[0]),
                    decision_id=_to_uuid(row[1]),
                    dependency_type=row[2] if row[2] else "depends_on",
                    created_at=row[3] if row[3] else str(datetime.now()),
                )
                for row in rows
            ]
    finally:
        conn.close()


def get_dependent_decisions(belief_id: UUID) -> List[Decision]:
    """Get all decisions that depend on a given belief."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT d.id, d.description, d.status, d.created_by_agent, d.created_at
                FROM dependencies dep
                JOIN decisions d ON d.id = dep.decision_id
                WHERE dep.belief_id = %s
            """, (str(belief_id),))
            rows = cur.fetchall()
            return [
                Decision(
                    id=_to_uuid(row[0]),
                    description=row[1],
                    status=row[2],
                    created_by_agent=row[3],
                    created_at=row[4] if row[4] else str(datetime.now()),
                )
                for row in rows
            ]
    finally:
        conn.close()


def _blast_radius_for_belief(conn, belief_id: UUID) -> List[BlastRadiusResult]:
    """Read-only dependents for a single belief (shared query core)."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                d.id,
                d.description,
                d.status,
                dep.belief_id
            FROM dependencies dep
            JOIN decisions d ON d.id = dep.decision_id
            WHERE dep.belief_id = %s
        """, (str(belief_id),))
        rows = cur.fetchall()

        results = []
        for row in rows:
            decision_id = _to_uuid(row[0])
            decision_status = row[2]
            belief_id_from_db = _to_uuid(row[3])

            is_operationally_affected = decision_status == "approved"
            is_historically_affected = decision_status in ("approved", "proposed", "invalid")
            is_executed = decision_status == "executed"

            results.append(
                BlastRadiusResult(
                    decision_id=decision_id,
                    decision_statement=row[1],
                    decision_state=decision_status,
                    dependency_relationship=f"depends_on belief {belief_id_from_db}",
                    relevant_belief_id=belief_id_from_db,
                    is_operationally_affected=is_operationally_affected,
                    is_historically_affected=is_historically_affected,
                    is_executed=is_executed,
                )
            )

        return results


def get_belief_blast_radius(belief_id: UUID) -> BlastRadiusReport:
    """Lifecycle-aware counterfactual blast radius query (read-only).

    Answers: "If belief B1 changed, which decisions across B1's full
    supersession lineage would be affected?"

    The report exposes B1's complete supersession lineage via
    get_superseding_generations (all generations B2, B3, ... deterministically
    ordered by created_at — never a single canonical generation) together with
    the decisions affected across the lineage. Each decision carries its own
    relevant_belief_id:

    - B1's dependents remain tagged with B1 (dependencies are never
      transferred to B2/B3).
    - A superseding generation's own dependents are reported independently,
      tagged with that generation.

    This is strictly read-only. It never invalidates decisions, never executes
    actions, and never mutates canonical state.

    Existing status semantics are preserved:
      approved  -> operationally affected
      proposed  -> logically affected
      invalid   -> historically affected
      executed  -> historical
    """
    belief = get_belief_from_consistency(belief_id)
    belief_status = belief["status"] if belief is not None else None

    superseding_generations = get_superseding_generations(belief_id)

    conn = get_connection()
    try:
        dependents = _blast_radius_for_belief(conn, belief_id)
        # Report each superseding generation's own dependents independently.
        for generation in superseding_generations:
            dependents.extend(_blast_radius_for_belief(conn, generation.belief_id))
    finally:
        conn.close()

    return BlastRadiusReport(
        belief_id=belief_id,
        belief_status=belief_status,
        superseding_generations=superseding_generations,
        dependents=dependents,
    )


def get_superseding_generations(belief_id: UUID) -> List[BeliefGeneration]:
    """Return all belief generations that supersede the given belief (read-only).

    Answers the belief-generation graph question:
        "What new generation(s) replaced belief B1?"

    This is the reverse of the stored lineage: it returns every belief whose
    `supersedes_belief_id` points at the given belief, ordered chronologically.
    A historical belief can have multiple superseding generations (Task 8B
    model); the entries with `status == 'active'` are the operationally current
    carriers of the claim.

    This is strictly read-only. It never transfers, mutates, or reinterprets
    B1's decision dependencies — the historical blast radius (see
    get_belief_blast_radius) remains attached to B1.

    Args:
        belief_id: The historical belief to look up superseders for.

    Returns:
        List of BeliefGeneration, ordered by created_at (oldest first).
        Empty list if the belief has not been superseded.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, statement, confidence, status, supersedes_belief_id, created_at
                FROM beliefs
                WHERE supersedes_belief_id = %s
                ORDER BY created_at ASC, id ASC
            """, (str(belief_id),))
            rows = cur.fetchall()
            return [
                BeliefGeneration(
                    belief_id=_to_uuid(row[0]),
                    statement=row[1],
                    confidence=float(row[2]),
                    status=row[3],
                    supersedes_belief_id=_to_uuid(row[4]),
                    created_at=str(row[5]) if row[5] else str(datetime.now()),
                )
                for row in rows
            ]
    finally:
        conn.close()
