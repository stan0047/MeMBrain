import os
import time
import threading
from dataclasses import dataclass, field
from typing import Optional 
from uuid import UUID 

import psycopg 
from psycopg import sql

from membrain.db.connection import get_connection

# Test hook for concurrency testing
_test_hook_after_select_for_update = None
_test_hook_lock = threading.Lock()


def _set_test_hook_after_select_for_update(hook):
    """Set a test hook to be called after SELECT FOR UPDATE.
    
    This is ONLY for testing concurrency scenarios.
    """
    global _test_hook_after_select_for_update
    with _test_hook_lock:
        _test_hook_after_select_for_update = hook


def _clear_test_hook_after_select_for_update():
    """Clear the test hook."""
    global _test_hook_after_select_for_update
    with _test_hook_lock:
        _test_hook_after_select_for_update = None
    
@dataclass
class RevisionInput:
    """Input data for a belief revision operation."""
    belief_id: UUID 
    evidence_content: str
    evidence_supports: bool 
    evidence_source: str
    evidence_agent_id: str 
    new_confidence: float 
    new_status: str 
    revision_reason: str
    revision_agent_id: str


@dataclass
class RevisionResult:
    """Result of a successful belief revision."""
    belief_id: UUID
    evidence_id: UUID
    revision_id: UUID
    previous_confidence: float
    previous_status: str
    new_confidence: float
    new_status: str
    invalidated_decisions: list[UUID]
    reconsideration_decisions: list[UUID] = field(default_factory=list)


class ConcurrencyError(Exception):
    """Raised when max retries exceeded due to serialization conflicts."""
    pass


class ValidationError(Exception):
    """Raised when input validation fails."""
    pass


def _validate_revision_input(input_data: RevisionInput) -> None:
    """Validate revision input data."""
    if not (0.0 <= input_data.new_confidence <= 1.0):
        raise ValidationError(f"new_confidence must be between 0.0 and 1.0, got {input_data.new_confidence}")
    if input_data.new_status not in ("active", "revised"):
        raise ValidationError(f"new_status must be 'active' or 'revised', got {input_data.new_status}")
    if not input_data.revision_reason.strip():
        raise ValidationError("revision_reason cannot be empty")
    if not input_data.evidence_content.strip():
        raise ValidationError("evidence_content cannot be empty")


def _execute_revision_transaction(conn, input_data: RevisionInput) -> RevisionResult:
    """
    Execute the core revision transaction.
    
    This function assumes it's running inside a transaction that has already begun.
    It performs all the state changes atomically.
    """
    with conn.cursor() as cur:
        # Test hook for concurrency testing - called BEFORE SELECT FOR UPDATE
        global _test_hook_after_select_for_update
        with _test_hook_lock:
            hook = _test_hook_after_select_for_update
        if hook:
            hook()
        
        # 1. Read/lock the target belief's current state
        cur.execute("""
            SELECT id, confidence, status, version
            FROM beliefs
            WHERE id = %s
            FOR UPDATE
        """, (str(input_data.belief_id),))
        
        belief_row = cur.fetchone()
        if belief_row is None:
            raise ValidationError(f"Belief not found: {input_data.belief_id}")
        
        belief_id, previous_confidence, previous_status, previous_version = belief_row
        
        # 2. Insert the new evidence
        cur.execute("""
            INSERT INTO evidence (belief_id, content, supports, source, agent_id)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
        """, (
            str(input_data.belief_id),
            input_data.evidence_content,
            input_data.evidence_supports,
            input_data.evidence_source,
            input_data.evidence_agent_id
        ))
        evidence_id = cur.fetchone()[0]
        
        # 3. Update the belief's canonical state
        new_version = previous_version + 1
        cur.execute("""
            UPDATE beliefs
            SET confidence = %s, status = %s, version = %s, updated_at = now()
            WHERE id = %s
        """, (
            input_data.new_confidence,
            input_data.new_status,
            new_version,
            str(input_data.belief_id)
        ))
        
        # 4. Insert belief_revisions history
        cur.execute("""
            INSERT INTO belief_revisions (
                belief_id, evidence_id, previous_confidence, new_confidence,
                previous_status, new_status, reason, agent_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """, (
            str(input_data.belief_id),
            evidence_id,
            previous_confidence,
            input_data.new_confidence,
            previous_status,
            input_data.new_status,
            input_data.revision_reason,
            input_data.revision_agent_id
        ))
        revision_id = cur.fetchone()[0]
        
        invalidated_decisions = []
        reconsideration_decisions = []

        should_reconsider_invalid_decisions = (
            input_data.evidence_supports
            and input_data.new_status == "active"
            and input_data.new_confidence > previous_confidence
        )

        if should_reconsider_invalid_decisions:
            # Supporting evidence can make previously invalid decisions worth revisiting,
            # but it must not silently restore them to approved/actionable.
            cur.execute("""
                INSERT INTO decision_reconsiderations (
                    decision_id, belief_id, revision_id, reason, status
                )
                SELECT d.id, %s, %s, %s, 'open'
                FROM decisions d
                JOIN dependencies dep ON dep.decision_id = d.id
                WHERE dep.belief_id = %s
                  AND d.status = 'invalid'
                  AND NOT EXISTS (
                      SELECT 1
                      FROM decision_reconsiderations dr
                      WHERE dr.decision_id = d.id
                        AND dr.belief_id = %s
                        AND dr.status = 'open'
                  )
                RETURNING decision_id
            """, (
                str(input_data.belief_id),
                revision_id,
                input_data.revision_reason,
                str(input_data.belief_id),
                str(input_data.belief_id),
            ))
            reconsideration_decisions = [row[0] for row in cur.fetchall()]
        else:
            # Contradictory evidence invalidates decisions that are currently actionable.
            cur.execute("""
                UPDATE decisions d
                SET status = 'invalid', updated_at = now()
                WHERE d.id IN (
                    SELECT dep.decision_id
                    FROM dependencies dep
                    WHERE dep.belief_id = %s
                )
                AND d.status = 'approved'
                RETURNING d.id
            """, (str(input_data.belief_id),))
            invalidated_decisions = [row[0] for row in cur.fetchall()]
        
        return RevisionResult(
            belief_id=belief_id,
            evidence_id=evidence_id,
            revision_id=revision_id,
            previous_confidence=previous_confidence,
            previous_status=previous_status,
            new_confidence=input_data.new_confidence,
            new_status=input_data.new_status,
            invalidated_decisions=invalidated_decisions,
            reconsideration_decisions=reconsideration_decisions
        )


def revise_belief(
    input_data: RevisionInput,
    max_retries: int = 3,
    base_backoff: float = 0.1
) -> RevisionResult:
    """
    Atomically revise a belief with all associated state changes.
    
    This function implements the core memBrain consistency kernel:
    - Records new evidence
    - Updates belief canonical state (confidence, status, version)
    - Records revision history
    - Invalidates dependent decisions
    
    All operations happen in a single CockroachDB transaction with
    automatic retry on serialization failures (SQLSTATE 40001).
    
    Args:
        input_data: RevisionInput containing all revision parameters
        max_retries: Maximum number of retry attempts for serialization failures
        base_backoff: Base backoff time in seconds (exponential backoff applied)
    
    Returns:
        RevisionResult with details of the committed revision
    
    Raises:
        ValidationError: If input data is invalid or belief not found
        ConcurrencyError: If max retries exceeded due to serialization conflicts
        psycopg.OperationalError: For other database errors
    """
    _validate_revision_input(input_data)
    
    for attempt in range(max_retries + 1):
        conn = get_connection()
        try:
            with conn:
                # Use the advanced client-side transaction retry protocol
                # as documented by CockroachDB
                with conn.cursor() as cur:
                    cur.execute("SAVEPOINT cockroach_restart")
                
                result = _execute_revision_transaction(conn, input_data)
                
                with conn.cursor() as cur:
                    cur.execute("RELEASE SAVEPOINT cockroach_restart")
                
                return result
                
        except psycopg.OperationalError as e:
            conn.rollback()
            
            # Check for serialization failure (SQLSTATE 40001)
            if e.sqlstate == "40001" and attempt < max_retries:
                # Exponential backoff before retry
                sleep_time = base_backoff * (2 ** attempt)
                time.sleep(sleep_time)
                # Fresh transaction will re-read canonical state on next iteration
                continue
            raise
        finally:
            conn.close()
    
    # Should not reach here due to loop structure, but safety net
    raise ConcurrencyError(f"Max retries ({max_retries}) exceeded for belief revision")


def get_belief(belief_id: UUID) -> Optional[dict]:
    """Retrieve a belief by ID."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, statement, confidence, status, version, embedding, created_at, updated_at
                FROM beliefs
                WHERE id = %s
            """, (str(belief_id),))
            row = cur.fetchone()
            if row is None:
                return None
            return {
                "id": row[0],
                "statement": row[1],
                "confidence": row[2],
                "status": row[3],
                "version": row[4],
                "embedding": row[5],
                "created_at": row[6],
                "updated_at": row[7]
            }
    finally:
        conn.close()


def get_decision(decision_id: UUID) -> Optional[dict]:
    """Retrieve a decision by ID."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, description, status, created_by_agent, created_at, updated_at
                FROM decisions
                WHERE id = %s
            """, (str(decision_id),))
            row = cur.fetchone()
            if row is None:
                return None
            return {
                "id": row[0],
                "description": row[1],
                "status": row[2],
                "created_by_agent": row[3],
                "created_at": row[4],
                "updated_at": row[5]
            }
    finally:
        conn.close()


def get_dependencies_for_belief(belief_id: UUID) -> list[UUID]:
    """Get all decision IDs that depend on a belief."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT decision_id FROM dependencies WHERE belief_id = %s
            """, (str(belief_id),))
            return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


def get_open_reconsiderations_for_belief(belief_id: UUID) -> list[dict]:
    """Get open reconsideration records for decisions depending on a belief."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, decision_id, belief_id, revision_id, reason, status, created_at, resolved_at
                FROM decision_reconsiderations
                WHERE belief_id = %s AND status = 'open'
                ORDER BY created_at
            """, (str(belief_id),))
            return [
                {
                    "id": row[0],
                    "decision_id": row[1],
                    "belief_id": row[2],
                    "revision_id": row[3],
                    "reason": row[4],
                    "status": row[5],
                    "created_at": row[6],
                    "resolved_at": row[7],
                }
                for row in cur.fetchall()
            ]
    finally:
        conn.close()
