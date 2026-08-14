import os
import time
import threading
from dataclasses import dataclass
from typing import Optional 
from uuid import UUID 

import psycopg 
from psycopg import sql

from membrain.db.connection import get_connection
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    create_embedding_provider,
)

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


@dataclass
class EstablishmentInput:
    """Input data for establishing a new belief generation.

    A new generation (B2) supersedes a historical revised belief (B1) rather
    than resurrecting it. See technical design §8.
    """
    supersedes_belief_id: UUID
    statement: str
    evidence_content: str
    evidence_source: str
    evidence_agent_id: str
    agent_id: str


@dataclass
class EstablishmentResult:
    """Result of establishing a new belief generation."""
    belief_id: UUID
    supersedes_belief_id: UUID
    evidence_id: UUID
    confidence: float
    status: str


class ConcurrencyError(Exception):
    """Raised when max retries exceeded due to serialization conflicts."""
    pass


class ValidationError(Exception):
    """Raised when input validation fails."""
    pass


# Deterministic establishment policy (technical design §8.3)
ESTABLISHMENT_NEW_CONFIDENCE = 0.85
ESTABLISHMENT_NEW_STATUS = "active"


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

        # Reactivation prohibition (technical design §8.7):
        # A historical/revised belief must never become operationally active
        # through revise_belief(). The only route to a new active state is the
        # explicit generation operation (establish_belief_generation).
        if previous_status == "revised" and input_data.new_status == "active":
            raise ValidationError(
                "A revised belief cannot be reactivated via revise_belief(); "
                "use establish_belief_generation() to create a new active generation"
            )
        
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

        if not input_data.evidence_supports:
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


def _validate_establishment_input(input_data: EstablishmentInput) -> None:
    """Validate establishment input data."""
    if not input_data.statement.strip():
        raise ValidationError("statement cannot be empty")
    if not input_data.evidence_content.strip():
        raise ValidationError("evidence_content cannot be empty")
    if not input_data.evidence_source.strip():
        raise ValidationError("evidence_source cannot be empty")
    if not input_data.evidence_agent_id.strip():
        raise ValidationError("evidence_agent_id cannot be empty")
    if not input_data.agent_id.strip():
        raise ValidationError("agent_id cannot be empty")


def _execute_establishment_transaction(
    conn,
    input_data: EstablishmentInput,
    embedding_literal: str,
) -> EstablishmentResult:
    """
    Execute the core establishment transaction.

    Establishes a new active belief generation B2 that supersedes the
    historical revised belief B1. B1 is never mutated:
    - B1 remains 'revised' with its revision history and evidence intact.
    - B2 is inserted as 'active' with the deterministic establishment confidence.
    - The supporting evidence E2 is attached to B2 with supports = true.
    - No belief_revisions row is written: no belief changes status.

    This function assumes it's running inside a transaction that has already begun.
    """
    with conn.cursor() as cur:
        # Test hook for concurrency testing - called BEFORE SELECT FOR UPDATE
        global _test_hook_after_select_for_update
        with _test_hook_lock:
            hook = _test_hook_after_select_for_update
        if hook:
            hook()

        # 1. Lock/read the historical source belief (B1). The row lock serializes
        #    concurrent establishments of generations superseding the same B1.
        cur.execute("""
            SELECT id, statement, confidence, status, version
            FROM beliefs
            WHERE id = %s
            FOR UPDATE
        """, (str(input_data.supersedes_belief_id),))

        source_row = cur.fetchone()
        if source_row is None:
            raise ValidationError(f"Belief not found: {input_data.supersedes_belief_id}")

        source_status = source_row[3]
        # 2. The source must be historical/revised. A new generation supersedes a
        #    revised belief; it must not be established from an active belief.
        if source_status != "revised":
            raise ValidationError(
                f"Cannot establish a new generation from belief {input_data.supersedes_belief_id} "
                f"with status '{source_status}'; expected 'revised'"
            )

        # 3. Insert the new active generation (B2). B1 is never reactivated.
        cur.execute("""
            INSERT INTO beliefs (statement, confidence, status, version, embedding, supersedes_belief_id)
            VALUES (%s, %s, 'active', 1, %s::vector, %s)
            RETURNING id
        """, (
            input_data.statement,
            ESTABLISHMENT_NEW_CONFIDENCE,
            embedding_literal,
            str(input_data.supersedes_belief_id),
        ))
        belief_id = cur.fetchone()[0]

        # 4. Record the supporting evidence attached to the new generation (E2).
        cur.execute("""
            INSERT INTO evidence (belief_id, content, supports, source, agent_id)
            VALUES (%s, %s, TRUE, %s, %s)
            RETURNING id
        """, (
            str(belief_id),
            input_data.evidence_content,
            input_data.evidence_source,
            input_data.evidence_agent_id,
        ))
        evidence_id = cur.fetchone()[0]

        return EstablishmentResult(
            belief_id=belief_id,
            supersedes_belief_id=input_data.supersedes_belief_id,
            evidence_id=evidence_id,
            confidence=ESTABLISHMENT_NEW_CONFIDENCE,
            status="active",
        )


def establish_belief_generation(
    input_data: EstablishmentInput,
    embedding_provider: Optional[EmbeddingProvider] = None,
    max_retries: int = 3,
    base_backoff: float = 0.1,
) -> EstablishmentResult:
    """
    Atomically establish a new active belief generation from supporting evidence.

    Implements technical design §8 (Belief Lifecycle: Establishment and Supersession).
    A revised belief B1 is never reactivated in place. Instead a new active belief
    B2 is inserted that supersedes B1:

    - B2.status = 'active', B2.confidence = ESTABLISHMENT_NEW_CONFIDENCE (0.85).
    - B2.supersedes_belief_id = B1 (explicit provenance/lineage).
    - The supporting evidence E2 is attached to B2 with supports = true.
    - B1 remains 'revised' with its revision history, evidence, and invalidated
      decisions untouched. Decisions are never re-approved and actions are never
      unblocked by establishment.

    The embedding for B2 is generated from the statement before the transaction
    opens, using the project's EmbeddingProvider, so B2 is operationally
    retrievable. Embedding generation is a deterministic function of the statement
    and is not repeated on retry.

    Args:
        input_data: EstablishmentInput describing the new generation and its
            provenance to the historical belief.
        embedding_provider: Optional EmbeddingProvider used to embed the new
            generation statement. Defaults to create_embedding_provider().
        max_retries: Maximum number of retry attempts for serialization failures.
        base_backoff: Base backoff time in seconds (exponential backoff applied).

    Returns:
        EstablishmentResult with the new generation's metadata.

    Raises:
        ValidationError: If input data is invalid, the source belief is missing,
            or the source belief is not in 'revised' state.
        ConcurrencyError: If max retries exceeded due to serialization conflicts.
        psycopg.OperationalError: For other database errors.
    """
    _validate_establishment_input(input_data)

    provider = embedding_provider if embedding_provider is not None else create_embedding_provider()
    try:
        embedding_result = provider.embed(input_data.statement)
    except EmbeddingProviderError as e:
        raise ValidationError(
            f"Cannot establish a new generation: embedding generation failed for statement: {e}"
        ) from e
    embedding_literal = "[" + ",".join(str(x) for x in embedding_result.vector) + "]"

    for attempt in range(max_retries + 1):
        conn = get_connection()
        try:
            with conn:
                # Use the advanced client-side transaction retry protocol
                # as documented by CockroachDB
                with conn.cursor() as cur:
                    cur.execute("SAVEPOINT cockroach_restart")

                result = _execute_establishment_transaction(conn, input_data, embedding_literal)

                with conn.cursor() as cur:
                    cur.execute("RELEASE SAVEPOINT cockroach_restart")

                return result

        except psycopg.OperationalError as e:
            conn.rollback()

            # Check for serialization failure (SQLSTATE 40001)
            if e.sqlstate == "40001" and attempt < max_retries:
                sleep_time = base_backoff * (2 ** attempt)
                time.sleep(sleep_time)
                # Fresh transaction will re-read canonical state on next iteration
                continue
            raise
        finally:
            conn.close()

    # Should not reach here due to loop structure, but safety net
    raise ConcurrencyError(f"Max retries ({max_retries}) exceeded for belief generation establishment")


def get_belief(belief_id: UUID) -> Optional[dict]:
    """Retrieve a belief by ID."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, statement, confidence, status, version, embedding, supersedes_belief_id, created_at, updated_at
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
                "supersedes_belief_id": row[6],
                "created_at": row[7],
                "updated_at": row[8]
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


