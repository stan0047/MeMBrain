"""Integration tests for belief generation / supersession (Task 8B).

Covers technical design §8 (Belief Lifecycle: Establishment and Supersession):
- New active generation instead of reactivation in place.
- Deterministic establishment confidence = 0.85.
- Explicit supersession/provenance (B2.supersedes_belief_id = B1).
- Supporting evidence attached to the new generation.
- Decision/action safety and the golden end-to-end invariant.
- Reactivation prohibition in revise_belief().
"""

import os
import threading
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from membrain.db.connection import get_connection
from membrain.db.migrations import run_migrations
from membrain.db.consistency import (
    ESTABLISHMENT_NEW_CONFIDENCE,
    ESTABLISHMENT_NEW_STATUS,
    EstablishmentInput,
    ValidationError,
    establish_belief_generation,
    get_belief,
    get_decision,
    revise_belief,
    RevisionInput,
)
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingResult,
    EXPECTED_EMBEDDING_DIMENSION,
)


@pytest.fixture(scope="module")
def db_available():
    """Check if DATABASE_URL is configured."""
    return os.getenv("DATABASE_URL") is not None


@pytest.fixture(scope="module")
def migrated_db(db_available):
    """Ensure migrations are applied before running tests."""
    if not db_available:
        pytest.skip("DATABASE_URL not configured")
    run_migrations()
    yield


def _create_test_belief(conn, statement="Test belief", confidence=0.85, status="active", embedding=None):
    """Helper to create a test belief."""
    with conn.cursor() as cur:
        if embedding is None:
            embedding = "[" + ",".join(["0.1"] * EXPECTED_EMBEDDING_DIMENSION) + "]"
        cur.execute("""
            INSERT INTO beliefs (statement, confidence, status, embedding)
            VALUES (%s, %s, %s, %s::vector)
            RETURNING id
        """, (statement, confidence, status, embedding))
        return cur.fetchone()[0]


def _create_test_decision(conn, description="Test decision", status="proposed", agent="test-agent"):
    """Helper to create a test decision."""
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO decisions (description, status, created_by_agent)
            VALUES (%s, %s, %s)
            RETURNING id
        """, (description, status, agent))
        return cur.fetchone()[0]


def _create_dependency(conn, belief_id, decision_id):
    """Helper to create a dependency."""
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO dependencies (belief_id, decision_id)
            VALUES (%s, %s)
        """, (str(belief_id), str(decision_id)))


def _create_test_action(conn, decision_id):
    """Helper to create a pending action."""
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO actions (decision_id, status)
            VALUES (%s, 'pending')
            RETURNING id
        """, (str(decision_id),))
        return cur.fetchone()[0]


def _mock_embedding_provider(value=0.7):
    """Create a mock EmbeddingProvider returning deterministic non-zero 1024-dim vectors."""
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=[value] * EXPECTED_EMBEDDING_DIMENSION,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


def _distinctive_embedding_provider():
    """Create a mock provider with an alternating-sign vector (orthogonal to all constants).

    Constant mock vectors are parallel, so accumulated active test beliefs all score
    similarity 1.0 and retrieval ordering is nondeterministic. The golden test uses
    an alternating-sign vector so B2 deterministically ranks first.
    """
    vector = [0.7 if i % 2 == 0 else -0.7 for i in range(EXPECTED_EMBEDDING_DIMENSION)]
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=vector,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


def _revise(conn, belief_id, evidence="Contradictory evidence", agent="agent-c"):
    """Revise an active belief through the consistency kernel."""
    input_data = RevisionInput(
        belief_id=belief_id,
        evidence_content=evidence,
        evidence_supports=False,
        evidence_source="monitoring-system",
        evidence_agent_id=agent,
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Confirmed contradiction",
        revision_agent_id=agent,
    )
    return revise_belief(input_data)


@pytest.mark.integration
def test_establish_generation_from_revised_belief(migrated_db):
    """TEST 1-7 — Establish a new generation from a revised belief.

    Verifies:
    - New generation is active.
    - New generation confidence = ESTABLISHMENT_NEW_CONFIDENCE (0.85).
    - Old belief remains revised.
    - Old belief remains historically queryable.
    - Supersession/provenance is recorded (B2.supersedes_belief_id = B1).
    - Supporting evidence is correctly associated with B2.
    """
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused the outage", 0.85, "active")

        # 1. Contradict and revise B1 through the consistency kernel
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")
        b1_before = get_belief(b1_id)
        assert b1_before["status"] == "revised"
        assert b1_before["confidence"] == 0.15

        # 2. Later supporting evidence establishes the new generation B2
        input_data = EstablishmentInput(
            supersedes_belief_id=b1_id,
            statement="Deploy 742 contributed to the outage",
            evidence_content="Post-deploy metrics confirm correlation with Deploy 742",
            evidence_source="monitoring-system",
            evidence_agent_id="agent-e",
            agent_id="agent-e",
        )
        result = establish_belief_generation(input_data, embedding_provider=_mock_embedding_provider(0.7))

        assert result.supersedes_belief_id == b1_id
        assert result.confidence == ESTABLISHMENT_NEW_CONFIDENCE
        assert result.status == ESTABLISHMENT_NEW_STATUS

        # 3. Verify database state of B2
        b2 = get_belief(result.belief_id)
        assert b2 is not None
        assert b2["status"] == "active"
        assert b2["confidence"] == 0.85
        assert b2["version"] == 1
        assert UUID(str(b2["supersedes_belief_id"])) == b1_id  # provenance recorded
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute(
                    "SELECT embedding FROM beliefs WHERE id = %s",
                    (str(result.belief_id),),
                )
                embedding = cur.fetchone()[0]
                assert embedding is not None  # operationally retrievable
        finally:
            conn2.close()

        # 4. Old belief remains revised and historically queryable
        b1_after = get_belief(b1_id)
        assert b1_after["status"] == "revised"
        assert b1_after["confidence"] == 0.15
        assert b1_after["supersedes_belief_id"] is None

        # 5. Supporting evidence E2 attached to B2 with supports = true
        conn3 = get_connection()
        try:
            with conn3.cursor() as cur:
                cur.execute(
                    "SELECT belief_id, content, supports, source, agent_id FROM evidence WHERE id = %s",
                    (str(result.evidence_id),),
                )
                ev = cur.fetchone()
                assert ev is not None
                assert UUID(str(ev[0])) == result.belief_id
                assert ev[1] == "Post-deploy metrics confirm correlation with Deploy 742"
                assert ev[2] is True  # supports
                assert ev[3] == "monitoring-system"

                # 6. Contradiction evidence remains attached to B1 (auditable chain)
                cur.execute(
                    "SELECT content, supports FROM evidence WHERE belief_id = %s",
                    (str(b1_id),),
                )
                evs = cur.fetchall()
                assert len(evs) == 1
                assert evs[0][1] is False  # contradicts

                # 7. Establishment writes no belief_revisions row (no status change)
                cur.execute(
                    "SELECT COUNT(*) FROM belief_revisions WHERE belief_id = %s",
                    (str(result.belief_id),),
                )
                assert cur.fetchone()[0] == 0
        finally:
            conn3.close()
    finally:
        conn.close()


@pytest.mark.integration
def test_reactivation_prohibited_via_revise_belief(migrated_db):
    """TEST 12 — revise_belief cannot resurrect a revised belief to active."""
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Reactivation target", 0.85, "active")

        _revise(conn, b1_id)
        assert get_belief(b1_id)["status"] == "revised"

        # Attempt the latent hazard: revised -> active through revise_belief()
        input_data = RevisionInput(
            belief_id=b1_id,
            evidence_content="Evidence attempting resurrection",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="agent-x",
            new_confidence=0.85,
            new_status="active",
            revision_reason="Attempt to reactivate",
            revision_agent_id="agent-x",
        )
        with pytest.raises(ValidationError, match="cannot be reactivated"):
            revise_belief(input_data)

        # Belief must remain revised; no evidence/revision recorded
        b1 = get_belief(b1_id)
        assert b1["status"] == "revised"
        assert b1["confidence"] == 0.15
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM evidence WHERE belief_id = %s", (str(b1_id),))
                count = cur.fetchone()[0]
                assert count == 1  # only the original contradiction evidence
        finally:
            conn2.close()
    finally:
        conn.close()


@pytest.mark.integration
def test_establish_missing_source_fails_safely(migrated_db):
    """TEST 13 — Missing source belief fails safely with no partial state."""
    conn = get_connection()
    try:
        missing_id = uuid4()
        input_data = EstablishmentInput(
            supersedes_belief_id=missing_id,
            statement="Orphan generation",
            evidence_content="Evidence",
            evidence_source="test",
            evidence_agent_id="agent-x",
            agent_id="agent-x",
        )
        with pytest.raises(ValidationError, match="Belief not found"):
            establish_belief_generation(input_data, embedding_provider=_mock_embedding_provider())

        # No belief or evidence rows were created
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs WHERE statement = %s", ("Orphan generation",))
                assert cur.fetchone()[0] == 0
                cur.execute("SELECT COUNT(*) FROM beliefs WHERE id = %s", (str(missing_id),))
                assert cur.fetchone()[0] == 0
        finally:
            conn2.close()
    finally:
        conn.close()


@pytest.mark.integration
def test_establish_from_wrong_state_fails_safely(migrated_db):
    """TEST 14 — Source belief in the wrong state (active) fails safely."""
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Active source belief", 0.85, "active")

        input_data = EstablishmentInput(
            supersedes_belief_id=b1_id,
            statement="Should not be established",
            evidence_content="Evidence",
            evidence_source="test",
            evidence_agent_id="agent-x",
            agent_id="agent-x",
        )
        with pytest.raises(ValidationError, match="expected 'revised'"):
            establish_belief_generation(input_data, embedding_provider=_mock_embedding_provider())

        # Source unchanged and still active; no new generation created
        b1 = get_belief(b1_id)
        assert b1["status"] == "active"
        assert b1["confidence"] == 0.85
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs WHERE statement = %s", ("Should not be established",))
                assert cur.fetchone()[0] == 0
        finally:
            conn2.close()
    finally:
        conn.close()


@pytest.mark.integration
def test_establish_rollback_leaves_no_partial_generation(migrated_db):
    """TEST 15 — Transaction rollback leaves no partial generation or evidence."""
    from membrain.db import consistency

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Rollback source", 0.85, "active")
        _revise(conn, b1_id)

        original_execute = consistency._execute_establishment_transaction

        def failing_execute(conn, input_data, embedding_literal):
            # Write the new generation then force an error inside the transaction
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO beliefs (statement, confidence, status, version, embedding, supersedes_belief_id)
                    VALUES (%s, %s, 'active', 1, %s::vector, %s)
                """, (
                    input_data.statement,
                    0.85,
                    embedding_literal,
                    str(input_data.supersedes_belief_id),
                ))
                cur.execute("SELECT 1/0")
            return None

        consistency._execute_establishment_transaction = failing_execute
        try:
            input_data = EstablishmentInput(
                supersedes_belief_id=b1_id,
                statement="Partial generation row",
                evidence_content="Partial evidence row",
                evidence_source="test",
                evidence_agent_id="agent-x",
                agent_id="agent-x",
            )
            with pytest.raises(Exception):
                establish_belief_generation(input_data, embedding_provider=_mock_embedding_provider())
        finally:
            consistency._execute_establishment_transaction = original_execute

        # No partial B2 and no partial evidence committed
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs WHERE statement = %s", ("Partial generation row",))
                assert cur.fetchone()[0] == 0
                cur.execute("SELECT COUNT(*) FROM evidence WHERE content = %s", ("Partial evidence row",))
                assert cur.fetchone()[0] == 0
        finally:
            conn2.close()

        # Source B1 unchanged
        b1 = get_belief(b1_id)
        assert b1["status"] == "revised"
    finally:
        conn.close()


@pytest.mark.integration
def test_concurrent_establishment_does_not_corrupt_provenance(migrated_db):
    """TEST 16 — Concurrent establishment from the same revised belief stays consistent.

    Two concurrent establishments superseding the same B1 are serialized by the
    SELECT FOR UPDATE row lock on B1. Each committed generation records the same
    explicit provenance; B1 remains revised.
    """
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Concurrent establishment source", 0.85, "active")
        _revise(conn, b1_id)

        # Both workers fire at the same time (start barrier only); the kernel's
        # SELECT FOR UPDATE + retry loop handles the actual DB serialization.
        start_barrier = threading.Barrier(2)

        results = []
        errors = []

        def worker(tag):
            try:
                start_barrier.wait(timeout=30)
                input_data = EstablishmentInput(
                    supersedes_belief_id=b1_id,
                    statement=f"Generation from worker {tag}",
                    evidence_content=f"Supporting evidence {tag}",
                    evidence_source="concurrency-test",
                    evidence_agent_id=f"worker-{tag}",
                    agent_id=f"worker-{tag}",
                )
                result = establish_belief_generation(
                    input_data,
                    embedding_provider=_mock_embedding_provider(0.5),
                    max_retries=5,
                    base_backoff=0.05,
                )
                results.append(result)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=worker, args=("A",))
        t2 = threading.Thread(target=worker, args=("B",))
        t1.start()
        t2.start()
        t1.join(timeout=60)
        t2.join(timeout=60)

        assert errors == [], f"Establishment worker errors: {errors}"
        assert len(results) == 2, f"Expected 2 committed generations, got {len(results)}"

        # Both generations record explicit provenance to B1; B1 stays revised
        for result in results:
            assert result.supersedes_belief_id == b1_id
            b = get_belief(result.belief_id)
            assert b["status"] == "active"
            assert UUID(str(b["supersedes_belief_id"])) == b1_id

        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM beliefs WHERE supersedes_belief_id = %s",
                    (str(b1_id),),
                )
                assert cur.fetchone()[0] == 2
                cur.execute(
                    "SELECT COUNT(*) FROM evidence WHERE belief_id IN (SELECT id FROM beliefs WHERE supersedes_belief_id = %s)",
                    (str(b1_id),),
                )
                assert cur.fetchone()[0] == 2  # exactly one supporting evidence per generation
        finally:
            conn2.close()

        assert get_belief(b1_id)["status"] == "revised"
    finally:
        conn.close()


@pytest.mark.integration
def test_golden_end_to_end_generation_invariant(migrated_db):
    """GOLDEN END-TO-END — B1 -> revise -> generate B2, decisions/actions stay guarded.

    Scenario:
    1. B1 active, D1 approved depends on B1, A1 pending depends on D1.
    2. Contradiction revises B1 via the consistency kernel: B1 revised, D1 invalid, A1 pending.
    3. Later supporting evidence establishes B2: B2 active, confidence 0.85, supersedes B1.
    4. D1 stays invalid, A1 stays non-executable.
    5. Operational retrieval returns B2 but never B1; historical queries still find B1.
    """
    from membrain.actions import create_action, execute_action, get_action
    from membrain.actions._exceptions import DecisionNotApprovedError
    from membrain.decisions.api import approve_decision
    from membrain.retrieval import BeliefRetriever

    conn = get_connection()
    try:
        # 1. Setup: B1 active, D1 proposed depends on B1
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused the outage", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        # Approve D1 (B1 active -> allowed)
        assert approve_decision(d1_id) is True
        a1 = get_action(a1_id)
        assert a1.status == "pending"

        # 2/3. Contradiction -> revise B1 via the existing consistency kernel
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")

        # 3. Verify post-revision state
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"
        assert get_action(a1_id).status == "pending"

        # 4. Later supporting evidence establishes B2
        result = establish_belief_generation(
            EstablishmentInput(
                supersedes_belief_id=b1_id,
                statement="Deploy 742 contributed to the outage",
                evidence_content="Post-deploy metrics confirm correlation with Deploy 742",
                evidence_source="monitoring-system",
                evidence_agent_id="agent-e",
                agent_id="agent-e",
            ),
            embedding_provider=_distinctive_embedding_provider(),
        )
        b2_id = result.belief_id

        # 4. Verify generation state
        b2 = get_belief(b2_id)
        assert b1_id != b2_id
        assert get_belief(b1_id)["status"] == "revised"          # B1 never resurrected
        assert b2["status"] == "active"
        assert b2["confidence"] == 0.85
        assert UUID(str(b2["supersedes_belief_id"])) == b1_id    # explicit supersession

        # 5. Decision safety: D1 stays invalid; action stays non-executable
        assert get_decision(d1_id)["status"] == "invalid"
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"
        assert get_action(a1_id).executed_at is None

        # 6. Operational retrieval returns B2 but not B1
        retriever = BeliefRetriever(embedding_provider=_distinctive_embedding_provider())
        candidates = retriever.retrieve_similar_beliefs(
            "Deploy 742 contributed to the outage", limit=50, similarity_threshold=-1.0
        )
        candidate_ids = [c.belief_id for c in candidates]
        assert b2_id in candidate_ids, "New active generation must be operationally retrievable"
        assert b1_id not in candidate_ids, "Revised belief must be excluded from operational retrieval"

        # 7. Historical/provenance queries still identify B1
        b1_historical = get_belief(b1_id)
        assert b1_historical["status"] == "revised"
        assert b1_historical["version"] == 2
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                # Contradiction evidence preserved on B1
                cur.execute("SELECT COUNT(*) FROM evidence WHERE belief_id = %s AND supports = FALSE", (str(b1_id),))
                assert cur.fetchone()[0] == 1
                # B1's revision history preserved
                cur.execute("SELECT COUNT(*) FROM belief_revisions WHERE belief_id = %s", (str(b1_id),))
                assert cur.fetchone()[0] == 1
                # B2 lineage points back to B1
                cur.execute(
                    "SELECT COUNT(*) FROM beliefs WHERE id = %s AND supersedes_belief_id = %s",
                    (str(b2_id), str(b1_id)),
                )
                assert cur.fetchone()[0] == 1
        finally:
            conn2.close()
    finally:
        conn.close()