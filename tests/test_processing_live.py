"""Integration tests against real CockroachDB for EvidenceProcessing API and Golden Invariant."""

import os
from datetime import datetime
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from membrain.db.connection import get_connection
from membrain.db.consistency import get_belief, get_decision, get_dependencies_for_belief
from membrain.db.migrations import run_migrations
from membrain.embeddings import EmbeddingProvider, EmbeddingResult, EXPECTED_EMBEDDING_DIMENSION
from membrain.pipeline import CandidateAssessment, EvidenceAnalysisResult, EvidenceAnalyzer
from membrain.processing import (
    CONTRADICTION_NEW_CONFIDENCE,
    CONTRADICTION_NEW_STATUS,
    EvidenceProcessor,
    ProcessingOutcome,
    process_evidence,
)
from membrain.reasoning import BedrockReasoningClient, ContradictionAssessment
from membrain.retrieval import BeliefCandidate, BeliefRetriever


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


def _create_test_belief(
    conn, statement="Test belief", confidence=0.85, status="active", embedding=None
) -> UUID:
    """Helper to create a test belief in CockroachDB."""
    with conn.cursor() as cur:
        if embedding is None:
            embedding = "[" + ",".join(["0.1"] * EXPECTED_EMBEDDING_DIMENSION) + "]"
        cur.execute(
            """
            INSERT INTO beliefs (statement, confidence, status, embedding)
            VALUES (%s, %s, %s, %s::vector)
            RETURNING id
            """,
            (statement, confidence, status, embedding),
        )
        return cur.fetchone()[0]


def _create_test_decision(
    conn, description="Test decision", status="approved", agent="test-agent"
) -> UUID:
    """Helper to create a test decision in CockroachDB."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO decisions (description, status, created_by_agent)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (description, status, agent),
        )
        return cur.fetchone()[0]


def _create_dependency(conn, belief_id: UUID, decision_id: UUID) -> None:
    """Helper to create a dependency in CockroachDB."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO dependencies (belief_id, decision_id)
            VALUES (%s, %s)
            """,
            (str(belief_id), str(decision_id)),
        )


def _create_mock_embedding_provider() -> Mock:
    """Helper to create a mock EmbeddingProvider returning deterministic 1024-dim vectors."""
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


@pytest.mark.integration
def test_golden_invariant_end_to_end_processing(migrated_db):
    """GOLDEN INVARIANT TEST — End-to-end Evidence -> Revision -> Invalidation.

    Scenario:
    Belief B17: "Deploy 742 caused the outage."
    Decision D42: "Rollback Deploy 742." (depends on B17)

    Unrelated Belief B18: "Database connection pool exhausted."
    Unrelated Decision D43: "Increase pool size." (depends on B18)

    New evidence: "Latency began before Deploy 742 was deployed."
    Reasoning: contradicts = True

    Processing verifies:
    1. Evidence row exists in CockroachDB after commit
    2. Belief B17 is revised atomically (confidence=0.15, status='revised', version=2)
    3. belief_revisions history record exists
    4. Dependent decision D42 is invalidated (status='invalid')
    5. Unrelated belief B18 remains active (confidence=0.90)
    6. Unrelated decision D43 remains approved
    7. No partial state exists
    """
    conn = get_connection()
    try:
        # 1. Setup initial state in CockroachDB
        with conn:
            b17_id = _create_test_belief(conn, "Deploy 742 caused the outage.", 0.85, "active")
            d42_id = _create_test_decision(conn, "Rollback Deploy 742.", "approved", "agent-b")
            _create_dependency(conn, b17_id, d42_id)

            b18_id = _create_test_belief(conn, "Database connection pool exhausted.", 0.90, "active")
            d43_id = _create_test_decision(conn, "Increase pool size.", "approved", "agent-d")
            _create_dependency(conn, b18_id, d43_id)

        # 2. Mock analyzer (retrieval + reasoning)
        candidate = BeliefCandidate(
            belief_id=b17_id,
            statement="Deploy 742 caused the outage.",
            confidence=0.85,
            status="active",
            similarity=0.95,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        assessment = ContradictionAssessment(
            contradicts=True,
            reasoning="Latency measurements preceded deployment timestamp by 14 minutes.",
            proposed_confidence=0.05,
        )
        ca = CandidateAssessment(belief=candidate, assessment=assessment)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            analyzed_at=datetime.now(),
            candidates=[ca],
        )

        # 3. Process evidence
        result = process_evidence(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent="agent-c",
            analyzer=mock_analyzer,
        )

        # 4. Verify return result metadata
        assert result.outcome == ProcessingOutcome.REVISION_COMMITTED
        assert result.affected_belief_id == b17_id
        assert result.previous_confidence == 0.85
        assert result.previous_status == "active"
        assert result.new_confidence == CONTRADICTION_NEW_CONFIDENCE  # 0.15
        assert result.new_status == CONTRADICTION_NEW_STATUS  # "revised"
        assert result.evidence_id is not None
        assert result.revision_id is not None
        assert d42_id in result.invalidated_decision_ids
        assert d43_id not in result.invalidated_decision_ids

        # 5. Verify CockroachDB state for target belief (B17)
        b17_db = get_belief(b17_id)
        assert b17_db["confidence"] == CONTRADICTION_NEW_CONFIDENCE
        assert b17_db["status"] == CONTRADICTION_NEW_STATUS
        assert b17_db["version"] == 2

        # 6. Verify CockroachDB evidence table
        conn_check = get_connection()
        try:
            with conn_check.cursor() as cur:
                cur.execute(
                    "SELECT belief_id, content, supports, source, agent_id FROM evidence WHERE id = %s",
                    (str(result.evidence_id),),
                )
                ev_row = cur.fetchone()
                assert ev_row is not None
                assert UUID(str(ev_row[0])) == b17_id
                assert ev_row[1] == "Latency began before Deploy 742 was deployed."
                assert ev_row[2] is False  # contradicts
                assert ev_row[3] == "monitoring-system"
                assert ev_row[4] == "agent-c"

                # 7. Verify CockroachDB belief_revisions history table
                cur.execute(
                    """
                    SELECT belief_id, evidence_id, previous_confidence, new_confidence,
                           previous_status, new_status, reason, agent_id
                    FROM belief_revisions WHERE id = %s
                    """,
                    (str(result.revision_id),),
                )
                rev_row = cur.fetchone()
                assert rev_row is not None
                assert UUID(str(rev_row[0])) == b17_id
                assert UUID(str(rev_row[1])) == result.evidence_id
                assert rev_row[2] == 0.85
                assert rev_row[3] == CONTRADICTION_NEW_CONFIDENCE
                assert rev_row[4] == "active"
                assert rev_row[5] == CONTRADICTION_NEW_STATUS
                assert "Latency measurements" in rev_row[6]
                assert rev_row[7] == "agent-c"
        finally:
            conn_check.close()

        # 8. Verify dependent decision D42 was invalidated in CockroachDB
        d42_db = get_decision(d42_id)
        assert d42_db["status"] == "invalid"

        # 9. Verify unrelated belief B18 and decision D43 remain unchanged in CockroachDB
        b18_db = get_belief(b18_id)
        assert b18_db["confidence"] == 0.90
        assert b18_db["status"] == "active"

        d43_db = get_decision(d43_id)
        assert d43_db["status"] == "approved"

    finally:
        conn.close()


@pytest.mark.integration
def test_revised_belief_excluded_from_normal_retrieval_live(migrated_db):
    """Test that revised beliefs are excluded from normal vector retrieval in CockroachDB,

    and newly added active beliefs can be retrieved.
    """
    conn = get_connection()
    try:
        # Create active belief and revised belief in CockroachDB with distinct embedding
        embedding_vector = [0.9 if i % 2 == 0 else -0.9 for i in range(EXPECTED_EMBEDDING_DIMENSION)]
        vec_str = "[" + ",".join([str(v) for v in embedding_vector]) + "]"

        with conn:
            active_id = _create_test_belief(conn, "Active belief statement", 0.85, "active", vec_str)
            revised_id = _create_test_belief(conn, "Revised belief statement", 0.15, "revised", vec_str)

        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=embedding_vector,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="mock-titan",
            provider="mock",
        )
        retriever = BeliefRetriever(embedding_provider=mock_provider)

        # Retrieve similar beliefs (using high limit to ensure candidate coverage)
        candidates = retriever.retrieve_similar_beliefs("query text", limit=50)

        # Verify active belief is present in results
        candidate_ids = [c.belief_id for c in candidates]
        assert active_id in candidate_ids
        # Verify revised belief is EXCLUDED from operational retrieval by CockroachDB SQL status filter
        assert revised_id not in candidate_ids

        # Now add a new active belief and verify it can be retrieved
        conn2 = get_connection()
        try:
            with conn2:
                new_active_id = _create_test_belief(conn2, "New active belief", 0.95, "active", vec_str)
        finally:
            conn2.close()

        candidates_after = retriever.retrieve_similar_beliefs("query text", limit=50)
        candidate_ids_after = [c.belief_id for c in candidates_after]
        assert new_active_id in candidate_ids_after
        assert active_id in candidate_ids_after
        assert revised_id not in candidate_ids_after

    finally:
        conn.close()


@pytest.mark.integration
def test_atomic_rollback_leaves_state_unchanged_live(migrated_db):
    """Test that transaction failure during processing leaves CockroachDB state unchanged."""
    conn = get_connection()
    try:
        with conn:
            belief_id = _create_test_belief(conn, "Belief before failed transaction", 0.85, "active")
            decision_id = _create_test_decision(conn, "Decision before failed transaction", "approved")
            _create_dependency(conn, belief_id, decision_id)

        candidate = BeliefCandidate(
            belief_id=belief_id,
            statement="Belief before failed transaction",
            confidence=0.85,
            status="active",
            similarity=0.90,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        assessment = ContradictionAssessment(
            contradicts=True,
            reasoning="Test contradiction",
        )
        ca = CandidateAssessment(belief=candidate, assessment=assessment)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[ca],
        )

        # Patch revise_belief to simulate database failure during transaction
        from membrain.processing import processor

        original_revise = processor.revise_belief
        processor.revise_belief = Mock(side_effect=RuntimeError("Database transaction deadlock"))

        try:
            result = process_evidence(
                evidence_content="Evidence causing failure",
                source="source",
                agent="agent-err",
                analyzer=mock_analyzer,
            )
        finally:
            processor.revise_belief = original_revise

        assert result.outcome == ProcessingOutcome.REVISION_FAILED
        assert "Database transaction deadlock" in result.error_message

        # Verify CockroachDB state is untouched
        belief_db = get_belief(belief_id)
        assert belief_db["confidence"] == 0.85
        assert belief_db["status"] == "active"
        assert belief_db["version"] == 1

        decision_db = get_decision(decision_id)
        assert decision_db["status"] == "approved"

    finally:
        conn.close()
