"""Integration tests against real CockroachDB for the agentic incident workflow.

Covers the full incident response story: contradiction -> belief revision ->
decision invalidation -> action blocking, then supporting evidence -> new
belief generation -> supersession, with dependencies never transferred and the
old belief/decision/action left historical and blocked.
"""

import os
from datetime import datetime
from unittest.mock import Mock
from uuid import UUID

import pytest

from membrain.agent import (
    IncidentConsistencyError,
    IncidentOutcome,
    IncidentValidationError,
    analyze_incident,
)
from membrain.actions import execute_action, get_action
from membrain.actions._exceptions import DecisionNotApprovedError
from membrain.db.connection import get_connection
from membrain.db.consistency import (
    ESTABLISHMENT_NEW_CONFIDENCE,
    get_belief,
    get_decision,
    revise_belief,
    RevisionInput,
)
from membrain.db.migrations import run_migrations
from membrain.decisions import (
    approve_decision,
    get_belief_blast_radius,
    get_decision_dependencies,
)
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingResult,
    EXPECTED_EMBEDDING_DIMENSION,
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


def _create_test_decision(conn, description="Test decision", status="proposed", agent="agent-b") -> UUID:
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


def _create_dependency(conn, belief_id, decision_id) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO dependencies (belief_id, decision_id)
            VALUES (%s, %s)
            """,
            (str(belief_id), str(decision_id)),
        )


def _create_test_action(conn, decision_id) -> UUID:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO actions (decision_id, status)
            VALUES (%s, 'pending')
            RETURNING id
            """,
            (str(decision_id),),
        )
        return cur.fetchone()[0]


def _candidate_for(belief_id, statement, similarity=0.95) -> BeliefCandidate:
    now = datetime.now()
    return BeliefCandidate(
        belief_id=belief_id,
        statement=statement,
        confidence=0.85,
        status="active",
        similarity=similarity,
        created_at=now,
        updated_at=now,
    )


def _mock_retriever(candidates):
    retriever = Mock(spec=BeliefRetriever)
    retriever.retrieve_similar_beliefs.return_value = candidates
    return retriever


def _mock_reasoning(contradicts, reasoning="Model reasoning"):
    client = Mock(spec=BedrockReasoningClient)
    client.evaluate_evidence.return_value = ContradictionAssessment(
        contradicts=contradicts,
        reasoning=reasoning,
    )
    return client


def _mock_embedding_provider(value=0.6):
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=[value] * EXPECTED_EMBEDDING_DIMENSION,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


def _distinctive_embedding_provider():
    """Alternating-sign vector so the established generation ranks first."""
    vector = [0.6 if i % 2 == 0 else -0.6 for i in range(EXPECTED_EMBEDDING_DIMENSION)]
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=vector,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


def _distinctive_vector():
    return [0.6 if i % 2 == 0 else -0.6 for i in range(EXPECTED_EMBEDDING_DIMENSION)]


# ---------------------------------------------------------------------------
# D/E: contradiction against an active belief causes revision
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_contradiction_revises_active_belief(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")

        result = analyze_incident(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )

        assert result.outcome == IncidentOutcome.BELIEF_REVISED
        assert result.lifecycle.changed is True
        assert result.lifecycle.kind == "revision"
        assert result.lifecycle.affected_belief_id == b1_id
        assert len(result.beliefs) == 1
        assert result.beliefs[0].change_type == "revision"
        assert result.beliefs[0].previous_status == "active"
        assert result.beliefs[0].new_status == "revised"
        assert result.beliefs[0].previous_confidence == 0.85
        assert result.beliefs[0].new_confidence == 0.15
        assert result.candidates[0].belief_id == b1_id
        assert result.candidates[0].contradicts is True
        assert "Latency preceded deployment" in result.evidence_assessment

        b1_db = get_belief(b1_id)
        assert b1_db["status"] == "revised"
        assert b1_db["confidence"] == 0.15
        assert b1_db["version"] == 2
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# F/G: revision invalidates decision and blocks action
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_revision_invalidates_decision_and_blocks_action(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        assert approve_decision(d1_id) is True
        assert get_action(a1_id).status == "pending"

        result = analyze_incident(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )

        # Decision impact reported
        assert len(result.decisions) == 1
        assert result.decisions[0].decision_id == d1_id
        assert result.decisions[0].status == "invalid"
        assert result.decisions[0].relevant_belief_id == b1_id
        assert result.decisions[0].is_historically_affected is True

        # Action safety reported: blocked, guard exercised
        assert len(result.actions) == 1
        assert result.actions[0].action_id == a1_id
        assert result.actions[0].can_execute is False
        assert result.actions[0].execution_verified is True
        assert "not approved" in result.actions[0].blocked_reason

        # Canonical state
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"
        assert get_action(a1_id).status == "pending"
        assert get_action(a1_id).executed_at is None

        # Direct execution attempt still rejected by the guard
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# H/I/J/K/M/N: supporting evidence -> new generation supersession
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_supporting_evidence_establishes_new_generation(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        assert approve_decision(d1_id) is True

        # Phase 1: contradiction revises B1, invalidates D1
        rev = analyze_incident(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )
        assert rev.outcome == IncidentOutcome.BELIEF_REVISED
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"

        # Phase 2: supporting evidence re-establishes the claim as B2
        embedding_provider = _distinctive_embedding_provider()
        est = analyze_incident(
            evidence_content="Post-incident review confirms latency correlated with Deploy 742.",
            source="post-incident-review",
            agent_id="agent-e",
            revised_belief_id=b1_id,
            reasoning_client=_mock_reasoning(False, "Evidence supports the belief."),
            embedding_provider=embedding_provider,
        )

        assert est.outcome == IncidentOutcome.NEW_GENERATION_ESTABLISHED
        assert est.lifecycle.changed is True
        assert est.lifecycle.kind == "establishment"
        assert est.lifecycle.affected_belief_id == b1_id
        b2_id = est.lifecycle.new_generation_belief_id
        assert b2_id is not None
        assert est.lifecycle.supersedes_belief_id == b1_id
        assert est.lifecycle.confidence == ESTABLISHMENT_NEW_CONFIDENCE

        # New generation reported
        assert len(est.beliefs) == 1
        assert est.beliefs[0].change_type == "establishment"
        assert est.beliefs[0].new_status == "active"
        assert est.beliefs[0].new_confidence == ESTABLISHMENT_NEW_CONFIDENCE
        assert est.beliefs[0].supersedes_belief_id == b1_id

        # J: old belief remains revised (never reactivated)
        assert get_belief(b1_id)["status"] == "revised"
        assert get_belief(b1_id)["confidence"] == 0.15

        # I: new generation is active and supersedes B1
        b2_db = get_belief(b2_id)
        assert b2_db["status"] == "active"
        assert UUID(str(b2_db["supersedes_belief_id"])) == b1_id

        # K: old decision remains invalid; never auto re-approved
        assert get_decision(d1_id)["status"] == "invalid"

        # A1 remains blocked
        assert est.actions[0].action_id == a1_id
        assert est.actions[0].can_execute is False
        assert est.actions[0].execution_verified is True
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"

        # N: blast radius reported with full lineage
        assert est.blast_radius is not None
        assert est.blast_radius.belief_status == "revised"
        assert [g.belief_id for g in est.blast_radius.superseding_generations] == [b2_id]
        assert {d.decision_id for d in est.blast_radius.dependents} == {d1_id}
        assert est.blast_radius.dependents[0].relevant_belief_id == b1_id

        # M: dependencies are NOT transferred from B1 to B2
        deps = get_decision_dependencies(d1_id)
        assert len(deps) == 1
        assert deps[0].belief_id == b1_id
        assert get_belief_blast_radius(b2_id).dependents == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# L: new generation is retrievable
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_new_generation_is_retrievable(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")

        # Revise B1 through the workflow
        analyze_incident(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )
        assert get_belief(b1_id)["status"] == "revised"

        # Establish B2 with the distinctive embedding vector
        embedding_provider = _distinctive_embedding_provider()
        est = analyze_incident(
            evidence_content="Review confirms latency correlated with Deploy 742.",
            source="review",
            agent_id="agent-e",
            revised_belief_id=b1_id,
            reasoning_client=_mock_reasoning(False, "Supports."),
            embedding_provider=embedding_provider,
        )
        b2_id = est.lifecycle.new_generation_belief_id

        # Real vector retrieval (active-only) finds the new generation
        retriever = BeliefRetriever(embedding_provider=_distinctive_embedding_provider())
        candidates = retriever.retrieve_similar_beliefs("Deploy 742 latency correlation", limit=50)
        candidate_ids = [c.belief_id for c in candidates]
        assert b2_id in candidate_ids
        # The revised historical belief is excluded from operational retrieval
        assert b1_id not in candidate_ids
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Supersession validation guardrails
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_establishment_requires_revised_belief(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b_active_id = _create_test_belief(conn, "Active belief", 0.85, "active")

        # Cannot supersede an active belief
        with pytest.raises(IncidentValidationError):
            analyze_incident(
                evidence_content="Supporting evidence.",
                source="source",
                agent_id="agent-e",
                revised_belief_id=b_active_id,
                reasoning_client=_mock_reasoning(False, "Supports."),
            )

        # Cannot supersede a missing belief
        with pytest.raises(IncidentValidationError):
            analyze_incident(
                evidence_content="Supporting evidence.",
                source="source",
                agent_id="agent-e",
                revised_belief_id="00000000-0000-0000-0000-000000000000",
                reasoning_client=_mock_reasoning(False, "Supports."),
            )
    finally:
        conn.close()


@pytest.mark.integration
def test_contradicting_revised_belief_never_reactivates(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")

        analyze_incident(
            evidence_content="Latency began before Deploy 742.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )
        assert get_belief(b1_id)["status"] == "revised"

        # New evidence that contradicts the already-revised belief must not
        # reactivate it and must not create a new generation.
        result = analyze_incident(
            evidence_content="Latency began before Deploy 742 was even scheduled.",
            source="monitoring-system",
            agent_id="agent-c",
            revised_belief_id=b1_id,
            reasoning_client=_mock_reasoning(True, "Still contradicts."),
        )
        assert result.outcome == IncidentOutcome.NO_LIFECYCLE_CHANGE
        assert get_belief(b1_id)["status"] == "revised"
        assert get_belief_blast_radius(b1_id).superseding_generations == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Q: transaction failure leaves consistent state
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_revision_failure_leaves_consistent_state(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "approved", "agent-b")
            _create_dependency(conn, b1_id, d1_id)

        from membrain.processing import processor

        original = processor.revise_belief
        processor.revise_belief = Mock(
            side_effect=RuntimeError("Database transaction deadlock")
        )
        try:
            with pytest.raises(IncidentConsistencyError) as excinfo:
                analyze_incident(
                    evidence_content="Latency began before Deploy 742.",
                    source="monitoring-system",
                    agent_id="agent-c",
                    retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
                    reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
                )
        finally:
            processor.revise_belief = original

        assert "revision failed" in str(excinfo.value).lower()

        # No partial state: belief unchanged, decision still approved
        b1_db = get_belief(b1_id)
        assert b1_db["status"] == "active"
        assert b1_db["confidence"] == 0.85
        assert b1_db["version"] == 1
        assert get_decision(d1_id)["status"] == "approved"
    finally:
        conn.close()


@pytest.mark.integration
def test_establishment_failure_leaves_consistent_state(migrated_db):
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")

        analyze_incident(
            evidence_content="Latency began before Deploy 742.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever([_candidate_for(b1_id, "Deploy 742 caused latency")]),
            reasoning_client=_mock_reasoning(True, "Latency preceded deployment."),
        )
        assert get_belief(b1_id)["status"] == "revised"

        # Embedding provider failure must abort establishment before any mutation
        failing_provider = Mock(spec=EmbeddingProvider)
        failing_provider.embed.side_effect = EmbeddingProviderError(
            "Embedding generation failed"
        )

        with pytest.raises(IncidentConsistencyError) as excinfo:
            analyze_incident(
                evidence_content="Review confirms correlation with Deploy 742.",
                source="review",
                agent_id="agent-e",
                revised_belief_id=b1_id,
                reasoning_client=_mock_reasoning(False, "Supports."),
                embedding_provider=failing_provider,
            )

        assert "establishment" in str(excinfo.value).lower()

        # No new generation was created
        assert get_belief_blast_radius(b1_id).superseding_generations == []
        assert get_belief(b1_id)["status"] == "revised"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# R: GOLDEN end-to-end agentic incident response
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_golden_agentic_incident_response(migrated_db):
    """GOLDEN — the hackathon demo scenario.

    B1: "Deploy 742 caused latency" (active)
    D1: "Rollback Deploy 742" (approved, depends on B1)
    A1: pending action on D1

    New evidence: "Latency began before Deploy 742 was deployed."

    1. The workflow revises B1.
    2. D1 is atomically invalidated.
    3. A1 stays pending and its execution is rejected.
    4. Supporting evidence establishes B2 (active) superseding B1.
    5. B1 stays revised, D1 stays invalid, A1 stays blocked.
    6. Historical provenance is intact; dependencies never transfer.
    """
    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused latency", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        assert approve_decision(d1_id) is True

        # ---- Phase 1: incident evidence triggers the full workflow ----
        result = analyze_incident(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent_id="agent-c",
            retriever=_mock_retriever(
                [_candidate_for(b1_id, "Deploy 742 caused latency", similarity=0.97)]
            ),
            reasoning_client=_mock_reasoning(
                True, "Latency measurements precede the deployment timestamp."
            ),
        )

        # Structured incident result is populated
        assert result.outcome == IncidentOutcome.BELIEF_REVISED
        assert result.evidence_content == "Latency began before Deploy 742 was deployed."
        assert result.source == "monitoring-system"
        assert result.agent_id == "agent-c"
        assert result.candidates[0].belief_id == b1_id
        assert len(result.beliefs) == 1
        assert result.beliefs[0].new_status == "revised"
        assert result.beliefs[0].new_confidence == 0.15

        # B1 revised
        assert get_belief(b1_id)["status"] == "revised"
        assert get_belief(b1_id)["confidence"] == 0.15

        # D1 invalid
        assert get_decision(d1_id)["status"] == "invalid"
        assert {d.decision_id for d in result.decisions} == {d1_id}
        assert result.decisions[0].status == "invalid"

        # A1 remains pending and is blocked by the guard
        assert get_action(a1_id).status == "pending"
        assert len(result.actions) == 1
        assert result.actions[0].action_id == a1_id
        assert result.actions[0].can_execute is False
        assert result.actions[0].execution_verified is True
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"
        assert get_action(a1_id).executed_at is None

        # Blast radius reported
        assert result.blast_radius is not None
        assert result.blast_radius.belief_status == "revised"
        assert [d.decision_id for d in result.blast_radius.dependents] == [d1_id]
        assert result.blast_radius.dependents[0].relevant_belief_id == b1_id
        assert result.blast_radius.superseding_generations == []

        # ---- Phase 2: supporting evidence establishes a new generation ----
        est = analyze_incident(
            evidence_content="Post-incident review confirms the outage correlated with Deploy 742.",
            source="post-incident-review",
            agent_id="agent-e",
            revised_belief_id=b1_id,
            reasoning_client=_mock_reasoning(False, "Review evidence supports the belief."),
            embedding_provider=_distinctive_embedding_provider(),
        )

        assert est.outcome == IncidentOutcome.NEW_GENERATION_ESTABLISHED
        b2_id = est.lifecycle.new_generation_belief_id

        # B1 remains revised; B2 is active and supersedes B1
        assert get_belief(b1_id)["status"] == "revised"
        b2_db = get_belief(b2_id)
        assert b2_db["status"] == "active"
        assert b2_db["confidence"] == ESTABLISHMENT_NEW_CONFIDENCE
        assert UUID(str(b2_db["supersedes_belief_id"])) == b1_id

        # D1 remains invalid; A1 remains blocked
        assert get_decision(d1_id)["status"] == "invalid"
        assert get_action(a1_id).status == "pending"
        assert est.actions[0].action_id == a1_id
        assert est.actions[0].can_execute is False
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"

        # Blast radius now exposes the full lineage
        assert [g.belief_id for g in est.blast_radius.superseding_generations] == [b2_id]
        assert {d.decision_id for d in est.blast_radius.dependents} == {d1_id}
        assert est.blast_radius.dependents[0].relevant_belief_id == b1_id

        # Historical provenance intact: D1 still depends on B1, not B2
        deps = get_decision_dependencies(d1_id)
        assert len(deps) == 1
        assert deps[0].belief_id == b1_id
        assert get_belief_blast_radius(b2_id).dependents == []

        # B2 is operationally retrievable
        retriever = BeliefRetriever(embedding_provider=_distinctive_embedding_provider())
        retrieved = retriever.retrieve_similar_beliefs("Deploy 742 latency", limit=50)
        assert b2_id in [c.belief_id for c in retrieved]
        assert b1_id not in [c.belief_id for c in retrieved]
    finally:
        conn.close()
