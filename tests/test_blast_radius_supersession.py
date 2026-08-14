"""Blast radius + belief supersession awareness (Task 8C).

Verifies the two-graph model stays distinct:
- GRAPH 1 (belief generation): B1 revised -> superseded by -> B2 active.
- GRAPH 2 (decision blast radius): B1 -> D1 -> A1.

Supersession changes the current belief generation, NOT the historical
blast radius. Dependencies are never transferred to the new generation.
"""

import os
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from membrain.db.connection import get_connection
from membrain.db.migrations import run_migrations
from membrain.db.consistency import (
    ESTABLISHMENT_NEW_CONFIDENCE,
    EstablishmentInput,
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


def _create_test_action(conn, decision_id):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO actions (decision_id, status)
            VALUES (%s, 'pending')
            RETURNING id
        """, (str(decision_id),))
        return cur.fetchone()[0]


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
    """Return a provider with a unique (non-constant) vector.

    Constant mock vectors are all parallel, so every active belief scores
    similarity 1.0 and ranking is nondeterministic across test runs. The
    golden test uses an alternating-sign vector (orthogonal to every
    constant vector) so B2 deterministically ranks first in retrieval.
    """
    vector = [0.6 if i % 2 == 0 else -0.6 for i in range(EXPECTED_EMBEDDING_DIMENSION)]
    provider = Mock(spec=EmbeddingProvider)
    provider.embed.return_value = EmbeddingResult(
        vector=vector,
        dimension=EXPECTED_EMBEDDING_DIMENSION,
        model_id="mock-titan",
        provider="mock",
    )
    return provider


def _revise(conn, belief_id, evidence="Contradictory evidence", agent="agent-c"):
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


def _establish(conn, b1_id, statement, evidence="Supporting evidence",
               provider_value=0.6, embedding_provider=None):
    input_data = EstablishmentInput(
        supersedes_belief_id=b1_id,
        statement=statement,
        evidence_content=evidence,
        evidence_source="monitoring-system",
        evidence_agent_id="agent-e",
        agent_id="agent-e",
    )
    if embedding_provider is None:
        embedding_provider = _mock_embedding_provider(provider_value)
    return establish_belief_generation(input_data, embedding_provider=embedding_provider)


# ---------------------------------------------------------------------------
# Static tests (no live DB required)
# ---------------------------------------------------------------------------

def test_supersession_lookup_parameterized_read_only_sql():
    """The supersession lookup uses parameterized SQL and is strictly read-only."""
    import inspect
    import membrain.decisions.api as decisions_api

    source = inspect.getsource(decisions_api.get_superseding_generations)
    # Parameterized
    assert "%s" in source
    assert ".format(" not in source
    # Read-only: a SELECT only, no DML and no data mutation API calls
    assert "SELECT" in source
    upper = source.upper()
    for dml in ("INSERT", "UPDATE", "DELETE", "SAVEPOINT", "COMMIT"):
        assert dml not in upper, f"get_superseding_generations must not contain {dml}"


def test_belief_generation_model():
    """BeliefGeneration dataclass exposes the superseding generation fields."""
    from membrain.decisions import BeliefGeneration

    gen = BeliefGeneration(
        belief_id=UUID("11111111-1111-1111-1111-111111111111"),
        statement="New generation",
        confidence=0.85,
        status="active",
        supersedes_belief_id=UUID("22222222-2222-2222-2222-222222222222"),
        created_at="2026-01-01T00:00:00Z",
    )
    assert gen.belief_id == UUID("11111111-1111-1111-1111-111111111111")
    assert gen.status == "active"
    assert gen.supersedes_belief_id == UUID("22222222-2222-2222-2222-222222222222")


def test_blast_radius_parameterized_sql():
    """Blast radius SQL remains parameterized (regression guard).

    The parameterized query lives in the shared query core
    (_blast_radius_for_belief); the public report builder composes that core.
    """
    import inspect
    import membrain.decisions.api as decisions_api

    core_source = inspect.getsource(decisions_api._blast_radius_for_belief)
    assert "%s" in core_source
    assert ".format(" not in core_source

    report_source = inspect.getsource(decisions_api.get_belief_blast_radius)
    # Report builder must not inline dynamic SQL or string-concatenate params
    assert ".format(" not in report_source


# ---------------------------------------------------------------------------
# Live integration tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_blast_radius_active_and_after_revision(migrated_db):
    """TEST 1-3 — Existing blast radius semantics for active and revised beliefs."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused outage", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "approved", "agent-b")
            _create_dependency(conn, b1_id, d1_id)

        # Active belief: approved decision is operationally affected
        blast = get_belief_blast_radius(b1_id)
        assert len(blast.dependents) == 1
        assert blast.dependents[0].decision_state == "approved"
        assert blast.dependents[0].is_operationally_affected is True

        # Revise B1 via the consistency kernel
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"

        # Historical blast radius retains the dependent, now invalid
        blast = get_belief_blast_radius(b1_id)
        assert len(blast.dependents) == 1
        assert blast.dependents[0].decision_state == "invalid"
        assert blast.dependents[0].is_operationally_affected is False
        assert blast.dependents[0].is_historically_affected is True
    finally:
        conn.close()


@pytest.mark.integration
def test_superseded_belief_exposes_superseding_generation(migrated_db):
    """TEST 4, 13 — A superseded belief exposes its superseding generation; no duplicates."""
    from membrain.decisions import get_superseding_generations

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Superseded belief", 0.85, "active")
        _revise(conn, b1_id)

        result = _establish(conn, b1_id, "New generation statement")
        b2_id = result.belief_id

        gens = get_superseding_generations(b1_id)
        assert len(gens) == 1
        assert gens[0].belief_id == b2_id
        assert gens[0].status == "active"
        assert gens[0].confidence == ESTABLISHMENT_NEW_CONFIDENCE
        assert gens[0].supersedes_belief_id == b1_id

        # Exactly one lineage record for this relationship (no duplication)
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs WHERE supersedes_belief_id = %s", (str(b1_id),))
                assert cur.fetchone()[0] == 1
        finally:
            conn2.close()

        # Belief with no superseders returns an empty list
        assert get_superseding_generations(b2_id) == []
    finally:
        conn.close()


@pytest.mark.integration
def test_active_generation_has_no_inherited_dependents(migrated_db):
    """TEST 5, 6 — Dependencies are NOT transferred from B1 to B2."""
    from membrain.decisions import (
        get_belief_blast_radius,
        get_decision_dependencies,
    )

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Original belief", 0.85, "active")
            d1_id = _create_test_decision(conn, "Dependent decision", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _revise(conn, b1_id)
        result = _establish(conn, b1_id, "New generation statement")
        b2_id = result.belief_id

        # B1 retains its historical dependents
        assert len(get_belief_blast_radius(b1_id).dependents) == 1
        # B2 has NO dependents unless explicitly created
        assert get_belief_blast_radius(b2_id).dependents == []
        # The decision still depends on B1, not B2
        deps = get_decision_dependencies(d1_id)
        assert len(deps) == 1
        assert deps[0].belief_id == b1_id
        assert deps[0].belief_id != b2_id
    finally:
        conn.close()


@pytest.mark.integration
def test_supersession_lookup_is_read_only(migrated_db):
    """TEST 11 — Supersession lookup never mutates canonical state."""
    from membrain.decisions import get_superseding_generations

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Read-only target", 0.85, "active")
        _revise(conn, b1_id)
        _establish(conn, b1_id, "Generation statement")

        # Snapshot counts
        conn2 = get_connection()
        try:
            with conn2.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs")
                beliefs_before = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM evidence")
                evidence_before = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM decisions")
                decisions_before = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM dependencies")
                dependencies_before = cur.fetchone()[0]
        finally:
            conn2.close()

        # Repeated calls return identical results (idempotent, no side effects)
        first = get_superseding_generations(b1_id)
        second = get_superseding_generations(b1_id)
        assert [g.belief_id for g in first] == [g.belief_id for g in second]

        conn3 = get_connection()
        try:
            with conn3.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM beliefs")
                assert cur.fetchone()[0] == beliefs_before
                cur.execute("SELECT COUNT(*) FROM evidence")
                assert cur.fetchone()[0] == evidence_before
                cur.execute("SELECT COUNT(*) FROM decisions")
                assert cur.fetchone()[0] == decisions_before
                cur.execute("SELECT COUNT(*) FROM dependencies")
                assert cur.fetchone()[0] == dependencies_before
        finally:
            conn3.close()
    finally:
        conn.close()


@pytest.mark.integration
def test_multiple_superseding_generations(migrated_db):
    """TEST 14 — Multiple superseding generations are all exposed per policy."""
    from membrain.decisions import get_superseding_generations

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Multi-generation source", 0.85, "active")
        _revise(conn, b1_id)

        r2 = _establish(conn, b1_id, "Generation B2")
        r3 = _establish(conn, b1_id, "Generation B3")

        gens = get_superseding_generations(b1_id)
        assert len(gens) == 2
        gen_ids = [g.belief_id for g in gens]
        assert r2.belief_id in gen_ids
        assert r3.belief_id in gen_ids
        # Both are active carriers of the claim
        assert {g.status for g in gens} == {"active"}
        # B1 remains revised
        assert get_belief(b1_id)["status"] == "revised"
    finally:
        conn.close()


@pytest.mark.integration
def test_blast_radius_isolated_from_unrelated(migrated_db):
    """TEST 15 — No unrelated beliefs/decisions appear in the blast radius."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Target belief", 0.85, "active")
            d1_id = _create_test_decision(conn, "Target decision", "approved", "agent-b")
            _create_dependency(conn, b1_id, d1_id)

            unrelated_b = _create_test_belief(conn, "Unrelated belief", 0.85, "active")
            unrelated_d = _create_test_decision(conn, "Unrelated decision", "approved", "agent-x")
            _create_dependency(conn, unrelated_b, unrelated_d)

        blast = get_belief_blast_radius(b1_id)
        assert len(blast.dependents) == 1
        assert blast.dependents[0].decision_id == d1_id
        assert unrelated_d not in [r.decision_id for r in blast.dependents]
    finally:
        conn.close()


@pytest.mark.integration
def test_golden_supersession_invariant(migrated_db):
    """GOLDEN — Supersession changes the current generation, not the historical blast radius.

    B1 active -> D1 approved -> A1 pending
    Contradiction: B1 revised, D1 invalid, A1 pending
    Supporting evidence: B2 active supersedes B1
    Verify: D1 stays invalid, A1 stays blocked, B2 does not inherit dependencies,
    B2 operationally retrievable, B1 historically queryable, lineage visible.
    """
    from membrain.actions import create_action, execute_action, get_action
    from membrain.actions._exceptions import DecisionNotApprovedError
    from membrain.decisions import (
        approve_decision,
        get_belief_blast_radius,
        get_superseding_generations,
    )
    from membrain.retrieval import BeliefRetriever

    conn = get_connection()
    try:
        # 1. Setup: B1 active, D1 proposed depends on B1, A1 pending
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused the outage", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        assert approve_decision(d1_id) is True
        assert get_action(a1_id).status == "pending"

        # 2. Contradict B1 through the consistency kernel
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"
        assert get_action(a1_id).status == "pending"

        # 3. Supporting evidence establishes B2 (distinctive embedding so it
        #    deterministically ranks first in the retrieval assertion below)
        result = _establish(conn, b1_id, "Deploy 742 contributed to the outage",
                            embedding_provider=_distinctive_embedding_provider())
        b2_id = result.belief_id

        # 4. Generation state
        assert b1_id != b2_id
        assert get_belief(b1_id)["status"] == "revised"
        b2 = get_belief(b2_id)
        assert b2["status"] == "active"
        assert b2["confidence"] == ESTABLISHMENT_NEW_CONFIDENCE
        assert UUID(str(b2["supersedes_belief_id"])) == b1_id

        # 5. Blast radius of B1 still shows D1 (invalid) — historical, not erased
        blast = get_belief_blast_radius(b1_id)
        assert len(blast.dependents) == 1
        assert blast.dependents[0].decision_id == d1_id
        assert blast.dependents[0].decision_state == "invalid"
        assert blast.dependents[0].is_operationally_affected is False
        assert blast.dependents[0].is_historically_affected is True

        # 6. A1 remains non-executable
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"
        assert get_action(a1_id).executed_at is None

        # 7. B2 does NOT inherit B1's dependency
        assert get_belief_blast_radius(b2_id).dependents == []

        # 8. B2 operationally retrievable; B1 excluded
        retriever = BeliefRetriever(embedding_provider=_distinctive_embedding_provider())
        candidates = retriever.retrieve_similar_beliefs(
            "Deploy 742 contributed to the outage", limit=50, similarity_threshold=-1.0
        )
        candidate_ids = [c.belief_id for c in candidates]
        assert b2_id in candidate_ids
        assert b1_id not in candidate_ids

        # 9. B1 remains historically queryable
        b1_historical = get_belief(b1_id)
        assert b1_historical is not None
        assert b1_historical["status"] == "revised"
        assert b1_historical["version"] == 2

        # 10. Supersession relationship is visible
        gens = get_superseding_generations(b1_id)
        assert len(gens) == 1
        assert gens[0].belief_id == b2_id
        assert gens[0].status == "active"

        # 11. Lifecycle-aware report exposes the lineage and the untouched B1 dependents
        report = get_belief_blast_radius(b1_id)
        assert report.belief_status == "revised"
        assert [g.belief_id for g in report.superseding_generations] == [b2_id]
        assert len(report.dependents) == 1
        assert report.dependents[0].relevant_belief_id == b1_id
    finally:
        conn.close()