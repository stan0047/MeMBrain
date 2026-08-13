"""Lifecycle-Aware Counterfactual Blast Radius (Task 8D).

Extends get_belief_blast_radius() so it understands belief supersession:
- For a revised/historical belief B1, the report exposes B1's full supersession
  lineage (all generations B2, B3, ... deterministically ordered by created_at).
- B1's dependents stay tagged with B1 (never transferred to B2/B3).
- Each superseding generation's own dependents are reported independently.
- The analysis is strictly read-only.
- Existing status semantics are preserved (approved/proposed/invalid/executed).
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


def _approve(conn, decision_id):
    from membrain.decisions import approve_decision
    assert approve_decision(decision_id) is True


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
    """Alternating-sign vector (orthogonal to constant test vectors).

    Makes the queried generation deterministically rank first in retrieval.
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

def test_blast_radius_report_model():
    """BlastRadiusReport exposes lineage + independently-tagged dependents."""
    from membrain.decisions import BlastRadiusReport

    report = BlastRadiusReport(belief_id=uuid4(), belief_status="revised")
    assert report.belief_id is not None
    assert report.belief_status == "revised"
    assert report.superseding_generations == []
    assert report.dependents == []


def test_superseding_generations_stable_ordering():
    """Lineage ordering is created_at ASC with a stable tie-breaker (id ASC)."""
    import inspect
    import membrain.decisions.api as decisions_api

    source = inspect.getsource(decisions_api.get_superseding_generations)
    assert "ORDER BY created_at ASC, id ASC" in source


def test_lifecycle_blast_radius_read_only_sql():
    """Report builder and query core are strictly read-only and parameterized."""
    import inspect
    import membrain.decisions.api as decisions_api

    for func_name in ("get_belief_blast_radius", "_blast_radius_for_belief"):
        source = inspect.getsource(getattr(decisions_api, func_name))
        upper = source.upper()
        for dml in ("INSERT", "UPDATE", "DELETE", "SAVEPOINT", "COMMIT", "CREATE "):
            assert dml not in upper, f"{func_name} must not contain {dml}"
        assert ".format(" not in source

    core = inspect.getsource(decisions_api._blast_radius_for_belief)
    assert "%s" in core


def test_existing_status_semantics_static():
    """Classification flags match the documented semantics."""
    from membrain.decisions import BlastRadiusResult

    approved = BlastRadiusResult(uuid4(), "s", "approved", "dep", uuid4(), True, True, False)
    proposed = BlastRadiusResult(uuid4(), "s", "proposed", "dep", uuid4(), False, True, False)
    invalid = BlastRadiusResult(uuid4(), "s", "invalid", "dep", uuid4(), False, True, False)
    executed = BlastRadiusResult(uuid4(), "s", "executed", "dep", uuid4(), False, False, True)

    assert approved.is_operationally_affected is True
    assert approved.is_historically_affected is True
    assert proposed.is_operationally_affected is False
    assert proposed.is_historically_affected is True
    assert invalid.is_operationally_affected is False
    assert invalid.is_historically_affected is True
    assert executed.is_historically_affected is False
    assert executed.is_executed is True


# ---------------------------------------------------------------------------
# Live integration tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_report_one_superseding_generation(migrated_db):
    """Revised B1 with one superseding generation: lineage + B1 dependents."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused outage", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _approve(conn, d1_id)
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")
        result = _establish(conn, b1_id, "Deploy 742 contributed to the outage")
        b2_id = result.belief_id

        report = get_belief_blast_radius(b1_id)

        # Full lineage exposed (all generations, not a single canonical one)
        assert report.belief_status == "revised"
        assert len(report.superseding_generations) == 1
        assert report.superseding_generations[0].belief_id == b2_id
        assert report.superseding_generations[0].status == "active"

        # B1's dependent stays represented, tagged with B1
        assert len(report.dependents) == 1
        assert report.dependents[0].decision_id == d1_id
        assert report.dependents[0].decision_state == "invalid"
        assert report.dependents[0].relevant_belief_id == b1_id

        # Decision remains invalid; never made actionable by the new generation
        assert get_decision(d1_id)["status"] == "invalid"
    finally:
        conn.close()


@pytest.mark.integration
def test_report_multiple_superseding_generations(migrated_db):
    """Revised B1 with multiple superseding generations, all exposed in order."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Multi-generation source", 0.85, "active")
            d1_id = _create_test_decision(conn, "Original dependent", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _approve(conn, d1_id)
        _revise(conn, b1_id)

        r2 = _establish(conn, b1_id, "Generation B2")
        r3 = _establish(conn, b1_id, "Generation B3")

        report = get_belief_blast_radius(b1_id)

        gen_ids = [g.belief_id for g in report.superseding_generations]
        assert len(gen_ids) == 2
        assert gen_ids[0] == r2.belief_id
        assert gen_ids[1] == r3.belief_id
        assert {g.status for g in report.superseding_generations} == {"active"}

        # B1's single dependent remains tagged with B1
        assert len(report.dependents) == 1
        assert report.dependents[0].relevant_belief_id == b1_id
        assert report.dependents[0].decision_state == "invalid"
    finally:
        conn.close()


@pytest.mark.integration
def test_superseding_generations_do_not_inherit_dependencies(migrated_db):
    """B1's dependencies are NOT transferred to B2/B3."""
    from membrain.decisions import get_belief_blast_radius, get_decision_dependencies

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Original belief", 0.85, "active")
            d1_id = _create_test_decision(conn, "Dependent decision", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _revise(conn, b1_id)
        r2 = _establish(conn, b1_id, "Generation B2")
        r3 = _establish(conn, b1_id, "Generation B3")

        # B2 and B3 have zero dependents — nothing inherited
        assert get_belief_blast_radius(r2.belief_id).dependents == []
        assert get_belief_blast_radius(r3.belief_id).dependents == []

        # The decision's dependency still points at B1
        deps = get_decision_dependencies(d1_id)
        assert len(deps) == 1
        assert deps[0].belief_id == b1_id
    finally:
        conn.close()


@pytest.mark.integration
def test_generation_dependents_reported_independently(migrated_db):
    """A superseding generation's own dependents are tagged with that generation."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Original belief", 0.85, "active")
            d1_id = _create_test_decision(conn, "B1 dependent", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _approve(conn, d1_id)
        _revise(conn, b1_id)
        r2 = _establish(conn, b1_id, "Generation B2")
        conn2 = get_connection()
        try:
            with conn2:
                d2_id = _create_test_decision(conn2, "B2 dependent", "approved", "agent-b")
                _create_dependency(conn2, r2.belief_id, d2_id)
        finally:
            conn2.close()

        report = get_belief_blast_radius(b1_id)

        # Both decisions appear, each tagged with its own belief
        tagged = {r.relevant_belief_id: r for r in report.dependents}
        assert tagged[b1_id].decision_id == d1_id
        assert tagged[b1_id].decision_state == "invalid"
        assert tagged[r2.belief_id].decision_id == d2_id
        assert tagged[r2.belief_id].decision_state == "approved"
        assert tagged[r2.belief_id].is_operationally_affected is True
    finally:
        conn.close()


@pytest.mark.integration
def test_unrelated_beliefs_excluded_from_report(migrated_db):
    """Unrelated beliefs/decisions never appear in the report."""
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

        report = get_belief_blast_radius(b1_id)
        assert len(report.dependents) == 1
        assert report.dependents[0].decision_id == d1_id
        assert unrelated_d not in [r.decision_id for r in report.dependents]
        assert report.superseding_generations == []
    finally:
        conn.close()


@pytest.mark.integration
def test_report_repeated_calls_idempotent(migrated_db):
    """Repeated read-only calls return identical results and mutate nothing."""
    from membrain.decisions import get_belief_blast_radius

    conn = get_connection()
    try:
        with conn:
            b1_id = _create_test_belief(conn, "Idempotent target", 0.85, "active")
            d1_id = _create_test_decision(conn, "Dependent", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
        _approve(conn, d1_id)
        _revise(conn, b1_id)
        _establish(conn, b1_id, "Generation statement")

        first = get_belief_blast_radius(b1_id)
        second = get_belief_blast_radius(b1_id)

        assert [g.belief_id for g in first.superseding_generations] == \
               [g.belief_id for g in second.superseding_generations]
        assert [(r.decision_id, r.decision_state, r.relevant_belief_id) for r in first.dependents] == \
               [(r.decision_id, r.decision_state, r.relevant_belief_id) for r in second.dependents]

        # No state mutated by either call
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"
    finally:
        conn.close()


@pytest.mark.integration
def test_golden_lifecycle_blast_radius_invariant(migrated_db):
    """GOLDEN — B1 historical, B2/B3 active, invalidated decision stays invalid,
    no action becomes executable, dependencies never transfer.
    """
    from membrain.actions import create_action, execute_action, get_action
    from membrain.actions._exceptions import DecisionNotApprovedError
    from membrain.decisions import (
        approve_decision,
        get_belief_blast_radius,
        get_superseding_generations,
    )

    conn = get_connection()
    try:
        # Setup: B1 active, D1 proposed depends on B1, A1 pending
        with conn:
            b1_id = _create_test_belief(conn, "Deploy 742 caused the outage", 0.85, "active")
            d1_id = _create_test_decision(conn, "Rollback Deploy 742", "proposed", "agent-b")
            _create_dependency(conn, b1_id, d1_id)
            a1_id = _create_test_action(conn, d1_id)

        assert approve_decision(d1_id) is True
        assert get_action(a1_id).status == "pending"

        # Contradiction revises B1
        _revise(conn, b1_id, "Latency began before Deploy 742 was deployed")
        assert get_belief(b1_id)["status"] == "revised"
        assert get_decision(d1_id)["status"] == "invalid"

        # Two generations supersede B1
        r2 = _establish(conn, b1_id, "Generation B2")
        r3 = _establish(conn, b1_id, "Generation B3")
        b2_id, b3_id = r2.belief_id, r3.belief_id

        # Lifecycle-aware report
        report = get_belief_blast_radius(b1_id)
        assert report.belief_status == "revised"
        assert [g.belief_id for g in report.superseding_generations] == [b2_id, b3_id]
        assert {g.status for g in report.superseding_generations} == {"active"}
        assert [r.decision_id for r in report.dependents] == [d1_id]
        assert report.dependents[0].relevant_belief_id == b1_id
        assert report.dependents[0].decision_state == "invalid"

        # B1 remains historical; B2/B3 remain active
        assert get_belief(b1_id)["status"] == "revised"
        assert get_belief(b2_id)["status"] == "active"
        assert get_belief(b3_id)["status"] == "active"
        assert get_belief(b1_id)["version"] == 2

        # Original invalidated decision stays invalid
        assert get_decision(d1_id)["status"] == "invalid"

        # No action becomes executable
        with pytest.raises(DecisionNotApprovedError):
            execute_action(a1_id)
        assert get_action(a1_id).status == "pending"
        assert get_action(a1_id).executed_at is None

        # B2/B3 do not inherit B1's dependency
        assert get_belief_blast_radius(b2_id).dependents == []
        assert get_belief_blast_radius(b3_id).dependents == []

        # Full lineage visible independently
        gens = get_superseding_generations(b1_id)
        assert [g.belief_id for g in gens] == [b2_id, b3_id]
    finally:
        conn.close()