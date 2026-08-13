"""Unit tests for the memBrain agentic incident response workflow.

These tests mock the provider boundaries (retrieval / reasoning) and require
no live database. The incident workflow itself raises typed IncidentError
exceptions for infrastructure failures instead of silently reporting "no
relevant beliefs".
"""

import inspect
from datetime import datetime
from unittest.mock import Mock
from uuid import uuid4

import pytest

from membrain.agent import (
    IncidentConsistencyError,
    IncidentOutcome,
    IncidentReasoningError,
    IncidentRetrievalError,
    IncidentValidationError,
    analyze_incident,
)
from membrain.agent import incident as incident_module
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
)
from membrain.retrieval import BeliefCandidate, BeliefRetriever, RetrievalProviderError


def _mock_retriever(candidates):
    retriever = Mock(spec=BeliefRetriever)
    retriever.retrieve_similar_beliefs.return_value = candidates
    return retriever


def _mock_reasoning(contradicts=False, reasoning="Model reasoning"):
    client = Mock(spec=BedrockReasoningClient)
    client.evaluate_evidence.return_value = ContradictionAssessment(
        contradicts=contradicts,
        reasoning=reasoning,
    )
    return client


def _candidate(statement="Deploy 742 caused latency", similarity=0.9):
    now = datetime.now()
    return BeliefCandidate(
        belief_id=uuid4(),
        statement=statement,
        confidence=0.85,
        status="active",
        similarity=similarity,
        created_at=now,
        updated_at=now,
    )


def test_empty_evidence_raises_validation_error():
    with pytest.raises(IncidentValidationError):
        analyze_incident(evidence_content="", source="monitoring-system")


def test_whitespace_evidence_raises_validation_error():
    with pytest.raises(IncidentValidationError):
        analyze_incident(evidence_content="   ", source="monitoring-system")


def test_empty_source_raises_validation_error():
    with pytest.raises(IncidentValidationError):
        analyze_incident(evidence_content="Latency observed.", source="")


def test_whitespace_agent_id_raises_validation_error():
    with pytest.raises(IncidentValidationError):
        analyze_incident(
            evidence_content="Latency observed.",
            source="monitoring-system",
            agent_id="   ",
        )


def test_no_matching_beliefs():
    retriever = _mock_retriever([])
    reasoning = _mock_reasoning()

    result = analyze_incident(
        evidence_content="Something completely unrelated to any belief.",
        source="monitoring-system",
        agent_id="agent-a",
        retriever=retriever,
        reasoning_client=reasoning,
    )

    assert result.outcome == IncidentOutcome.NO_RELEVANT_BELIEFS
    assert result.candidates == []
    assert result.beliefs == []
    assert result.decisions == []
    assert result.actions == []
    assert result.blast_radius is None
    retriever.retrieve_similar_beliefs.assert_called_once()


def test_normal_supporting_evidence_changes_nothing():
    candidate = _candidate()
    retriever = _mock_retriever([candidate])
    reasoning = _mock_reasoning(contradicts=False, reasoning="Evidence is consistent.")

    result = analyze_incident(
        evidence_content="Monitoring confirms elevated latency during deployment.",
        source="monitoring-system",
        agent_id="agent-a",
        retriever=retriever,
        reasoning_client=reasoning,
    )

    assert result.outcome == IncidentOutcome.SUPPORTING_EVIDENCE
    assert len(result.candidates) == 1
    assert result.candidates[0].belief_id == candidate.belief_id
    assert result.candidates[0].contradicts is False
    assert result.beliefs == []
    assert result.lifecycle.changed is False


def test_retrieval_provider_failure_raises(retriever_error=None):
    retriever = Mock(spec=BeliefRetriever)
    original = RetrievalProviderError(
        "Embedding provider unavailable", original_error=RuntimeError("no credentials")
    )
    retriever.retrieve_similar_beliefs.side_effect = original
    reasoning = _mock_reasoning()

    with pytest.raises(IncidentRetrievalError) as excinfo:
        analyze_incident(
            evidence_content="Latency began before Deploy 742.",
            source="monitoring-system",
            agent_id="agent-a",
            retriever=retriever,
            reasoning_client=reasoning,
        )

    assert "Embedding provider unavailable" in str(excinfo.value)
    assert excinfo.value.original_error is original


def test_reasoning_failure_raises():
    candidate = _candidate()
    retriever = _mock_retriever([candidate])
    reasoning = Mock(spec=BedrockReasoningClient)
    original = ReasoningError("Bedrock Mantle API call failed: 500")
    reasoning.evaluate_evidence.side_effect = original

    with pytest.raises(IncidentReasoningError) as excinfo:
        analyze_incident(
            evidence_content="Latency began before Deploy 742.",
            source="monitoring-system",
            agent_id="agent-a",
            retriever=retriever,
            reasoning_client=reasoning,
        )

    assert "Bedrock Mantle API call failed" in str(excinfo.value)
    assert excinfo.value.original_error is original


def test_no_direct_sql_mutation_in_agent_layer():
    """The agent layer must not perform raw DML outside the consistency kernels."""
    source = inspect.getsource(incident_module)
    upper = source.upper()

    for banned in (
        " INSERT ",
        " UPDATE ",
        " DELETE ",
        "SAVEPOINT",
        " COMMIT ",
        " BEGIN ",
    ):
        assert banned not in upper

    assert "cur.execute" not in source
    assert "get_connection" not in source


def test_incident_models_are_dataclasses():
    from membrain.agent import (
        ActionSafety,
        AffectedDecision,
        BeliefChange,
        IncidentAnalysis,
        IncidentCandidate,
        LifecycleSummary,
    )

    from dataclasses import is_dataclass

    for model in (
        IncidentAnalysis,
        IncidentCandidate,
        BeliefChange,
        AffectedDecision,
        ActionSafety,
        LifecycleSummary,
    ):
        assert is_dataclass(model)