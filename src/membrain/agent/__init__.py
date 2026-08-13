"""Agentic incident response application layer for memBrain.

This package turns existing memory primitives (retrieval, reasoning, belief
revision/supersession, dependency blast radius, action guard) into one
coherent application-level operation.

Usage:
    from membrain.agent import analyze_incident

    result = analyze_incident(
        evidence_content="Latency began before Deploy 742 was deployed.",
        source="monitoring-system",
        agent_id="agent-c",
    )

    print(result.outcome)
    print(result.beliefs)
    print(result.decisions)
    print(result.actions)
    print(result.blast_radius)
"""

from membrain.agent._exceptions import (
    IncidentActionSafetyError,
    IncidentConsistencyError,
    IncidentDecisionLookupError,
    IncidentError,
    IncidentReasoningError,
    IncidentRetrievalError,
    IncidentValidationError,
)
from membrain.agent._models import (
    ActionSafety,
    AffectedDecision,
    BeliefChange,
    IncidentAnalysis,
    IncidentCandidate,
    IncidentOutcome,
    LifecycleSummary,
)
from membrain.agent.incident import (
    DEFAULT_AGENT_ID,
    IncidentAnalyzer,
    analyze_incident,
    create_incident_analyzer,
)

__all__ = [
    "ActionSafety",
    "AffectedDecision",
    "BeliefChange",
    "IncidentAnalysis",
    "IncidentCandidate",
    "IncidentOutcome",
    "LifecycleSummary",
    "IncidentError",
    "IncidentValidationError",
    "IncidentRetrievalError",
    "IncidentReasoningError",
    "IncidentConsistencyError",
    "IncidentDecisionLookupError",
    "IncidentActionSafetyError",
    "IncidentAnalyzer",
    "analyze_incident",
    "create_incident_analyzer",
    "DEFAULT_AGENT_ID",
]