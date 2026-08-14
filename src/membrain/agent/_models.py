"""Structured result models for the memBrain incident response workflow.

These dataclasses describe what happened during an agentic incident analysis.
They are UI/demo-friendly views over the canonical state and deliberately do
not expose raw database tuples or connections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional
from uuid import UUID

from membrain.decisions import BlastRadiusReport
from membrain.integrations.cockroach_mcp import McpInspectionResult


class IncidentOutcome(str, Enum):
    """High-level outcome of an incident analysis."""

    VALIDATION_FAILED = "validation_failed"
    NO_RELEVANT_BELIEFS = "no_relevant_beliefs"
    SUPPORTING_EVIDENCE = "supporting_evidence"
    BELIEF_REVISED = "belief_revised"
    NEW_GENERATION_ESTABLISHED = "new_generation_established"
    REVIEW_REQUIRED = "review_required"
    NO_LIFECYCLE_CHANGE = "no_lifecycle_change"


@dataclass(frozen=True)
class IncidentCandidate:
    """A candidate belief that the evidence was evaluated against.

    Attributes:
        belief_id: The candidate belief's id.
        statement: The belief statement.
        contradicts: Whether the reasoning layer judged the evidence to
            contradict this belief.
        reasoning: The reasoning-layer explanation.
        similarity: Semantic similarity for retrieval candidates, or None for
            an explicitly referenced (non-retrieved) belief.
    """

    belief_id: UUID
    statement: str
    contradicts: bool
    reasoning: str
    similarity: Optional[float] = None


@dataclass(frozen=True)
class BeliefChange:
    """A single belief lifecycle transition produced by this analysis.

    change_type is 'revision' (active -> revised) or 'establishment'
    (a new active generation superseding a revised belief).
    """

    belief_id: UUID
    statement: str
    change_type: str
    previous_status: Optional[str] = None
    new_status: Optional[str] = None
    previous_confidence: Optional[float] = None
    new_confidence: Optional[float] = None
    supersedes_belief_id: Optional[UUID] = None
    evidence_id: Optional[UUID] = None


@dataclass(frozen=True)
class AffectedDecision:
    """A decision impacted by the belief lifecycle change."""

    decision_id: UUID
    description: str
    status: str
    relevant_belief_id: UUID
    is_operationally_affected: bool = False
    is_historically_affected: bool = False
    is_executed: bool = False


@dataclass(frozen=True)
class ActionSafety:
    """Action safety outcome after the belief lifecycle change.

    Attributes:
        action_id: The action id.
        decision_id: The decision the action is attached to.
        action_status: Current action status ('pending', 'executed', 'failed').
        can_execute: Whether the action may currently be executed.
        execution_ref: Metadata-only reference (never interpreted as a side
            effect).
        blocked_reason: Why execution is blocked, if it is.
        execution_verified: True when the existing execute_action() guard was
            exercised during this analysis (the guard is never exercised for
            a decision that is currently approved, so no action can ever be
            transitioned by an analysis).
    """

    action_id: UUID
    decision_id: UUID
    action_status: str
    can_execute: bool
    execution_ref: Optional[str] = None
    blocked_reason: Optional[str] = None
    execution_verified: bool = False


@dataclass(frozen=True)
class LifecycleSummary:
    """Compact summary of the belief lifecycle outcome."""

    changed: bool
    kind: str
    affected_belief_id: Optional[UUID] = None
    new_generation_belief_id: Optional[UUID] = None
    supersedes_belief_id: Optional[UUID] = None
    confidence: Optional[float] = None


@dataclass(frozen=True)
class IncidentAnalysis:
    """Complete structured result of an agentic incident analysis.

    Attributes:
        evidence_content: The original evidence text.
        source: Source of the evidence (monitoring system, agent, ...).
        agent_id: Agent that submitted the evidence.
        analyzed_at: Timestamp of the analysis.
        outcome: High-level outcome.
        candidates: Candidate beliefs considered (with assessments).
        evidence_assessment: Human-readable summary of the evidence reasoning.
        lifecycle: Belief lifecycle summary.
        beliefs: Concrete belief lifecycle changes, if any.
        decisions: Affected decisions, if any.
        actions: Action safety outcomes, if any.
        blast_radius: Lifecycle-aware blast radius report, when a belief's
            lineage was involved.
        warnings: Non-fatal warnings produced during analysis.
    """

    evidence_content: str
    source: str
    agent_id: str
    analyzed_at: datetime
    outcome: IncidentOutcome
    candidates: List[IncidentCandidate]
    evidence_assessment: str
    lifecycle: LifecycleSummary
    beliefs: List[BeliefChange] = field(default_factory=list)
    decisions: List[AffectedDecision] = field(default_factory=list)
    actions: List[ActionSafety] = field(default_factory=list)
    blast_radius: Optional[BlastRadiusReport] = None
    mcp_inspection: Optional[McpInspectionResult] = None
    warnings: List[str] = field(default_factory=list)
