"""Agentic incident response workflow for memBrain.

This application layer turns raw incident evidence into one coherent,
structured incident analysis by composing the existing memBrain primitives:

    Evidence
      -> Validation
      -> Semantic retrieval            (create_belief_retriever)
      -> Candidate beliefs
      -> Evidence reasoning            (create_reasoning_client)
      -> Existing processing/consistency kernel (revise_belief) OR
         establishment/supersession kernel       (establish_belief_generation)
      -> Decision impact               (get_belief_blast_radius)
      -> Action safety                 (execute_action guard)
      -> Structured incident result    (IncidentAnalysis)

Architectural rules honored here:

- CockroachDB remains the source of truth.
- No direct SQL mutation: every state change is delegated to the existing
  consistency kernels (revise_belief via the processing layer, or
  establish_belief_generation).
- No fake retrieval/reasoning providers, no lexical fallback.
- A revised belief is never reactivated; supporting evidence against a
  revised belief goes through establishment/supersession.
- Invalidated decisions are never automatically re-approved.
- The action guard is never bypassed and never exercised against an approved
  decision (an analysis must not transition an action to executed).
- Infrastructure failures are surfaced as typed IncidentError exceptions,
  never silently converted into "no relevant beliefs".
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from membrain.actions import (
    ActionAlreadyExecutedError,
    ActionExecutionTransactionError,
    ActionNotPendingError,
    DecisionNotApprovedError,
    DependencyBeliefNotActiveError,
    execute_action,
    list_actions,
)
from membrain.db.consistency import (
    ConcurrencyError as ConsistencyConcurrencyError,
    EstablishmentInput,
    ValidationError as ConsistencyValidationError,
    establish_belief_generation,
    get_belief,
)
from membrain.decisions import (
    BlastRadiusReport,
    get_belief_blast_radius,
    get_decision,
)
from membrain.embeddings import EmbeddingProvider
from membrain.pipeline import (
    CandidateAssessment,
    EvidenceAnalysisResult,
)
from membrain.processing import (
    ProcessingError,
    ProcessingOutcome,
    create_evidence_processor,
)
from membrain.reasoning import (
    BedrockReasoningClient,
    ConfigurationError as ReasoningConfigurationError,
    ReasoningError,
    ValidationError as ReasoningValidationError,
    create_reasoning_client,
)
from membrain.retrieval import (
    BeliefCandidate,
    BeliefRetriever,
    RetrievalError,
    RetrievalProviderError,
    RetrievalValidationError,
    create_belief_retriever,
)
from membrain.integrations.cockroach_mcp import (
    CockroachMCPClient,
    McpInspectionResult,
    create_cockroach_mcp_client,
)

from membrain.agent._exceptions import (
    IncidentActionSafetyError,
    IncidentConsistencyError,
    IncidentDecisionLookupError,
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

DEFAULT_AGENT_ID = "incident-analyzer"


class _PrecomputedAnalyzer:
    """Adapter returning a precomputed EvidenceAnalysisResult.

    Lets the existing EvidenceProcessor reuse an analysis already produced by
    the incident workflow (single retrieval/reasoning pass) without duplicating
    the contradiction-selection or revision-input construction logic.
    """

    def __init__(self, analysis: EvidenceAnalysisResult) -> None:
        self._analysis = analysis

    def analyze_evidence(self, *args, **kwargs) -> EvidenceAnalysisResult:
        return self._analysis


class IncidentAnalyzer:
    """Orchestrates the end-to-end agentic incident response workflow.

    The analyzer is stateless and thread-safe. All configuration is passed at
    construction time or via environment variables. Providers may be injected
    at the boundaries (retrieval, reasoning, embedding) for testing.
    """

    def __init__(
        self,
        retriever: Optional[BeliefRetriever] = None,
        reasoning_client: Optional[BedrockReasoningClient] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        max_candidates: int = 5,
        similarity_threshold: Optional[float] = None,
        mcp_client: Optional[CockroachMCPClient] = None,
    ) -> None:
        self._retriever = retriever
        self._reasoning_client = reasoning_client
        self._embedding_provider = embedding_provider
        self._max_candidates = max_candidates
        self._similarity_threshold = similarity_threshold
        self._mcp_client = mcp_client

    def _get_mcp_client(self) -> Optional[CockroachMCPClient]:
        """Return the injected MCP client, or build one from config.

        Returns None when MCP is not configured so callers degrade gracefully.
        """
        if self._mcp_client is not None:
            return self._mcp_client
        client = create_cockroach_mcp_client()
        return client if client.is_configured else None

    def _get_retriever(self) -> BeliefRetriever:
        if self._retriever is not None:
            return self._retriever
        return create_belief_retriever()

    def _get_reasoning_client(self) -> BedrockReasoningClient:
        if self._reasoning_client is not None:
            return self._reasoning_client
        return create_reasoning_client()

    def _validate(
        self, evidence_content: str, source: str, agent_id: Optional[str]
    ) -> None:
        if not evidence_content or not evidence_content.strip():
            raise IncidentValidationError("Evidence content cannot be empty")
        if not source or not source.strip():
            raise IncidentValidationError("Evidence source cannot be empty")
        if agent_id is not None and not agent_id.strip():
            raise IncidentValidationError("agent_id cannot be empty")

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def analyze_incident(
        self,
        evidence_content: str,
        source: str,
        agent_id: Optional[str] = None,
        revised_belief_id: Optional[UUID] = None,
        statement: Optional[str] = None,
    ) -> IncidentAnalysis:
        """Analyze an incident against persistent memory.

        Args:
            evidence_content: The incident evidence text.
            source: Source of the evidence (e.g., "monitoring-system").
            agent_id: Optional agent/actor metadata. Defaults to
                ``DEFAULT_AGENT_ID``.
            revised_belief_id: Optional explicit reference to a revised
                (historical) belief that supporting evidence should re-establish
                as a new active generation. When omitted, the normal
                retrieval -> reasoning -> contradiction path is used.
            statement: Optional statement for the newly established generation
                (only used with ``revised_belief_id``). Defaults to the revised
                belief's own statement.

        Returns:
            IncidentAnalysis describing what happened.

        Raises:
            IncidentValidationError: Invalid incident payload.
            IncidentRetrievalError: Retrieval unavailable.
            IncidentReasoningError: Reasoning unavailable.
            IncidentConsistencyError: Consistency/revision failure.
            IncidentDecisionLookupError: Decision/blast-radius lookup failure.
            IncidentActionSafetyError: Action safety verification failure.
        """
        self._validate(evidence_content, source, agent_id)
        agent = agent_id if agent_id is not None else DEFAULT_AGENT_ID
        analyzed_at = datetime.now()

        if revised_belief_id is not None:
            return self._analyze_supersession(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                revised_belief_id=revised_belief_id,
                statement=statement,
                analyzed_at=analyzed_at,
            )

        return self._analyze_contradiction(
            evidence_content=evidence_content,
            source=source,
            agent=agent,
            analyzed_at=analyzed_at,
        )

    # ------------------------------------------------------------------ #
    # Normal path: retrieval -> reasoning -> contradiction -> revision
    # ------------------------------------------------------------------ #

    def _analyze_contradiction(
        self,
        evidence_content: str,
        source: str,
        agent: str,
        analyzed_at: datetime,
    ) -> IncidentAnalysis:
        retriever = self._get_retriever()
        try:
            beliefs = retriever.retrieve_similar_beliefs(
                query_text=evidence_content,
                limit=self._max_candidates,
                similarity_threshold=self._similarity_threshold,
            )
        except RetrievalValidationError as e:
            raise IncidentValidationError(f"Retrieval validation failed: {e}") from e
        except RetrievalProviderError as e:
            raise IncidentRetrievalError(
                f"Retrieval provider unavailable: {e}", original_error=e
            ) from e
        except RetrievalError as e:
            raise IncidentRetrievalError(f"Retrieval failed: {e}", original_error=e) from e

        if not beliefs:
            return self._no_change_result(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                analyzed_at=analyzed_at,
                outcome=IncidentOutcome.NO_RELEVANT_BELIEFS,
                assessment="No semantically related active beliefs found.",
            )

        reasoning_client = self._get_reasoning_client()
        incident_candidates: List[IncidentCandidate] = []
        pairings: List[CandidateAssessment] = []
        current_belief: Optional[BeliefCandidate] = None
        try:
            for belief in beliefs:
                current_belief = belief
                assessment = reasoning_client.evaluate_evidence(
                    belief_statement=belief.statement,
                    evidence_content=evidence_content,
                )
                incident_candidates.append(
                    IncidentCandidate(
                        belief_id=belief.belief_id,
                        statement=belief.statement,
                        similarity=belief.similarity,
                        contradicts=assessment.contradicts,
                        reasoning=assessment.reasoning,
                    )
                )
                pairings.append(CandidateAssessment(belief=belief, assessment=assessment))
        except ReasoningConfigurationError as e:
            raise IncidentReasoningError(
                "Reasoning configuration unavailable", candidate=current_belief, original_error=e
            ) from e
        except ReasoningValidationError as e:
            raise IncidentReasoningError(
                f"Reasoning validation failed: {e}", candidate=current_belief, original_error=e
            ) from e
        except ReasoningError as e:
            raise IncidentReasoningError(
                f"Reasoning failed: {e}", candidate=current_belief, original_error=e
            ) from e

        contradicting = [c for c in incident_candidates if c.contradicts]

        if not contradicting:
            return self._no_change_result(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                analyzed_at=analyzed_at,
                outcome=IncidentOutcome.SUPPORTING_EVIDENCE,
                assessment=(
                    f"Evaluated {len(incident_candidates)} candidate belief(s); "
                    "none contradicted by the evidence."
                ),
                candidates=incident_candidates,
            )

        # Reuse the existing processing/consistency kernel. The precomputed
        # analysis avoids a second retrieval/reasoning pass while preserving the
        # kernel's authoritative contradiction selection and revision input.
        analysis = EvidenceAnalysisResult(
            evidence_content=evidence_content,
            source=source,
            analyzed_at=analyzed_at,
            candidates=pairings,
        )
        processor = create_evidence_processor(
            analyzer=_PrecomputedAnalyzer(analysis),
            max_candidates=self._max_candidates,
            similarity_threshold=self._similarity_threshold,
        )
        try:
            proc_result = processor.process_evidence(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
            )
        except ProcessingError as e:
            raise IncidentConsistencyError(
                f"Evidence processing failed: {e}", original_error=e
            ) from e

        if proc_result.outcome == ProcessingOutcome.REVISION_FAILED:
            raise IncidentConsistencyError(
                f"Belief revision failed: {proc_result.error_message}"
            )
        if proc_result.outcome == ProcessingOutcome.REVIEW_REQUIRED:
            return self._no_change_result(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                analyzed_at=analyzed_at,
                outcome=IncidentOutcome.REVIEW_REQUIRED,
                assessment=f"Ambiguous contradiction: {proc_result.error_message}",
                candidates=incident_candidates,
                warnings=[proc_result.error_message or "Ambiguous contradiction selection"],
            )
        if proc_result.outcome != ProcessingOutcome.REVISION_COMMITTED:
            raise IncidentConsistencyError(
                f"Unexpected processing outcome '{proc_result.outcome.value}' "
                "during incident analysis"
            )

        changed_belief_id = proc_result.affected_belief_id
        changed_statement = self._statement_for(incident_candidates, changed_belief_id)

        belief_changes = [
            BeliefChange(
                belief_id=changed_belief_id,
                statement=changed_statement or proc_result.previous_belief_statement or "",
                change_type="revision",
                previous_status=proc_result.previous_status,
                new_status=proc_result.new_status,
                previous_confidence=proc_result.previous_confidence,
                new_confidence=proc_result.new_confidence,
                evidence_id=proc_result.evidence_id,
            )
        ]
        lifecycle = LifecycleSummary(
            changed=True,
            kind="revision",
            affected_belief_id=changed_belief_id,
            confidence=proc_result.new_confidence,
        )

        blast_radius = self._blast_radius_or_raise(changed_belief_id)
        affected_decisions = self._decisions_from_report(blast_radius)
        affected_decision_ids = {d.decision_id for d in affected_decisions}
        if proc_result.invalidated_decision_ids:
            affected_decision_ids.update(proc_result.invalidated_decision_ids)
        action_safety = self._assess_action_safety(affected_decision_ids)
        mcp_inspection = self._inspect_belief_via_mcp(changed_belief_id)

        return IncidentAnalysis(
            evidence_content=evidence_content,
            source=source,
            agent_id=agent,
            analyzed_at=analyzed_at,
            outcome=IncidentOutcome.BELIEF_REVISED,
            candidates=incident_candidates,
            evidence_assessment=(
                f"Confirmed contradiction for belief {changed_belief_id}: "
                f"{self._contradiction_reason(incident_candidates, changed_belief_id)}"
            ),
            lifecycle=lifecycle,
            beliefs=belief_changes,
            decisions=affected_decisions,
            actions=action_safety,
            blast_radius=blast_radius,
            mcp_inspection=mcp_inspection,
        )

    # ------------------------------------------------------------------ #
    # Supersession path: supporting evidence against a revised belief
    # ------------------------------------------------------------------ #

    def _analyze_supersession(
        self,
        evidence_content: str,
        source: str,
        agent: str,
        revised_belief_id: UUID,
        statement: Optional[str],
        analyzed_at: datetime,
    ) -> IncidentAnalysis:
        belief = get_belief(revised_belief_id)
        if belief is None:
            raise IncidentValidationError(f"Belief not found: {revised_belief_id}")
        if belief["status"] != "revised":
            raise IncidentValidationError(
                f"Cannot supersede belief {revised_belief_id} with status "
                f"'{belief['status']}'; establishment requires a revised belief"
            )

        reasoning_client = self._get_reasoning_client()
        try:
            assessment = reasoning_client.evaluate_evidence(
                belief_statement=belief["statement"],
                evidence_content=evidence_content,
            )
        except ReasoningConfigurationError as e:
            raise IncidentReasoningError(
                "Reasoning configuration unavailable", original_error=e
            ) from e
        except ReasoningValidationError as e:
            raise IncidentReasoningError(
                f"Reasoning validation failed: {e}", original_error=e
            ) from e
        except ReasoningError as e:
            raise IncidentReasoningError(
                f"Reasoning failed: {e}", original_error=e
            ) from e

        candidate = IncidentCandidate(
            belief_id=revised_belief_id,
            statement=belief["statement"],
            contradicts=assessment.contradicts,
            reasoning=assessment.reasoning,
            similarity=None,
        )

        blast_radius = self._blast_radius_or_raise(revised_belief_id)
        affected_decisions = self._decisions_from_report(blast_radius)
        affected_decision_ids = {d.decision_id for d in affected_decisions}
        action_safety = self._assess_action_safety(affected_decision_ids)

        if assessment.contradicts:
            # Evidence contradicts an already-revised belief: no lifecycle
            # change. The historical belief is never reactivated.
            mcp_inspection = self._inspect_belief_via_mcp(revised_belief_id)
            return IncidentAnalysis(
                evidence_content=evidence_content,
                source=source,
                agent_id=agent,
                analyzed_at=analyzed_at,
                outcome=IncidentOutcome.NO_LIFECYCLE_CHANGE,
                candidates=[candidate],
                evidence_assessment=(
                    f"Evidence contradicts the already-revised belief "
                    f"{revised_belief_id}; no lifecycle change."
                ),
                lifecycle=LifecycleSummary(changed=False, kind="none"),
                decisions=affected_decisions,
                actions=action_safety,
                blast_radius=blast_radius,
                mcp_inspection=mcp_inspection,
                warnings=[
                    "Evidence contradicts a revised belief; the historical "
                    "belief is not reactivated and no new generation was created."
                ],
            )

        # Supporting evidence: establish a new active generation via the
        # existing establishment/supersession kernel.
        new_statement = statement if statement is not None else belief["statement"]
        establishment_input = EstablishmentInput(
            supersedes_belief_id=revised_belief_id,
            statement=new_statement,
            evidence_content=evidence_content,
            evidence_source=source,
            evidence_agent_id=agent,
            agent_id=agent,
        )
        try:
            est_result = establish_belief_generation(
                establishment_input, embedding_provider=self._embedding_provider
            )
        except ConsistencyValidationError as e:
            raise IncidentConsistencyError(
                f"Belief generation establishment failed: {e}", original_error=e
            ) from e
        except ConsistencyConcurrencyError as e:
            raise IncidentConsistencyError(
                f"Belief generation establishment failed due to concurrency conflict: {e}",
                original_error=e,
            ) from e
        except Exception as e:
            raise IncidentConsistencyError(
                f"Belief generation establishment transaction failed: {e}",
                original_error=e,
            ) from e

        # Recompute blast radius now that the lineage includes the new
        # generation (the report exposes B2 but B1's dependents stay on B1).
        blast_radius = self._blast_radius_or_raise(revised_belief_id)
        affected_decisions = self._decisions_from_report(blast_radius)
        affected_decision_ids = {d.decision_id for d in affected_decisions}
        action_safety = self._assess_action_safety(affected_decision_ids)
        mcp_inspection = self._inspect_belief_via_mcp(revised_belief_id)

        return IncidentAnalysis(
            evidence_content=evidence_content,
            source=source,
            agent_id=agent,
            analyzed_at=analyzed_at,
            outcome=IncidentOutcome.NEW_GENERATION_ESTABLISHED,
            candidates=[candidate],
            evidence_assessment=(
                f"Supporting evidence established a new active generation "
                f"{est_result.belief_id} superseding {revised_belief_id}."
            ),
            lifecycle=LifecycleSummary(
                changed=True,
                kind="establishment",
                affected_belief_id=revised_belief_id,
                new_generation_belief_id=est_result.belief_id,
                supersedes_belief_id=est_result.supersedes_belief_id,
                confidence=est_result.confidence,
            ),
            beliefs=[
                BeliefChange(
                    belief_id=est_result.belief_id,
                    statement=new_statement,
                    change_type="establishment",
                    new_status=est_result.status,
                    new_confidence=est_result.confidence,
                    supersedes_belief_id=est_result.supersedes_belief_id,
                    evidence_id=est_result.evidence_id,
                )
            ],
            decisions=affected_decisions,
            actions=action_safety,
            blast_radius=blast_radius,
            mcp_inspection=mcp_inspection,
        )

    # ------------------------------------------------------------------ #
    # Decision impact + action safety
    # ------------------------------------------------------------------ #

    def _blast_radius_or_raise(self, belief_id: UUID) -> BlastRadiusReport:
        try:
            return get_belief_blast_radius(belief_id)
        except Exception as e:
            raise IncidentDecisionLookupError(
                f"Failed to compute blast radius for belief {belief_id}: {e}",
                original_error=e,
            ) from e

    def _decision_or_raise(self, decision_id: UUID):
        try:
            return get_decision(decision_id)
        except Exception as e:
            raise IncidentDecisionLookupError(
                f"Failed to read decision {decision_id}: {e}", original_error=e
            ) from e

    def _decisions_from_report(
        self, report: BlastRadiusReport
    ) -> List[AffectedDecision]:
        return [
            AffectedDecision(
                decision_id=d.decision_id,
                description=d.decision_statement,
                status=d.decision_state,
                relevant_belief_id=d.relevant_belief_id,
                is_operationally_affected=d.is_operationally_affected,
                is_historically_affected=d.is_historically_affected,
                is_executed=d.is_executed,
            )
            for d in report.dependents
        ]

    def _assess_action_safety(self, decision_ids) -> List[ActionSafety]:
        """Report action safety for decisions affected by this analysis.

        The existing execute_action() guard is exercised ONLY for actions whose
        decision is not approved (a stale/invalid decision must block). It is
        never exercised against an approved decision, so an analysis can never
        transition an action to executed.
        """
        if not decision_ids:
            return []

        try:
            all_actions = list_actions()
        except Exception as e:
            raise IncidentActionSafetyError(
                f"Failed to read actions: {e}", original_error=e
            ) from e

        relevant = [a for a in all_actions if a.decision_id in decision_ids]
        safety: List[ActionSafety] = []

        for action in relevant:
            decision = self._decision_or_raise(action.decision_id)

            if decision is None:
                safety.append(
                    ActionSafety(
                        action_id=action.id,
                        decision_id=action.decision_id,
                        action_status=action.status,
                        can_execute=False,
                        execution_ref=action.execution_ref,
                        blocked_reason="Associated decision not found",
                    )
                )
                continue

            if action.status != "pending":
                safety.append(
                    ActionSafety(
                        action_id=action.id,
                        decision_id=action.decision_id,
                        action_status=action.status,
                        can_execute=False,
                        execution_ref=action.execution_ref,
                        blocked_reason=f"Action is not pending (status '{action.status}')",
                    )
                )
                continue

            if decision.status == "approved":
                # Approved decision + pending action: report actionable but do
                # NOT exercise the guard (that would execute the action).
                safety.append(
                    ActionSafety(
                        action_id=action.id,
                        decision_id=action.decision_id,
                        action_status=action.status,
                        can_execute=True,
                        execution_ref=action.execution_ref,
                        execution_verified=False,
                    )
                )
                continue

            # Decision is not approved: the guard must reject the transition.
            blocked_reason = None
            try:
                execute_action(action.id, execution_ref=action.execution_ref)
                raise IncidentActionSafetyError(
                    f"Action guard unexpectedly allowed execution of action "
                    f"{action.id} while decision {action.decision_id} is "
                    f"'{decision.status}'"
                )
            except DecisionNotApprovedError as e:
                blocked_reason = str(e)
            except DependencyBeliefNotActiveError as e:
                blocked_reason = str(e)
            except ActionNotPendingError as e:
                blocked_reason = str(e)
            except ActionAlreadyExecutedError as e:
                blocked_reason = str(e)
            except ActionExecutionTransactionError as e:
                raise IncidentActionSafetyError(
                    f"Action safety check failed: {e}", original_error=e
                ) from e

            safety.append(
                ActionSafety(
                    action_id=action.id,
                    decision_id=action.decision_id,
                    action_status=action.status,
                    can_execute=False,
                    execution_ref=action.execution_ref,
                    blocked_reason=blocked_reason,
                    execution_verified=True,
                )
            )

        return safety

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _no_change_result(
        evidence_content: str,
        source: str,
        agent: str,
        analyzed_at: datetime,
        outcome: IncidentOutcome,
        assessment: str,
        candidates: Optional[List[IncidentCandidate]] = None,
        warnings: Optional[List[str]] = None,
    ) -> IncidentAnalysis:
        return IncidentAnalysis(
            evidence_content=evidence_content,
            source=source,
            agent_id=agent,
            analyzed_at=analyzed_at,
            outcome=outcome,
            candidates=candidates or [],
            evidence_assessment=assessment,
            lifecycle=LifecycleSummary(changed=False, kind="none"),
            warnings=warnings or [],
        )

    @staticmethod
    def _statement_for(
        candidates: List[IncidentCandidate], belief_id: UUID
    ) -> Optional[str]:
        for c in candidates:
            if c.belief_id == belief_id:
                return c.statement
        return None

    @staticmethod
    def _contradiction_reason(
        candidates: List[IncidentCandidate], belief_id: UUID
    ) -> str:
        for c in candidates:
            if c.belief_id == belief_id:
                return c.reasoning
        return ""

    # ------------------------------------------------------------------ #
    # MCP read-only inspection (optional, graceful degradation)
    # ------------------------------------------------------------------ #

    def _inspect_belief_via_mcp(self, belief_id: UUID) -> McpInspectionResult:
        """Inspect a belief's live memory state via CockroachDB Managed MCP.

        This is an optional observation stage. If MCP is not configured or the
        connection fails, the analysis degrades gracefully: the result is
        marked unavailable and the incident continues without fabricated data.
        """
        client = self._get_mcp_client()
        if client is None:
            return McpInspectionResult(
                available=False,
                observation="MCP inspection unavailable: COCKROACHDB_MCP_API_KEY is not set",
                unavailable_reason="MCP is not configured",
            )
        try:
            inspection = client.inspect_belief_dependencies(belief_id)
        except Exception as e:
            return McpInspectionResult(
                available=False,
                observation=f"MCP inspection unavailable: {e}",
                unavailable_reason=str(e),
            )
        tools = list(inspection.get("tools") or [])
        data = inspection.get("data") or {}
        belief = data.get("belief")
        dependents = data.get("dependents") or []
        actions = data.get("actions") or []

        observations = []
        if belief:
            status = belief.get("status")
            if status:
                observations.append(
                    f"Belief {belief.get('id')} is {status} (live CockroachDB "
                    f"state via MCP)."
                )
        for dep in dependents:
            decision_id = self._row_val(dep, "decision_id")
            belief_id = self._row_val(dep, "relevant_belief_id")
            state = self._row_val(dep, "decision_state")
            if decision_id and belief_id and state:
                observations.append(
                    f"Decision {decision_id} depends on belief {belief_id} and "
                    f"is {state}."
                )
        for action in actions:
            action_id = self._row_val(action, "id")
            action_status = self._row_val(action, "status")
            if action_id and action_status:
                observations.append(f"Action {action_id} is {action_status}.")
        if not observations:
            observations.append("MCP inspection found no observable state.")

        return McpInspectionResult(
            available=True,
            observation=" ".join(observations),
            tools=tools,
            detail=data,
        )

    @staticmethod
    def _row_val(row, column: str, fallback=None):
        if isinstance(row, dict):
            return row.get(column, fallback)
        if isinstance(row, (list, tuple)):
            aliases = {
                "id": 0,
                "statement": 1,
                "status": 2,
                "decision_id": 0,
                "decision_state": 2,
                "relevant_belief_id": 3,
                "is_executed": 4,
            }
            idx = aliases.get(column)
            if idx is not None and idx < len(row):
                return row[idx]
        return fallback


def create_incident_analyzer(
    retriever: Optional[BeliefRetriever] = None,
    reasoning_client: Optional[BedrockReasoningClient] = None,
    embedding_provider: Optional[EmbeddingProvider] = None,
    max_candidates: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    mcp_client: Optional[CockroachMCPClient] = None,
) -> IncidentAnalyzer:
    """Factory function to create an IncidentAnalyzer from configuration.

    Args:
        retriever: Optional pre-configured belief retriever.
        reasoning_client: Optional pre-configured reasoning client.
        embedding_provider: Optional embedding provider used for belief
            generation establishment.
        max_candidates: Max retrieval candidates (default: 5, or env var
            AGENT_MAX_CANDIDATES).
        similarity_threshold: Min retrieval similarity (or env var
            AGENT_SIMILARITY_THRESHOLD).
        mcp_client: Optional pre-configured CockroachDB Managed MCP client.
            When omitted, a client is built from environment configuration.
    """
    effective_max = max_candidates
    if effective_max is None:
        env_max = os.getenv("AGENT_MAX_CANDIDATES")
        effective_max = int(env_max) if env_max else 5

    effective_threshold = similarity_threshold
    if effective_threshold is None:
        env_threshold = os.getenv("AGENT_SIMILARITY_THRESHOLD")
        effective_threshold = float(env_threshold) if env_threshold else None

    return IncidentAnalyzer(
        retriever=retriever,
        reasoning_client=reasoning_client,
        embedding_provider=embedding_provider,
        max_candidates=effective_max,
        similarity_threshold=effective_threshold,
        mcp_client=mcp_client,
    )


def analyze_incident(
    evidence_content: str,
    source: str,
    agent_id: Optional[str] = None,
    revised_belief_id: Optional[UUID] = None,
    statement: Optional[str] = None,
    retriever: Optional[BeliefRetriever] = None,
    reasoning_client: Optional[BedrockReasoningClient] = None,
    embedding_provider: Optional[EmbeddingProvider] = None,
    max_candidates: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    mcp_client: Optional[CockroachMCPClient] = None,
) -> IncidentAnalysis:
    """Convenience function to analyze an incident with a default analyzer.

    Args:
        evidence_content: The incident evidence text.
        source: Source of the evidence.
        agent_id: Optional agent/actor metadata.
        revised_belief_id: Optional reference to a revised belief to supersede.
        statement: Optional statement for a newly established generation.
        retriever: Optional pre-configured retriever.
        reasoning_client: Optional pre-configured reasoning client.
        embedding_provider: Optional embedding provider for establishment.
        max_candidates: Max retrieval candidates.
        similarity_threshold: Min retrieval similarity.
        mcp_client: Optional pre-configured CockroachDB Managed MCP client.

    Returns:
        IncidentAnalysis.

    Raises:
        The typed IncidentError subclasses documented on
        IncidentAnalyzer.analyze_incident.
    """
    analyzer = create_incident_analyzer(
        retriever=retriever,
        reasoning_client=reasoning_client,
        embedding_provider=embedding_provider,
        max_candidates=max_candidates,
        similarity_threshold=similarity_threshold,
        mcp_client=mcp_client,
    )
    return analyzer.analyze_incident(
        evidence_content=evidence_content,
        source=source,
        agent_id=agent_id,
        revised_belief_id=revised_belief_id,
        statement=statement,
    )
