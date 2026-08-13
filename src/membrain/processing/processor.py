"""Evidence processing orchestration for memBrain.

This module integrates the evidence contradiction analysis pipeline with the
consistency kernel to perform end-to-end epistemic revision operations.

The processing layer coordinates:
1. Semantic retrieval of candidate beliefs (active only)
2. Contradiction reasoning via GLM 4.7
3. Deterministic contradiction selection
4. Transactional belief revision via consistency kernel
5. Dependent decision invalidation (handled by consistency kernel)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from membrain.db.consistency import (
    RevisionInput,
    RevisionResult,
    ValidationError as ConsistencyValidationError,
    ConcurrencyError,
    revise_belief,
)
from membrain.pipeline import (
    EvidenceAnalysisResult,
    CandidateAssessment,
    EvidenceAnalyzer,
    PipelineError,
    PipelineValidationError,
    PipelineRetrievalError,
    PipelineReasoningError,
    analyze_evidence,
    create_evidence_analyzer,
)
from membrain.retrieval import BeliefCandidate
from membrain.reasoning import ContradictionAssessment


class ProcessingOutcome(Enum):
    """Outcome of evidence processing operation."""
    NO_CANDIDATES = "no_candidates"
    NO_CONTRADICTION = "no_contradiction"
    REVIEW_REQUIRED = "review_required"
    REVISION_COMMITTED = "revision_committed"
    RESTORATION_COMMITTED = "restoration_committed"
    REVISION_FAILED = "revision_failed"
    RETRIEVAL_FAILED = "retrieval_failed"
    REASONING_FAILED = "reasoning_failed"


@dataclass(frozen=True)
class EvidenceProcessingResult:
    """Complete result of processing evidence through the revision pipeline.
    
    Attributes:
        evidence_content: The original evidence text.
        source: Source of the evidence (e.g., agent ID, system name).
        agent: Agent that submitted the evidence.
        processed_at: Timestamp when processing completed.
        outcome: High-level outcome of the processing.
        affected_belief_id: ID of the belief that was revised (if any).
        previous_belief_statement: Statement of the belief before revision (if any).
        previous_confidence: Confidence of the belief before revision (if any).
        previous_status: Status of the belief before revision (if any).
        new_belief_statement: Statement of the belief after revision (if any).
        new_confidence: Confidence of the belief after revision (if any).
        new_status: Status of the belief after revision (if any).
        revision_id: ID of the belief revision record (if any).
        evidence_id: ID of the inserted evidence record (if any).
        invalidated_decision_ids: List of decision IDs that were invalidated (if any).
        reconsideration_decision_ids: List of invalid decision IDs queued for reconsideration.
        additional_results: Other revisions committed from the same evidence item.
        contradiction_reasoning: Reasoning from GLM for the selected contradiction (if any).
        contradiction_similarity: Similarity score of the selected candidate (if any).
        error_message: Error details if processing failed.
    """
    evidence_content: str
    source: str
    agent: str
    processed_at: datetime
    outcome: ProcessingOutcome
    affected_belief_id: Optional[UUID] = None
    previous_belief_statement: Optional[str] = None
    previous_confidence: Optional[float] = None
    previous_status: Optional[str] = None
    new_belief_statement: Optional[str] = None
    new_confidence: Optional[float] = None
    new_status: Optional[str] = None
    revision_id: Optional[UUID] = None
    evidence_id: Optional[UUID] = None
    invalidated_decision_ids: Optional[list[UUID]] = None
    reconsideration_decision_ids: Optional[list[UUID]] = None
    additional_results: Optional[list[EvidenceProcessingResult]] = None
    contradiction_reasoning: Optional[str] = None
    contradiction_similarity: Optional[float] = None
    error_message: Optional[str] = None


class ProcessingError(Exception):
    """Base exception for processing errors."""
    pass


class ProcessingValidationError(ProcessingError):
    """Raised when processing input validation fails."""
    pass


class ProcessingRetrievalError(ProcessingError):
    """Raised when retrieval fails during processing."""
    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class ProcessingReasoningError(ProcessingError):
    """Raised when reasoning fails during processing."""
    def __init__(self, message: str, candidate: Optional[BeliefCandidate] = None, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.candidate = candidate
        self.original_error = original_error


class ProcessingRevisionError(ProcessingError):
    """Raised when revision transaction fails."""
    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


# Confidence policy constants (from technical design section 7)
CONTRADICTION_NEW_CONFIDENCE = 0.15
CONTRADICTION_NEW_STATUS = "revised"
SUPPORT_NEW_CONFIDENCE = 0.80
SUPPORT_NEW_STATUS = "active"


class EvidenceProcessor:
    """Orchestrates end-to-end evidence processing and belief revision.
    
    This class coordinates the full pipeline:
    1. Analyzes evidence against active beliefs via EvidenceAnalyzer
    2. Selects a single contradiction candidate using deterministic policy
    3. Executes transactional revision via consistency kernel (revise_belief)
    
    The processor is stateless and thread-safe. All configuration is passed
    at construction time.
    
    Example:
        processor = EvidenceProcessor()
        result = processor.process_evidence(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            agent="agent-c"
        )
    """
    
    def __init__(
        self,
        analyzer: Optional[EvidenceAnalyzer] = None,
        max_candidates: int = 5,
        similarity_threshold: Optional[float] = 0.7,
    ) -> None:
        """Initialize the evidence processor.
        
        Args:
            analyzer: EvidenceAnalyzer instance. If None, creates one via
                      create_evidence_analyzer() using env vars.
            max_candidates: Maximum number of candidate beliefs to retrieve.
            similarity_threshold: Minimum similarity to include candidate.
        """
        self._analyzer = analyzer
        self._max_candidates = max_candidates
        self._similarity_threshold = similarity_threshold
    
    def _get_analyzer(self) -> EvidenceAnalyzer:
        """Get or create the evidence analyzer."""
        if self._analyzer is not None:
            return self._analyzer
        return create_evidence_analyzer()
    
    def _validate_input(self, evidence_content: str, source: str, agent: str) -> None:
        """Validate processing input."""
        if not evidence_content or not evidence_content.strip():
            raise ProcessingValidationError("Evidence content cannot be empty")
        if not source or not source.strip():
            raise ProcessingValidationError("Evidence source cannot be empty")
        if not agent or not agent.strip():
            raise ProcessingValidationError("Agent cannot be empty")
    
    def _select_contradiction_candidate(
        self,
        analysis_result: EvidenceAnalysisResult
    ) -> Optional[CandidateAssessment]:
        """Select a single contradiction candidate using deterministic policy.
        
        Selection policy:
        1. Filter candidates where assessment.contradicts == True
        2. If zero: return None (no contradiction)
        3. If one: return that candidate
        4. If multiple: return the candidate with highest similarity score
           (strongest semantic match)
        
        Args:
            analysis_result: Result from evidence analysis pipeline.
            
        Returns:
            Selected CandidateAssessment, or None if no contradictions.
            
        Raises:
            ProcessingValidationError: If multiple candidates have identical
                similarity scores (ambiguous selection).
        """
        contradictory = [
            ca for ca in analysis_result.candidates
            if ca.assessment.contradicts
        ]
        
        if not contradictory:
            return None
        
        if len(contradictory) == 1:
            return contradictory[0]
        
        # Multiple contradictions - select highest similarity
        # Sort by similarity descending
        contradictory.sort(key=lambda ca: ca.belief.similarity, reverse=True)
        
        # Check for tie at top
        if len(contradictory) >= 2:
            top_sim = contradictory[0].belief.similarity
            second_sim = contradictory[1].belief.similarity
            if abs(top_sim - second_sim) < 1e-9:  # Essentially equal
                raise ProcessingValidationError(
                    f"Ambiguous contradiction selection: multiple candidates with "
                    f"similarity ~{top_sim:.3f}. Review required."
                )
        
        return contradictory[0]

    def _select_support_candidate(
        self,
        analysis_result: EvidenceAnalysisResult
    ) -> Optional[CandidateAssessment]:
        """Select one revised belief that the evidence appears to support.

        Prefer the explicit reasoning relationship. Older assessments without
        relationship are treated as support only when they propose a higher
        confidence.
        """
        supportive = [
            ca for ca in analysis_result.candidates
            if (
                not ca.assessment.contradicts
                and (
                    ca.assessment.relationship == "supports"
                    or ca.assessment.relationship is None
                )
                and ca.assessment.proposed_confidence is not None
                and ca.assessment.proposed_confidence > ca.belief.confidence
            )
        ]

        if not supportive:
            return None

        if len(supportive) == 1:
            return supportive[0]

        supportive.sort(
            key=lambda ca: (ca.assessment.proposed_confidence or 0.0, ca.belief.similarity),
            reverse=True,
        )

        if len(supportive) >= 2:
            top = supportive[0]
            second = supportive[1]
            if (
                abs((top.assessment.proposed_confidence or 0.0) - (second.assessment.proposed_confidence or 0.0)) < 1e-9
                and abs(top.belief.similarity - second.belief.similarity) < 1e-9
            ):
                raise ProcessingValidationError(
                    "Ambiguous support restoration selection: multiple candidates "
                    "with equal proposed confidence and similarity. Review required."
                )

        return supportive[0]
    
    def _build_revision_input(
        self,
        candidate: CandidateAssessment,
        evidence_content: str,
        source: str,
        agent: str,
    ) -> RevisionInput:
        """Build RevisionInput for the consistency kernel.
        
        Uses the deterministic confidence policy from technical design:
        - new_confidence = 0.15
        - new_status = "revised"
        
        The GLM's proposed_confidence is advisory only and NOT used.
        
        Args:
            candidate: The selected contradiction candidate.
            evidence_content: Original evidence text.
            source: Evidence source.
            agent: Agent performing the revision.
            
        Returns:
            RevisionInput for revise_belief().
        """
        return RevisionInput(
            belief_id=candidate.belief.belief_id,
            evidence_content=evidence_content,
            evidence_supports=False,  # contradiction
            evidence_source=source,
            evidence_agent_id=agent,
            new_confidence=CONTRADICTION_NEW_CONFIDENCE,
            new_status=CONTRADICTION_NEW_STATUS,
            revision_reason=candidate.assessment.reasoning,
            revision_agent_id=agent,
        )

    def _build_support_revision_input(
        self,
        candidate: CandidateAssessment,
        evidence_content: str,
        source: str,
        agent: str,
    ) -> RevisionInput:
        """Build RevisionInput for restoring confidence in a revised belief."""
        proposed = candidate.assessment.proposed_confidence
        new_confidence = proposed if proposed is not None else SUPPORT_NEW_CONFIDENCE
        new_confidence = max(candidate.belief.confidence, min(1.0, new_confidence))

        return RevisionInput(
            belief_id=candidate.belief.belief_id,
            evidence_content=evidence_content,
            evidence_supports=True,
            evidence_source=source,
            evidence_agent_id=agent,
            new_confidence=new_confidence,
            new_status=SUPPORT_NEW_STATUS,
            revision_reason=candidate.assessment.reasoning,
            revision_agent_id=agent,
        )
    
    def process_evidence(
        self,
        evidence_content: str,
        source: str,
        agent: str,
    ) -> EvidenceProcessingResult:
        """Process evidence through the full revision pipeline.
        
        This method:
        1. Validates input
        2. Analyzes evidence against active beliefs (retrieval + reasoning)
        3. Selects a single contradiction candidate (deterministic policy)
        4. If contradiction found, executes transactional revision
        5. Returns structured result with all relevant metadata
        
        Args:
            evidence_content: The new evidence text to process.
            source: Source of the evidence (e.g., "monitoring-system", "agent-b").
            agent: Agent performing the processing (for audit trail).
            
        Returns:
            EvidenceProcessingResult with outcome and all relevant metadata.
            
        Raises:
            ProcessingValidationError: If input validation fails.
            ProcessingRetrievalError: If retrieval fails.
            ProcessingReasoningError: If reasoning fails.
            ProcessingRevisionError: If revision transaction fails.
        """
        self._validate_input(evidence_content, source, agent)
        processed_at = datetime.now()
        
        # Step 1: Analyze evidence against active beliefs for contradictions.
        analyzer = self._get_analyzer()
        try:
            analysis_result = analyzer.analyze_evidence(
                evidence_content=evidence_content,
                source=source,
                limit=self._max_candidates,
                similarity_threshold=self._similarity_threshold,
                statuses=("active",),
            )
        except PipelineValidationError as e:
            raise ProcessingValidationError(f"Analysis validation failed: {e}") from e
        except PipelineRetrievalError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.RETRIEVAL_FAILED,
                error_message=str(e),
            )
        except PipelineReasoningError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REASONING_FAILED,
                error_message=f"Reasoning failed for belief {e.candidate.belief_id}: {e}",
            )
        except PipelineError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.RETRIEVAL_FAILED,
                error_message=str(e),
            )
        
        # Step 2: Always analyze revised beliefs for support/restoration too.
        try:
            restoration_result = analyzer.analyze_evidence(
                evidence_content=evidence_content,
                source=source,
                limit=self._max_candidates,
                similarity_threshold=self._similarity_threshold,
                statuses=("revised",),
            )
            selected_support = self._select_support_candidate(restoration_result)
        except PipelineValidationError as e:
            raise ProcessingValidationError(f"Analysis validation failed: {e}") from e
        except PipelineRetrievalError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.RETRIEVAL_FAILED,
                error_message=str(e),
            )
        except PipelineReasoningError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REASONING_FAILED,
                error_message=f"Reasoning failed for belief {e.candidate.belief_id}: {e}",
            )
        except PipelineError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.RETRIEVAL_FAILED,
                error_message=str(e),
            )
        except ProcessingValidationError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REVIEW_REQUIRED,
                error_message=str(e),
            )

        # Step 3: Select contradiction candidate
        try:
            selected = self._select_contradiction_candidate(analysis_result)
        except ProcessingValidationError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REVIEW_REQUIRED,
                error_message=str(e),
            )
        
        if selected is None and selected_support is None:
            outcome = (
                ProcessingOutcome.NO_CANDIDATES
                if not analysis_result.candidates and not restoration_result.candidates
                else ProcessingOutcome.NO_CONTRADICTION
            )
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=outcome,
            )

        if selected is None and selected_support is not None:
            support_input = self._build_support_revision_input(
                candidate=selected_support,
                evidence_content=evidence_content,
                source=source,
                agent=agent,
            )
            return self._commit_revision_result(
                revision_input=support_input,
                selected=selected_support,
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.RESTORATION_COMMITTED,
            )

        # Step 4: Execute contradiction revision. If the same evidence also
        # restores a revised belief, commit that too and attach it as an
        # additional result.
        revision_input = self._build_revision_input(
            candidate=selected,
            evidence_content=evidence_content,
            source=source,
            agent=agent,
        )

        primary_result = self._commit_revision_result(
            revision_input=revision_input,
            selected=selected,
            evidence_content=evidence_content,
            source=source,
            agent=agent,
            processed_at=processed_at,
            outcome=ProcessingOutcome.REVISION_COMMITTED,
        )

        if primary_result.outcome != ProcessingOutcome.REVISION_COMMITTED or selected_support is None:
            return primary_result

        support_input = self._build_support_revision_input(
            candidate=selected_support,
            evidence_content=evidence_content,
            source=source,
            agent=agent,
        )
        support_result = self._commit_revision_result(
            revision_input=support_input,
            selected=selected_support,
            evidence_content=evidence_content,
            source=source,
            agent=agent,
            processed_at=processed_at,
            outcome=ProcessingOutcome.RESTORATION_COMMITTED,
        )

        return replace(primary_result, additional_results=[support_result])

    def _commit_revision_result(
        self,
        revision_input: RevisionInput,
        selected: CandidateAssessment,
        evidence_content: str,
        source: str,
        agent: str,
        processed_at: datetime,
        outcome: ProcessingOutcome,
    ) -> EvidenceProcessingResult:
        """Commit a prepared revision and return the processing result."""
        try:
            revision_result = revise_belief(revision_input)
        except ConsistencyValidationError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REVISION_FAILED,
                error_message=f"Revision validation failed: {e}",
            )
        except ConcurrencyError as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REVISION_FAILED,
                error_message=f"Revision failed due to concurrency conflict: {e}",
            )
        except Exception as e:
            return EvidenceProcessingResult(
                evidence_content=evidence_content,
                source=source,
                agent=agent,
                processed_at=processed_at,
                outcome=ProcessingOutcome.REVISION_FAILED,
                error_message=f"Revision transaction failed: {e}",
            )
        
        # Step 5: Return successful result
        return EvidenceProcessingResult(
            evidence_content=evidence_content,
            source=source,
            agent=agent,
            processed_at=processed_at,
            outcome=outcome,
            affected_belief_id=revision_result.belief_id,
            previous_belief_statement=selected.belief.statement,
            previous_confidence=revision_result.previous_confidence,
            previous_status=revision_result.previous_status,
            new_belief_statement=selected.belief.statement,  # Statement unchanged, only confidence/status
            new_confidence=revision_result.new_confidence,
            new_status=revision_result.new_status,
            revision_id=revision_result.revision_id,
            evidence_id=revision_result.evidence_id,
            invalidated_decision_ids=revision_result.invalidated_decisions,
            reconsideration_decision_ids=revision_result.reconsideration_decisions,
            contradiction_reasoning=selected.assessment.reasoning,
            contradiction_similarity=selected.belief.similarity,
        )


def create_evidence_processor(
    analyzer: Optional[EvidenceAnalyzer] = None,
    max_candidates: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
) -> EvidenceProcessor:
    """Factory function to create an EvidenceProcessor from configuration.
    
    Args:
        analyzer: Optional pre-configured EvidenceAnalyzer.
        max_candidates: Maximum candidates to retrieve (default: 5, or env var).
        similarity_threshold: Minimum similarity threshold (default: 0.7, or env var).
        
    Returns:
        Configured EvidenceProcessor instance.
    """
    effective_max = max_candidates
    if effective_max is None:
        env_max = os.getenv("PROCESSING_MAX_CANDIDATES")
        effective_max = int(env_max) if env_max else 5
    
    effective_threshold = similarity_threshold
    if effective_threshold is None:
        env_threshold = os.getenv("PROCESSING_SIMILARITY_THRESHOLD")
        effective_threshold = float(env_threshold) if env_threshold else 0.7
    
    return EvidenceProcessor(
        analyzer=analyzer,
        max_candidates=effective_max,
        similarity_threshold=effective_threshold,
    )


def process_evidence(
    evidence_content: str,
    source: str,
    agent: str,
    analyzer: Optional[EvidenceAnalyzer] = None,
    max_candidates: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
) -> EvidenceProcessingResult:
    """Convenience function to process evidence with default processor.
    
    Args:
        evidence_content: The new evidence text to process.
        source: Source of the evidence.
        agent: Agent performing the processing.
        analyzer: Optional pre-configured EvidenceAnalyzer.
        max_candidates: Maximum candidates to retrieve.
        similarity_threshold: Minimum similarity threshold.
        
    Returns:
        EvidenceProcessingResult with outcome and metadata.
    """
    processor = create_evidence_processor(
        analyzer=analyzer,
        max_candidates=max_candidates,
        similarity_threshold=similarity_threshold,
    )
    return processor.process_evidence(
        evidence_content=evidence_content,
        source=source,
        agent=agent,
    )
