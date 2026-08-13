"""Evidence contradiction analysis orchestrator for memBrain.

This module integrates BeliefRetriever and BedrockReasoningClient to analyze
new evidence against existing beliefs.

The pipeline is strictly read-only and does not modify any epistemic state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence
from uuid import UUID

from membrain.retrieval import (
    BeliefCandidate,
    BeliefRetriever,
    RetrievalError,
    RetrievalProviderError,
    RetrievalValidationError,
    create_belief_retriever,
)
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
    ValidationError as ReasoningValidationError,
    ConfigurationError as ReasoningConfigurationError,
    create_reasoning_client,
)


@dataclass(frozen=True)
class CandidateAssessment:
    """A candidate belief paired with its contradiction assessment.
    
    Attributes:
        belief: The candidate belief retrieved from the database.
        assessment: The contradiction assessment from the reasoning layer.
    """
    belief: BeliefCandidate
    assessment: ContradictionAssessment


@dataclass(frozen=True)
class EvidenceAnalysisResult:
    """Complete result of analyzing evidence against existing beliefs.
    
    Attributes:
        evidence_content: The original evidence text.
        source: Source of the evidence (e.g., agent ID, system name).
        analyzed_at: Timestamp when analysis was performed.
        candidates: List of candidate beliefs with their contradiction assessments.
    """
    evidence_content: str
    source: str
    analyzed_at: datetime
    candidates: List[CandidateAssessment]


class PipelineError(Exception):
    """Base exception for pipeline errors."""
    pass


class PipelineValidationError(PipelineError):
    """Raised when pipeline input validation fails."""
    pass


class PipelineRetrievalError(PipelineError):
    """Raised when retrieval fails during pipeline execution.
    
    Wraps RetrievalError to provide pipeline-specific context.
    """
    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class PipelineReasoningError(PipelineError):
    """Raised when reasoning fails for a candidate during pipeline execution.
    
    This wraps the reasoning error and includes the candidate belief
    that caused the failure, allowing the caller to decide how to handle it.
    """
    def __init__(self, message: str, candidate: BeliefCandidate, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.candidate = candidate
        self.original_error = original_error


class EvidenceAnalyzer:
    """Orchestrates evidence contradiction analysis.
    
    This class coordinates the retrieval and reasoning layers to analyze
    new evidence against semantically similar existing beliefs.
    
    The analyzer is stateless and thread-safe. All configuration is passed
    at construction time or via environment variables.
    
    Example:
        analyzer = EvidenceAnalyzer()
        result = analyzer.analyze_evidence(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system"
        )
    """
    
    def __init__(
        self,
        retriever: Optional[BeliefRetriever] = None,
        reasoning_client: Optional[BedrockReasoningClient] = None,
    ) -> None:
        """Initialize the evidence analyzer.
        
        Args:
            retriever: BeliefRetriever instance. If None, creates one via
                      create_belief_retriever() using env vars.
            reasoning_client: BedrockReasoningClient instance. If None, creates
                              one via create_reasoning_client() using env vars.
        """
        self._retriever = retriever
        self._reasoning_client = reasoning_client
    
    def _get_retriever(self) -> BeliefRetriever:
        """Get or create the belief retriever."""
        if self._retriever is not None:
            return self._retriever
        return create_belief_retriever()
    
    def _get_reasoning_client(self) -> BedrockReasoningClient:
        """Get or create the reasoning client."""
        if self._reasoning_client is not None:
            return self._reasoning_client
        return create_reasoning_client()
    
    def _validate_evidence(self, evidence_content: str, source: str) -> None:
        """Validate evidence input."""
        if not evidence_content or not evidence_content.strip():
            raise PipelineValidationError("Evidence content cannot be empty")
        if not source or not source.strip():
            raise PipelineValidationError("Evidence source cannot be empty")
    
    def analyze_evidence(
        self,
        evidence_content: str,
        source: str,
        limit: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        statuses: Optional[Sequence[str]] = None,
    ) -> EvidenceAnalysisResult:
        """Analyze evidence against existing beliefs for contradictions.
        
        This method:
        1. Validates the evidence input
        2. Retrieves candidate beliefs via semantic search
        3. For each candidate, evaluates contradiction using the reasoning layer
        4. Returns structured analysis result
        
        Args:
            evidence_content: The new evidence text to analyze.
            source: Source of the evidence (e.g., agent ID, monitoring system).
            limit: Maximum number of candidate beliefs to retrieve (overrides retriever default).
            similarity_threshold: Minimum similarity to include candidate (overrides retriever default).
            
        Returns:
            EvidenceAnalysisResult containing original evidence, source, timestamp,
            and list of CandidateAssessment objects.
            
        Raises:
            PipelineValidationError: If evidence_content or source is empty.
            PipelineRetrievalError: If retrieval fails (provider unavailable, etc.).
            PipelineReasoningError: If reasoning fails for any candidate.
        """
        self._validate_evidence(evidence_content, source)
        
        # Step 1: Retrieve candidate beliefs
        retriever = self._get_retriever()
        try:
            candidates = retriever.retrieve_similar_beliefs(
                query_text=evidence_content,
                limit=limit,
                similarity_threshold=similarity_threshold,
                statuses=statuses,
            )
        except RetrievalValidationError as e:
            raise PipelineValidationError(f"Retrieval validation failed: {e}") from e
        except RetrievalProviderError as e:
            raise PipelineRetrievalError(f"Retrieval provider error: {e}", original_error=e) from e
        except RetrievalError as e:
            raise PipelineRetrievalError(f"Retrieval failed: {e}", original_error=e) from e
        
        # Step 2: Evaluate contradiction for each candidate
        reasoning_client = self._get_reasoning_client()
        candidate_assessments = []
        
        for candidate in candidates:
            try:
                assessment = reasoning_client.evaluate_evidence(
                    belief_statement=candidate.statement,
                    evidence_content=evidence_content,
                )
                candidate_assessments.append(CandidateAssessment(
                    belief=candidate,
                    assessment=assessment,
                ))
            except ReasoningValidationError as e:
                raise PipelineReasoningError(
                    f"Reasoning validation failed for belief {candidate.belief_id}: {e}",
                    candidate=candidate,
                    original_error=e,
                ) from e
            except ReasoningConfigurationError as e:
                raise PipelineReasoningError(
                    f"Reasoning configuration error for belief {candidate.belief_id}: {e}",
                    candidate=candidate,
                    original_error=e,
                ) from e
            except ReasoningError as e:
                raise PipelineReasoningError(
                    f"Reasoning failed for belief {candidate.belief_id}: {e}",
                    candidate=candidate,
                    original_error=e,
                ) from e
        
        return EvidenceAnalysisResult(
            evidence_content=evidence_content,
            source=source,
            analyzed_at=datetime.now(),
            candidates=candidate_assessments,
        )


def create_evidence_analyzer(
    retriever: Optional[BeliefRetriever] = None,
    reasoning_client: Optional[BedrockReasoningClient] = None,
) -> EvidenceAnalyzer:
    """Factory function to create an EvidenceAnalyzer from configuration.
    
    Args:
        retriever: Optional pre-configured BeliefRetriever.
        reasoning_client: Optional pre-configured BedrockReasoningClient.
        
    Returns:
        Configured EvidenceAnalyzer instance.
    """
    return EvidenceAnalyzer(
        retriever=retriever,
        reasoning_client=reasoning_client,
    )


def analyze_evidence(
    evidence_content: str,
    source: str,
    limit: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    statuses: Optional[Sequence[str]] = None,
    retriever: Optional[BeliefRetriever] = None,
    reasoning_client: Optional[BedrockReasoningClient] = None,
) -> EvidenceAnalysisResult:
    """Convenience function to analyze evidence with default analyzer.
    
    Args:
        evidence_content: The new evidence text to analyze.
        source: Source of the evidence.
        limit: Maximum number of candidates to retrieve.
        similarity_threshold: Minimum similarity threshold.
        retriever: Optional pre-configured retriever.
        reasoning_client: Optional pre-configured reasoning client.
        
    Returns:
        EvidenceAnalysisResult with contradiction assessments.
        
    Raises:
        PipelineValidationError: If input validation fails.
        PipelineRetrievalError: If retrieval fails.
        PipelineReasoningError: If reasoning fails for any candidate.
    """
    analyzer = EvidenceAnalyzer(
        retriever=retriever,
        reasoning_client=reasoning_client,
    )
    return analyzer.analyze_evidence(
        evidence_content=evidence_content,
        source=source,
        limit=limit,
        similarity_threshold=similarity_threshold,
        statuses=statuses,
    )
