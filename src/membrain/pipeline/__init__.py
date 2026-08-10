"""Evidence contradiction analysis pipeline for memBrain.

This package provides the orchestration layer that integrates retrieval and reasoning
to analyze new evidence against existing beliefs.

Usage:
    from membrain.pipeline import analyze_evidence, EvidenceAnalysisResult
    
    result = analyze_evidence(
        evidence_content="Latency began before Deploy 742 was deployed.",
        source="monitoring-system",
        limit=5,
        similarity_threshold=0.7
    )
    
    for candidate in result.candidates:
        print(f"Belief: {candidate.belief.statement}")
        print(f"Contradicts: {candidate.assessment.contradicts}")
        print(f"Reasoning: {candidate.assessment.reasoning}")
"""

from membrain.pipeline.orchestrator import (
    EvidenceAnalysisResult,
    CandidateAssessment,
    EvidenceAnalyzer,
    analyze_evidence,
    create_evidence_analyzer,
    PipelineError,
    PipelineValidationError,
    PipelineRetrievalError,
    PipelineReasoningError,
)

__all__ = [
    "EvidenceAnalysisResult",
    "CandidateAssessment",
    "EvidenceAnalyzer",
    "analyze_evidence",
    "create_evidence_analyzer",
    "PipelineError",
    "PipelineValidationError",
    "PipelineRetrievalError",
    "PipelineReasoningError",
]