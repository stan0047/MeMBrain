"""Evidence processing orchestration for memBrain."""

from membrain.processing.processor import (
    CONTRADICTION_NEW_CONFIDENCE,
    CONTRADICTION_NEW_STATUS,
    SUPPORT_NEW_CONFIDENCE,
    SUPPORT_NEW_STATUS,
    EvidenceProcessor,
    EvidenceProcessingResult,
    ProcessingOutcome,
    ProcessingError,
    ProcessingValidationError,
    ProcessingRetrievalError,
    ProcessingReasoningError,
    ProcessingRevisionError,
    create_evidence_processor,
    process_evidence,
)

__all__ = [
    "CONTRADICTION_NEW_CONFIDENCE",
    "CONTRADICTION_NEW_STATUS",
    "SUPPORT_NEW_CONFIDENCE",
    "SUPPORT_NEW_STATUS",
    "EvidenceProcessor",
    "EvidenceProcessingResult",
    "ProcessingOutcome",
    "ProcessingError",
    "ProcessingValidationError",
    "ProcessingRetrievalError",
    "ProcessingReasoningError",
    "ProcessingRevisionError",
    "create_evidence_processor",
    "process_evidence",
]
