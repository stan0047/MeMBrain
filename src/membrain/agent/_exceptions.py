"""Typed exceptions for the memBrain incident response workflow.

The workflow distinguishes failure categories so that an infrastructure
failure is never silently converted into "no relevant beliefs":

- invalid input            -> IncidentValidationError
- retrieval unavailable    -> IncidentRetrievalError
- reasoning unavailable    -> IncidentReasoningError
- consistency/revision     -> IncidentConsistencyError
- decision lookup failure  -> IncidentDecisionLookupError
- action safety failure    -> IncidentActionSafetyError

Domain errors raised by the existing layers are preserved via
``original_error`` and wrapped only with application context.
"""

from __future__ import annotations

from typing import Optional


class IncidentError(Exception):
    """Base exception for incident analysis errors."""


class IncidentValidationError(IncidentError):
    """Raised when the incident payload is invalid."""


class IncidentRetrievalError(IncidentError):
    """Raised when semantic retrieval is unavailable or fails."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class IncidentReasoningError(IncidentError):
    """Raised when the reasoning provider is unavailable or fails."""

    def __init__(
        self,
        message: str,
        candidate: Optional[object] = None,
        original_error: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.candidate = candidate
        self.original_error = original_error


class IncidentConsistencyError(IncidentError):
    """Raised when the consistency/revision kernel fails."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class IncidentDecisionLookupError(IncidentError):
    """Raised when the decision/blast-radius lookup fails."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class IncidentActionSafetyError(IncidentError):
    """Raised when the action safety verification itself fails."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error
