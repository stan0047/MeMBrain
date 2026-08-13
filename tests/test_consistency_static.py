import os
import pytest
from uuid import UUID
from unittest.mock import Mock, patch

# Static tests that don't require DATABASE_URL
# These test the data structures and validation logic


def test_revision_input_creation():
    """Test that RevisionInput can be created with valid data."""
    from membrain.db.consistency import RevisionInput
    
    input_data = RevisionInput(
        belief_id=UUID("12345678-1234-5678-1234-567812345678"),
        evidence_content="New contradicting evidence",
        evidence_supports=False,
        evidence_source="sensor-42",
        evidence_agent_id="agent-c",
        new_confidence=0.15,
        new_status="revised",
        revision_reason="Contradicting evidence found",
        revision_agent_id="agent-c"
    )
    
    assert input_data.belief_id == UUID("12345678-1234-5678-1234-567812345678")
    assert input_data.new_confidence == 0.15
    assert input_data.new_status == "revised"


def test_revision_input_validation_confidence_bounds():
    """Test that confidence bounds are validated."""
    from membrain.db.consistency import RevisionInput, ValidationError, _validate_revision_input
    
    # Test confidence > 1.0
    with pytest.raises(ValidationError, match="new_confidence must be between 0.0 and 1.0"):
        _validate_revision_input(RevisionInput(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            evidence_content="test",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="test",
            new_confidence=1.5,
            new_status="revised",
            revision_reason="test",
            revision_agent_id="test"
        ))
    
    # Test confidence < 0.0
    with pytest.raises(ValidationError, match="new_confidence must be between 0.0 and 1.0"):
        _validate_revision_input(RevisionInput(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            evidence_content="test",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="test",
            new_confidence=-0.1,
            new_status="revised",
            revision_reason="test",
            revision_agent_id="test"
        ))


def test_revision_input_validation_status():
    """Test that status validation works."""
    from membrain.db.consistency import RevisionInput, ValidationError, _validate_revision_input
    
    with pytest.raises(ValidationError, match="new_status must be 'active' or 'revised'"):
        _validate_revision_input(RevisionInput(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            evidence_content="test",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="test",
            new_confidence=0.5,
            new_status="invalid",
            revision_reason="test",
            revision_agent_id="test"
        ))


def test_revision_input_validation_empty_reason():
    """Test that empty revision reason is rejected."""
    from membrain.db.consistency import RevisionInput, ValidationError, _validate_revision_input
    
    with pytest.raises(ValidationError, match="revision_reason cannot be empty"):
        _validate_revision_input(RevisionInput(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            evidence_content="test",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="test",
            new_confidence=0.5,
            new_status="revised",
            revision_reason="",
            revision_agent_id="test"
        ))


def test_revision_input_validation_empty_evidence():
    """Test that empty evidence content is rejected."""
    from membrain.db.consistency import RevisionInput, ValidationError, _validate_revision_input
    
    with pytest.raises(ValidationError, match="evidence_content cannot be empty"):
        _validate_revision_input(RevisionInput(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            evidence_content="",
            evidence_supports=True,
            evidence_source="test",
            evidence_agent_id="test",
            new_confidence=0.5,
            new_status="revised",
            revision_reason="test",
            revision_agent_id="test"
        ))


def test_revision_result_dataclass():
    """Test that RevisionResult can be created and has expected fields."""
    from membrain.db.consistency import RevisionResult
    
    result = RevisionResult(
        belief_id=UUID("12345678-1234-5678-1234-567812345678"),
        evidence_id=UUID("87654321-4321-8765-4321-876543210987"),
        revision_id=UUID("11111111-2222-3333-4444-555555555555"),
        previous_confidence=0.85,
        previous_status="active",
        new_confidence=0.15,
        new_status="revised",
        invalidated_decisions=[UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")]
    )
    
    assert result.belief_id == UUID("12345678-1234-5678-1234-567812345678")
    assert result.previous_confidence == 0.85
    assert result.new_confidence == 0.15
    assert result.previous_status == "active"
    assert result.new_status == "revised"
    assert len(result.invalidated_decisions) == 1
    assert result.reconsideration_decisions == []


def test_concurrency_error():
    """Test that ConcurrencyError can be raised."""
    from membrain.db.consistency import ConcurrencyError
    
    with pytest.raises(ConcurrencyError):
        raise ConcurrencyError("Max retries exceeded")


def test_validation_error():
    """Test that ValidationError can be raised."""
    from membrain.db.consistency import ValidationError
    
    with pytest.raises(ValidationError):
        raise ValidationError("Invalid input")


def test_imports_work():
    """Test that all public imports are available."""
    from membrain.db.consistency import (
        revise_belief,
        RevisionInput,
        RevisionResult,
        ConcurrencyError,
        ValidationError,
        get_belief,
        get_decision,
        get_dependencies_for_belief,
        get_open_reconsiderations_for_belief,
    )
    
    # Just verify they're importable
    assert callable(revise_belief)
    assert callable(get_belief)
    assert callable(get_decision)
    assert callable(get_dependencies_for_belief)
    assert callable(get_open_reconsiderations_for_belief)
