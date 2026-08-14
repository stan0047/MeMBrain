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
    )
    
    # Just verify they're importable
    assert callable(revise_belief)
    assert callable(get_belief)
    assert callable(get_decision)
    assert callable(get_dependencies_for_belief)


def test_establishment_policy_constants():
    """Test the deterministic establishment policy constants (technical design §8.3)."""
    from membrain.db.consistency import (
        ESTABLISHMENT_NEW_CONFIDENCE,
        ESTABLISHMENT_NEW_STATUS,
    )

    assert ESTABLISHMENT_NEW_CONFIDENCE == 0.85
    assert ESTABLISHMENT_NEW_STATUS == "active"


def test_establishment_input_creation():
    """Test that EstablishmentInput can be created with valid data."""
    from membrain.db.consistency import EstablishmentInput

    input_data = EstablishmentInput(
        supersedes_belief_id=UUID("12345678-1234-5678-1234-567812345678"),
        statement="Deploy 742 contributed to the outage",
        evidence_content="Post-deploy metrics confirm correlation",
        evidence_source="monitoring-system",
        evidence_agent_id="agent-e",
        agent_id="agent-e",
    )

    assert input_data.supersedes_belief_id == UUID("12345678-1234-5678-1234-567812345678")
    assert input_data.statement == "Deploy 742 contributed to the outage"
    assert input_data.evidence_content == "Post-deploy metrics confirm correlation"


def test_establishment_input_validation():
    """Test establishment input validation."""
    from membrain.db.consistency import (
        EstablishmentInput,
        ValidationError,
        _validate_establishment_input,
    )

    base = {
        "supersedes_belief_id": UUID("12345678-1234-5678-1234-567812345678"),
        "statement": "Statement",
        "evidence_content": "Evidence",
        "evidence_source": "Source",
        "evidence_agent_id": "Agent",
        "agent_id": "Agent",
    }
    # Valid input passes
    _validate_establishment_input(EstablishmentInput(**base))

    # Empty statement
    with pytest.raises(ValidationError, match="statement cannot be empty"):
        _validate_establishment_input(EstablishmentInput(**{**base, "statement": "  "}))

    # Empty evidence content
    with pytest.raises(ValidationError, match="evidence_content cannot be empty"):
        _validate_establishment_input(EstablishmentInput(**{**base, "evidence_content": ""}))

    # Empty evidence source
    with pytest.raises(ValidationError, match="evidence_source cannot be empty"):
        _validate_establishment_input(EstablishmentInput(**{**base, "evidence_source": ""}))

    # Empty evidence agent
    with pytest.raises(ValidationError, match="evidence_agent_id cannot be empty"):
        _validate_establishment_input(EstablishmentInput(**{**base, "evidence_agent_id": ""}))

    # Empty establishing agent
    with pytest.raises(ValidationError, match="agent_id cannot be empty"):
        _validate_establishment_input(EstablishmentInput(**{**base, "agent_id": ""}))


def test_establishment_result_dataclass():
    """Test that EstablishmentResult can be created and has expected fields."""
    from membrain.db.consistency import EstablishmentResult

    result = EstablishmentResult(
        belief_id=UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
        supersedes_belief_id=UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
        evidence_id=UUID("cccccccc-cccc-cccc-cccc-cccccccccccc"),
        confidence=0.85,
        status="active",
    )

    assert result.belief_id == UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    assert result.supersedes_belief_id == UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    assert result.evidence_id == UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
    assert result.confidence == 0.85
    assert result.status == "active"


def test_establishment_api_importable():
    """Test that the establishment API is importable."""
    from membrain.db.consistency import (
        EstablishmentInput,
        EstablishmentResult,
        establish_belief_generation,
    )

    assert callable(establish_belief_generation)
    assert EstablishmentInput is not None
    assert EstablishmentResult is not None
