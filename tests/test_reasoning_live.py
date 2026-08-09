import os
import pytest
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
    ConfigurationError,
    create_reasoning_client,
)


# Skip all tests in this module unless AWS credentials are available
pytestmark = pytest.mark.skipif(
    not (os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_BEARER_TOKEN_BEDROCK")) or not os.getenv("BEDROCK_REASONING_MODEL_ID"),
    reason="AWS credentials (AWS_ACCESS_KEY_ID or AWS_BEARER_TOKEN_BEDROCK) and BEDROCK_REASONING_MODEL_ID not configured; skipping live Bedrock integration tests"
)


@pytest.fixture(scope="module")
def reasoning_client():
    """Create a real Bedrock client for integration testing."""
    return create_reasoning_client()


@pytest.mark.integration
def test_live_contradiction_evaluation(reasoning_client):
    """Test live contradiction evaluation with real Bedrock Mantle.
    
    Uses the demo scenario:
    Belief: "Deploy 742 caused the outage."
    Evidence: "Latency began before Deploy 742 was deployed."
    Expected: contradicts = true
    """
    belief = "Deploy 742 caused the outage."
    evidence = "Latency began before Deploy 742 was deployed."
    
    result = reasoning_client.evaluate_evidence(belief, evidence)
    
    assert isinstance(result, ContradictionAssessment)
    assert result.contradicts is True
    assert len(result.reasoning) > 10  # Should have meaningful reasoning
    assert result.proposed_confidence is None or 0.0 <= result.proposed_confidence <= 1.0


@pytest.mark.integration
def test_live_support_evaluation(reasoning_client):
    """Test live support evaluation with real Bedrock Mantle."""
    belief = "The service is running normally."
    evidence = "Health checks pass and latency is within normal range."
    
    result = reasoning_client.evaluate_evidence(belief, evidence)
    
    assert isinstance(result, ContradictionAssessment)
    assert result.contradicts is False
    assert len(result.reasoning) > 10
    assert result.proposed_confidence is None or 0.0 <= result.proposed_confidence <= 1.0


@pytest.mark.integration
def test_live_unrelated_evaluation(reasoning_client):
    """Test live unrelated evidence evaluation with real Bedrock Mantle."""
    belief = "The database is overloaded."
    evidence = "The weather is sunny today."
    
    result = reasoning_client.evaluate_evidence(belief, evidence)
    
    assert isinstance(result, ContradictionAssessment)
    # Unrelated evidence should not contradict
    assert result.contradicts is False
    assert len(result.reasoning) > 10


@pytest.mark.integration
def test_live_error_handling(reasoning_client):
    """Test that invalid inputs are handled properly."""
    # Empty belief should raise
    with pytest.raises(Exception):
        reasoning_client.evaluate_evidence("", "some evidence")
    
    # Empty evidence should raise
    with pytest.raises(Exception):
        reasoning_client.evaluate_evidence("some belief", "")


if __name__ == "__main__":
    # Allow running directly for manual testing
    if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("BEDROCK_REASONING_MODEL_ID"):
        print("Running live Bedrock Mantle integration tests...")
        client = create_reasoning_client()
        
        # Test contradiction
        result = client.evaluate_evidence(
            "Deploy 742 caused the outage.",
            "Latency began before Deploy 742 was deployed."
        )
        print(f"Contradiction test: contradicts={result.contradicts}, reasoning={result.reasoning}")
        
        # Test support
        result = client.evaluate_evidence(
            "The service is running normally.",
            "Health checks pass and latency is within normal range."
        )
        print(f"Support test: contradicts={result.contradicts}, reasoning={result.reasoning}")
        
        print("Live tests completed!")
    else:
        print("AWS credentials not configured. Set AWS_ACCESS_KEY_ID and BEDROCK_REASONING_MODEL_ID to run.")