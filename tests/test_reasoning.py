import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
    ConfigurationError,
    ValidationError,
    create_reasoning_client,
)


class TestContradictionAssessment:
    """Tests for the ContradictionAssessment dataclass."""

    def test_valid_assessment_with_all_fields(self):
        """Test creating assessment with all fields."""
        assessment = ContradictionAssessment(
            contradicts=True,
            reasoning="Evidence directly negates belief",
            proposed_confidence=0.15
        )
        assert assessment.contradicts is True
        assert assessment.reasoning == "Evidence directly negates belief"
        assert assessment.proposed_confidence == 0.15

    def test_valid_assessment_without_confidence(self):
        """Test creating assessment without proposed_confidence."""
        assessment = ContradictionAssessment(
            contradicts=False,
            reasoning="Evidence supports belief"
        )
        assert assessment.contradicts is False
        assert assessment.reasoning == "Evidence supports belief"
        assert assessment.proposed_confidence is None

    def test_invalid_confidence_too_high(self):
        """Test that confidence > 1.0 raises ValueError."""
        with pytest.raises(ValueError, match="proposed_confidence must be in"):
            ContradictionAssessment(
                contradicts=True,
                reasoning="test",
                proposed_confidence=1.5
            )

    def test_invalid_confidence_too_low(self):
        """Test that confidence < 0.0 raises ValueError."""
        with pytest.raises(ValueError, match="proposed_confidence must be in"):
            ContradictionAssessment(
                contradicts=True,
                reasoning="test",
                proposed_confidence=-0.1
            )


class TestBedrockReasoningClientInitialization:
    """Tests for client initialization and configuration."""

    def test_init_with_explicit_params(self):
        """Test initialization with explicit parameters."""
        with patch.dict(os.environ, {}, clear=True):
            client = BedrockReasoningClient(
                model_id="zai.glm-4.7",
                region="us-west-2"
            )
            assert client.model_id == "zai.glm-4.7"
            assert client.region == "us-west-2"

    def test_init_uses_env_vars(self):
        """Test initialization reads from environment variables."""
        with patch.dict(os.environ, {
            "BEDROCK_REASONING_MODEL_ID": "zai.glm-4.7",
            "AWS_REGION": "eu-west-1"
        }):
            client = BedrockReasoningClient()
            assert client.model_id == "zai.glm-4.7"
            assert client.region == "eu-west-1"

    def test_init_default_region(self):
        """Test default region when not specified."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}, clear=True):
            client = BedrockReasoningClient()
            assert client.region == "us-east-1"

    def test_init_missing_model_id_raises(self):
        """Test that missing model_id with no default raises ConfigurationError."""
        # The default is now zai.glm-4.7, so this test verifies the default works
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                client = BedrockReasoningClient()
                assert client.model_id == "zai.glm-4.7"

    def test_init_missing_boto3_raises(self):
        """Test that missing boto3 raises ConfigurationError."""
        with patch("membrain.reasoning.bedrock.BOTO3_AVAILABLE", False):
            with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
                with pytest.raises(ConfigurationError, match="boto3 is not installed"):
                    BedrockReasoningClient()


class TestPromptBuilding:
    """Tests for prompt building logic."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked boto3."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                yield BedrockReasoningClient()

    def test_build_prompt_includes_belief_and_evidence(self, client):
        """Test that prompt includes both belief and evidence."""
        belief = "Deploy 742 caused the outage"
        evidence = "Latency began before Deploy 742 was deployed"
        
        prompt = client._build_prompt(belief, evidence)
        
        assert "Deploy 742 caused the outage" in prompt
        assert "Latency began before Deploy 742 was deployed" in prompt
        assert "BELIEF:" in prompt
        assert "EVIDENCE:" in prompt

    def test_build_prompt_format(self, client):
        """Test prompt format structure."""
        prompt = client._build_prompt("belief", "evidence")
        lines = prompt.strip().split("\n")
        assert lines[0] == "BELIEF: belief"
        assert lines[2] == "EVIDENCE: evidence"
        assert "Does the evidence contradict the belief?" in lines[-1]


class TestResponseParsing:
    """Tests for model response parsing and validation."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked boto3."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                yield BedrockReasoningClient()

    def test_parse_valid_contradiction_response(self, client):
        """Test parsing a valid contradiction response."""
        response = '{"contradicts": true, "reasoning": "Evidence negates belief", "proposed_confidence": 0.15}'
        result = client._parse_response(response)
        
        assert result.contradicts is True
        assert result.reasoning == "Evidence negates belief"
        assert result.proposed_confidence == 0.15

    def test_parse_valid_support_response(self, client):
        """Test parsing a valid support response."""
        response = '{"contradicts": false, "reasoning": "Evidence supports belief", "proposed_confidence": 0.90}'
        result = client._parse_response(response)
        
        assert result.contradicts is False
        assert result.reasoning == "Evidence supports belief"
        assert result.proposed_confidence == 0.90

    def test_parse_valid_no_confidence(self, client):
        """Test parsing response without proposed_confidence."""
        response = '{"contradicts": true, "reasoning": "Evidence contradicts"}'
        result = client._parse_response(response)
        
        assert result.contradicts is True
        assert result.reasoning == "Evidence contradicts"
        assert result.proposed_confidence is None

    def test_parse_invalid_json_raises(self, client):
        """Test that invalid JSON raises ValidationError."""
        response = 'not valid json'
        with pytest.raises(ValidationError, match="not valid JSON"):
            client._parse_response(response)

    def test_parse_missing_contradicts_raises(self, client):
        """Test that missing contradicts field raises ValidationError."""
        response = '{"reasoning": "test"}'
        with pytest.raises(ValidationError, match="missing required field: 'contradicts'"):
            client._parse_response(response)

    def test_parse_missing_reasoning_raises(self, client):
        """Test that missing reasoning field raises ValidationError."""
        response = '{"contradicts": true}'
        with pytest.raises(ValidationError, match="missing required field: 'reasoning'"):
            client._parse_response(response)

    def test_parse_non_boolean_contradicts_raises(self, client):
        """Test that non-boolean contradicts raises ValidationError."""
        response = '{"contradicts": "yes", "reasoning": "test"}'
        with pytest.raises(ValidationError, match=r"'contradicts' must be boolean"):
            client._parse_response(response)

    def test_parse_empty_reasoning_raises(self, client):
        """Test that empty reasoning raises ValidationError."""
        response = '{"contradicts": true, "reasoning": "  "}'
        with pytest.raises(ValidationError, match=r"'reasoning' must be a non-empty string"):
            client._parse_response(response)

    def test_parse_invalid_confidence_type_raises(self, client):
        """Test that non-numeric confidence raises ValidationError."""
        response = '{"contradicts": true, "reasoning": "test", "proposed_confidence": "high"}'
        with pytest.raises(ValidationError, match=r"'proposed_confidence' must be numeric"):
            client._parse_response(response)

    def test_parse_confidence_out_of_bounds_raises(self, client):
        """Test that out-of-bounds confidence raises ValidationError."""
        response = '{"contradicts": true, "reasoning": "test", "proposed_confidence": 1.5}'
        with pytest.raises(ValidationError, match=r"'proposed_confidence' must be in"):
            client._parse_response(response)


class TestEvaluateEvidenceValidation:
    """Tests for input validation in evaluate_evidence."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked boto3."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                yield BedrockReasoningClient()

    def test_empty_belief_raises(self, client):
        """Test that empty belief raises ValidationError."""
        with pytest.raises(ValidationError, match="belief_statement cannot be empty"):
            client.evaluate_evidence("", "evidence")

    def test_empty_evidence_raises(self, client):
        """Test that empty evidence raises ValidationError."""
        with pytest.raises(ValidationError, match="evidence_content cannot be empty"):
            client.evaluate_evidence("belief", "")

    def test_whitespace_only_belief_raises(self, client):
        """Test that whitespace-only belief raises ValidationError."""
        with pytest.raises(ValidationError, match="belief_statement cannot be empty"):
            client.evaluate_evidence("   ", "evidence")


class TestEvaluateEvidenceIntegration:
    """Integration-style tests with mocked Bedrock responses."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked boto3 and response."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_boto3:
                mock_client = Mock()
                mock_boto3.return_value = mock_client
                # Default successful response
                mock_client.converse.return_value = {
                    "output": {
                        "message": {
                            "content": [{"text": '{"contradicts": true, "reasoning": "Test reasoning", "proposed_confidence": 0.15}'}
                        ]
                    }
                }
                }
                client = BedrockReasoningClient()
                yield client

    def test_evaluate_evidence_contradiction(self, client):
        """Test successful contradiction evaluation."""
        result = client.evaluate_evidence(
            "Deploy 742 caused the outage",
            "Latency began before Deploy 742 was deployed"
        )
        
        assert isinstance(result, ContradictionAssessment)
        assert result.contradicts is True
        assert result.reasoning == "Test reasoning"
        assert result.proposed_confidence == 0.15

    def test_evaluate_evidence_supports(self, client):
        """Test successful support evaluation."""
        client._client.converse.return_value = {
            "output": {
                "message": {
                    "content": [{"text": '{"contradicts": false, "reasoning": "Evidence supports", "proposed_confidence": 0.90}'}
                ]
            }
            }
        }
        
        result = client.evaluate_evidence("belief", "supporting evidence")
        
        assert result.contradicts is False
        assert result.proposed_confidence == 0.90

    def test_bedrock_api_error_raises_reasoning_error(self, client):
        """Test that Bedrock API errors raise ReasoningError."""
        from botocore.exceptions import ClientError
        
        error_response = {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}}
        client._client.converse.side_effect = ClientError(error_response, "converse")
        
        with pytest.raises(ReasoningError, match="Bedrock API call failed"):
            client.evaluate_evidence("belief", "evidence")

    def test_boto_core_error_raises_reasoning_error(self, client):
        """Test that botocore errors raise ReasoningError."""
        from botocore.exceptions import BotoCoreError
        
        # BotoCoreError is a base class; use a concrete subclass or mock
        client._client.converse.side_effect = BotoCoreError()
        
        with pytest.raises(ReasoningError, match="Bedrock API call failed"):
            client.evaluate_evidence("belief", "evidence")

    def test_malformed_model_response_raises_validation_error(self, client):
        """Test that malformed model response raises ValidationError."""
        client._client.converse.return_value = {
            "output": {
                "message": {
                    "content": [{"text": "not json"}]
                }
            }
            }
        
        with pytest.raises(ValidationError, match="not valid JSON"):
            client.evaluate_evidence("belief", "evidence")

    def test_model_response_missing_fields_raises_validation_error(self, client):
        """Test that model response missing fields raises ValidationError."""
        client._client.converse.return_value = {
            "output": {
                "message": {
                    "content": [{"text": '{"reasoning": "missing contradicts"}'}
                ]
            }
            }
        }
        
        with pytest.raises(ValidationError, match="missing required field: 'contradicts'"):
            client.evaluate_evidence("belief", "evidence")


class TestFactoryFunction:
    """Tests for the create_reasoning_client factory."""

    def test_create_client_from_env(self):
        """Test factory creates client from environment."""
        with patch.dict(os.environ, {
            "BEDROCK_REASONING_MODEL_ID": "zai.glm-4.7",
            "AWS_REGION": "us-west-2"
        }):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                client = create_reasoning_client()
                assert client.model_id == "zai.glm-4.7"
                assert client.region == "us-west-2"

    def test_create_client_missing_env_raises(self):
        """Test factory uses default when env var missing."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client") as mock_client:
                mock_client.return_value = Mock()
                client = create_reasoning_client()
                assert client.model_id == "zai.glm-4.7"