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
        assert assessment.relationship == "contradicts"
        assert assessment.reasoning == "Evidence directly negates belief"
        assert assessment.proposed_confidence == 0.15

    def test_valid_assessment_without_confidence(self):
        """Test creating assessment without proposed_confidence."""
        assessment = ContradictionAssessment(
            contradicts=False,
            reasoning="Evidence supports belief"
        )
        assert assessment.contradicts is False
        assert assessment.relationship == "unrelated"
        assert assessment.reasoning == "Evidence supports belief"
        assert assessment.proposed_confidence is None

    def test_valid_support_relationship(self):
        """Test explicit support relationship."""
        assessment = ContradictionAssessment(
            contradicts=False,
            relationship="supports",
            reasoning="Evidence supports belief",
            proposed_confidence=0.90
        )
        assert assessment.relationship == "supports"

    def test_invalid_relationship_mismatch(self):
        """Test contradicts and relationship must agree."""
        with pytest.raises(ValueError, match="requires relationship"):
            ContradictionAssessment(
                contradicts=True,
                relationship="supports",
                reasoning="test",
            )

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

    @patch("membrain.reasoning.bedrock.OpenAI")
    def test_init_with_explicit_params(self, mock_openai):
        """Test initialization with explicit parameters."""
        with patch.dict(os.environ, {}, clear=True):
            client = BedrockReasoningClient(
                model_id="zai.glm-4.7",
                region="us-west-2",
                api_key="test-key",
                base_url="https://test.endpoint/v1"
            )
            assert client.model_id == "zai.glm-4.7"
            assert client.region == "us-west-2"
            assert client.api_key == "test-key"
            assert client.base_url == "https://test.endpoint/v1"

    @patch("membrain.reasoning.bedrock.OpenAI")
    def test_init_uses_env_vars(self, mock_openai):
        """Test initialization reads from environment variables."""
        with patch.dict(os.environ, {
            "BEDROCK_REASONING_MODEL_ID": "zai.glm-4.7",
            "AWS_REGION": "eu-west-1",
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://test.endpoint/v1"
        }):
            client = BedrockReasoningClient()
            assert client.model_id == "zai.glm-4.7"
            assert client.region == "eu-west-1"
            assert client.api_key == "test-key"
            assert client.base_url == "https://test.endpoint/v1"

    @patch("membrain.reasoning.bedrock.OpenAI")
    def test_init_uses_aws_bearer_token_fallback(self, mock_openai):
        """Test initialization falls back to AWS_BEARER_TOKEN_BEDROCK."""
        with patch.dict(os.environ, {
            "BEDROCK_REASONING_MODEL_ID": "zai.glm-4.7",
            "AWS_REGION": "eu-west-1",
            "AWS_BEARER_TOKEN_BEDROCK": "bearer-token-value"
        }, clear=True):
            client = BedrockReasoningClient()
            assert client.model_id == "zai.glm-4.7"
            assert client.region == "eu-west-1"
            assert client.api_key == "bearer-token-value"

    def test_init_default_region(self):
        """Test default region when not specified."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}, clear=True):
            with patch("membrain.reasoning.bedrock.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                client = BedrockReasoningClient(api_key="test-key")
                assert client.region == "us-east-1"

    def test_init_missing_model_id_raises(self):
        """Test that missing model_id with no default uses default."""
        # The default is now zai.glm-4.7, so this test verifies the default works
        with patch.dict(os.environ, {}, clear=True):
            with patch("membrain.reasoning.bedrock.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                client = BedrockReasoningClient(api_key="test-key")
                assert client.model_id == "zai.glm-4.7"

    def test_init_missing_openai_raises(self):
        """Test that missing openai raises ConfigurationError."""
        with patch("membrain.reasoning.bedrock.OPENAI_AVAILABLE", False):
            with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
                with pytest.raises(ConfigurationError, match="openai package is not installed"):
                    BedrockReasoningClient(api_key="test-key")

    def test_init_missing_api_key_raises(self):
        """Test that missing API key raises ConfigurationError."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}, clear=True):
            with pytest.raises(ConfigurationError, match="API key is required"):
                BedrockReasoningClient()


class TestPromptBuilding:
    """Tests for prompt building logic."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked OpenAI."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("openai.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                yield BedrockReasoningClient(api_key="test-key")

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
        assert "Classify the evidence's relationship" in lines[-1]


class TestResponseParsing:
    """Tests for model response parsing and validation."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked OpenAI."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("openai.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                yield BedrockReasoningClient(api_key="test-key")

    def test_parse_valid_contradiction_response(self, client):
        """Test parsing a valid contradiction response."""
        response = '{"relationship": "contradicts", "contradicts": true, "reasoning": "Evidence negates belief", "proposed_confidence": 0.15}'
        result = client._parse_response(response)
        
        assert result.contradicts is True
        assert result.relationship == "contradicts"
        assert result.reasoning == "Evidence negates belief"
        assert result.proposed_confidence == 0.15

    def test_parse_valid_support_response(self, client):
        """Test parsing a valid support response."""
        response = '{"relationship": "supports", "contradicts": false, "reasoning": "Evidence supports belief", "proposed_confidence": 0.90}'
        result = client._parse_response(response)
        
        assert result.contradicts is False
        assert result.relationship == "supports"
        assert result.reasoning == "Evidence supports belief"
        assert result.proposed_confidence == 0.90

    def test_parse_valid_no_confidence(self, client):
        """Test parsing response without proposed_confidence."""
        response = '{"relationship": "contradicts", "contradicts": true, "reasoning": "Evidence contradicts"}'
        result = client._parse_response(response)
        
        assert result.contradicts is True
        assert result.relationship == "contradicts"
        assert result.reasoning == "Evidence contradicts"
        assert result.proposed_confidence is None

    def test_parse_valid_unrelated_response(self, client):
        """Test parsing explicit unrelated response."""
        response = '{"relationship": "unrelated", "contradicts": false, "reasoning": "Evidence is unrelated", "proposed_confidence": null}'
        result = client._parse_response(response)

        assert result.contradicts is False
        assert result.relationship == "unrelated"
        assert result.proposed_confidence is None

    def test_parse_legacy_response_without_relationship(self, client):
        """Test old JSON shape still parses for compatibility."""
        response = '{"contradicts": false, "reasoning": "Evidence supports belief", "proposed_confidence": 0.90}'
        result = client._parse_response(response)

        assert result.contradicts is False
        assert result.relationship == "supports"
        assert result.proposed_confidence == 0.90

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

    def test_parse_invalid_relationship_raises(self, client):
        """Test invalid relationship value raises ValidationError."""
        response = '{"relationship": "maybe", "contradicts": false, "reasoning": "test"}'
        with pytest.raises(ValidationError, match=r"'relationship' must be one of"):
            client._parse_response(response)

    def test_parse_relationship_contradicts_mismatch_raises(self, client):
        """Test relationship and contradicts boolean must agree."""
        response = '{"relationship": "contradicts", "contradicts": false, "reasoning": "test"}'
        with pytest.raises(ValidationError, match=r"requires contradicts=true"):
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
        """Create a client with mocked OpenAI."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("openai.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                yield BedrockReasoningClient(api_key="test-key")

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
    """Integration-style tests with mocked OpenAI responses."""

    @pytest.fixture
    def client(self):
        """Create a client with mocked OpenAI and response."""
        with patch.dict(os.environ, {"BEDROCK_REASONING_MODEL_ID": "test-model"}):
            with patch("openai.OpenAI") as mock_openai_class:
                # Create a mock OpenAI client instance
                mock_openai_client = Mock()
                mock_openai_class.return_value = mock_openai_client
                
                # Default successful response
                mock_response = Mock()
                mock_response.choices = [
                    Mock(message=Mock(content='{"contradicts": true, "reasoning": "Test reasoning", "proposed_confidence": 0.15}'))
                ]
                mock_openai_client.chat.completions.create.return_value = mock_response
                
                # Create client and replace its internal client with mock
                client = BedrockReasoningClient(api_key="test-key")
                client._client = mock_openai_client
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
        client._client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=Mock(content='{"contradicts": false, "reasoning": "Evidence supports", "proposed_confidence": 0.90}'))]
        )
        
        result = client.evaluate_evidence("belief", "supporting evidence")
        
        assert result.contradicts is False
        assert result.proposed_confidence == 0.90

    def test_api_error_raises_reasoning_error(self, client):
        """Test that API errors raise ReasoningError."""
        client._client.chat.completions.create.side_effect = Exception("API error")
        
        with pytest.raises(ReasoningError, match="Bedrock Mantle API call failed"):
            client.evaluate_evidence("belief", "evidence")

    def test_malformed_model_response_raises_validation_error(self, client):
        """Test that malformed model response raises ReasoningError (wraps ValidationError)."""
        client._client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=Mock(content="not json"))]
        )
        
        with pytest.raises(ReasoningError, match="Bedrock Mantle API call failed"):
            client.evaluate_evidence("belief", "evidence")

    def test_model_response_missing_fields_raises_validation_error(self, client):
        """Test that model response missing fields raises ReasoningError (wraps ValidationError)."""
        client._client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=Mock(content='{"reasoning": "missing contradicts"}'))]
        )
        
        with pytest.raises(ReasoningError, match="Bedrock Mantle API call failed"):
            client.evaluate_evidence("belief", "evidence")


class TestFactoryFunction:
    """Tests for the create_reasoning_client factory."""

    def test_create_client_from_env(self):
        """Test factory creates client from environment."""
        with patch.dict(os.environ, {
            "BEDROCK_REASONING_MODEL_ID": "zai.glm-4.7",
            "AWS_REGION": "us-west-2",
            "OPENAI_API_KEY": "test-key"
        }):
            with patch("openai.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                client = create_reasoning_client()
                assert client.model_id == "zai.glm-4.7"
                assert client.region == "us-west-2"

    def test_create_client_missing_env_raises(self):
        """Test factory uses default when env var missing."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("openai.OpenAI") as mock_openai:
                mock_openai.return_value = Mock()
                # Set API key via environment variable since factory doesn't accept parameters
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
                    client = create_reasoning_client()
                    assert client.model_id == "zai.glm-4.7"
