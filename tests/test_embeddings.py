import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import List

from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    EmbeddingProviderConfigurationError,
    EmbeddingValidationError,
    EXPECTED_EMBEDDING_DIMENSION,
    TitanEmbeddingProvider,
    VoyageEmbeddingProvider,
    create_embedding_provider,
    BaseEmbeddingProvider,
)


class TestEmbeddingResult:
    """Tests for the EmbeddingResult dataclass."""

    def test_valid_result(self):
        """Test creating a valid embedding result."""
        vector = [0.1] * EXPECTED_EMBEDDING_DIMENSION
        result = EmbeddingResult(
            vector=vector,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="amazon.titan-embed-text-v2:0",
            provider="bedrock",
        )
        assert result.vector == vector
        assert result.dimension == EXPECTED_EMBEDDING_DIMENSION
        assert result.model_id == "amazon.titan-embed-text-v2:0"
        assert result.provider == "bedrock"

    def test_valid_result_with_metadata(self):
        """Test creating result with metadata."""
        vector = [0.1] * EXPECTED_EMBEDDING_DIMENSION
        result = EmbeddingResult(
            vector=vector,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test-model",
            provider="test",
            metadata={"request_id": "abc123", "latency_ms": 150},
        )
        assert result.metadata == {"request_id": "abc123", "latency_ms": 150}

    def test_invalid_dimension_mismatch(self):
        """Test that dimension mismatch raises ValueError."""
        vector = [0.1] * 512  # Wrong dimension
        with pytest.raises(ValueError, match="Dimension mismatch"):
            EmbeddingResult(
                vector=vector,
                dimension=EXPECTED_EMBEDDING_DIMENSION,  # Claims 1024
                model_id="test",
                provider="test",
            )

    def test_invalid_dimension_not_1024(self):
        """Test that non-1024 dimension raises ValueError."""
        vector = [0.1] * 512
        with pytest.raises(ValueError, match="Invalid embedding dimension"):
            EmbeddingResult(
                vector=vector,
                dimension=512,
                model_id="test",
                provider="test",
            )

    def test_non_numeric_vector_raises(self):
        """Test that non-numeric elements raise ValueError."""
        vector = [0.1] * 1023 + ["not_a_number"]
        with pytest.raises(ValueError, match="All vector elements must be numeric"):
            EmbeddingResult(
                vector=vector,
                dimension=EXPECTED_EMBEDDING_DIMENSION,
                model_id="test",
                provider="test",
            )


class TestEmbeddingProviderErrors:
    """Tests for embedding provider exception hierarchy."""

    def test_error_hierarchy(self):
        """Test that all errors inherit from base EmbeddingProviderError."""
        assert issubclass(EmbeddingProviderUnavailableError, EmbeddingProviderError)
        assert issubclass(EmbeddingProviderConfigurationError, EmbeddingProviderError)
        assert issubclass(EmbeddingValidationError, EmbeddingProviderError)

    def test_error_instantiation(self):
        """Test that errors can be instantiated with messages."""
        err = EmbeddingProviderUnavailableError("Provider down")
        assert str(err) == "Provider down"
        
        err = EmbeddingProviderConfigurationError("Missing config")
        assert str(err) == "Missing config"
        
        err = EmbeddingValidationError("Invalid input")
        assert str(err) == "Invalid input"


class TestTitanEmbeddingProviderConfiguration:
    """Tests for TitanEmbeddingProvider configuration and initialization."""

    def test_default_configuration(self):
        """Test default configuration from environment."""
        with patch.dict(os.environ, {
            "BEDROCK_EMBEDDING_MODEL_ID": "custom-model",
            "AWS_REGION": "us-west-2",
        }):
            provider = TitanEmbeddingProvider()
            assert provider.model_id == "custom-model"
            assert provider._region == "us-west-2"

    def test_explicit_configuration_overrides_env(self):
        """Test that explicit parameters override environment variables."""
        with patch.dict(os.environ, {
            "BEDROCK_EMBEDDING_MODEL_ID": "env-model",
            "AWS_REGION": "eu-west-1",
        }):
            provider = TitanEmbeddingProvider(
                model_id="explicit-model",
                region="ap-southeast-1",
            )
            assert provider.model_id == "explicit-model"
            assert provider._region == "ap-southeast-1"

    def test_missing_boto3_raises_configuration_error(self):
        """Test that missing boto3 raises ConfigurationError on client access."""
        with patch.dict("sys.modules", {"boto3": None}):
            provider = TitanEmbeddingProvider()
            with pytest.raises(EmbeddingProviderConfigurationError, match="boto3 is not installed"):
                provider._get_client()

    def test_invalid_model_id_raises(self):
        """Test that empty model_id raises ConfigurationError.
        
        The base class validates model_id, but TitanEmbeddingProvider computes
        the value from env vars before calling super().__init__.
        Test that an explicitly empty model_id with no env var fails.
        """
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                # model_id="" is falsy, so it falls back to DEFAULT_MODEL_ID
                # To test the validation, we need to test the base class directly
                class TestProvider(BaseEmbeddingProvider):
                    def _embed_impl(self, text: str) -> List[float]:
                        return [0.1] * 1024
                
                with pytest.raises(EmbeddingProviderConfigurationError, match="model_id is required"):
                    TestProvider(model_id="", provider_name="test")

    def test_invalid_provider_name_raises(self):
        """Test that empty provider_name raises ConfigurationError."""
        class TestProvider(BaseEmbeddingProvider):
            def _embed_impl(self, text: str) -> List[float]:
                return [0.1] * 1024
        
        with pytest.raises(EmbeddingProviderConfigurationError, match="provider_name is required"):
            TestProvider(model_id="test", provider_name="")

    def test_invalid_expected_dimension_raises(self):
        """Test that non-positive expected_dimension raises ConfigurationError."""
        with pytest.raises(EmbeddingProviderConfigurationError, match="expected_dimension must be positive"):
            TitanEmbeddingProvider(expected_dimension=0)


class TestTitanEmbeddingProviderValidation:
    """Tests for input/output validation in TitanEmbeddingProvider."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked boto3 client."""
        with patch.dict(os.environ, {"BEDROCK_EMBEDDING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = TitanEmbeddingProvider()
                # Access client to trigger lazy init
                _ = provider._get_client()
                return provider, mock_client

    def test_empty_text_raises_validation_error(self):
        """Test that empty input text raises EmbeddingValidationError."""
        provider = TitanEmbeddingProvider()
        with pytest.raises(EmbeddingValidationError, match="Input text cannot be empty"):
            provider.embed("")

    def test_whitespace_only_text_raises_validation_error(self):
        """Test that whitespace-only input raises EmbeddingValidationError."""
        provider = TitanEmbeddingProvider()
        with pytest.raises(EmbeddingValidationError, match="Input text cannot be empty"):
            provider.embed("   ")

    def test_empty_vector_raises_validation_error(self):
        """Test that empty vector from provider raises EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        mock_client.invoke_model.return_value = {
            "body": Mock(read=lambda: b'{"embedding": []}')
        }
        
        with pytest.raises(EmbeddingValidationError, match="Provider returned empty vector"):
            provider.embed("test text")

    def test_wrong_dimension_vector_raises_validation_error(self):
        """Test that wrong dimension vector raises EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        # Return 512-dimensional vector instead of 1024 - valid JSON
        import json
        test_vector = [0.1] * 512
        mock_client.invoke_model.return_value = {
            "body": Mock(read=lambda: json.dumps({"embedding": test_vector}).encode())
        }
        
        with pytest.raises(EmbeddingValidationError, match="Invalid embedding dimension: expected 1024, got 512"):
            provider.embed("test text")

    def test_non_numeric_vector_elements_raises(self):
        """Test that non-numeric vector elements raise EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        # Create a vector with a string element - valid JSON
        import json
        test_vector = [0.1, 0.2, "not_a_number"] + [0.0] * 1021  # Pad to 1024
        mock_client.invoke_model.return_value = {
            "body": Mock(read=lambda: json.dumps({"embedding": test_vector}).encode())
        }
        
        with pytest.raises(EmbeddingValidationError, match="non-numeric"):
            provider.embed("test text")

    def test_missing_embedding_field_raises(self):
        """Test that missing embedding field in response raises EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        import json
        mock_client.invoke_model.return_value = {
            "body": Mock(read=lambda: json.dumps({"other_field": "value"}).encode())
        }
        
        with pytest.raises(EmbeddingValidationError, match="missing 'embedding' field"):
            provider.embed("test text")


class TestTitanEmbeddingProviderErrorHandling:
    """Tests for error handling in TitanEmbeddingProvider."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked boto3 client."""
        with patch.dict(os.environ, {"BEDROCK_EMBEDDING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = TitanEmbeddingProvider()
                _ = provider._get_client()
                return provider, mock_client

    def test_validation_exception_operation_not_allowed(self):
        """Test handling of ValidationException: Operation not allowed."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.ClientError(
            error_response={
                "Error": {
                    "Code": "ValidationException",
                    "Message": "Operation not allowed"
                }
            },
            operation_name="InvokeModel"
        )
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="Bedrock Runtime not authorized for this account"):
            provider.embed("test text")

    def test_access_denied_exception(self):
        """Test handling of AccessDeniedException."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.ClientError(
            error_response={
                "Error": {
                    "Code": "AccessDeniedException",
                    "Message": "User not authorized"
                }
            },
            operation_name="InvokeModel"
        )
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="Insufficient IAM permissions"):
            provider.embed("test text")

    def test_resource_not_found_exception(self):
        """Test handling of ResourceNotFoundException."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.ClientError(
            error_response={
                "Error": {
                    "Code": "ResourceNotFoundException",
                    "Message": "Model not found"
                }
            },
            operation_name="InvokeModel"
        )
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="Model not found or not available in region"):
            provider.embed("test text")

    def test_expired_token_exception(self):
        """Test handling of ExpiredTokenException."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.ClientError(
            error_response={
                "Error": {
                    "Code": "ExpiredTokenException",
                    "Message": "Token expired"
                }
            },
            operation_name="InvokeModel"
        )
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="AWS credentials expired"):
            provider.embed("test text")

    def test_no_credentials_error(self):
        """Test handling of NoCredentialsError."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.NoCredentialsError()
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="AWS credentials not found"):
            provider.embed("test text")

    def test_generic_client_error(self):
        """Test handling of generic ClientError."""
        import botocore.exceptions
        
        provider, mock_client = self._create_provider_with_mock_client()
        
        error = botocore.exceptions.ClientError(
            error_response={
                "Error": {
                    "Code": "SomeOtherError",
                    "Message": "Something went wrong"
                }
            },
            operation_name="InvokeModel"
        )
        mock_client.invoke_model.side_effect = error
        
        with pytest.raises(EmbeddingProviderUnavailableError, match="Bedrock Runtime invocation failed"):
            provider.embed("test text")


class TestTitanEmbeddingProviderSuccessfulEmbed:
    """Tests for successful embedding generation."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked boto3 client."""
        with patch.dict(os.environ, {"BEDROCK_EMBEDDING_MODEL_ID": "test-model"}):
            with patch("boto3.client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = TitanEmbeddingProvider()
                _ = provider._get_client()
                return provider, mock_client

    def test_successful_embed_returns_valid_result(self):
        """Test that successful embedding returns valid EmbeddingResult."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        # Create a valid 1024-dimensional vector
        test_vector = [0.1] * EXPECTED_EMBEDDING_DIMENSION
        import json
        mock_client.invoke_model.return_value = {
            "body": Mock(read=lambda: json.dumps({"embedding": test_vector}).encode())
        }
        
        result = provider.embed("Deploy 742 caused the outage.")
        
        assert isinstance(result, EmbeddingResult)
        assert result.dimension == EXPECTED_EMBEDDING_DIMENSION
        assert result.model_id == "test-model"
        assert result.provider == "bedrock"
        assert len(result.vector) == EXPECTED_EMBEDDING_DIMENSION
        assert result.vector[:3] == [0.1, 0.1, 0.1]

    def test_request_payload_format(self):
        """Test that the request payload matches Titan V2 format."""
        provider, mock_client = self._create_provider_with_mock_client()
        
        import json
        captured_body = {}
        
        def capture_body(**kwargs):
            captured_body["body"] = kwargs.get("body")
            return {"body": Mock(read=lambda: json.dumps({"embedding": [0.1] * 1024}).encode())}
        
        mock_client.invoke_model.side_effect = capture_body
        
        provider.embed("test text")
        
        # Verify the request body
        request_data = json.loads(captured_body["body"])
        assert request_data["inputText"] == "test text"
        assert request_data["dimensions"] == EXPECTED_EMBEDDING_DIMENSION
        assert request_data["normalize"] is True
        assert mock_client.invoke_model.call_args[1]["modelId"] == "test-model"
        assert mock_client.invoke_model.call_args[1]["contentType"] == "application/json"
        assert mock_client.invoke_model.call_args[1]["accept"] == "application/json"


class TestVoyageEmbeddingProviderConfiguration:
    """Tests for VoyageEmbeddingProvider configuration and initialization."""

    def test_default_configuration(self):
        """Test default configuration from environment."""
        with patch.dict(os.environ, {
            "VOYAGE_EMBEDDING_MODEL_ID": "voyage-3-large",
            "VOYAGE_API_KEY": "test-key",
        }):
            provider = VoyageEmbeddingProvider()
            assert provider.model_id == "voyage-3-large"
            assert provider._api_key == "test-key"

    def test_default_model_id(self):
        """Test the default model id when env vars are unset."""
        with patch.dict(os.environ, {}, clear=True):
            provider = VoyageEmbeddingProvider()
            assert provider.model_id == VoyageEmbeddingProvider.DEFAULT_MODEL_ID

    def test_explicit_configuration_overrides_env(self):
        """Test that explicit parameters override environment variables."""
        with patch.dict(os.environ, {
            "VOYAGE_EMBEDDING_MODEL_ID": "env-model",
            "VOYAGE_API_KEY": "env-key",
        }):
            provider = VoyageEmbeddingProvider(
                model_id="explicit-model",
                api_key="explicit-key",
            )
            assert provider.model_id == "explicit-model"
            assert provider._api_key == "explicit-key"

    def test_missing_voyageai_raises_configuration_error(self):
        """Test that missing voyageai raises ConfigurationError on client access."""
        with patch.dict("sys.modules", {"voyageai": None}):
            provider = VoyageEmbeddingProvider()
            with pytest.raises(EmbeddingProviderConfigurationError, match="voyageai is not installed"):
                provider._get_client()

    def test_invalid_expected_dimension_raises(self):
        """Test that non-positive expected_dimension raises ConfigurationError."""
        with pytest.raises(EmbeddingProviderConfigurationError, match="expected_dimension must be positive"):
            VoyageEmbeddingProvider(expected_dimension=0)


class TestVoyageEmbeddingProviderValidation:
    """Tests for input/output validation in VoyageEmbeddingProvider."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked voyageai client."""
        with patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key"}):
            with patch("voyageai.Client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = VoyageEmbeddingProvider()
                _ = provider._get_client()
                return provider, mock_client

    def test_empty_text_raises_validation_error(self):
        """Test that empty input text raises EmbeddingValidationError."""
        provider = VoyageEmbeddingProvider()
        with pytest.raises(EmbeddingValidationError, match="Input text cannot be empty"):
            provider.embed("")

    def test_whitespace_only_text_raises_validation_error(self):
        """Test that whitespace-only input raises EmbeddingValidationError."""
        provider = VoyageEmbeddingProvider()
        with pytest.raises(EmbeddingValidationError, match="Input text cannot be empty"):
            provider.embed("   ")

    def test_empty_embeddings_raises_validation_error(self):
        """Test that empty response from provider raises EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()

        mock_response = MagicMock()
        mock_response.embeddings = []

        mock_client.embed.return_value = mock_response

        with pytest.raises(EmbeddingValidationError, match="Voyage AI returned no embeddings"):
            provider.embed("test text")

    def test_wrong_dimension_vector_raises_validation_error(self):
        """Test that wrong dimension vector raises EmbeddingValidationError."""
        provider, mock_client = self._create_provider_with_mock_client()

        mock_response = MagicMock()
        mock_response.embeddings = [[0.1] * 512]

        mock_client.embed.return_value = mock_response

        with pytest.raises(EmbeddingValidationError, match="Invalid embedding dimension: expected 1024, got 512"):
            provider.embed("test text")


class TestVoyageEmbeddingProviderErrorHandling:
    """Tests for error handling in VoyageEmbeddingProvider."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked voyageai client."""
        with patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key"}):
            with patch("voyageai.Client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = VoyageEmbeddingProvider()
                _ = provider._get_client()
                return provider, mock_client

    def test_authentication_error(self):
        """Test handling of AuthenticationError."""
        import voyageai.error as ve

        provider, mock_client = self._create_provider_with_mock_client()

        mock_client.embed.side_effect = ve.AuthenticationError("invalid key")

        with pytest.raises(EmbeddingProviderUnavailableError, match="authentication failed"):
            provider.embed("test text")

    def test_rate_limit_error(self):
        """Test handling of RateLimitError."""
        import voyageai.error as ve

        provider, mock_client = self._create_provider_with_mock_client()

        mock_client.embed.side_effect = ve.RateLimitError("rate limited")

        with pytest.raises(EmbeddingProviderUnavailableError, match="service unavailable"):
            provider.embed("test text")

    def test_service_unavailable_error(self):
        """Test handling of ServiceUnavailableError."""
        import voyageai.error as ve

        provider, mock_client = self._create_provider_with_mock_client()

        mock_client.embed.side_effect = ve.ServiceUnavailableError("server down")

        with pytest.raises(EmbeddingProviderUnavailableError, match="service unavailable"):
            provider.embed("test text")

    def test_generic_voyage_error(self):
        """Test handling of a generic VoyageError."""
        import voyageai.error as ve

        provider, mock_client = self._create_provider_with_mock_client()

        mock_client.embed.side_effect = ve.VoyageError("something went wrong")

        with pytest.raises(EmbeddingProviderUnavailableError, match="request failed"):
            provider.embed("test text")

    def test_unexpected_error(self):
        """Test handling of an unexpected non-Voyage error."""
        provider, mock_client = self._create_provider_with_mock_client()

        mock_client.embed.side_effect = RuntimeError("boom")

        with pytest.raises(EmbeddingProviderUnavailableError, match="Unexpected error invoking Voyage AI"):
            provider.embed("test text")


class TestVoyageEmbeddingProviderSuccessfulEmbed:
    """Tests for successful embedding generation."""

    def _create_provider_with_mock_client(self):
        """Create a provider with a mocked voyageai client."""
        with patch.dict(os.environ, {"VOYAGE_API_KEY": "test-key"}):
            with patch("voyageai.Client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = VoyageEmbeddingProvider()
                _ = provider._get_client()
                return provider, mock_client

    def test_successful_embed_returns_valid_result(self):
        """Test that successful embedding returns valid EmbeddingResult."""
        provider, mock_client = self._create_provider_with_mock_client()

        test_vector = [0.1] * EXPECTED_EMBEDDING_DIMENSION
        mock_response = MagicMock()
        mock_response.embeddings = [test_vector]
        mock_client.embed.return_value = mock_response

        result = provider.embed("Deploy 742 caused the outage.")

        assert isinstance(result, EmbeddingResult)
        assert result.dimension == EXPECTED_EMBEDDING_DIMENSION
        assert result.model_id == VoyageEmbeddingProvider.DEFAULT_MODEL_ID
        assert result.provider == "voyage"
        assert len(result.vector) == EXPECTED_EMBEDDING_DIMENSION
        assert result.vector[:3] == [0.1, 0.1, 0.1]

    def test_request_format(self):
        """Test that the request uses the expected Voyage AI format."""
        provider, mock_client = self._create_provider_with_mock_client()

        mock_response = MagicMock()
        mock_response.embeddings = [[0.1] * EXPECTED_EMBEDDING_DIMENSION]
        mock_client.embed.return_value = mock_response

        provider.embed("test text")

        mock_client.embed.assert_called_once_with(
            ["test text"],
            model=provider.model_id,
            truncation=True,
        )


class TestCreateEmbeddingProviderFactory:
    """Tests for the create_embedding_provider factory function."""

    def test_default_creates_titan(self):
        """Test default provider is titan."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider()
                assert isinstance(provider, TitanEmbeddingProvider)
                assert provider.provider_name == "bedrock"

    def test_explicit_titan_provider(self):
        """Test explicit 'titan' provider."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider(provider="titan")
                assert isinstance(provider, TitanEmbeddingProvider)

    def test_explicit_bedrock_provider(self):
        """Test explicit 'bedrock' provider (alias)."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider(provider="bedrock")
                assert isinstance(provider, TitanEmbeddingProvider)

    def test_env_var_provider(self):
        """Test provider from environment variable."""
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "titan"}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider()
                assert isinstance(provider, TitanEmbeddingProvider)

    def test_unknown_provider_raises(self):
        """Test that unknown provider raises ConfigurationError."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(EmbeddingProviderConfigurationError, match="Unknown embedding provider"):
                create_embedding_provider(provider="unknown")

    def test_case_insensitive_provider(self):
        """Test provider name is case-insensitive."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider(provider="TITAN")
                assert isinstance(provider, TitanEmbeddingProvider)
                provider = create_embedding_provider(provider="Bedrock")
                assert isinstance(provider, TitanEmbeddingProvider)

    def test_explicit_voyage_provider(self):
        """Test explicit 'voyage' provider."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("voyageai.Client"):
                provider = create_embedding_provider(provider="voyage")
                assert isinstance(provider, VoyageEmbeddingProvider)
                assert provider.provider_name == "voyage"

    def test_env_var_voyage_provider(self):
        """Test voyage provider from environment variable."""
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "voyage"}, clear=True):
            with patch("voyageai.Client"):
                provider = create_embedding_provider()
                assert isinstance(provider, VoyageEmbeddingProvider)


class TestEmbeddingProviderProtocol:
    """Tests for the EmbeddingProvider protocol/interface."""

    def test_titan_implements_protocol(self):
        """Test that TitanEmbeddingProvider satisfies the EmbeddingProvider protocol."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider: EmbeddingProvider = create_embedding_provider()
                assert hasattr(provider, "model_id")
                assert hasattr(provider, "provider_name")
                assert hasattr(provider, "embed")
                assert callable(provider.embed)

    def test_embed_method_signature(self):
        """Test that embed method takes text and returns EmbeddingResult."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client"):
                provider = create_embedding_provider()
                # The actual implementation is tested elsewhere
                assert callable(getattr(provider, "embed", None))


class TestDimensionContract:
    """Tests enforcing the 1024-dimension contract."""

    def test_expected_dimension_constant(self):
        """Test that EXPECTED_EMBEDDING_DIMENSION is 1024."""
        assert EXPECTED_EMBEDDING_DIMENSION == 1024

    def test_embedding_result_enforces_dimension(self):
        """Test that EmbeddingResult enforces the dimension contract."""
        # Valid 1024-dim vector
        vector = [0.0] * 1024
        result = EmbeddingResult(
            vector=vector,
            dimension=1024,
            model_id="test",
            provider="test",
        )
        assert result.dimension == 1024

    def test_rejects_512_dim(self):
        """Test that 512-dim vectors are rejected."""
        vector = [0.0] * 512
        with pytest.raises(ValueError, match="Invalid embedding dimension"):
            EmbeddingResult(
                vector=vector,
                dimension=512,
                model_id="test",
                provider="test",
            )

    def test_rejects_1536_dim(self):
        """Test that 1536-dim vectors are rejected."""
        vector = [0.0] * 1536
        with pytest.raises(ValueError, match="Invalid embedding dimension"):
            EmbeddingResult(
                vector=vector,
                dimension=1536,
                model_id="test",
                provider="test",
            )

    def test_titan_provider_enforces_dimension(self):
        """Test that TitanEmbeddingProvider enforces 1024-dim output."""
        with patch.dict(os.environ, {}, clear=True):
            with patch("boto3.client") as mock_client_factory:
                mock_client = Mock()
                mock_client_factory.return_value = mock_client
                provider = TitanEmbeddingProvider()
                _ = provider._get_client()
                
                import json
                # Return 512-dim vector
                mock_client.invoke_model.return_value = {
                    "body": Mock(read=lambda: json.dumps({"embedding": [0.1] * 512}).encode())
                }
                
                with pytest.raises(EmbeddingValidationError, match="expected 1024, got 512"):
                    provider.embed("test")


# Test fixture for a known-good test vector (clearly marked as test-only)
def _test_embedding_vector() -> List[float]:
    """Test-only fixture: returns a clearly fake 1024-dim vector for testing.
    
    This is NOT a production embedding. It's a deterministic fixture for unit tests.
    """
    return [float(i % 10) / 10.0 for i in range(EXPECTED_EMBEDDING_DIMENSION)]


class TestTestFixture:
    """Tests for the test fixture."""

    def test_fixture_returns_correct_dimension(self):
        """Test fixture returns 1024-dim vector."""
        vec = _test_embedding_vector()
        assert len(vec) == 1024

    def test_fixture_values_are_numeric(self):
        """Test fixture values are numeric."""
        vec = _test_embedding_vector()
        assert all(isinstance(x, float) for x in vec)

    def test_fixture_can_create_valid_result(self):
        """Test fixture can create a valid EmbeddingResult."""
        result = EmbeddingResult(
            vector=_test_embedding_vector(),
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test-fixture",
            provider="test",
        )
        assert result.dimension == 1024