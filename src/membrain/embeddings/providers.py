"""Embeddings provider abstraction for memBrain.

This module provides a clean provider interface for generating embeddings,
allowing the application to swap providers without changing business logic.

The expected embedding dimension is 1024, matching the CockroachDB VECTOR(1024) schema
and Amazon Titan Text Embeddings V2.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol
from uuid import uuid4


# The contract dimension for all embeddings in memBrain
EXPECTED_EMBEDDING_DIMENSION = 1024


@dataclass(frozen=True)
class EmbeddingResult:
    """Result of an embedding generation operation.
    
    Attributes:
        vector: The embedding vector as a list of floats.
        dimension: The dimension of the vector (must match EXPECTED_EMBEDDING_DIMENSION).
        model_id: The model identifier used to generate this embedding.
        provider: The provider name (e.g., "bedrock", "titan").
        metadata: Additional provider-specific metadata.
    """
    vector: List[float]
    dimension: int
    model_id: str
    provider: str
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.dimension != len(self.vector):
            raise ValueError(
                f"Dimension mismatch: declared {self.dimension} but vector has {len(self.vector)} elements"
            )
        if self.dimension != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Invalid embedding dimension: expected {EXPECTED_EMBEDDING_DIMENSION}, got {self.dimension}"
            )
        if not all(isinstance(x, (int, float)) for x in self.vector):
            raise ValueError("All vector elements must be numeric")


class EmbeddingProviderError(Exception):
    """Base exception for embedding provider errors."""
    pass


class EmbeddingProviderUnavailableError(EmbeddingProviderError):
    """Raised when the provider is configured but currently unavailable."""
    pass


class EmbeddingProviderConfigurationError(EmbeddingProviderError):
    """Raised when provider configuration is missing or invalid."""
    pass


class EmbeddingValidationError(EmbeddingProviderError):
    """Raised when embedding output fails validation."""
    pass


class EmbeddingProvider(Protocol):
    """Protocol defining the embedding provider interface.
    
    Implementations must provide an embed method that takes text and returns
    an EmbeddingResult. The interface is intentionally minimal to allow
    easy swapping of providers.
    """
    
    @property
    def model_id(self) -> str:
        """The model identifier for this provider."""
        ...
    
    @property
    def provider_name(self) -> str:
        """The provider name (e.g., 'bedrock', 'titan')."""
        ...
    
    def embed(self, text: str) -> EmbeddingResult:
        """Generate an embedding for the given text.
        
        Args:
            text: The input text to embed. Must be non-empty.
            
        Returns:
            EmbeddingResult containing the vector and metadata.
            
        Raises:
            EmbeddingValidationError: If input text is empty or invalid.
            EmbeddingProviderUnavailableError: If the provider cannot be reached.
            EmbeddingProviderConfigurationError: If configuration is missing.
        """
        ...


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers.
    
    Provides common validation and configuration logic.
    """
    
    def __init__(
        self,
        model_id: str,
        provider_name: str,
        expected_dimension: int = EXPECTED_EMBEDDING_DIMENSION,
    ) -> None:
        if not model_id:
            raise EmbeddingProviderConfigurationError("model_id is required")
        if not provider_name:
            raise EmbeddingProviderConfigurationError("provider_name is required")
        if expected_dimension <= 0:
            raise EmbeddingProviderConfigurationError("expected_dimension must be positive")
            
        self._model_id = model_id
        self._provider_name = provider_name
        self._expected_dimension = expected_dimension
    
    @property
    def model_id(self) -> str:
        return self._model_id
    
    @property
    def provider_name(self) -> str:
        return self._provider_name
    
    def _validate_input(self, text: str) -> None:
        """Validate input text before embedding."""
        if not text or not text.strip():
            raise EmbeddingValidationError("Input text cannot be empty")
    
    def _validate_output(self, vector: List[float]) -> EmbeddingResult:
        """Validate embedding output and create result."""
        if not vector:
            raise EmbeddingValidationError("Provider returned empty vector")
        
        if len(vector) != self._expected_dimension:
            raise EmbeddingValidationError(
                f"Invalid embedding dimension: expected {self._expected_dimension}, got {len(vector)}"
            )
        
        if not all(isinstance(x, (int, float)) for x in vector):
            raise EmbeddingValidationError("Provider returned non-numeric vector elements")
        
        return EmbeddingResult(
            vector=vector,
            dimension=len(vector),
            model_id=self._model_id,
            provider=self._provider_name,
        )
    
    @abstractmethod
    def _embed_impl(self, text: str) -> List[float]:
        """Implementation-specific embedding logic.
        
        Args:
            text: Validated non-empty input text.
            
        Returns:
            Raw embedding vector as list of floats.
            
        Raises:
            EmbeddingProviderUnavailableError: If provider is unreachable.
            EmbeddingValidationError: If provider returns invalid data.
        """
        ...
    
    def embed(self, text: str) -> EmbeddingResult:
        """Generate an embedding for the given text.
        
        Args:
            text: The input text to embed.
            
        Returns:
            EmbeddingResult containing the validated vector and metadata.
            
        Raises:
            EmbeddingValidationError: If input is invalid or output fails validation.
            EmbeddingProviderUnavailableError: If the provider cannot be reached.
            EmbeddingProviderConfigurationError: If configuration is missing.
        """
        self._validate_input(text)
        vector = self._embed_impl(text)
        return self._validate_output(vector)


class TitanEmbeddingProvider(BaseEmbeddingProvider):
    """Amazon Titan Text Embeddings V2 provider via Bedrock Runtime.
    
    This provider uses the AWS Bedrock Runtime API to invoke the Titan V2 model.
    It requires valid AWS credentials with bedrock:InvokeModel permission.
    
    Configuration via environment variables:
    - AWS_REGION: AWS region (default: us-east-1)
    - BEDROCK_EMBEDDING_MODEL_ID: Model ID (default: amazon.titan-embed-text-v2:0)
    - AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY: Credentials (or use IAM role)
    
    If Bedrock Runtime is unavailable (e.g., account not authorized), this provider
    will raise EmbeddingProviderUnavailableError with a clear message.
    """
    
    DEFAULT_MODEL_ID = "amazon.titan-embed-text-v2:0"
    DEFAULT_REGION = "us-east-1"
    
    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        expected_dimension: int = EXPECTED_EMBEDDING_DIMENSION,
    ) -> None:
        self._model_id = model_id or os.getenv("BEDROCK_EMBEDDING_MODEL_ID", self.DEFAULT_MODEL_ID)
        self._region = region or os.getenv("AWS_REGION", self.DEFAULT_REGION)
        self._expected_dimension = expected_dimension
        
        super().__init__(self._model_id, "bedrock", self._expected_dimension)
        
        # Lazy initialization of boto3 client
        self._client = None
    
    def _get_client(self):
        """Lazy initialization of Bedrock Runtime client."""
        if self._client is None:
            try:
                import boto3
                self._client = boto3.client("bedrock-runtime", region_name=self._region)
            except ImportError:
                raise EmbeddingProviderConfigurationError(
                    "boto3 is not installed. Install with: pip install boto3"
                )
            except Exception as e:
                raise EmbeddingProviderConfigurationError(
                    f"Failed to create Bedrock Runtime client: {e}"
                ) from e
        return self._client
    
    def _embed_impl(self, text: str) -> List[float]:
        """Invoke Bedrock Runtime to generate embedding."""
        import json
        import botocore.exceptions
        
        client = self._get_client()
        
        # Titan V2 request format per AWS documentation
        request_body = {
            "inputText": text,
            "dimensions": self._expected_dimension,
            "normalize": True,
        }
        
        try:
            response = client.invoke_model(
                modelId=self._model_id,
                body=json.dumps(request_body),
                contentType="application/json",
                accept="application/json",
            )
            
            response_body = json.loads(response["body"].read())
            embedding = response_body.get("embedding")
            
            if embedding is None:
                raise EmbeddingValidationError(
                    f"Model response missing 'embedding' field: {response_body}"
                )
            
            if not isinstance(embedding, list):
                raise EmbeddingValidationError(
                    f"Embedding is not a list: {type(embedding).__name__}"
                )
            
            return embedding
            
        except botocore.exceptions.ClientError as e:
            error_code = e.response["Error"]["Code"]
            error_message = e.response["Error"]["Message"]
            
            if error_code == "ValidationException" and "Operation not allowed" in error_message:
                raise EmbeddingProviderUnavailableError(
                    f"Bedrock Runtime not authorized for this account. "
                    f"Model: {self._model_id}, Region: {self._region}. "
                    f"AWS Error: {error_code}: {error_message}. "
                    f"See AWS Support case for resolution."
                ) from e
            elif error_code in ("AccessDeniedException", "UnauthorizedOperation"):
                raise EmbeddingProviderUnavailableError(
                    f"Insufficient IAM permissions for bedrock:InvokeModel. "
                    f"Model: {self._model_id}. AWS Error: {error_code}: {error_message}"
                ) from e
            elif error_code == "ResourceNotFoundException":
                raise EmbeddingProviderUnavailableError(
                    f"Model not found or not available in region. "
                    f"Model: {self._model_id}, Region: {self._region}. "
                    f"AWS Error: {error_code}: {error_message}"
                ) from e
            elif error_code == "ExpiredTokenException":
                raise EmbeddingProviderUnavailableError(
                    f"AWS credentials expired. Please refresh credentials. "
                    f"AWS Error: {error_code}: {error_message}"
                ) from e
            else:
                raise EmbeddingProviderUnavailableError(
                    f"Bedrock Runtime invocation failed. "
                    f"Model: {self._model_id}. AWS Error: {error_code}: {error_message}"
                ) from e
                
        except botocore.exceptions.NoCredentialsError:
            raise EmbeddingProviderUnavailableError(
                "AWS credentials not found. Set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY "
                "or configure IAM role/SSO."
            ) from None
        except EmbeddingValidationError:
            # Re-raise validation errors directly - they indicate provider returned invalid data
            raise
        except Exception as e:
            raise EmbeddingProviderUnavailableError(
                f"Unexpected error invoking Bedrock Runtime: {type(e).__name__}: {e}"
            ) from e


class VoyageEmbeddingProvider(BaseEmbeddingProvider):
    """Voyage AI embedding provider.

    Uses the voyageai SDK to generate embeddings from Voyage AI's hosted
    embedding models (e.g., voyage-4-lite). Requires a VOYAGE_API_KEY environment
    variable (or an explicitly passed api_key).

    Configuration via environment variables:
    - VOYAGE_API_KEY: Voyage AI API key
    - VOYAGE_EMBEDDING_MODEL_ID: Model ID (default: voyage-4-lite)

    The default model voyage-4-lite produces 1024-dimensional embeddings matching
    the CockroachDB VECTOR(1024) schema.
    """

    DEFAULT_MODEL_ID = "voyage-4-lite"
    DEFAULT_API_KEY_ENV = "VOYAGE_API_KEY"

    def __init__(
        self,
        model_id: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 2,
        expected_dimension: int = EXPECTED_EMBEDDING_DIMENSION,
    ) -> None:
        self._model_id = model_id or os.getenv("VOYAGE_EMBEDDING_MODEL_ID", self.DEFAULT_MODEL_ID)
        self._api_key = api_key or os.getenv(self.DEFAULT_API_KEY_ENV)
        self._max_retries = max_retries
        self._expected_dimension = expected_dimension

        super().__init__(self._model_id, "voyage", self._expected_dimension)

        # Lazy initialization of voyageai client
        self._client = None

    def _get_client(self):
        """Lazy initialization of the Voyage AI client."""
        if self._client is None:
            try:
                import voyageai
            except ImportError:
                raise EmbeddingProviderConfigurationError(
                    "voyageai is not installed. Install with: pip install voyageai"
                )
            self._client = voyageai.Client(
                api_key=self._api_key,
                max_retries=self._max_retries,
            )
        return self._client

    def _embed_impl(self, text: str) -> List[float]:
        """Invoke Voyage AI to generate an embedding."""
        from voyageai.error import (
            APIConnectionError,
            APIError,
            AuthenticationError,
            RateLimitError,
            ServiceUnavailableError,
            Timeout,
            VoyageError,
        )

        client = self._get_client()

        try:
            response = client.embed(
                [text],
                model=self._model_id,
                truncation=True,
            )
        except AuthenticationError as e:
            raise EmbeddingProviderUnavailableError(
                f"Voyage AI authentication failed. Check {self.DEFAULT_API_KEY_ENV}. "
                f"Error: {e}"
            ) from e
        except (RateLimitError, ServiceUnavailableError, APIConnectionError, Timeout, APIError) as e:
            raise EmbeddingProviderUnavailableError(
                f"Voyage AI embedding service unavailable. Model: {self._model_id}. Error: {e}"
            ) from e
        except VoyageError as e:
            raise EmbeddingProviderUnavailableError(
                f"Voyage AI embedding request failed. Model: {self._model_id}. Error: {e}"
            ) from e
        except EmbeddingValidationError:
            raise
        except Exception as e:
            raise EmbeddingProviderUnavailableError(
                f"Unexpected error invoking Voyage AI: {type(e).__name__}: {e}"
            ) from e

        embeddings = response.embeddings
        if not embeddings:
            raise EmbeddingValidationError("Voyage AI returned no embeddings")

        return embeddings[0]


def create_embedding_provider(
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    region: Optional[str] = None,
) -> EmbeddingProvider:
    """Factory function to create an embedding provider from configuration.
    
    Args:
        provider: Provider name ("titan", "bedrock", or "voyage"). Defaults to EMBEDDING_PROVIDER env var or "titan".
        model_id: Model ID override. Defaults to provider-specific env var.
        region: AWS region override. Defaults to AWS_REGION env var.
        
    Returns:
        Configured EmbeddingProvider instance.
        
    Raises:
        EmbeddingProviderConfigurationError: If provider name is unknown.
    """
    provider_name = (provider or os.getenv("EMBEDDING_PROVIDER", "titan")).lower()
    
    if provider_name in ("titan", "bedrock"):
        return TitanEmbeddingProvider(
            model_id=model_id,
            region=region,
        )
    
    if provider_name == "voyage":
        return VoyageEmbeddingProvider(model_id=model_id)
    
    raise EmbeddingProviderConfigurationError(
        f"Unknown embedding provider: '{provider_name}'. Supported: 'titan', 'bedrock', 'voyage'"
    )