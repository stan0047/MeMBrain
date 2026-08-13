"""Embeddings provider abstraction for memBrain.

This package provides a clean interface for generating embeddings,
allowing the application to swap providers without changing business logic.

Usage:
    from membrain.embeddings import create_embedding_provider, EmbeddingResult
    
    provider = create_embedding_provider()
    result = provider.embed("Deploy 742 caused the outage.")
    print(f"Dimension: {result.dimension}")
    print(f"Vector: {result.vector[:5]}...")
"""

from membrain.embeddings.providers import (
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    EmbeddingProviderConfigurationError,
    EmbeddingValidationError,
    EXPECTED_EMBEDDING_DIMENSION,
    TitanEmbeddingProvider,
    VoyageEmbeddingProvider,
    BaseEmbeddingProvider,
    create_embedding_provider,
)

__all__ = [
    "EmbeddingProvider",
    "EmbeddingResult",
    "EmbeddingProviderError",
    "EmbeddingProviderUnavailableError",
    "EmbeddingProviderConfigurationError",
    "EmbeddingValidationError",
    "EXPECTED_EMBEDDING_DIMENSION",
    "TitanEmbeddingProvider",
    "VoyageEmbeddingProvider",
    "BaseEmbeddingProvider",
    "create_embedding_provider",
]