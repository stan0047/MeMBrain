# memBrain database package
from membrain.db.connection import get_connection, health_check
from membrain.db.migrations import run_migrations, verify_schema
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
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    EmbeddingProviderConfigurationError,
    EmbeddingValidationError,
    EXPECTED_EMBEDDING_DIMENSION,
    TitanEmbeddingProvider,
    create_embedding_provider,
)
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
    ConfigurationError,
    ValidationError as ReasoningValidationError,
    create_reasoning_client,
)

__all__ = [
    "get_connection",
    "health_check",
    "run_migrations",
    "verify_schema",
    "revise_belief",
    "RevisionInput",
    "RevisionResult",
    "ConcurrencyError",
    "ValidationError",
    "get_belief",
    "get_decision",
    "get_dependencies_for_belief",
    "EmbeddingProvider",
    "EmbeddingResult",
    "EmbeddingProviderError",
    "EmbeddingProviderUnavailableError",
    "EmbeddingProviderConfigurationError",
    "EmbeddingValidationError",
    "EXPECTED_EMBEDDING_DIMENSION",
    "TitanEmbeddingProvider",
    "create_embedding_provider",
    "BedrockReasoningClient",
    "ContradictionAssessment",
    "ReasoningError",
    "ConfigurationError",
    "ReasoningValidationError",
    "create_reasoning_client",
]