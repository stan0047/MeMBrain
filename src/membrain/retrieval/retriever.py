"""Semantic belief retrieval for memBrain.

This module provides the retrieval layer that finds semantically similar beliefs
given a query text. It uses the EmbeddingProvider abstraction to generate
embeddings and CockroachDB's vector similarity search (<=> operator) to find
candidate beliefs.

The retrieval layer is strictly read-only and does not modify any epistemic state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence
from uuid import UUID

from membrain.db.connection import get_connection
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    create_embedding_provider,
    EXPECTED_EMBEDDING_DIMENSION,
)


@dataclass(frozen=True)
class BeliefCandidate:
    """A candidate belief returned by semantic retrieval.
    
    This is the public API for retrieval results. It contains enough information
    for the reasoning layer to evaluate contradiction, but does not expose
    database internals.
    
    Attributes:
        belief_id: Unique identifier of the belief.
        statement: The belief statement text.
        confidence: Current confidence in the belief (0.0 to 1.0).
        status: Current status ('active' or 'revised').
        similarity: Cosine similarity score (1.0 = identical, -1.0 = opposite).
                    Derived from CockroachDB's cosine distance: similarity = 1 - distance.
        created_at: When the belief was originally created.
        updated_at: When the belief was last updated.
    """
    belief_id: UUID
    statement: str
    confidence: float
    status: str
    similarity: float
    created_at: datetime
    updated_at: datetime


class RetrievalError(Exception):
    """Base exception for retrieval errors."""
    pass


class RetrievalProviderError(RetrievalError):
    """Raised when the embedding provider fails during retrieval.
    
    This wraps EmbeddingProviderError to provide retrieval-specific context.
    """
    def __init__(self, message: str, original_error: Optional[Exception] = None):
        super().__init__(message)
        self.original_error = original_error


class RetrievalConfigurationError(RetrievalError):
    """Raised when retrieval configuration is missing or invalid."""
    pass


class RetrievalValidationError(RetrievalError):
    """Raised when retrieval input validation fails."""
    pass


def _cosine_distance_to_similarity(distance: float) -> float:
    """Convert CockroachDB cosine distance to cosine similarity.
    
    CockroachDB's <=> operator returns cosine distance in range [0, 2]:
    - 0 = identical vectors (cosine similarity = 1.0)
    - 1 = orthogonal vectors (cosine similarity = 0.0)  
    - 2 = opposite vectors (cosine similarity = -1.0)
    
    Cosine similarity = 1 - cosine_distance
    
    Args:
        distance: Cosine distance from CockroachDB (<=> operator).
        
    Returns:
        Cosine similarity in range [-1.0, 1.0].
    """
    return 1.0 - distance


class BeliefRetriever:
    """Semantic belief retriever using vector similarity search.
    
    This class handles the full retrieval pipeline:
    1. Generate embedding for query text via EmbeddingProvider
    2. Execute parameterized vector similarity query against CockroachDB
    3. Convert cosine distance to similarity and return ranked candidates
    
    The retriever is stateless and thread-safe. All configuration is passed
    at construction time or via environment variables.
    
    Example:
        retriever = BeliefRetriever()
        candidates = retriever.retrieve_similar_beliefs(
            "Latency began before Deploy 742 was deployed",
            limit=5,
            similarity_threshold=0.7
        )
    """
    
    def __init__(
        self,
        embedding_provider: Optional[EmbeddingProvider] = None,
        limit: int = 5,
        similarity_threshold: Optional[float] = None,
        statuses: Optional[Sequence[str]] = None,
    ) -> None:
        """Initialize the belief retriever.
        
        Args:
            embedding_provider: Embedding provider instance. If None, creates
                               one via create_embedding_provider() using env vars.
            limit: Maximum number of candidates to return (default: 5).
            similarity_threshold: Minimum similarity score to include candidate.
                                 None means no threshold (default: None).
                                 
        Raises:
            RetrievalConfigurationError: If limit is invalid or threshold out of range.
        """
        if limit <= 0:
            raise RetrievalConfigurationError(f"limit must be positive, got {limit}")
        if limit > 100:
            raise RetrievalConfigurationError(f"limit must not exceed 100, got {limit}")
        if similarity_threshold is not None:
            if not (-1.0 <= similarity_threshold <= 1.0):
                raise RetrievalConfigurationError(
                    f"similarity_threshold must be in [-1.0, 1.0], got {similarity_threshold}"
                )
        
        self._default_statuses = self._validate_statuses(statuses or ("active",))
        self._embedding_provider = embedding_provider
        self._default_limit = limit
        self._default_similarity_threshold = similarity_threshold
    
    def _get_embedding_provider(self) -> EmbeddingProvider:
        """Get or create the embedding provider."""
        if self._embedding_provider is not None:
            return self._embedding_provider
        return create_embedding_provider()
    
    def _validate_query(self, query_text: str) -> None:
        """Validate the query text."""
        if not query_text or not query_text.strip():
            raise RetrievalValidationError("Query text cannot be empty")

    def _validate_statuses(self, statuses: Sequence[str]) -> tuple[str, ...]:
        """Validate belief statuses used for retrieval filtering."""
        if not statuses:
            raise RetrievalConfigurationError("statuses cannot be empty")

        allowed = {"active", "revised"}
        normalized = tuple(statuses)
        invalid = [status for status in normalized if status not in allowed]
        if invalid:
            raise RetrievalConfigurationError(
                f"statuses must contain only 'active' or 'revised', got {invalid}"
            )
        if len(set(normalized)) != len(normalized):
            raise RetrievalConfigurationError("statuses cannot contain duplicates")
        return normalized
    
    def _vector_to_pg_literal(self, vector: List[float]) -> str:
        """Convert a Python list of floats to a PostgreSQL vector literal.
        
        Format: '[0.1,0.2,0.3,...]'
        """
        return "[" + ",".join(str(x) for x in vector) + "]"
    
    def retrieve_similar_beliefs(
        self,
        query_text: str,
        limit: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        statuses: Optional[Sequence[str]] = None,
    ) -> List[BeliefCandidate]:
        """Retrieve semantically similar beliefs for the given query text.
        
        This method:
        1. Validates the query text
        2. Generates an embedding via the configured EmbeddingProvider
        3. Executes a parameterized CockroachDB vector similarity query
        4. Returns ranked BeliefCandidate objects
        
        Args:
            query_text: The evidence or query text to find similar beliefs for.
            limit: Maximum number of candidates (overrides default if provided).
            similarity_threshold: Minimum similarity to include (overrides default).
            
        Returns:
            List of BeliefCandidate objects, ranked by similarity (highest first).
            Empty list if no candidates meet the threshold.
            
        Raises:
            RetrievalValidationError: If query_text is empty or parameters invalid.
            RetrievalProviderError: If embedding provider is unavailable or fails.
            RetrievalConfigurationError: If configuration is invalid.
        """
        self._validate_query(query_text)
        
        effective_limit = limit if limit is not None else self._default_limit
        effective_threshold = (
            similarity_threshold 
            if similarity_threshold is not None 
            else self._default_similarity_threshold
        )
        effective_statuses = (
            self._validate_statuses(statuses)
            if statuses is not None
            else self._default_statuses
        )
        
        if effective_limit <= 0:
            raise RetrievalValidationError(f"limit must be positive, got {effective_limit}")
        if effective_threshold is not None and not (-1.0 <= effective_threshold <= 1.0):
            raise RetrievalValidationError(
                f"similarity_threshold must be in [-1.0, 1.0], got {effective_threshold}"
            )
        
        # Step 1: Generate embedding
        try:
            provider = self._get_embedding_provider()
            embedding_result = provider.embed(query_text)
        except EmbeddingProviderUnavailableError as e:
            raise RetrievalProviderError(
                f"Embedding provider unavailable: {e}", original_error=e
            ) from e
        except EmbeddingProviderError as e:
            raise RetrievalProviderError(
                f"Embedding provider error: {e}", original_error=e
            ) from e
        
        # Verify dimension (should already be validated by provider, but defense in depth)
        if len(embedding_result.vector) != EXPECTED_EMBEDDING_DIMENSION:
            raise RetrievalProviderError(
                f"Embedding dimension mismatch: expected {EXPECTED_EMBEDDING_DIMENSION}, "
                f"got {len(embedding_result.vector)}"
            )
        
        # Step 2: Execute vector similarity query
        vector_literal = self._vector_to_pg_literal(embedding_result.vector)
        
        # CockroachDB query using <=> (cosine distance) operator
        # We order by cosine distance ASC (most similar first)
        # Similarity = 1 - distance
        status_placeholders = ", ".join(["%s"] * len(effective_statuses))
        sql = """
            SELECT 
                id,
                statement,
                confidence,
                status,
                created_at,
                updated_at,
                1 - (embedding <=> %s::vector) AS similarity
            FROM beliefs
            WHERE embedding IS NOT NULL
              AND vector_norm(embedding) > 0
              AND status IN ({status_placeholders})
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """.format(status_placeholders=status_placeholders)
        
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                params = (vector_literal, *effective_statuses, vector_literal, effective_limit)
                cur.execute(sql, params)
                rows = cur.fetchall()
        finally:
            conn.close()
        
        # Step 3: Convert to BeliefCandidate objects, apply threshold
        candidates = []
        for row in rows:
            belief_id, statement, confidence, status, created_at, updated_at, similarity = row
            
            # Apply similarity threshold if configured
            if effective_threshold is not None and similarity < effective_threshold:
                continue
            
            candidates.append(BeliefCandidate(
                belief_id=UUID(str(belief_id)),
                statement=statement,
                confidence=float(confidence),
                status=status,
                similarity=float(similarity),
                created_at=created_at,
                updated_at=updated_at,
            ))
        
        return candidates


def create_belief_retriever(
    embedding_provider: Optional[EmbeddingProvider] = None,
    limit: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    statuses: Optional[Sequence[str]] = None,
) -> BeliefRetriever:
    """Factory function to create a BeliefRetriever from configuration.
    
    Args:
        embedding_provider: Optional pre-configured embedding provider.
        limit: Default limit (defaults to 5, or env var RETRIEVAL_DEFAULT_LIMIT).
        similarity_threshold: Default similarity threshold (or env var).
        
    Returns:
        Configured BeliefRetriever instance.
    """
    effective_limit = limit
    if effective_limit is None:
        env_limit = os.getenv("RETRIEVAL_DEFAULT_LIMIT")
        effective_limit = int(env_limit) if env_limit else 5
    
    effective_threshold = similarity_threshold
    if effective_threshold is None:
        env_threshold = os.getenv("RETRIEVAL_SIMILARITY_THRESHOLD")
        effective_threshold = float(env_threshold) if env_threshold else None
    
    return BeliefRetriever(
        embedding_provider=embedding_provider,
        limit=effective_limit,
        similarity_threshold=effective_threshold,
        statuses=statuses,
    )
