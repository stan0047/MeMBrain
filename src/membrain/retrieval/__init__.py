"""Semantic belief retrieval for memBrain.

This package provides the retrieval layer that finds semantically similar beliefs
given a query text using vector similarity search in CockroachDB.

Usage:
    from membrain.retrieval import create_belief_retriever, BeliefCandidate
    
    retriever = create_belief_retriever()
    candidates = retriever.retrieve_similar_beliefs(
        "Latency began before Deploy 742 was deployed",
        limit=5,
        similarity_threshold=0.7
    )
    for candidate in candidates:
        print(f"{candidate.similarity:.3f}: {candidate.statement}")
"""

from membrain.retrieval.retriever import (
    BeliefCandidate,
    BeliefRetriever,
    RetrievalError,
    RetrievalProviderError,
    RetrievalConfigurationError,
    RetrievalValidationError,
    create_belief_retriever,
)

__all__ = [
    "BeliefCandidate",
    "BeliefRetriever",
    "RetrievalError",
    "RetrievalProviderError",
    "RetrievalConfigurationError",
    "RetrievalValidationError",
    "create_belief_retriever",
]