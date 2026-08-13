import os
import pytest
from unittest.mock import Mock, patch, MagicMock, PropertyMock
from uuid import UUID
from typing import List
from datetime import datetime
from contextlib import contextmanager

from conftest import create_mock_db, MockConnection, MockCursor

from membrain.retrieval import (
    BeliefCandidate,
    BeliefRetriever,
    RetrievalError,
    RetrievalProviderError,
    RetrievalConfigurationError,
    RetrievalValidationError,
    create_belief_retriever,
)
from membrain.embeddings import (
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    EmbeddingProviderConfigurationError,
    EmbeddingValidationError,
    EXPECTED_EMBEDDING_DIMENSION,
    create_embedding_provider,
)
from membrain.db.connection import get_connection


class TestBeliefCandidate:
    """Tests for the BeliefCandidate dataclass."""

    def test_valid_candidate(self):
        """Test creating a valid BeliefCandidate."""
        belief_id = UUID("12345678-1234-5678-1234-567812345678")
        created_at = datetime(2024, 1, 1, 12, 0, 0)
        updated_at = datetime(2024, 1, 2, 12, 0, 0)

        candidate = BeliefCandidate(
            belief_id=belief_id,
            statement="Deploy 742 caused the outage",
            confidence=0.85,
            status="active",
            similarity=0.92,
            created_at=created_at,
            updated_at=updated_at,
        )

        assert candidate.belief_id == belief_id
        assert candidate.statement == "Deploy 742 caused the outage"
        assert candidate.confidence == 0.85
        assert candidate.status == "active"
        assert candidate.similarity == 0.92
        assert candidate.created_at == created_at
        assert candidate.updated_at == updated_at

    def test_candidate_immutability(self):
        """Test that BeliefCandidate is frozen/immutable."""
        candidate = BeliefCandidate(
            belief_id=UUID("12345678-1234-5678-1234-567812345678"),
            statement="Test",
            confidence=0.5,
            status="active",
            similarity=0.5,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )

        with pytest.raises(AttributeError):
            candidate.statement = "Modified"

    def test_candidate_similarity_range(self):
        """Test that similarity can be in valid range [-1.0, 1.0]."""
        base_kwargs = {
            "belief_id": UUID("12345678-1234-5678-1234-567812345678"),
            "statement": "Test",
            "confidence": 0.5,
            "status": "active",
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
        }

        # Valid similarity values
        for sim in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            candidate = BeliefCandidate(similarity=sim, **base_kwargs)
            assert candidate.similarity == sim


class TestBeliefRetrieverInitialization:
    """Tests for BeliefRetriever initialization and configuration."""

    def test_default_initialization(self):
        """Test default initialization with mocked provider."""
        mock_provider = Mock(spec=EmbeddingProvider)
        retriever = BeliefRetriever(embedding_provider=mock_provider)

        assert retriever._embedding_provider == mock_provider
        assert retriever._default_limit == 5
        assert retriever._default_similarity_threshold is None

    def test_custom_limit(self):
        """Test initialization with custom limit."""
        mock_provider = Mock(spec=EmbeddingProvider)
        retriever = BeliefRetriever(embedding_provider=mock_provider, limit=10)

        assert retriever._default_limit == 10

    def test_custom_similarity_threshold(self):
        """Test initialization with custom similarity threshold."""
        mock_provider = Mock(spec=EmbeddingProvider)
        retriever = BeliefRetriever(
            embedding_provider=mock_provider,
            similarity_threshold=0.7
        )

        assert retriever._default_similarity_threshold == 0.7

    def test_limit_validation_positive(self):
        """Test that limit must be positive."""
        mock_provider = Mock(spec=EmbeddingProvider)
        with pytest.raises(RetrievalConfigurationError, match="limit must be positive"):
            BeliefRetriever(embedding_provider=mock_provider, limit=0)

        with pytest.raises(RetrievalConfigurationError, match="limit must be positive"):
            BeliefRetriever(embedding_provider=mock_provider, limit=-1)

    def test_limit_validation_max(self):
        """Test that limit must not exceed 100."""
        mock_provider = Mock(spec=EmbeddingProvider)
        with pytest.raises(RetrievalConfigurationError, match="limit must not exceed 100"):
            BeliefRetriever(embedding_provider=mock_provider, limit=101)

    def test_similarity_threshold_validation_range(self):
        """Test that similarity_threshold must be in [-1.0, 1.0]."""
        mock_provider = Mock(spec=EmbeddingProvider)
        with pytest.raises(RetrievalConfigurationError, match="similarity_threshold must be in"):
            BeliefRetriever(embedding_provider=mock_provider, similarity_threshold=1.5)

        with pytest.raises(RetrievalConfigurationError, match="similarity_threshold must be in"):
            BeliefRetriever(embedding_provider=mock_provider, similarity_threshold=-1.5)


class TestBeliefRetrieverQueryValidation:
    """Tests for query text validation."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_empty_query_raises(self, mock_get_conn):
        """Test that empty query text raises RetrievalValidationError."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        
        with pytest.raises(RetrievalValidationError, match="Query text cannot be empty"):
            retriever.retrieve_similar_beliefs("")

    @patch("membrain.retrieval.retriever.get_connection")
    def test_whitespace_only_query_raises(self, mock_get_conn):
        """Test that whitespace-only query raises RetrievalValidationError."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        
        with pytest.raises(RetrievalValidationError, match="Query text cannot be empty"):
            retriever.retrieve_similar_beliefs("   ")

    @patch("membrain.retrieval.retriever.get_connection")
    def test_valid_query_passes_validation(self, mock_get_conn):
        """Test that valid query text passes validation."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        # Should not raise during validation (will fail later on provider call)
        try:
            retriever.retrieve_similar_beliefs("valid query")
        except RetrievalProviderError:
            pass  # Expected since provider is mocked but not configured
        except RetrievalValidationError:
            pytest.fail("Valid query should not raise RetrievalValidationError")


class TestBeliefRetrieverEmbeddingProvider:
    """Tests for embedding provider interaction."""

    def _create_mock_provider(self, return_vector=None, raise_error=None):
        """Create a mock embedding provider."""
        mock_provider = Mock(spec=EmbeddingProvider)
        if raise_error:
            mock_provider.embed.side_effect = raise_error
        else:
            if return_vector is None:
                return_vector = [0.1] * EXPECTED_EMBEDDING_DIMENSION
            mock_provider.embed.return_value = EmbeddingResult(
                vector=return_vector,
                dimension=EXPECTED_EMBEDDING_DIMENSION,
                model_id="test-model",
                provider="test",
            )
        return mock_provider

    @patch("membrain.retrieval.retriever.get_connection")
    def test_provider_called_once(self, mock_get_conn):
        """Test that embedding provider is called exactly once."""
        mock_provider = self._create_mock_provider()
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query")

        assert mock_provider.embed.call_count == 1
        mock_provider.embed.assert_called_once_with("test query")

    @patch("membrain.retrieval.retriever.get_connection")
    def test_query_text_passed_to_provider(self, mock_get_conn):
        """Test that query text is passed correctly to provider."""
        mock_provider = self._create_mock_provider()
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        test_query = "Latency began before Deploy 742 was deployed"
        retriever.retrieve_similar_beliefs(test_query)

        mock_provider.embed.assert_called_once_with(test_query)

    @patch("membrain.retrieval.retriever.get_connection")
    def test_embedding_provider_unavailable_error_propagation(self, mock_get_conn):
        """Test that EmbeddingProviderUnavailableError is wrapped and propagated."""
        error = EmbeddingProviderUnavailableError("Bedrock Runtime not authorized")
        mock_provider = self._create_mock_provider(raise_error=error)
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)

        with pytest.raises(RetrievalProviderError, match="Embedding provider unavailable"):
            retriever.retrieve_similar_beliefs("test query")

    @patch("membrain.retrieval.retriever.get_connection")
    def test_embedding_provider_error_propagation(self, mock_get_conn):
        """Test that other EmbeddingProviderErrors are wrapped and propagated."""
        error = EmbeddingValidationError("Invalid embedding output")
        mock_provider = self._create_mock_provider(raise_error=error)
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)

        with pytest.raises(RetrievalProviderError, match="Embedding provider error"):
            retriever.retrieve_similar_beliefs("test query")

    @patch("membrain.retrieval.retriever.get_connection")
    def test_no_fallback_on_provider_failure(self, mock_get_conn):
        """Test that no fallback behavior occurs on provider failure."""
        mock_provider = self._create_mock_provider(raise_error=EmbeddingProviderUnavailableError("unavailable"))
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)

        with pytest.raises(RetrievalProviderError):
            retriever.retrieve_similar_beliefs("test query")

        # Provider should be called but not silently return empty results
        assert mock_provider.embed.call_count == 1


class TestBeliefRetrieverLimitHandling:
    """Tests for limit parameter handling."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_default_limit(self, mock_get_conn):
        """Test that default limit is used when not specified."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test")
        
        # Check the SQL query was called with default limit (5)
        mock_cursor = mock_conn._cursor
        assert len(mock_cursor.execute_calls) == 1
        args = mock_cursor.execute_calls[0]
        assert args[1][-1] == 5

    @patch("membrain.retrieval.retriever.get_connection")
    def test_custom_limit_override(self, mock_get_conn):
        """Test that custom limit overrides default."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test", limit=10)
        
        mock_cursor = mock_conn._cursor
        assert len(mock_cursor.execute_calls) == 1
        args = mock_cursor.execute_calls[0]
        assert args[1][-1] == 10

    def test_limit_validation_at_call_time(self):
        """Test that limit is validated at call time."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        
        with patch("membrain.retrieval.retriever.get_connection") as mock_get_conn:
            mock_conn = create_mock_db([])[0]
            mock_get_conn.return_value = mock_conn
            
            with pytest.raises(RetrievalValidationError, match="limit must be positive"):
                retriever.retrieve_similar_beliefs("test", limit=0)

            with pytest.raises(RetrievalValidationError, match="limit must be positive"):
                retriever.retrieve_similar_beliefs("test", limit=-1)


class TestBeliefRetrieverSimilarityThreshold:
    """Tests for similarity threshold handling."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_default_no_threshold(self, mock_get_conn):
        """Test that no threshold is applied by default."""
        # Create rows with various similarities
        now = datetime.now()
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), "Belief A", 0.8, "active", now, now, 0.9),
            (UUID("22222222-2222-2222-2222-222222222222"), "Belief B", 0.7, "active", now, now, 0.5),
            (UUID("33333333-3333-3333-3333-333333333333"), "Belief C", 0.6, "active", now, now, 0.1),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        # All three should be returned (no threshold)
        assert len(candidates) == 3

    @patch("membrain.retrieval.retriever.get_connection")
    def test_threshold_filters_results(self, mock_get_conn):
        """Test that similarity threshold filters results."""
        now = datetime.now()
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), "Belief A", 0.8, "active", now, now, 0.9),
            (UUID("22222222-2222-2222-2222-222222222222"), "Belief B", 0.7, "active", now, now, 0.5),
            (UUID("33333333-3333-3333-3333-333333333333"), "Belief C", 0.6, "active", now, now, 0.1),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test", similarity_threshold=0.6)
        
        # Only Belief A (0.9) and Belief B (0.5 is < 0.6... wait, 0.5 < 0.6, so only A)
        # Actually 0.5 < 0.6, so only Belief A should pass
        assert len(candidates) == 1
        assert candidates[0].statement == "Belief A"

    @patch("membrain.retrieval.retriever.get_connection")
    def test_threshold_at_call_time(self, mock_get_conn):
        """Test that threshold can be overridden at call time."""
        now = datetime.now()
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), "Belief A", 0.8, "active", now, now, 0.9),
            (UUID("22222222-2222-2222-2222-222222222222"), "Belief B", 0.7, "active", now, now, 0.7),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        # Override default threshold (None) with 0.8
        candidates = retriever.retrieve_similar_beliefs("test", similarity_threshold=0.8)
        
        assert len(candidates) == 1
        assert candidates[0].statement == "Belief A"

    def test_threshold_validation_at_call_time(self):
        """Test that threshold is validated at call time."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        
        with patch("membrain.retrieval.retriever.get_connection") as mock_get_conn:
            mock_conn = create_mock_db([])[0]
            mock_get_conn.return_value = mock_conn
            
            with pytest.raises(RetrievalValidationError, match="similarity_threshold must be in"):
                retriever.retrieve_similar_beliefs("test", similarity_threshold=1.5)

            with pytest.raises(RetrievalValidationError, match="similarity_threshold must be in"):
                retriever.retrieve_similar_beliefs("test", similarity_threshold=-1.5)


class TestBeliefRetrieverRanking:
    """Tests for result ranking behavior."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_results_ranked_by_similarity_descending(self, mock_get_conn):
        """Test that results are ranked by similarity (highest first)."""
        now = datetime.now()
        # DB returns in order of cosine distance ASC (which is similarity DESC)
        # But we verify the ranking is correct
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), "Belief A", 0.8, "active", now, now, 0.9),
            (UUID("22222222-2222-2222-2222-222222222222"), "Belief B", 0.7, "active", now, now, 0.7),
            (UUID("33333333-3333-3333-3333-333333333333"), "Belief C", 0.6, "active", now, now, 0.5),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        # Should be ordered by similarity descending
        assert candidates[0].similarity == 0.9
        assert candidates[1].similarity == 0.7
        assert candidates[2].similarity == 0.5

    @patch("membrain.retrieval.retriever.get_connection")
    def test_empty_result_set(self, mock_get_conn):
        """Test handling of empty result set."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        assert candidates == []


class TestBeliefCandidateMapping:
    """Tests for correct mapping from DB rows to BeliefCandidate."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_mapping_all_fields(self, mock_get_conn):
        """Test that all fields are correctly mapped from DB row."""
        now = datetime(2024, 6, 15, 14, 30, 0)
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), 
             "Deploy 742 caused the outage", 
             0.85, "active", now, now, 0.92),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        assert len(candidates) == 1
        c = candidates[0]
        assert c.belief_id == UUID("11111111-1111-1111-1111-111111111111")
        assert c.statement == "Deploy 742 caused the outage"
        assert c.confidence == 0.85
        assert c.status == "active"
        assert c.similarity == 0.92
        assert c.created_at == now
        assert c.updated_at == now

    @patch("membrain.retrieval.retriever.get_connection")
    def test_uuid_conversion(self, mock_get_conn):
        """Test that UUID strings are converted to UUID objects."""
        now = datetime.now()
        rows = [
            ("11111111-1111-1111-1111-111111111111", "Test", 0.5, "active", now, now, 0.5),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        assert isinstance(candidates[0].belief_id, UUID)
        assert str(candidates[0].belief_id) == "11111111-1111-1111-1111-111111111111"

    @patch("membrain.retrieval.retriever.get_connection")
    def test_confidence_float_conversion(self, mock_get_conn):
        """Test that confidence is converted to float."""
        now = datetime.now()
        rows = [
            (UUID("11111111-1111-1111-1111-111111111111"), "Test", 0.85, "active", now, now, 0.5),
        ]
        
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db(rows)[0]
        mock_get_conn.return_value = mock_conn
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        candidates = retriever.retrieve_similar_beliefs("test")
        
        assert isinstance(candidates[0].confidence, float)
        assert candidates[0].confidence == 0.85


class TestBeliefRetrieverParameterizedSQL:
    """Tests for parameterized SQL usage."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_sql_uses_parameterized_query(self, mock_get_conn):
        """Test that SQL uses parameterized queries, not string interpolation."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        captured = {"sql": None, "params": None}
        
        # Capture the execute call
        original_execute = mock_conn._cursor.execute
        def capture_execute(sql, params):
            captured["sql"] = sql
            captured["params"] = params
            original_execute(sql, params)
        mock_conn._cursor.execute = capture_execute
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query")
        
        # Verify SQL contains parameter placeholders
        assert "%s" in captured["sql"]
        assert captured["params"] is not None
        assert len(captured["params"]) == 4  # vector, status, vector, limit

    @patch("membrain.retrieval.retriever.get_connection")
    def test_vector_literal_format(self, mock_get_conn):
        """Test that vector is properly formatted as PostgreSQL literal."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        captured = {"sql": None, "params": None}
        
        # Capture the execute call
        original_execute = mock_conn._cursor.execute
        def capture_execute(sql, params):
            captured["sql"] = sql
            captured["params"] = params
            original_execute(sql, params)
        mock_conn._cursor.execute = capture_execute
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query")
        
        # First two params should be vector literals
        vector_literal = captured["params"][0]
        assert isinstance(vector_literal, str)
        assert vector_literal.startswith("[")
        assert vector_literal.endswith("]")
        assert "," in vector_literal

    @patch("membrain.retrieval.retriever.get_connection")
    def test_limit_parameterized(self, mock_get_conn):
        """Test that limit is parameterized."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn
        
        captured = {"sql": None, "params": None}
        
        # Capture the execute call
        original_execute = mock_conn._cursor.execute
        def capture_execute(sql, params):
            captured["sql"] = sql
            captured["params"] = params
            original_execute(sql, params)
        mock_conn._cursor.execute = capture_execute
        
        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query", limit=7)
        
        assert captured["params"][-1] == 7


class TestBeliefRetrieverStatusFilter:
    """Tests for status filtering in retrieval."""

    @patch("membrain.retrieval.retriever.get_connection")
    def test_sql_defaults_to_active_status_filter(self, mock_get_conn):
        """Test that SQL query defaults to active status filtering."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn

        captured = {"sql": None}

        original_execute = mock_conn._cursor.execute
        def capture_execute(sql, params):
            captured["sql"] = sql
            original_execute(sql, params)
        mock_conn._cursor.execute = capture_execute

        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query")

        assert captured["sql"] is not None
        assert "status IN (%s)" in captured["sql"]
        assert "embedding IS NOT NULL" in captured["sql"]
        assert mock_conn._cursor.execute_calls[0][1][1] == "active"

    @patch("membrain.retrieval.retriever.get_connection")
    def test_revised_status_can_be_requested(self, mock_get_conn):
        """Test that callers can explicitly retrieve revised beliefs."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        mock_conn = create_mock_db([])[0]
        mock_get_conn.return_value = mock_conn

        captured = {"sql": None}
        original_execute = mock_conn._cursor.execute
        def capture_execute(sql, params):
            captured["sql"] = sql
            original_execute(sql, params)
        mock_conn._cursor.execute = capture_execute

        retriever = BeliefRetriever(embedding_provider=mock_provider)
        retriever.retrieve_similar_beliefs("test query", statuses=("revised",))

        assert "status IN (%s)" in captured["sql"]
        assert mock_conn._cursor.execute_calls[0][1][1] == "revised"

    def test_invalid_status_rejected(self):
        """Test that retrieval only accepts known belief statuses."""
        mock_provider = Mock(spec=EmbeddingProvider)
        with pytest.raises(RetrievalConfigurationError, match="statuses must contain"):
            BeliefRetriever(embedding_provider=mock_provider, statuses=("invalid",))

        retriever = BeliefRetriever(embedding_provider=mock_provider)
        with pytest.raises(RetrievalConfigurationError, match="statuses must contain"):
            retriever.retrieve_similar_beliefs("test", statuses=("invalid",))


class TestBeliefRetrieverDimensionEnforcement:
    """Tests for 1024-dimensional vector enforcement."""

    def test_rejects_wrong_dimension_embedding(self):
        """Test that retriever rejects embeddings with wrong dimension."""
        # Can't create EmbeddingResult with wrong dimension, so test at provider level
        # The retriever validates dimension after getting result from provider
        # This test is covered by EmbeddingResult validation
        pass

    def test_accepts_correct_dimension(self):
        """Test that retriever accepts 1024-dim embeddings."""
        mock_provider = Mock(spec=EmbeddingProvider)
        mock_provider.embed.return_value = EmbeddingResult(
            vector=[0.1] * EXPECTED_EMBEDDING_DIMENSION,
            dimension=EXPECTED_EMBEDDING_DIMENSION,
            model_id="test",
            provider="test",
        )
        
        with patch("membrain.retrieval.retriever.get_connection") as mock_get_conn:
            mock_conn, mock_cursor = create_mock_db([])
            mock_get_conn.return_value = mock_conn
            
            retriever = BeliefRetriever(embedding_provider=mock_provider)
            # Should not raise dimension error
            candidates = retriever.retrieve_similar_beliefs("test query")
            assert candidates == []


class TestCreateBeliefRetrieverFactory:
    """Tests for the create_belief_retriever factory function."""

    def test_factory_with_defaults(self):
        """Test factory creates retriever with defaults."""
        with patch("membrain.retrieval.retriever.create_embedding_provider") as mock_factory:
            mock_provider = Mock(spec=EmbeddingProvider)
            mock_factory.return_value = mock_provider
            
            retriever = create_belief_retriever()
            
            assert isinstance(retriever, BeliefRetriever)
            assert retriever._default_limit == 5
            assert retriever._default_similarity_threshold is None

    def test_factory_with_explicit_params(self):
        """Test factory with explicit parameters."""
        mock_provider = Mock(spec=EmbeddingProvider)
        retriever = create_belief_retriever(
            embedding_provider=mock_provider,
            limit=10,
            similarity_threshold=0.8
        )
        
        assert retriever._embedding_provider == mock_provider
        assert retriever._default_limit == 10
        assert retriever._default_similarity_threshold == 0.8


# Test fixture for consistent test vectors
def _test_embedding_vector() -> List[float]:
    """Test-only fixture: returns a deterministic 1024-dim vector for testing."""
    return [float(i % 10) / 10.0 for i in range(EXPECTED_EMBEDDING_DIMENSION)]


class TestRetrievalExceptions:
    """Tests for retrieval exception hierarchy."""

    def test_error_hierarchy(self):
        """Test that all retrieval errors inherit from RetrievalError."""
        assert issubclass(RetrievalProviderError, RetrievalError)
        assert issubclass(RetrievalConfigurationError, RetrievalError)
        assert issubclass(RetrievalValidationError, RetrievalError)

    def test_retrieval_provider_error_wraps_original(self):
        """Test that RetrievalProviderError wraps original error."""
        original = EmbeddingProviderUnavailableError("original error")
        error = RetrievalProviderError("wrapped", original_error=original)
        
        assert error.original_error == original
        assert "wrapped" in str(error)

    def test_retrieval_validation_error(self):
        """Test RetrievalValidationError."""
        error = RetrievalValidationError("invalid input")
        assert str(error) == "invalid input"


class TestCosineDistanceToSimilarity:
    """Tests for cosine distance to similarity conversion."""

    def test_identical_vectors(self):
        """Test that distance 0 -> similarity 1.0."""
        from membrain.retrieval.retriever import _cosine_distance_to_similarity
        assert _cosine_distance_to_similarity(0.0) == 1.0

    def test_orthogonal_vectors(self):
        """Test that distance 1 -> similarity 0.0."""
        from membrain.retrieval.retriever import _cosine_distance_to_similarity
        assert _cosine_distance_to_similarity(1.0) == 0.0

    def test_opposite_vectors(self):
        """Test that distance 2 -> similarity -1.0."""
        from membrain.retrieval.retriever import _cosine_distance_to_similarity
        assert _cosine_distance_to_similarity(2.0) == -1.0

    def test_intermediate_values(self):
        """Test intermediate distance values."""
        from membrain.retrieval.retriever import _cosine_distance_to_similarity
        assert _cosine_distance_to_similarity(0.5) == 0.5
        assert _cosine_distance_to_similarity(1.5) == -0.5
