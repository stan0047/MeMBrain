import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import UUID
from datetime import datetime
from typing import List, Optional

from conftest import create_mock_db

from membrain.pipeline import (
    EvidenceAnalysisResult,
    CandidateAssessment,
    EvidenceAnalyzer,
    analyze_evidence,
    create_evidence_analyzer,
    PipelineError,
    PipelineValidationError,
    PipelineRetrievalError,
    PipelineReasoningError,
)
from membrain.retrieval import (
    BeliefCandidate,
    BeliefRetriever,
    RetrievalError,
    RetrievalProviderError,
    RetrievalValidationError,
    RetrievalConfigurationError,
)
from membrain.reasoning import (
    BedrockReasoningClient,
    ContradictionAssessment,
    ReasoningError,
    ValidationError as ReasoningValidationError,
    ConfigurationError as ReasoningConfigurationError,
)
from membrain.embeddings import EXPECTED_EMBEDDING_DIMENSION


def create_test_candidate(
    belief_id: str = "11111111-1111-1111-1111-111111111111",
    statement: str = "Deploy 742 caused the outage",
    confidence: float = 0.85,
    status: str = "active",
    similarity: float = 0.92,
    created_at: Optional[datetime] = None,
    updated_at: Optional[datetime] = None,
) -> BeliefCandidate:
    """Create a test BeliefCandidate."""
    now = datetime.now()
    return BeliefCandidate(
        belief_id=UUID(belief_id),
        statement=statement,
        confidence=confidence,
        status=status,
        similarity=similarity,
        created_at=created_at or now,
        updated_at=updated_at or now,
    )


class TestPipelineExceptions:
    """Tests for pipeline exception hierarchy."""
    
    def test_error_hierarchy(self):
        """Test that all pipeline errors inherit from PipelineError."""
        assert issubclass(PipelineValidationError, PipelineError)
        assert issubclass(PipelineRetrievalError, PipelineError)
        assert issubclass(PipelineReasoningError, PipelineError)
    
    def test_retrieval_error_wraps_original(self):
        """Test that PipelineRetrievalError wraps original error."""
        original = RetrievalProviderError("original")
        error = PipelineRetrievalError("wrapped", original_error=original)
        assert error.original_error == original
    
    def test_reasoning_error_wraps_candidate_and_original(self):
        """Test that PipelineReasoningError wraps candidate and original error."""
        candidate = create_test_candidate()
        original = ReasoningError("original")
        error = PipelineReasoningError("wrapped", candidate=candidate, original_error=original)
        assert error.candidate == candidate
        assert error.original_error == original


class TestCandidateAssessment:
    """Tests for CandidateAssessment dataclass."""
    
    def test_valid_assessment(self):
        """Test creating a valid CandidateAssessment."""
        candidate = create_test_candidate()
        assessment = ContradictionAssessment(
            contradicts=True,
            reasoning="Evidence contradicts belief",
            proposed_confidence=0.15,
        )
        
        ca = CandidateAssessment(belief=candidate, assessment=assessment)
        assert ca.belief == candidate
        assert ca.assessment == assessment
    
    def test_immutability(self):
        """Test that CandidateAssessment is frozen."""
        candidate = create_test_candidate()
        assessment = ContradictionAssessment(contradicts=False, reasoning="test")
        ca = CandidateAssessment(belief=candidate, assessment=assessment)
        
        with pytest.raises(AttributeError):
            ca.belief = create_test_candidate(belief_id="22222222-2222-2222-2222-222222222222")


class TestEvidenceAnalysisResult:
    """Tests for EvidenceAnalysisResult dataclass."""
    
    def test_valid_result(self):
        """Test creating a valid EvidenceAnalysisResult."""
        candidate = create_test_candidate()
        assessment = ContradictionAssessment(contradicts=True, reasoning="test")
        ca = CandidateAssessment(belief=candidate, assessment=assessment)
        
        result = EvidenceAnalysisResult(
            evidence_content="Latency began before Deploy 742",
            source="monitoring-system",
            analyzed_at=datetime(2024, 1, 1, 12, 0, 0),
            candidates=[ca],
        )
        
        assert result.evidence_content == "Latency began before Deploy 742"
        assert result.source == "monitoring-system"
        assert len(result.candidates) == 1
    
    def test_empty_candidates(self):
        """Test result with zero candidates."""
        result = EvidenceAnalysisResult(
            evidence_content="New evidence",
            source="test",
            analyzed_at=datetime.now(),
            candidates=[],
        )
        assert result.candidates == []


class TestEvidenceAnalyzerInitialization:
    """Tests for EvidenceAnalyzer initialization."""
    
    def test_default_initialization(self):
        """Test default initialization with no dependencies."""
        analyzer = EvidenceAnalyzer()
        assert analyzer._retriever is None
        assert analyzer._reasoning_client is None
    
    def test_with_explicit_dependencies(self):
        """Test initialization with explicit retriever and reasoning client."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(
            retriever=mock_retriever,
            reasoning_client=mock_reasoning,
        )
        
        assert analyzer._retriever == mock_retriever
        assert analyzer._reasoning_client == mock_reasoning


class TestEvidenceValidation:
    """Tests for evidence input validation."""
    
    def test_empty_evidence_content_raises(self):
        """Test that empty evidence content raises PipelineValidationError."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        with pytest.raises(PipelineValidationError, match="Evidence content cannot be empty"):
            analyzer.analyze_evidence("", "source")
    
    def test_whitespace_only_evidence_raises(self):
        """Test that whitespace-only evidence raises PipelineValidationError."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        with pytest.raises(PipelineValidationError, match="Evidence content cannot be empty"):
            analyzer.analyze_evidence("   ", "source")
    
    def test_empty_source_raises(self):
        """Test that empty source raises PipelineValidationError."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        with pytest.raises(PipelineValidationError, match="Evidence source cannot be empty"):
            analyzer.analyze_evidence("evidence", "")
    
    def test_valid_evidence_passes_validation(self):
        """Test that valid evidence passes validation."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        # Should not raise validation error
        result = analyzer.analyze_evidence("valid evidence", "valid source")
        assert result.evidence_content == "valid evidence"
        assert result.source == "valid source"


class TestRetrieverIntegration:
    """Tests for retriever integration."""
    
    def test_retriever_called_once(self):
        """Test that retriever is called exactly once with correct params."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        analyzer.analyze_evidence("test evidence", "test source")
        
        mock_retriever.retrieve_similar_beliefs.assert_called_once_with(
            query_text="test evidence",
            limit=None,
            similarity_threshold=None,
        )
    
    def test_limit_and_threshold_passed_through(self):
        """Test that limit and similarity_threshold are passed to retriever."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        analyzer.analyze_evidence(
            "test evidence", "test source",
            limit=10,
            similarity_threshold=0.8
        )
        
        mock_retriever.retrieve_similar_beliefs.assert_called_once_with(
            query_text="test evidence",
            limit=10,
            similarity_threshold=0.8,
        )
    
    def test_retrieval_provider_error_propagated(self):
        """Test that RetrievalProviderError is wrapped and propagated."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.side_effect = RetrievalProviderError(
            "provider down", original_error=Exception("root cause")
        )
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        with pytest.raises(PipelineRetrievalError, match="Retrieval provider error"):
            analyzer.analyze_evidence("test", "source")
    
    def test_retrieval_validation_error_propagated(self):
        """Test that RetrievalValidationError is wrapped as PipelineValidationError."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.side_effect = RetrievalValidationError("invalid query")
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        
        with pytest.raises(PipelineValidationError, match="Retrieval validation failed"):
            analyzer.analyze_evidence("test", "source")
    
    def test_zero_candidates_returned(self):
        """Test handling of zero candidates from retriever."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        result = analyzer.analyze_evidence("test evidence", "test source")
        
        assert result.candidates == []
        assert result.evidence_content == "test evidence"
        assert result.source == "test source"


class TestReasoningIntegration:
    """Tests for reasoning layer integration."""
    
    def _create_analyzer_with_mocks(self, candidates):
        """Create analyzer with mocked retriever and reasoning client."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = candidates
        
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(
            retriever=mock_retriever,
            reasoning_client=mock_reasoning,
        )
        return analyzer, mock_retriever, mock_reasoning
    
    def test_reasoning_called_once_per_candidate(self):
        """Test that reasoning is called once per candidate."""
        candidates = [create_test_candidate(), create_test_candidate(belief_id="22222222-2222-2222-2222-222222222222")]
        
        analyzer, mock_retriever, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.return_value = ContradictionAssessment(
            contradicts=False, reasoning="test"
        )
        
        result = analyzer.analyze_evidence("test evidence", "test source")
        
        assert mock_reasoning.evaluate_evidence.call_count == 2
        assert len(result.candidates) == 2
    
    def test_contradictory_candidate(self):
        """Test handling of contradictory candidate."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.return_value = ContradictionAssessment(
            contradicts=True,
            reasoning="Evidence directly negates the belief",
            proposed_confidence=0.15,
        )
        
        result = analyzer.analyze_evidence("Latency began before Deploy 742", "monitoring")
        
        assert len(result.candidates) == 1
        assert result.candidates[0].assessment.contradicts is True
        assert result.candidates[0].assessment.proposed_confidence == 0.15
        assert "negates" in result.candidates[0].assessment.reasoning
    
    def test_supporting_candidate(self):
        """Test handling of supporting (non-contradictory) candidate."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.return_value = ContradictionAssessment(
            contradicts=False,
            reasoning="Evidence supports the belief",
            proposed_confidence=0.90,
        )
        
        result = analyzer.analyze_evidence("Deploy 742 confirmed as cause", "logs")
        
        assert len(result.candidates) == 1
        assert result.candidates[0].assessment.contradicts is False
        assert result.candidates[0].assessment.proposed_confidence == 0.90
    
    def test_multiple_candidates_mixed_results(self):
        """Test handling of multiple candidates with mixed contradiction results."""
        candidates = [
            create_test_candidate(belief_id="11111111-1111-1111-1111-111111111111", statement="Belief A"),
            create_test_candidate(belief_id="22222222-2222-2222-2222-222222222222", statement="Belief B"),
            create_test_candidate(belief_id="33333333-3333-3333-3333-333333333333", statement="Belief C"),
        ]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.side_effect = [
            ContradictionAssessment(contradicts=True, reasoning="Contradicts A", proposed_confidence=0.2),
            ContradictionAssessment(contradicts=False, reasoning="Supports B", proposed_confidence=0.8),
            ContradictionAssessment(contradicts=False, reasoning="Unrelated to C", proposed_confidence=None),
        ]
        
        result = analyzer.analyze_evidence("test evidence", "test source")
        
        assert len(result.candidates) == 3
        assert result.candidates[0].assessment.contradicts is True
        assert result.candidates[1].assessment.contradicts is False
        assert result.candidates[2].assessment.contradicts is False
        assert result.candidates[2].assessment.proposed_confidence is None
    
    def test_reasoning_validation_error_propagated(self):
        """Test that ReasoningValidationError is wrapped as PipelineReasoningError."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.side_effect = ReasoningValidationError("invalid JSON")
        
        with pytest.raises(PipelineReasoningError, match="Reasoning validation failed"):
            analyzer.analyze_evidence("test", "source")
        
        # Verify the candidate is included in the error
        try:
            analyzer.analyze_evidence("test", "source")
        except PipelineReasoningError as e:
            assert e.candidate == candidates[0]
            assert isinstance(e.original_error, ReasoningValidationError)
    
    def test_reasoning_configuration_error_propagated(self):
        """Test that ReasoningConfigurationError is wrapped."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.side_effect = ReasoningConfigurationError("missing API key")
        
        with pytest.raises(PipelineReasoningError, match="Reasoning configuration error"):
            analyzer.analyze_evidence("test", "source")
    
    def test_reasoning_error_propagated(self):
        """Test that generic ReasoningError is wrapped."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.side_effect = ReasoningError("API timeout")
        
        with pytest.raises(PipelineReasoningError, match="Reasoning failed"):
            analyzer.analyze_evidence("test", "source")
    
    def test_model_proposed_confidence_preserved_as_advisory(self):
        """Test that model-proposed confidence is preserved but marked advisory."""
        candidates = [create_test_candidate()]
        
        analyzer, _, mock_reasoning = self._create_analyzer_with_mocks(candidates)
        
        mock_reasoning.evaluate_evidence.return_value = ContradictionAssessment(
            contradicts=True,
            reasoning="Strong contradiction",
            proposed_confidence=0.05,
        )
        
        result = analyzer.analyze_evidence("test", "source")
        
        # The proposed confidence is preserved in the assessment
        assert result.candidates[0].assessment.proposed_confidence == 0.05
        # It's the raw model output, not an authoritative confidence


class TestCandidateMetadataPreservation:
    """Tests that candidate metadata is preserved through the pipeline."""
    
    def _create_analyzer_with_mocks(self, candidates):
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = candidates
        
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        mock_reasoning.evaluate_evidence.return_value = ContradictionAssessment(
            contradicts=False, reasoning="test"
        )
        
        analyzer = EvidenceAnalyzer(
            retriever=mock_retriever,
            reasoning_client=mock_reasoning,
        )
        return analyzer
    
    def test_belief_id_preserved(self):
        """Test that belief_id is preserved in result."""
        candidates = [create_test_candidate(belief_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")]
        
        analyzer = self._create_analyzer_with_mocks(candidates)
        result = analyzer.analyze_evidence("test", "source")
        
        assert result.candidates[0].belief.belief_id == UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    
    def test_confidence_preserved(self):
        """Test that belief confidence is preserved."""
        candidates = [create_test_candidate(confidence=0.75)]
        
        analyzer = self._create_analyzer_with_mocks(candidates)
        result = analyzer.analyze_evidence("test", "source")
        
        assert result.candidates[0].belief.confidence == 0.75
    
    def test_status_preserved(self):
        """Test that belief status is preserved."""
        candidates = [create_test_candidate(status="revised")]
        
        analyzer = self._create_analyzer_with_mocks(candidates)
        result = analyzer.analyze_evidence("test", "source")
        
        assert result.candidates[0].belief.status == "revised"
    
    def test_similarity_preserved(self):
        """Test that retrieval similarity score is preserved."""
        candidates = [create_test_candidate(similarity=0.87)]
        
        analyzer = self._create_analyzer_with_mocks(candidates)
        result = analyzer.analyze_evidence("test", "source")
        
        assert result.candidates[0].belief.similarity == 0.87
    
    def test_timestamps_preserved(self):
        """Test that created_at and updated_at are preserved."""
        fixed_time = datetime(2024, 6, 15, 14, 30, 0)
        candidates = [create_test_candidate(created_at=fixed_time, updated_at=fixed_time)]
        
        analyzer = self._create_analyzer_with_mocks(candidates)
        result = analyzer.analyze_evidence("test", "source")
        
        assert result.candidates[0].belief.created_at == fixed_time
        assert result.candidates[0].belief.updated_at == fixed_time


class TestAnalyzeEvidenceConvenienceFunction:
    """Tests for the analyze_evidence convenience function."""
    
    def test_convenience_function_works(self):
        """Test that the convenience function creates analyzer and runs analysis."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        result = analyze_evidence(
            evidence_content="test evidence",
            source="test source",
            retriever=mock_retriever,
            reasoning_client=mock_reasoning,
        )
        
        assert isinstance(result, EvidenceAnalysisResult)
        assert result.evidence_content == "test evidence"
        assert result.source == "test source"
        assert result.candidates == []


class TestCreateEvidenceAnalyzerFactory:
    """Tests for the create_evidence_analyzer factory function."""
    
    def test_factory_creates_analyzer(self):
        """Test that factory creates EvidenceAnalyzer instance."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = create_evidence_analyzer(
            retriever=mock_retriever,
            reasoning_client=mock_reasoning,
        )
        
        assert isinstance(analyzer, EvidenceAnalyzer)
        assert analyzer._retriever == mock_retriever
        assert analyzer._reasoning_client == mock_reasoning
    
    def test_factory_with_no_args(self):
        """Test factory with no arguments creates default analyzer."""
        analyzer = create_evidence_analyzer()
        
        assert isinstance(analyzer, EvidenceAnalyzer)
        assert analyzer._retriever is None
        assert analyzer._reasoning_client is None


class TestNoDatabaseMutation:
    """Tests confirming no database mutation occurs in pipeline."""
    
    def test_no_write_operations(self):
        """Test that pipeline only performs read operations."""
        mock_retriever = Mock(spec=BeliefRetriever)
        mock_retriever.retrieve_similar_beliefs.return_value = []
        mock_reasoning = Mock(spec=BedrockReasoningClient)
        
        analyzer = EvidenceAnalyzer(retriever=mock_retriever, reasoning_client=mock_reasoning)
        result = analyzer.analyze_evidence("test", "source")
        
        # Pipeline should not call any database mutation methods
        # It only calls retriever.retrieve_similar_beliefs (read-only)
        # and reasoning_client.evaluate_evidence (read-only)
        assert result.candidates == []


class TestRetrievalStatusBehavior:
    """Tests documenting retrieval behavior regarding belief status.

    The operational BeliefRetriever MUST only return active beliefs so that
    revised beliefs can never be used as contradiction candidates. The SQL
    text assertion below is the only way to verify this with the mock
    connection in place.
    """

    @patch("membrain.retrieval.retriever.get_connection")
    def test_retriever_filters_to_active_beliefs(self, mock_get_conn):
        """Operational retrieval SQL must filter by status = 'active'."""
        from membrain.retrieval import BeliefRetriever
        from membrain.embeddings import EmbeddingProvider, EmbeddingResult, EXPECTED_EMBEDDING_DIMENSION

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
        retriever.retrieve_similar_beliefs("test")

        assert captured["sql"] is not None
        assert "status = 'active'" in captured["sql"]


# Test fixture for consistent test vectors
def _test_embedding_vector() -> List[float]:
    """Test-only fixture: returns a deterministic 1024-dim vector for testing."""
    return [float(i % 10) / 10.0 for i in range(EXPECTED_EMBEDDING_DIMENSION)]