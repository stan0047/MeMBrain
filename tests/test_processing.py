"""Unit tests for EvidenceProcessor and EvidenceProcessing API."""

from datetime import datetime
from unittest.mock import Mock, patch
from uuid import UUID

import pytest

from membrain.db.consistency import (
    ConcurrencyError,
    RevisionInput,
    RevisionResult,
    ValidationError as ConsistencyValidationError,
)
from membrain.pipeline import (
    CandidateAssessment,
    EvidenceAnalysisResult,
    EvidenceAnalyzer,
    PipelineReasoningError,
    PipelineRetrievalError,
)
from membrain.processing import (
    CONTRADICTION_NEW_CONFIDENCE,
    CONTRADICTION_NEW_STATUS,
    SUPPORT_NEW_STATUS,
    EvidenceProcessingResult,
    EvidenceProcessor,
    ProcessingOutcome,
    ProcessingValidationError,
    create_evidence_processor,
    process_evidence,
)
from membrain.reasoning import ContradictionAssessment
from membrain.retrieval import BeliefCandidate


def create_test_candidate(
    belief_id: str = "11111111-1111-1111-1111-111111111111",
    statement: str = "Deploy 742 caused the outage.",
    confidence: float = 0.85,
    status: str = "active",
    similarity: float = 0.92,
) -> BeliefCandidate:
    """Helper to create a test BeliefCandidate."""
    now = datetime.now()
    return BeliefCandidate(
        belief_id=UUID(belief_id),
        statement=statement,
        confidence=confidence,
        status=status,
        similarity=similarity,
        created_at=now,
        updated_at=now,
    )


def create_test_assessment(
    candidate: BeliefCandidate,
    contradicts: bool = True,
    reasoning: str = "Evidence directly contradicts belief.",
    proposed_confidence: float = 0.05,
) -> CandidateAssessment:
    """Helper to create a test CandidateAssessment."""
    assessment = ContradictionAssessment(
        contradicts=contradicts,
        reasoning=reasoning,
        proposed_confidence=proposed_confidence,
    )
    return CandidateAssessment(belief=candidate, assessment=assessment)


class TestInputValidation:
    """Tests for EvidenceProcessor input validation."""

    def test_empty_evidence_content_raises(self):
        """Empty evidence_content raises ProcessingValidationError."""
        processor = EvidenceProcessor(analyzer=Mock(spec=EvidenceAnalyzer))
        with pytest.raises(ProcessingValidationError, match="Evidence content cannot be empty"):
            processor.process_evidence("", "source", "agent")

    def test_whitespace_evidence_content_raises(self):
        """Whitespace evidence_content raises ProcessingValidationError."""
        processor = EvidenceProcessor(analyzer=Mock(spec=EvidenceAnalyzer))
        with pytest.raises(ProcessingValidationError, match="Evidence content cannot be empty"):
            processor.process_evidence("   ", "source", "agent")

    def test_empty_source_raises(self):
        """Empty source raises ProcessingValidationError."""
        processor = EvidenceProcessor(analyzer=Mock(spec=EvidenceAnalyzer))
        with pytest.raises(ProcessingValidationError, match="Evidence source cannot be empty"):
            processor.process_evidence("content", "", "agent")

    def test_empty_agent_raises(self):
        """Empty agent raises ProcessingValidationError."""
        processor = EvidenceProcessor(analyzer=Mock(spec=EvidenceAnalyzer))
        with pytest.raises(ProcessingValidationError, match="Agent cannot be empty"):
            processor.process_evidence("content", "source", "")


class TestNoCandidates:
    """Tests for NO_CANDIDATES processing outcome."""

    @patch("membrain.processing.processor.revise_belief")
    def test_no_candidates_returns_no_candidates_outcome(self, mock_revise):
        """When analyzer returns zero candidates, outcome is NO_CANDIDATES and no revision is called."""
        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="New observation",
            source="monitoring",
            analyzed_at=datetime.now(),
            candidates=[],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("New observation", "monitoring", "agent-a")

        assert result.outcome == ProcessingOutcome.NO_CANDIDATES
        assert result.affected_belief_id is None
        assert result.revision_id is None
        mock_revise.assert_not_called()


class TestNoContradiction:
    """Tests for NO_CONTRADICTION processing outcome."""

    @patch("membrain.processing.processor.revise_belief")
    def test_candidates_without_contradiction(self, mock_revise):
        """When candidates exist but none contradict, outcome is NO_CONTRADICTION and no revision is called."""
        candidate = create_test_candidate()
        assessment = create_test_assessment(candidate, contradicts=False, reasoning="Evidence supports belief")

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Supporting observation",
            source="monitoring",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Supporting observation", "monitoring", "agent-a")

        assert result.outcome == ProcessingOutcome.NO_CONTRADICTION
        assert result.affected_belief_id is None
        mock_revise.assert_not_called()


class TestSupportRestoration:
    """Tests for supporting evidence restoring revised beliefs."""

    @patch("membrain.processing.processor.revise_belief")
    def test_supporting_revised_belief_executes_restoration(self, mock_revise):
        """No active contradiction plus revised support triggers restoration revision."""
        active_candidate = create_test_candidate(
            belief_id="11111111-1111-1111-1111-111111111111",
            statement="Unrelated active belief",
            confidence=0.85,
            status="active",
        )
        active_assessment = create_test_assessment(
            active_candidate,
            contradicts=False,
            reasoning="Unrelated",
            proposed_confidence=None,
        )

        revised_candidate = create_test_candidate(
            belief_id="22222222-2222-2222-2222-222222222222",
            statement="Deploy 742 caused the outage",
            confidence=0.15,
            status="revised",
            similarity=0.91,
        )
        revised_assessment = create_test_assessment(
            revised_candidate,
            contradicts=False,
            reasoning="Evidence supports restoring this belief",
            proposed_confidence=0.82,
        )

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.side_effect = [
            EvidenceAnalysisResult(
                evidence_content="Rollback improved error rate",
                source="monitoring",
                analyzed_at=datetime.now(),
                candidates=[active_assessment],
            ),
            EvidenceAnalysisResult(
                evidence_content="Rollback improved error rate",
                source="monitoring",
                analyzed_at=datetime.now(),
                candidates=[revised_assessment],
            ),
        ]

        mock_revise.return_value = RevisionResult(
            belief_id=revised_candidate.belief_id,
            evidence_id=UUID("33333333-3333-3333-3333-333333333333"),
            revision_id=UUID("44444444-4444-4444-4444-444444444444"),
            previous_confidence=0.15,
            previous_status="revised",
            new_confidence=0.82,
            new_status=SUPPORT_NEW_STATUS,
            invalidated_decisions=[],
            reconsideration_decisions=[UUID("55555555-5555-5555-5555-555555555555")],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Rollback improved error rate", "monitoring", "agent-c")

        assert result.outcome == ProcessingOutcome.RESTORATION_COMMITTED
        assert result.affected_belief_id == revised_candidate.belief_id
        assert result.previous_status == "revised"
        assert result.new_confidence == 0.82
        assert result.new_status == SUPPORT_NEW_STATUS
        assert result.reconsideration_decision_ids == [UUID("55555555-5555-5555-5555-555555555555")]

        assert mock_analyzer.analyze_evidence.call_args_list[0].kwargs["statuses"] == ("active",)
        assert mock_analyzer.analyze_evidence.call_args_list[1].kwargs["statuses"] == ("revised",)

        input_passed: RevisionInput = mock_revise.call_args[0][0]
        assert input_passed.evidence_supports is True
        assert input_passed.new_confidence == 0.82
        assert input_passed.new_status == SUPPORT_NEW_STATUS

    @patch("membrain.processing.processor.revise_belief")
    def test_contradiction_still_runs_restoration_search(self, mock_revise):
        """Revised-belief analysis still runs when an active contradiction exists."""
        candidate = create_test_candidate()
        assessment = create_test_assessment(candidate, contradicts=True)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )
        mock_revise.return_value = RevisionResult(
            belief_id=candidate.belief_id,
            evidence_id=UUID("22222222-2222-2222-2222-222222222222"),
            revision_id=UUID("33333333-3333-3333-3333-333333333333"),
            previous_confidence=0.85,
            previous_status="active",
            new_confidence=CONTRADICTION_NEW_CONFIDENCE,
            new_status=CONTRADICTION_NEW_STATUS,
            invalidated_decisions=[],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REVISION_COMMITTED
        assert mock_analyzer.analyze_evidence.call_count == 2
        assert mock_analyzer.analyze_evidence.call_args_list[0].kwargs["statuses"] == ("active",)
        assert mock_analyzer.analyze_evidence.call_args_list[1].kwargs["statuses"] == ("revised",)

    @patch("membrain.processing.processor.revise_belief")
    def test_contradiction_and_support_both_commit(self, mock_revise):
        """One evidence item can revise an active belief and restore a revised belief."""
        active_candidate = create_test_candidate(
            belief_id="11111111-1111-1111-1111-111111111111",
            statement="Deploy 742 caused latency regression",
            confidence=0.85,
            status="active",
            similarity=0.93,
        )
        active_assessment = create_test_assessment(
            active_candidate,
            contradicts=True,
            reasoning="Latency started before Deploy 742",
            proposed_confidence=0.05,
        )

        revised_candidate = create_test_candidate(
            belief_id="22222222-2222-2222-2222-222222222222",
            statement="Database saturation caused the outage",
            confidence=0.20,
            status="revised",
            similarity=0.89,
        )
        revised_assessment = create_test_assessment(
            revised_candidate,
            contradicts=False,
            reasoning="New metrics support database saturation",
            proposed_confidence=0.84,
        )

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.side_effect = [
            EvidenceAnalysisResult(
                evidence_content="Evidence",
                source="source",
                analyzed_at=datetime.now(),
                candidates=[active_assessment],
            ),
            EvidenceAnalysisResult(
                evidence_content="Evidence",
                source="source",
                analyzed_at=datetime.now(),
                candidates=[revised_assessment],
            ),
        ]

        mock_revise.side_effect = [
            RevisionResult(
                belief_id=active_candidate.belief_id,
                evidence_id=UUID("33333333-3333-3333-3333-333333333333"),
                revision_id=UUID("44444444-4444-4444-4444-444444444444"),
                previous_confidence=0.85,
                previous_status="active",
                new_confidence=CONTRADICTION_NEW_CONFIDENCE,
                new_status=CONTRADICTION_NEW_STATUS,
                invalidated_decisions=[UUID("55555555-5555-5555-5555-555555555555")],
            ),
            RevisionResult(
                belief_id=revised_candidate.belief_id,
                evidence_id=UUID("66666666-6666-6666-6666-666666666666"),
                revision_id=UUID("77777777-7777-7777-7777-777777777777"),
                previous_confidence=0.20,
                previous_status="revised",
                new_confidence=0.84,
                new_status=SUPPORT_NEW_STATUS,
                invalidated_decisions=[],
                reconsideration_decisions=[UUID("88888888-8888-8888-8888-888888888888")],
            ),
        ]

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert mock_revise.call_count == 2
        assert result.outcome == ProcessingOutcome.REVISION_COMMITTED
        assert result.affected_belief_id == active_candidate.belief_id
        assert result.additional_results is not None
        assert len(result.additional_results) == 1

        restoration = result.additional_results[0]
        assert restoration.outcome == ProcessingOutcome.RESTORATION_COMMITTED
        assert restoration.affected_belief_id == revised_candidate.belief_id
        assert restoration.reconsideration_decision_ids == [UUID("88888888-8888-8888-8888-888888888888")]

        first_input: RevisionInput = mock_revise.call_args_list[0][0][0]
        second_input: RevisionInput = mock_revise.call_args_list[1][0][0]
        assert first_input.evidence_supports is False
        assert second_input.evidence_supports is True


class TestSingleContradiction:
    """Tests for successful revision with a single contradiction candidate."""

    @patch("membrain.processing.processor.revise_belief")
    def test_one_contradiction_executes_revision(self, mock_revise):
        """Single contradiction triggers revise_belief with correct arguments and returns REVISION_COMMITTED."""
        candidate = create_test_candidate(
            belief_id="11111111-1111-1111-1111-111111111111",
            statement="Deploy 742 caused outage",
            confidence=0.85,
            status="active",
            similarity=0.92,
        )
        assessment = create_test_assessment(
            candidate,
            contradicts=True,
            reasoning="Latency started prior to deploy",
            proposed_confidence=0.05,
        )

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Latency began before Deploy 742 was deployed.",
            source="monitoring-system",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )

        revision_result = RevisionResult(
            belief_id=UUID("11111111-1111-1111-1111-111111111111"),
            evidence_id=UUID("22222222-2222-2222-2222-222222222222"),
            revision_id=UUID("33333333-3333-3333-3333-333333333333"),
            previous_confidence=0.85,
            previous_status="active",
            new_confidence=CONTRADICTION_NEW_CONFIDENCE,
            new_status=CONTRADICTION_NEW_STATUS,
            invalidated_decisions=[UUID("44444444-4444-4444-4444-444444444444")],
        )
        mock_revise.return_value = revision_result

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence(
            "Latency began before Deploy 742 was deployed.",
            "monitoring-system",
            "agent-c",
        )

        # Assert outcome and metadata
        assert result.outcome == ProcessingOutcome.REVISION_COMMITTED
        assert result.affected_belief_id == UUID("11111111-1111-1111-1111-111111111111")
        assert result.previous_belief_statement == "Deploy 742 caused outage"
        assert result.previous_confidence == 0.85
        assert result.previous_status == "active"
        assert result.new_confidence == CONTRADICTION_NEW_CONFIDENCE
        assert result.new_status == CONTRADICTION_NEW_STATUS
        assert result.revision_id == UUID("33333333-3333-3333-3333-333333333333")
        assert result.evidence_id == UUID("22222222-2222-2222-2222-222222222222")
        assert result.invalidated_decision_ids == [UUID("44444444-4444-4444-4444-444444444444")]
        assert result.contradiction_reasoning == "Latency started prior to deploy"
        assert result.contradiction_similarity == 0.92

        # Assert revise_belief received correct RevisionInput
        mock_revise.assert_called_once()
        input_passed: RevisionInput = mock_revise.call_args[0][0]
        assert input_passed.belief_id == UUID("11111111-1111-1111-1111-111111111111")
        assert input_passed.evidence_content == "Latency began before Deploy 742 was deployed."
        assert input_passed.evidence_supports is False
        assert input_passed.evidence_source == "monitoring-system"
        assert input_passed.evidence_agent_id == "agent-c"
        assert input_passed.new_confidence == CONTRADICTION_NEW_CONFIDENCE
        assert input_passed.new_status == CONTRADICTION_NEW_STATUS
        assert input_passed.revision_reason == "Latency started prior to deploy"
        assert input_passed.revision_agent_id == "agent-c"


class TestMultipleContradictionsSelection:
    """Tests for deterministic candidate selection among multiple contradictions."""

    @patch("membrain.processing.processor.revise_belief")
    def test_highest_similarity_selected(self, mock_revise):
        """When multiple candidates contradict, the one with highest similarity is selected."""
        cand_low = create_test_candidate("11111111-1111-1111-1111-111111111111", "Low similarity", similarity=0.75)
        cand_high = create_test_candidate("22222222-2222-2222-2222-222222222222", "High similarity", similarity=0.95)
        cand_mid = create_test_candidate("33333333-3333-3333-3333-333333333333", "Mid similarity", similarity=0.85)

        ca_low = create_test_assessment(cand_low, contradicts=True)
        ca_high = create_test_assessment(cand_high, contradicts=True, reasoning="Selected high sim")
        ca_mid = create_test_assessment(cand_mid, contradicts=True)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[ca_low, ca_high, ca_mid],
        )

        mock_revise.return_value = RevisionResult(
            belief_id=UUID("22222222-2222-2222-2222-222222222222"),
            evidence_id=UUID("44444444-4444-4444-4444-444444444444"),
            revision_id=UUID("55555555-5555-5555-5555-555555555555"),
            previous_confidence=0.85,
            previous_status="active",
            new_confidence=0.15,
            new_status="revised",
            invalidated_decisions=[],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REVISION_COMMITTED
        assert result.affected_belief_id == UUID("22222222-2222-2222-2222-222222222222")
        assert result.contradiction_similarity == 0.95
        assert result.contradiction_reasoning == "Selected high sim"

    @patch("membrain.processing.processor.revise_belief")
    def test_ambiguous_selection_returns_review_required(self, mock_revise):
        """When multiple contradictions have identical top similarity, outcome is REVIEW_REQUIRED."""
        cand_a = create_test_candidate("11111111-1111-1111-1111-111111111111", "Belief A", similarity=0.90)
        cand_b = create_test_candidate("22222222-2222-2222-2222-222222222222", "Belief B", similarity=0.90)

        ca_a = create_test_assessment(cand_a, contradicts=True)
        ca_b = create_test_assessment(cand_b, contradicts=True)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Ambiguous evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[ca_a, ca_b],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Ambiguous evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REVIEW_REQUIRED
        assert "Ambiguous contradiction selection" in result.error_message
        mock_revise.assert_not_called()


class TestAdvisoryConfidencePolicy:
    """Tests confirming that model-proposed confidence is purely advisory."""

    @patch("membrain.processing.processor.revise_belief")
    def test_proposed_confidence_ignored(self, mock_revise):
        """Proposed confidence of 0.99 or 0.01 from GLM is ignored in favor of CONTRADICTION_NEW_CONFIDENCE (0.15)."""
        candidate = create_test_candidate()
        # Model proposes confidence 0.99 despite contradicts=True
        assessment = create_test_assessment(candidate, contradicts=True, proposed_confidence=0.99)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )

        mock_revise.return_value = RevisionResult(
            belief_id=candidate.belief_id,
            evidence_id=UUID("22222222-2222-2222-2222-222222222222"),
            revision_id=UUID("33333333-3333-3333-3333-333333333333"),
            previous_confidence=0.85,
            previous_status="active",
            new_confidence=CONTRADICTION_NEW_CONFIDENCE,
            new_status=CONTRADICTION_NEW_STATUS,
            invalidated_decisions=[],
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        input_passed: RevisionInput = mock_revise.call_args[0][0]
        # Must be 0.15, NOT 0.99
        assert input_passed.new_confidence == CONTRADICTION_NEW_CONFIDENCE
        assert result.new_confidence == CONTRADICTION_NEW_CONFIDENCE


class TestPipelineFailureHandling:
    """Tests for handling retrieval, reasoning, and revision failures."""

    def test_retrieval_failure_returns_retrieval_failed(self):
        """Retrieval error in pipeline returns RETRIEVAL_FAILED outcome."""
        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.side_effect = PipelineRetrievalError("Retrieval database connection timeout")

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.RETRIEVAL_FAILED
        assert "Retrieval database connection timeout" in result.error_message

    def test_reasoning_failure_returns_reasoning_failed(self):
        """Reasoning error in pipeline returns REASONING_FAILED outcome."""
        candidate = create_test_candidate()
        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.side_effect = PipelineReasoningError(
            "GLM timeout", candidate=candidate
        )

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REASONING_FAILED
        assert "Reasoning failed" in result.error_message

    @patch("membrain.processing.processor.revise_belief")
    def test_revision_validation_failure_returns_revision_failed(self, mock_revise):
        """Consistency validation error returns REVISION_FAILED outcome."""
        candidate = create_test_candidate()
        assessment = create_test_assessment(candidate, contradicts=True)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )

        mock_revise.side_effect = ConsistencyValidationError("Invalid status")

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REVISION_FAILED
        assert "Revision validation failed" in result.error_message

    @patch("membrain.processing.processor.revise_belief")
    def test_revision_concurrency_failure_returns_revision_failed(self, mock_revise):
        """Concurrency error during revision returns REVISION_FAILED outcome."""
        candidate = create_test_candidate()
        assessment = create_test_assessment(candidate, contradicts=True)

        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[assessment],
        )

        mock_revise.side_effect = ConcurrencyError("Max retries exceeded")

        processor = EvidenceProcessor(analyzer=mock_analyzer)
        result = processor.process_evidence("Evidence", "source", "agent")

        assert result.outcome == ProcessingOutcome.REVISION_FAILED
        assert "concurrency conflict" in result.error_message


class TestFactoryAndConvenienceFunctions:
    """Tests for create_evidence_processor and process_evidence."""

    def test_create_evidence_processor_factory(self):
        """Factory creates EvidenceProcessor with custom or env parameters."""
        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        processor = create_evidence_processor(
            analyzer=mock_analyzer,
            max_candidates=10,
            similarity_threshold=0.8,
        )

        assert processor._analyzer == mock_analyzer
        assert processor._max_candidates == 10
        assert processor._similarity_threshold == 0.8

    @patch("membrain.processing.processor.revise_belief")
    def test_process_evidence_convenience_function(self, mock_revise):
        """Convenience function process_evidence works end-to-end with mock analyzer."""
        mock_analyzer = Mock(spec=EvidenceAnalyzer)
        mock_analyzer.analyze_evidence.return_value = EvidenceAnalysisResult(
            evidence_content="Evidence",
            source="source",
            analyzed_at=datetime.now(),
            candidates=[],
        )

        result = process_evidence(
            evidence_content="Evidence",
            source="source",
            agent="agent-a",
            analyzer=mock_analyzer,
        )

        assert isinstance(result, EvidenceProcessingResult)
        assert result.outcome == ProcessingOutcome.NO_CANDIDATES
