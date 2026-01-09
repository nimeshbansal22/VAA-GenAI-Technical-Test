import pytest
from unittest.mock import Mock
from app.evaluation.evaluator import RAGEvaluator
from app.services.rag_service import RAGService


@pytest.fixture
def mock_rag_service():
    service = Mock(spec=RAGService)
    service.answer_query.return_value = {
        "answer": "Economy passengers are allowed one checked bag up to 23kg.",
        "sources": ["baggage_001"],
        "confidence": 0.85,
        "retrieved_chunks": 1
    }

    mock_vs = Mock()
    service.vector_store = mock_vs

    mock_vs.search.return_value = [
        {
            "chunk_id": "baggage_001_0",
            "text": "For international flights, Economy passengers are allowed one checked bag up to 23kg.",
            "metadata": {"source_id": "baggage_001", "title": "Baggage Allowance"},
            "similarity": 0.85
        }
    ]

    return service


@pytest.fixture
def evaluator(mock_rag_service):
    return RAGEvaluator(mock_rag_service)


class TestGroundednessEvaluation:
    def test_grounded_answer_with_numbers(self, evaluator):
        answer = "Economy passengers can check one bag up to 23kg."
        sources = ["baggage_001"]
        contexts = [
            {
                "text": "Economy passengers are allowed one checked bag up to 23kg.",
                "metadata": {"source_id": "baggage_001"}
            }
        ]

        score = evaluator.evaluate_groundedness(answer, sources, contexts)

        assert score > 0.5
        assert score <= 1.0

    def test_hallucinated_answer(self, evaluator):
        answer = "Passengers can check five bags up to 50kg each."
        sources = ["baggage_001"]
        contexts = [
            {
                "text": "Economy passengers are allowed one checked bag up to 23kg.",
                "metadata": {"source_id": "baggage_001"}
            }
        ]

        score = evaluator.evaluate_groundedness(answer, sources, contexts)

        assert score < 0.7  # Should detect mismatch

    def test_no_context_available(self, evaluator):
        answer = "I don't have enough information to answer that."
        sources = []
        contexts = []

        score = evaluator.evaluate_groundedness(answer, sources, contexts)
        assert score == 0.0


class TestRelevanceEvaluation:
    def test_relevant_answer(self, evaluator):
        query = "What is the baggage allowance for economy?"
        answer = "Economy passengers are allowed one checked bag up to 23kg."
        contexts = [{"text": "Economy baggage allowance information"}]

        score = evaluator.evaluate_relevance(query, answer, contexts)

        assert score > 0.3

    def test_irrelevant_answer(self, evaluator):
        query = "What is the baggage allowance?"
        answer = "You can check in online 24 hours before departure."
        contexts = [{"text": "Check-in information"}]

        score = evaluator.evaluate_relevance(query, answer, contexts)

        assert score < 0.8


class TestCitationAccuracy:
    def test_cited_sources(self, evaluator):
        answer = "According to baggage_001, Economy passengers get one checked bag."
        sources = ["baggage_001"]

        score = evaluator.evaluate_citation_accuracy(answer, sources)

        assert score == 1.0

    def test_partial_citations(self, evaluator):
        answer = "Economy passengers get one checked bag (baggage_001)."
        sources = ["baggage_001", "baggage_002"]

        score = evaluator.evaluate_citation_accuracy(answer, sources)

        assert score == 0.5

    def test_no_citations(self, evaluator):
        answer = "Economy passengers get one checked bag."
        sources = ["baggage_001"]

        score = evaluator.evaluate_citation_accuracy(answer, sources)

        assert score < 1.0


class TestCompletenessEvaluation:
    def test_complete_answer(self, evaluator):
        answer = "Economy passengers are allowed one checked bag up to 23kg for international flights."

        score = evaluator.evaluate_completeness(answer)

        assert score > 0.7

    def test_incomplete_answer(self, evaluator):
        answer = "One bag"

        score = evaluator.evaluate_completeness(answer)

        assert score < 0.7

    def test_empty_answer(self, evaluator):
        answer = ""

        score = evaluator.evaluate_completeness(answer)

        assert score == 0.0


class TestComprehensiveEvaluation:
    def test_evaluate_query(self, evaluator, mock_rag_service):
        query = "What is the baggage allowance?"

        metrics = evaluator.evaluate_query(query)

        assert "query" in metrics
        assert "answer" in metrics
        assert "sources" in metrics
        assert "confidence" in metrics
        assert "groundedness" in metrics
        assert "relevance" in metrics
        assert "citation_accuracy" in metrics
        assert "completeness" in metrics
        assert "overall_score" in metrics

        assert 0 <= metrics["overall_score"] <= 1

    def test_evaluate_test_set(self, evaluator):
        test_queries = [
            "What is the baggage allowance?",
            "How much does excess baggage cost?",
            "When can I check in online?"
        ]

        results = evaluator.evaluate_test_set(test_queries)

        assert "total_queries" in results
        assert "successful_evaluations" in results
        assert "average_overall_score" in results
        assert "detailed_results" in results
        assert results["total_queries"] == 3
