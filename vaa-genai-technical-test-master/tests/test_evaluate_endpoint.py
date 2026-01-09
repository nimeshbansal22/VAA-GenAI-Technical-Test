import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_rag_service():
    mock = Mock()

    mock.answer_query.return_value = {
        "answer": "Test answer about baggage policy.",
        "sources": ["baggage_001", "baggage_002"],
        "confidence": 0.85,
        "retrieved_chunks": 3,
        "evaluation_metrics": {
            "groundedness": 0.88,
            "relevance": 0.92,
            "citation_accuracy": 0.75,
            "completeness": 0.85,
            "overall_score": 0.86
        }
    }

    mock.vector_store.get_stats.return_value = {
        "total_chunks": 12,
        "collection_name": "help_content",
        "persist_directory": "./data/chroma_db"
    }
    return mock


class TestEvaluateEndpoint:

    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_endpoint_success(self, mock_evaluator, mock_rag, client):
        mock_rag.answer_query.return_value = {
            "answer": "Economy passengers are allowed one checked bag up to 23kg.",
            "sources": ["baggage_001"],
            "confidence": 0.87,
            "retrieved_chunks": 2,
            "evaluation_metrics": {
                "groundedness": 0.90,
                "relevance": 0.92,
                "citation_accuracy": 0.80,
                "completeness": 0.88,
                "overall_score": 0.89
            }
        }

        response = client.post(
            "/evaluate",
            json={"query": "What is the baggage allowance?"}
        )

        assert response.status_code == 200
        data = response.json()

        assert "query" in data
        assert "answer" in data
        assert "sources" in data
        assert "confidence" in data
        assert "evaluation_metrics" in data

        metrics = data["evaluation_metrics"]
        assert "groundedness" in metrics
        assert "relevance" in metrics
        assert "citation_accuracy" in metrics
        assert "completeness" in metrics
        assert "overall_score" in metrics

        assert 0.0 <= metrics["groundedness"] <= 1.0
        assert 0.0 <= metrics["relevance"] <= 1.0
        assert 0.0 <= metrics["citation_accuracy"] <= 1.0
        assert 0.0 <= metrics["completeness"] <= 1.0
        assert 0.0 <= metrics["overall_score"] <= 1.0

        assert mock_rag.answer_query.called
        call_kwargs = mock_rag.answer_query.call_args[1]
        assert call_kwargs["include_evaluation"] is True

    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_with_filters(self, mock_evaluator, mock_rag, client):
        """Test evaluation with category filter and top_k."""
        mock_rag.answer_query.return_value = {
            "answer": "Filtered response.",
            "sources": ["baggage_001"],
            "confidence": 0.85,
            "retrieved_chunks": 2,
            "evaluation_metrics": {
                "groundedness": 0.85,
                "relevance": 0.90,
                "citation_accuracy": 0.70,
                "completeness": 0.80,
                "overall_score": 0.83
            }
        }

        response = client.post(
            "/evaluate",
            json={
                "query": "baggage policy",
                "category_filter": "baggage",
                "top_k": 5
            }
        )

        assert response.status_code == 200

        call_kwargs = mock_rag.answer_query.call_args[1]
        assert call_kwargs["category_filter"] == "baggage"
        assert call_kwargs["top_k"] == 5

    def test_evaluate_empty_query(self, client):
        response = client.post(
            "/evaluate",
            json={"query": ""}
        )

        assert response.status_code == 422

    def test_evaluate_invalid_top_k(self, client):
        response = client.post(
            "/evaluate",
            json={
                "query": "test query",
                "top_k": 20
            }
        )

        assert response.status_code == 422

    @patch('app.main.rag_service', None)
    @patch('app.main.evaluator', None)
    def test_evaluate_service_not_initialized(self, client):
        response = client.post(
            "/evaluate",
            json={"query": "test query"}
        )

        assert response.status_code == 503
        assert "not ready" in response.json()["detail"].lower()

    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_query_included_in_response(self, mock_evaluator, mock_rag, client):
        test_query = "What is the cancellation policy?"

        mock_rag.answer_query.return_value = {
            "answer": "Test answer.",
            "sources": ["booking_002"],
            "confidence": 0.80,
            "retrieved_chunks": 1,
            "evaluation_metrics": {
                "groundedness": 0.85,
                "relevance": 0.88,
                "citation_accuracy": 0.65,
                "completeness": 0.82,
                "overall_score": 0.82
            }
        }

        response = client.post(
            "/evaluate",
            json={"query": test_query}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["query"] == test_query

    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_high_quality_response(self, mock_evaluator, mock_rag, client):
        """Test evaluation of high-quality response."""
        mock_rag.answer_query.return_value = {
            "answer": "Economy passengers are allowed one checked bag up to 23kg.",
            "sources": ["baggage_001"],
            "confidence": 0.95,
            "retrieved_chunks": 2,
            "evaluation_metrics": {
                "groundedness": 0.95,
                "relevance": 0.98,
                "citation_accuracy": 0.90,
                "completeness": 0.92,
                "overall_score": 0.94
            }
        }

        response = client.post(
            "/evaluate",
            json={"query": "What is the baggage allowance for economy?"}
        )

        assert response.status_code == 200
        data = response.json()

        metrics = data["evaluation_metrics"]
        assert metrics["overall_score"] > 0.8
        assert metrics["groundedness"] > 0.8
        assert metrics["relevance"] > 0.8

    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_low_quality_response(self, mock_evaluator, mock_rag, client):
        """Test evaluation of low-quality response."""
        mock_rag.answer_query.return_value = {
            "answer": "I don't have information.",
            "sources": [],
            "confidence": 0.25,
            "retrieved_chunks": 0,
            "evaluation_metrics": {
                "groundedness": 0.40,
                "relevance": 0.35,
                "citation_accuracy": 0.00,
                "completeness": 0.30,
                "overall_score": 0.32
            }
        }

        response = client.post(
            "/evaluate",
            json={"query": "What's the weather like?"}
        )

        assert response.status_code == 200
        data = response.json()

        metrics = data["evaluation_metrics"]
        assert metrics["overall_score"] < 0.5


class TestHelpAssistantDoesNotIncludeMetrics:
    @patch('app.main.rag_service')
    def test_help_assistant_no_metrics(self, mock_rag, client):
        """Test that /help-assistant does not include evaluation metrics."""
        mock_rag.answer_query.return_value = {
            "answer": "Test answer.",
            "sources": ["baggage_001"],
            "confidence": 0.85,
            "retrieved_chunks": 2
        }

        response = client.post(
            "/help-assistant",
            json={"query": "What is the baggage allowance?"}
        )

        assert response.status_code == 200
        data = response.json()

        assert "evaluation_metrics" not in data

        assert "answer" in data
        assert "sources" in data
        assert "confidence" in data

        call_kwargs = mock_rag.answer_query.call_args[1]
        assert call_kwargs.get("include_evaluation", False) is False


class TestEvaluateVsHelpAssistant:
    @patch('app.main.rag_service')
    @patch('app.main.evaluator')
    def test_evaluate_has_metrics_help_assistant_does_not(self, mock_evaluator, mock_rag, client):
        def answer_query_side_effect(*args, **kwargs):
            base_result = {
                "answer": "Test answer.",
                "sources": ["baggage_001"],
                "confidence": 0.85,
                "retrieved_chunks": 2
            }

            if kwargs.get("include_evaluation", False):
                base_result["evaluation_metrics"] = {
                    "groundedness": 0.88,
                    "relevance": 0.90,
                    "citation_accuracy": 0.75,
                    "completeness": 0.85,
                    "overall_score": 0.86
                }

                return base_result

            mock_rag.answer_query.side_effect = answer_query_side_effect
            response1 = client.post(
                "/help-assistant",
                json={"query": "test query"}
            )
            assert response1.status_code == 200
            assert "evaluation_metrics" not in response1.json()

            response2 = client.post(
                "/evaluate",
                json={"query": "test query"}
            )
            assert response2.status_code == 200
            assert "evaluation_metrics" in response2.json()



if __name__ == "__main__":
    pytest.main([__file__, "-v"])
