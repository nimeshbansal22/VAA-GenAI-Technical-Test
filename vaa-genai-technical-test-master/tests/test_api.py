import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
from app.main import app
from app.services.rag_service import RAGService


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_rag_service():
    mock = Mock(spec=RAGService)
    mock.answer_query.return_value = {
        "answer": "Test answer about baggage policy.",
        "sources": ["baggage_001", "baggage_002"],
        "confidence": 0.85,
        "retrieved_chunks": 3
    }
    mock.vector_store.get_stats.return_value = {
        "total_chunks": 12,
        "collection_name": "help_content",
        "persist_directory": "./data/chroma_db"
    }
    return mock


class TestRootEndpoint:
    def test_root_endpoint(self, client):
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data


class TestHealthEndpoint:
    @patch('app.main.rag_service')
    def test_health_check_healthy(self, mock_rag, client):
        mock_rag.vector_store.get_stats.return_value = {"total_chunks": 12}

        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data


class TestStatsEndpoint:
    @patch('app.main.rag_service')
    def test_get_stats(self, mock_rag, client):
        mock_rag.vector_store.get_stats.return_value = {
            "total_chunks": 12,
            "collection_name": "help_content"
        }

        response = client.get("/stats")

        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data
        assert "embedding_model" in data


class TestHelpAssistantEndpoint:
    @patch('app.main.rag_service')
    def test_help_assistant_success(self, mock_rag, client):
        mock_rag.answer_query.return_value = {
            "answer": "Excess baggage costs £65 per bag for domestic flights.",
            "sources": ["baggage_002"],
            "confidence": 0.92,
            "retrieved_chunks": 2
        }

        response = client.post(
            "/help-assistant",
            json={"query": "What are excess baggage charges?"}
        )

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "confidence" in data
        assert data["confidence"] == 0.92
        assert "baggage_002" in data["sources"]

    @patch('app.main.rag_service')
    def test_help_assistant_with_category_filter(self, mock_rag, client):
        mock_rag.answer_query.return_value = {
            "answer": "Filtered response about baggage.",
            "sources": ["baggage_001"],
            "confidence": 0.88,
            "retrieved_chunks": 1
        }

        response = client.post(
            "/help-assistant",
            json={
                "query": "baggage policy",
                "category_filter": "baggage"
            }
        )

        assert response.status_code == 200
        assert mock_rag.answer_query.called
        call_args = mock_rag.answer_query.call_args
        assert call_args[1]["category_filter"] == "baggage"

    @patch('app.main.rag_service')
    def test_help_assistant_with_top_k(self, mock_rag, client):
        mock_rag.answer_query.return_value = {
            "answer": "Response with custom top_k.",
            "sources": ["test_001"],
            "confidence": 0.75,
            "retrieved_chunks": 5
        }

        response = client.post(
            "/help-assistant",
            json={
                "query": "test query",
                "top_k": 5
            }
        )

        assert response.status_code == 200
        assert mock_rag.answer_query.called
        call_args = mock_rag.answer_query.call_args
        assert call_args[1]["top_k"] == 5

    def test_help_assistant_empty_query(self, client):
        response = client.post(
            "/help-assistant",
            json={"query": ""}
        )

        assert response.status_code == 422  # Validation error

    def test_help_assistant_invalid_top_k(self, client):
        response = client.post(
            "/help-assistant",
            json={
                "query": "test",
                "top_k": 20  # Exceeds maximum of 10
            }
        )

        assert response.status_code == 422

    @patch('app.main.rag_service', None)
    def test_help_assistant_service_not_initialized(self, client):
        response = client.post(
            "/help-assistant",
            json={"query": "test query"}
        )

        assert response.status_code == 503
