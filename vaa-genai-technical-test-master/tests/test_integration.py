import pytest
import tempfile
from app.services.rag_service import RAGService
from app.vector_store import VectorStoreService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.data import load_help_content
from app.config import settings


@pytest.fixture(scope="module")
def temp_vector_store():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture(scope="module")
def initialized_rag_service(temp_vector_store):
    if not settings.openai_api_key:
        pytest.skip("OpenAI API key not available")

    embedding_service = EmbeddingService()
    vector_store = VectorStoreService(persist_directory=temp_vector_store)
    llm_service = LLMService()
    rag_service = RAGService(
        vector_store=vector_store,
        llm_service=llm_service
    )

    help_content = load_help_content()
    rag_service.load_help_content(help_content)

    return rag_service


class TestEndToEndRAG:
    def test_baggage_query(self, initialized_rag_service):
        query = "What is the baggage allowance for economy class?"

        result = initialized_rag_service.answer_query(query)

        assert "answer" in result
        assert "sources" in result
        assert "confidence" in result

        answer = result["answer"].lower()
        assert any(term in answer for term in ["economy", "bag", "23kg", "allowance"])

        assert len(result["sources"]) > 0
        assert any("baggage" in source for source in result["sources"])
        assert result["confidence"] > 0.5

    def test_excess_baggage_fee_query(self, initialized_rag_service):
        query = "How much does excess baggage cost?"

        result = initialized_rag_service.answer_query(query)

        answer = result["answer"].lower()

        assert "£" in result["answer"] or "cost" in answer or "fee" in answer

        assert "baggage_002" in result["sources"]

    def test_booking_change_query(self, initialized_rag_service):
        query = "Can I change my flight booking?"

        result = initialized_rag_service.answer_query(query)

        answer = result["answer"].lower()

        assert any(term in answer for term in ["change", "permitted", "fee", "hours"])
        assert any("booking" in source for source in result["sources"])

    def test_category_filter(self, initialized_rag_service):
        query = "What are the policies?"

        result = initialized_rag_service.answer_query(
            query,
            category_filter="baggage"
        )
        assert len(result["sources"]) > 0

    def test_out_of_domain_query(self, initialized_rag_service):
        query = "What's the weather like today?"

        result = initialized_rag_service.answer_query(query)

        assert result["confidence"] < 0.7

        answer = result["answer"].lower()
        assert len(answer) > 0

    def test_multiple_source_synthesis(self, initialized_rag_service):
        query = "What is the complete baggage policy including fees and allowances?"

        result = initialized_rag_service.answer_query(query, top_k=5)

        assert len(result["sources"]) >= 2

        answer = result["answer"]
        assert len(answer) > 100

    def test_confidence_scoring(self, initialized_rag_service):
        high_relevance_query = "What is the baggage allowance for economy passengers?"
        result1 = initialized_rag_service.answer_query(high_relevance_query)

        low_relevance_query = "Tell me about the company history"
        result2 = initialized_rag_service.answer_query(low_relevance_query)

        assert result1["confidence"] > result2["confidence"]

    def test_chunking_preservation(self, initialized_rag_service):
        query = "What are all the baggage weight limits?"

        result = initialized_rag_service.answer_query(query, top_k=5)
        assert len(result["sources"]) > 0
        assert result["confidence"] > 0.4


class TestRAGRobustness:
    def test_empty_query_handling(self, initialized_rag_service):
        with pytest.raises(Exception):
            initialized_rag_service.answer_query("")

    def test_very_long_query(self, initialized_rag_service):
        query = "What is the baggage policy? " * 50

        result = initialized_rag_service.answer_query(query)
        assert "answer" in result

    def test_special_characters_query(self, initialized_rag_service):
        query = "What's the baggage policy? (£/$)"

        result = initialized_rag_service.answer_query(query)
        assert "answer" in result

    def test_different_top_k_values(self, initialized_rag_service):
        query = "What is the baggage allowance?"

        result1 = initialized_rag_service.answer_query(query, top_k=1)
        result2 = initialized_rag_service.answer_query(query, top_k=5)

        assert len(result1["sources"]) <= len(result2["sources"])
        assert result1["retrieved_chunks"] <= result2["retrieved_chunks"]


class TestVectorStoreOperations:
    def test_vector_store_stats(self, initialized_rag_service):
        stats = initialized_rag_service.vector_store.get_stats()

        assert "total_chunks" in stats
        assert stats["total_chunks"] > 0
        assert "collection_name" in stats

    def test_similarity_search(self, initialized_rag_service):
        query = "baggage allowance"

        results = initialized_rag_service.vector_store.search(query, top_k=3)

        assert len(results) <= 3
        assert all("similarity" in r for r in results)
        similarities = [r["similarity"] for r in results]
        assert similarities == sorted(similarities, reverse=True)
