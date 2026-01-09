import pytest
from app.services.chunking import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.utils.exceptions import EmbeddingError


class TestChunkingService:
    def test_chunk_short_document(self):
        service = ChunkingService(chunk_size=500, chunk_overlap=50)

        doc = {
            "id": "test_001",
            "title": "Test Document",
            "category": "test",
            "content": "Short content."
        }

        chunks = service.chunk_document(doc)

        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short content."
        assert chunks[0]["source_id"] == "test_001"
        assert chunks[0]["chunk_index"] == 0

    def test_chunk_long_document(self):
        service = ChunkingService(chunk_size=50, chunk_overlap=10)

        doc = {
            "id": "test_002",
            "title": "Long Document",
            "category": "test",
            "content": "This is a long document. " * 10  # 250 chars
        }

        chunks = service.chunk_document(doc)

        assert len(chunks) > 1
        assert all(chunk["source_id"] == "test_002" for chunk in chunks)
        assert chunks[0]["chunk_index"] == 0
        assert chunks[1]["chunk_index"] == 1

    def test_chunk_empty_document(self):
        service = ChunkingService(chunk_size=500, chunk_overlap=50)

        doc = {
            "id": "test_003",
            "title": "Empty",
            "category": "test",
            "content": ""
        }

        chunks = service.chunk_document(doc)
        assert len(chunks) == 0

    def test_chunk_multiple_documents(self):
        service = ChunkingService(chunk_size=100, chunk_overlap=20)

        docs = [
            {"id": "doc_1", "title": "Doc 1", "category": "cat1", "content": "Content 1" * 20},
            {"id": "doc_2", "title": "Doc 2", "category": "cat2", "content": "Content 2" * 20}
        ]

        chunks = service.chunk_documents(docs)

        assert len(chunks) > 0
        source_ids = set(chunk["source_id"] for chunk in chunks)
        assert "doc_1" in source_ids
        assert "doc_2" in source_ids


class TestEmbeddingService:
    def test_embed_single_text(self):
        service = EmbeddingService()

        text = "This is a test document about baggage policy."
        embedding = service.embed_text(text)

        assert isinstance(embedding, list)
        assert len(embedding) == service.embedding_dimension
        assert all(isinstance(x, float) for x in embedding)

    def test_embed_empty_text_raises_error(self):
        service = EmbeddingService()

        with pytest.raises(EmbeddingError):
            service.embed_text("")

        with pytest.raises(EmbeddingError):
            service.embed_text(" ")

    def test_embed_batch(self):
        service = EmbeddingService()

        texts = [
            "First document about flights.",
            "Second document about hotels.",
            "Third document about baggage."
        ]

        embeddings = service.embed_batch(texts)

        assert len(embeddings) == 3
        assert all(len(emb) == service.embedding_dimension for emb in embeddings)

    def test_embed_empty_batch_raises_error(self):
        service = EmbeddingService()

        with pytest.raises(EmbeddingError):
            service.embed_batch([])

        with pytest.raises(EmbeddingError):
            service.embed_batch(["", " ", ""])

    def test_embeddings_are_consistent(self):
        service = EmbeddingService()

        text = "Consistent embedding test"

        emb1 = service.embed_text(text)
        emb2 = service.embed_text(text)

        assert len(emb1) == len(emb2)
        differences = [abs(a - b) for a, b in zip(emb1, emb2)]
        assert all(diff < 1e-6 for diff in differences)
