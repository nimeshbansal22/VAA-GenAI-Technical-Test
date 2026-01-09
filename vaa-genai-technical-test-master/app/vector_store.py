import os
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.chunking import ChunkingService
from app.utils.logger import setup_logger
from app.utils.exceptions import VectorStoreError, RetrievalError

logger = setup_logger(__name__)


class VectorStoreService:
    COLLECTION_NAME = "help_content"

    def __init__(
            self,
            persist_directory: str = None,
            embedding_service: EmbeddingService = None,
            chunking_service: ChunkingService = None
    ):
        self.persist_directory = persist_directory or settings.vector_store_path
        self.embedding_service = embedding_service or EmbeddingService()
        self.chunking_service = chunking_service or ChunkingService(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

        os.makedirs(self.persist_directory, exist_ok=True)

        try:
            logger.info(f"Initializing ChromaDB at {self.persist_directory}")
            self.client = chromadb.Client(
                ChromaSettings(
                    persist_directory=self.persist_directory,
                    anonymized_telemetry=False
                )
            )

            self.collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(
                f"Vector store initialized with {self.collection.count()} documents"
            )
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise VectorStoreError(f"Vector store initialization failed: {e}")

    def load_and_index_documents(self, documents: List[Dict[str, str]]) -> int:
        try:
            logger.info(f"Processing {len(documents)} documents for indexing")

            chunks = self.chunking_service.chunk_documents(documents)
            if not chunks:
                logger.warning("No chunks generated from documents")
                return 0

            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_service.embed_batch(texts)

            ids = [chunk["chunk_id"] for chunk in chunks]
            metadatas = [
                {
                    "source_id": chunk["source_id"],
                    "title": chunk["title"],
                    "category": chunk["category"],
                    "chunk_index": chunk["chunk_index"]
                }
                for chunk in chunks
            ]

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

            logger.info(f"Successfully indexed {len(chunks)} chunks")
            return len(chunks)

        except Exception as e:
            logger.error(f"Failed to index documents: {e}")
            raise VectorStoreError(f"Document indexing failed: {e}")

    def search(
            self,
            query: str,
            top_k: int = None,
            category_filter: Optional[str] = None
    ) -> List[Dict]:
        if not query or not query.strip():
            raise RetrievalError("Query cannot be empty")

        top_k = top_k or settings.top_k_results

        try:
            logger.info(f"Searching for: '{query}' (top_k={top_k})")

            query_embedding = self.embedding_service.embed_text(query)

            where_clause = {"category": category_filter} if category_filter else None

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause
            )

            formatted_results = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    formatted_results.append({
                        "chunk_id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "distance": results["distances"][0][i],
                        "similarity": 1 - results["distances"][0][i]  # Convert distance to similarity
                    })

            logger.info(f"Found {len(formatted_results)} results")
            return formatted_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise RetrievalError(f"Document search failed: {e}")

    def clear_collection(self):
        try:
            self.client.delete_collection(name=self.COLLECTION_NAME)
            self.collection = self.client.create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info("Collection cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise VectorStoreError(f"Collection clearing failed: {e}")

    def get_stats(self) -> Dict:
        return {
            "total_chunks": self.collection.count(),
            "collection_name": self.COLLECTION_NAME,
            "persist_directory": self.persist_directory
        }
