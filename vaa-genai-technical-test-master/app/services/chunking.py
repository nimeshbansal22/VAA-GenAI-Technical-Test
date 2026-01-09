from typing import List, Dict
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class ChunkingService:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(
            f"Initialized ChunkingService with size={chunk_size}, overlap={chunk_overlap}"
        )

    def chunk_document(self, document: Dict[str, str]) -> List[Dict[str, str]]:
        content = document.get("content", "")
        if not content:
            logger.warning(f"Empty content for document {document.get('id')}")
            return []

        if len(content) <= self.chunk_size:
            return [{
                "chunk_id": f"{document['id']}_0",
                "source_id": document["id"],
                "title": document["title"],
                "category": document["category"],
                "text": content,
                "chunk_index": 0
            }]

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(content):
            end = start + self.chunk_size

            if end < len(content):
                sentence_end = max(
                    content.rfind('. ', start, end),
                    content.rfind('! ', start, end),
                    content.rfind('? ', start, end)
                )
                if sentence_end > start:
                    end = sentence_end + 1

            chunk_text = content[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": f"{document['id']}_{chunk_index}",
                    "source_id": document["id"],
                    "title": document["title"],
                    "category": document["category"],
                    "text": chunk_text,
                    "chunk_index": chunk_index
                })
                chunk_index += 1

            start = end - self.chunk_overlap
            if start >= len(content):
                break

        logger.debug(
            f"Document {document['id']} split into {len(chunks)} chunks"
        )
        return chunks

    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(
            f"Chunked {len(documents)} documents into {len(all_chunks)} total chunks"
        )
        return all_chunks
