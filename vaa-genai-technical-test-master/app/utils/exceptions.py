class VectorStoreError(Exception):
    """Raised when vector store operations fail."""
    pass


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
    pass


class RetrievalError(Exception):
    """Raised when document retrieval fails."""
    pass


class OpenAIError(Exception):
    """Raised when OpenAI API calls fail."""
    pass


class ValidationError(Exception):
    """Raised when input validation fails."""
    pass
