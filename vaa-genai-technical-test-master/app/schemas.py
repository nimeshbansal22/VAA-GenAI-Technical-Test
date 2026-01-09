from pydantic import BaseModel, Field
from typing import List, Optional


class TravelQuery(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User's help query",
        examples=["What is the excess baggage policy and fees?"]
    )

    category_filter: Optional[str] = Field(
        None,
        description="Optional category filter (e.g., 'baggage', 'booking')",
        examples=["baggage"]
    )

    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=10,
        description="Number of results to retrieve (1-10)",
        examples=[3]
    )


class HelpResponse(BaseModel):
    answer: str = Field(
        ...,
        description="AI-generated answer based on retrieved context"
    )
    sources: List[str] = Field(
        ...,
        description="IDs of help content used to generate the answer"
    )
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Confidence score of the response (0-1)"
    )
    retrieved_chunks: Optional[int] = Field(
        None,
        description="Number of context chunks retrieved"
    )


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    version: str = Field(..., examples=["1.0.0"])
    vector_store_status: Optional[str] = Field(None, examples=["ready"])


class StatsResponse(BaseModel):
    total_documents: int = Field(..., description="Total chunks in vector store")
    collection_name: str = Field(..., description="Collection name")
    embedding_model: str = Field(..., description="Embedding model name")


class EvaluationRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User's help query to evaluate",
        examples=["What is the excess baggage policy and fees?"]
    )
    category_filter: Optional[str] = Field(
        None,
        description="Optional category filter (e.g., 'baggage', 'booking')",
        examples=["baggage"]
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=10,
        description="Number of results to retrieve (1-10)",
        examples=[3]
    )


class EvaluationMetrics(BaseModel):
    groundedness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score indicating if answer is based on retrieved context (0-1)"
    )
    relevance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score indicating if answer addresses the query (0-1)"
    )
    citation_accuracy: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score indicating if sources are properly cited (0-1)"
    )
    completeness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score indicating if answer is well-formed and complete (0-1)"
    )
    overall_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weighted overall quality score (0-1)"
    )


class EvaluationResponse(BaseModel):
    query: str = Field(
        ...,
        description="The query that was evaluated"
    )
    answer: str = Field(
        ...,
        description="AI-generated answer based on retrieved context"
    )
    sources: List[str] = Field(
        ...,
        description="IDs of help content used to generate the answer"
    )
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Confidence score of the response (0-1)"
    )
    retrieved_chunks: Optional[int] = Field(
        None,
        description="Number of context chunks retrieved"
    )
    evaluation_metrics: EvaluationMetrics = Field(
        ...,
        description="Detailed evaluation metrics for response quality"
    )