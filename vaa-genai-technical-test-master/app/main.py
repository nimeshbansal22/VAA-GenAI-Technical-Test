from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.evaluation import evaluator
from app.schemas import TravelQuery, HelpResponse, HealthResponse, StatsResponse, EvaluationResponse, EvaluationRequest
from app.services.rag_service import RAGService
import uvicorn
from app.data import load_help_content
from app.config import settings
from app.utils.logger import setup_logger
from app.utils.exceptions import RetrievalError, OpenAIError, VectorStoreError

logger = setup_logger(__name__)

rag_service: RAGService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_service

    try:
        logger.info("Starting application initialization")
        rag_service = RAGService()

        help_content = load_help_content()
        indexed_count = rag_service.load_help_content(help_content)

        logger.info(f"Application startup complete. Indexed {indexed_count} chunks.")

        yield

    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    finally:
        logger.info("Application shutdown")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="RAG-based Help Assistant for customer support queries",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def read_root():
    return {
        "message": f"{settings.app_name} is running",
        "version": settings.app_version,
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    try:
        vector_store_status = "ready" if rag_service else "not_initialized"
        if rag_service:
            stats = rag_service.vector_store.get_stats()
            if stats["total_chunks"] == 0:
                vector_store_status = "empty"

        return HealthResponse(
            status="healthy",
            version=settings.app_version,
            vector_store_status=vector_store_status
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unhealthy")


@app.get("/stats", response_model=StatsResponse, tags=["Information"])
def get_stats():
    if not rag_service:
        raise HTTPException(status_code=503, detail="RAG service not initialized")

    try:
        stats = rag_service.vector_store.get_stats()
        return StatsResponse(
            total_documents=stats["total_chunks"],
            collection_name=stats["collection_name"],
            embedding_model=settings.embedding_model
        )
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve statistics")


@app.post("/help-assistant", response_model=HelpResponse, tags=["Help Assistant"])
def help_assistant(query: TravelQuery):
    if not rag_service:
        logger.error("RAG service not initialized")
        raise HTTPException(
            status_code=503,
            detail="Service not ready. Please try again in a moment."
        )

    try:
        logger.info(f"Received query: '{query.query}'")
        result = rag_service.answer_query(
            query=query.query,
            top_k=query.top_k,
            category_filter=query.category_filter
        )

        if result["confidence"] < settings.confidence_threshold:
            logger.warning(
                f"Low confidence response: {result['confidence']:.2f} "
                f"(threshold: {settings.confidence_threshold})"
            )

        return HelpResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            retrieved_chunks=result["retrieved_chunks"]
        )

    except RetrievalError as e:
        logger.error(f"Retrieval error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve relevant information. Please try again."
        )

    except OpenAIError as e:
        logger.error(f"OpenAI error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate response. Please try again."
        )
    except VectorStoreError as e:
        logger.error(f"Vector store error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Database error. Please try again."
        )
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred. Please try again."
        )


@app.post("/evaluate", response_model=EvaluationResponse, tags=["Evaluation"])
def evaluate_response(request: EvaluationRequest):
    if not rag_service or not evaluator:
        logger.error("Services not initialized")
        raise HTTPException(
            status_code=503,
            detail="Service not ready. Please try again in a moment."
        )

    try:
        logger.info(f"Received evaluation request for query: '{request.query}'")
        result = rag_service.answer_query(
            query=request.query,
            top_k=request.top_k,
            category_filter=request.category_filter,
            include_evaluation=True  # Include evaluation metrics
        )

        logger.info(
            f"Evaluation complete. Overall score: {result['evaluation_metrics']['overall_score']:.3f}"
        )

        return EvaluationResponse(
            query=request.query,
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            retrieved_chunks=result["retrieved_chunks"],
            evaluation_metrics=result["evaluation_metrics"]
        )

    except RetrievalError as e:
        logger.error(f"Retrieval error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve relevant information. Please try again."
        )
    except OpenAIError as e:
        logger.error(f"OpenAI error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate response. Please try again."
        )
    except Exception as e:
        logger.error(f"Unexpected error during evaluation: {e}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during evaluation."
        )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.environment == "development"
    )
