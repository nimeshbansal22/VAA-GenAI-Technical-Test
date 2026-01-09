from typing import List, Dict, Optional
from app.vector_store import VectorStoreService
from app.services.llm_service import LLMService
from app.prompt import PromptService
from app.evaluation.evaluator import RAGEvaluator
from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class RAGService:
    def __init__(
            self,
            vector_store: VectorStoreService = None,
            llm_service: LLMService = None,
            prompt_service: PromptService = None
    ):
        self.vector_store = vector_store or VectorStoreService()
        self.llm_service = llm_service or LLMService()
        self.prompt_service = prompt_service or PromptService()
        # Fix: Pass 'self' to RAGEvaluator constructor
        self.evaluator = RAGEvaluator(self)
        logger.info("RAG service initialized")

    def answer_query(
            self,
            query: str,
            top_k: int = None,
            category_filter: Optional[str] = None,
            include_evaluation: bool = False
    ) -> Dict:
        logger.info(f"Processing query: '{query}'")

        retrieved_contexts = self.vector_store.search(
            query=query,
            top_k=top_k or settings.top_k_results,
            category_filter=category_filter
        )

        confidence = self._calculate_confidence(retrieved_contexts)

        prompt = self.prompt_service.generate_prompt(query, retrieved_contexts)
        system_prompt = self.prompt_service.generate_system_prompt()

        answer = self.llm_service.generate_response(
            prompt=prompt,
            system_prompt=system_prompt
        )

        sources = self._extract_sources(retrieved_contexts)

        result = {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "retrieved_chunks": len(retrieved_contexts)
        }

        if include_evaluation:
            # This method call works now that we added it to RAGEvaluator
            evaluation_metrics = self.evaluator.evaluate_response(
                query=query,
                answer=answer,
                sources=sources,
                contexts=retrieved_contexts
            )
            result["evaluation_metrics"] = evaluation_metrics
            logger.info(
                f"Generated answer with evaluation "
                f"(overall_score: {evaluation_metrics['overall_score']:.2f})"
            )
        else:
            logger.info(f"Generated answer with {len(sources)} sources")

        return result

    def _calculate_confidence(self, contexts: List[Dict]) -> Optional[float]:
        if not contexts:
            return 0.0

        similarities = [ctx.get("similarity", 0) for ctx in contexts]
        avg_similarity = sum(similarities) / len(similarities)

        if similarities:
            top_similarity = similarities[0]
            confidence = 0.7 * avg_similarity + 0.3 * top_similarity
        else:
            confidence = avg_similarity

        return round(confidence, 3)

    def _extract_sources(self, contexts: List[Dict]) -> List[str]:
        sources = []
        seen = set()

        for ctx in contexts:
            source_id = ctx["metadata"]["source_id"]
            if source_id not in seen:
                sources.append(source_id)
                seen.add(source_id)

        return sources

    def load_help_content(self, documents: List[Dict[str, str]]) -> int:
        return self.vector_store.load_and_index_documents(documents)