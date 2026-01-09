from typing import List, Dict, TYPE_CHECKING
import re
from app.utils.logger import setup_logger

if TYPE_CHECKING:
    from app.services.rag_service import RAGService

logger = setup_logger(__name__)


class RAGEvaluator:

    def __init__(self, rag_service: "RAGService"):
        self.rag_service = rag_service

    def evaluate_groundedness(self, answer: str, sources: List[str], contexts: List[Dict]) -> float:
        if not contexts or not answer:
            return 0.0

        answer_lower = answer.lower()

        hallucination_phrases = [
            "i don't have enough information",
            "i cannot answer",
            "not available in",
            "please contact"
        ]

        if any(phrase in answer_lower for phrase in hallucination_phrases):
            return 1.0

        combined_context = " ".join([ctx["text"].lower() for ctx in contexts])

        answer_numbers = set(re.findall(r'£?\d+(?:\.\d+)?(?:kg|lbs)?', answer_lower))
        context_numbers = set(re.findall(r'£?\d+(?:\.\d+)?(?:kg|lbs)?', combined_context))

        if answer_numbers:
            matched_numbers = answer_numbers.intersection(context_numbers)
            number_score = len(matched_numbers) / len(answer_numbers)
        else:
            number_score = 1.0

        citation_score = 0.0
        for source_id in sources:
            if source_id in answer or source_id.split('_')[0] in answer_lower:
                citation_score = 1.0
                break

        groundedness = 0.6 * number_score + 0.4 * citation_score
        return round(groundedness, 3)

    def evaluate_relevance(self, query: str, answer: str, contexts: List[Dict]) -> float:
        if not answer or not query:
            return 0.0

        query_lower = query.lower()
        answer_lower = answer.lower()

        stop_words = {'the', 'is', 'are', 'what', 'how', 'can', 'do', 'does', 'and', 'or', 'a', 'an'}
        query_terms = set(re.findall(r'\w+', query_lower)) - stop_words

        matched_terms = sum(1 for term in query_terms if term in answer_lower)
        term_coverage = matched_terms / len(query_terms) if query_terms else 0.0

        query_type_score = 0.0
        if "policy" in query_lower and "policy" in answer_lower:
            query_type_score = 1.0
        elif "fee" in query_lower or "cost" in query_lower or "charge" in query_lower:
            if "£" in answer or "fee" in answer_lower or "cost" in answer_lower:
                query_type_score = 1.0
        elif "how" in query_lower and ("can" in answer_lower or "you can" in answer_lower):
            query_type_score = 1.0
        else:
            query_type_score = 0.5

        relevance = 0.5 * term_coverage + 0.5 * query_type_score
        return round(relevance, 3)

    def evaluate_citation_accuracy(self, answer: str, sources: List[str]) -> float:
        if not sources:
            return 0.0

        cited_sources = 0
        for source_id in sources:
            if source_id in answer:
                cited_sources += 1

        accuracy = cited_sources / len(sources)
        return round(accuracy, 3)

    def evaluate_completeness(self, answer: str) -> float:
        if not answer:
            return 0.0

        length_score = min(len(answer) / 50, 1.0)  # At least 50 chars

        ends_properly = answer.strip()[-1] in '.!?'
        ending_score = 1.0 if ends_properly else 0.5

        substance_score = 0.0
        if len(answer.split()) > 10:
            substance_score = 1.0
        elif len(answer.split()) > 5:
            substance_score = 0.5

        completeness = 0.3 * length_score + 0.3 * ending_score + 0.4 * substance_score
        return round(completeness, 3)

    def evaluate_response(self, query: str, answer: str, sources: List[str], contexts: List[Dict]) -> Dict:
        """Evaluate a specific response without running the query again."""
        metrics = {
            "groundedness": self.evaluate_groundedness(answer, sources, contexts),
            "relevance": self.evaluate_relevance(query, answer, contexts),
            "citation_accuracy": self.evaluate_citation_accuracy(answer, sources),
            "completeness": self.evaluate_completeness(answer)
        }

        metrics["overall_score"] = round(
            0.3 * metrics["groundedness"] +
            0.3 * metrics["relevance"] +
            0.2 * metrics["citation_accuracy"] +
            0.2 * metrics["completeness"],
            3
        )
        return metrics

    def evaluate_query(self, query: str, top_k: int = 3) -> Dict:
        logger.info(f"Evaluating query: '{query}'")

        result = self.rag_service.answer_query(query, top_k=top_k)
        answer = result["answer"]
        sources = result["sources"]

        contexts = self.rag_service.vector_store.search(query, top_k=top_k)

        metrics = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "confidence": result["confidence"],
            "groundedness": self.evaluate_groundedness(answer, sources, contexts),
            "relevance": self.evaluate_relevance(query, answer, contexts),
            "citation_accuracy": self.evaluate_citation_accuracy(answer, sources),
            "completeness": self.evaluate_completeness(answer),
            "retrieved_chunks": len(contexts)
        }

        metrics["overall_score"] = round(
            0.3 * metrics["groundedness"] +
            0.3 * metrics["relevance"] +
            0.2 * metrics["citation_accuracy"] +
            0.2 * metrics["completeness"],
            3
        )

        logger.info(f"Evaluation complete. Overall score: {metrics['overall_score']:.3f}")
        return metrics

    def evaluate_test_set(self, test_queries: List[str]) -> Dict:
        logger.info(f"Evaluating {len(test_queries)} test queries")

        results = []
        for query in test_queries:
            try:
                metrics = self.evaluate_query(query)
                results.append(metrics)
            except Exception as e:
                logger.error(f"Failed to evaluate query '{query}': {e}")
                continue

        if not results:
            return {"error": "No successful evaluations"}

        aggregated = {
            "total_queries": len(test_queries),
            "successful_evaluations": len(results),
            "average_confidence": round(sum(r["confidence"] for r in results) / len(results), 3),
            "average_groundedness": round(sum(r["groundedness"] for r in results) / len(results), 3),
            "average_relevance": round(sum(r["relevance"] for r in results) / len(results), 3),
            "average_citation_accuracy": round(sum(r["citation_accuracy"] for r in results) / len(results), 3),
            "average_completeness": round(sum(r["completeness"] for r in results) / len(results), 3),
            "average_overall_score": round(sum(r["overall_score"] for r in results) / len(results), 3),
            "detailed_results": results
        }

        logger.info(f"Test set evaluation complete. Average score: {aggregated['average_overall_score']:.3f}")
        return aggregated