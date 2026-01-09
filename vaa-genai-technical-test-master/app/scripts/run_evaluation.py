import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.rag_service import RAGService

from app.evaluation.evaluator import RAGEvaluator
from app.data import load_help_content
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

TEST_QUERIES = [
    # Baggage queries
    "What is the baggage allowance for economy class?",
    "How much does excess baggage cost?",
    "What are the weight limits for checked bags?",

    # Booking queries
    "Can I change my flight booking?",
    "What is the cancellation policy?",
    "How much does it cost to change a flight?",

    # Check-in queries
    "When does online check-in open?",
    "What do I need for airport check-in?",
    "Can I get a mobile boarding pass?",

    # Other categories
    "What special meals are available?",
    "How do I request special assistance?",
    "What are the Flying Club benefits?",

    # Complex queries
    "What is the excess baggage policy and fees?",
    "Can I check in online if I'm traveling with an infant?",

    # Edge cases
    "What's the weather like?",
    "Tell me about your company",
]


def main():
    logger.info("=" * 60)
    logger.info("Starting RAG System Evaluation")
    logger.info("=" * 60)

    try:
        logger.info("Initializing RAG service...")
        rag_service = RAGService()

        logger.info("Loading help content...")
        help_content = load_help_content()
        chunks_indexed = rag_service.load_help_content(help_content)
        logger.info(f"Indexed {chunks_indexed} chunks from {len(help_content)} documents")

        evaluator = RAGEvaluator(rag_service)

        logger.info(f"\nEvaluating {len(TEST_QUERIES)} test queries...")
        logger.info("-" * 60)

        results = evaluator.evaluate_test_set(TEST_QUERIES)

        logger.info("\n" + "=" * 60)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total Queries: {results['total_queries']}")
        logger.info(f"Successful Evaluations: {results['successful_evaluations']}")
        logger.info(f"\nAverage Metrics:")
        logger.info(f" Overall Score: {results['average_overall_score']:.3f}")
        logger.info(f" Confidence: {results['average_confidence']:.3f}")
        logger.info(f" Groundedness: {results['average_groundedness']:.3f}")
        logger.info(f" Relevance: {results['average_relevance']:.3f}")
        logger.info(f" Citation Accuracy: {results['average_citation_accuracy']:.3f}")
        logger.info(f" Completeness: {results['average_completeness']:.3f}")

        logger.info("\n" + "=" * 60)
        logger.info("LOW-SCORING QUERIES (score < 0.6)")
        logger.info("=" * 60)

        low_scoring = [r for r in results['detailed_results'] if r['overall_score'] < 0.6]
        if low_scoring:
            for result in low_scoring:
                logger.info(f"\nQuery: {result['query']}")
                logger.info(f"Score: {result['overall_score']:.3f}")
                logger.info(f"Answer: {result['answer'][:100]}...")
                logger.info(f"Issues:")
                if result['groundedness'] < 0.5:
                    logger.info(" - Low groundedness")
                if result['relevance'] < 0.5:
                    logger.info(" - Low relevance")
                if result['citation_accuracy'] < 0.3:
                    logger.info(" - Poor citation")
        else:
            logger.info("No low-scoring queries found!")

        output_file = "../evaluation_results.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"\n✓ Detailed results saved to {output_file}")

        logger.info("\n" + "=" * 60)
        logger.info("Evaluation Complete!")
        logger.info("=" * 60)

        if results['average_overall_score'] >= 0.7:
            logger.info("✓ System performance is GOOD (score >= 0.7)")
            return 0
        elif results['average_overall_score'] >= 0.5:
            logger.info("⚠ System performance is ACCEPTABLE (score >= 0.5)")
            return 0
        else:
            logger.info("✗ System performance is POOR (score < 0.5)")
            return 1

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
