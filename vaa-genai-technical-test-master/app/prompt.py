from typing import List, Dict
from app.utils.logger import setup_logger

logger = setup_logger(__name__)


class PromptService:
    SYSTEM_PROMPT = """You are a helpful customer service assistant for an airline.
    
    
    Your role is to provide accurate, friendly, and concise answers to customer queries using only the provided context.
    
    Guidelines:
    
    - Only use information from the provided context
    - Be specific and cite source IDs when relevant
    - Be friendly but professional
    - If the context doesn’t contain enough information, clearly state this
    - Do not make up or infer information not in the context
    - Keep responses concise and directly answer the question"""

    @staticmethod
    def generate_prompt(user_query: str, retrieved_contexts: List[Dict]) -> str:
        if not retrieved_contexts:
            return f"""No relevant context was found in our help documentation.
        
        
        Question: {user_query}
        
        Response: I apologize, but I don’t have enough information in our help documentation to answer that question. Please contact our customer service team directly for assistance."""

        context_parts = []
        for i, ctx in enumerate(retrieved_contexts, 1):
            source_id = ctx["metadata"]["source_id"]
            title = ctx["metadata"]["title"]
            text = ctx["text"]
            similarity = ctx.get("similarity", 0)

            context_parts.append(
                f"[Source {i}: {source_id} - {title}] (Relevance: {similarity:.2f})\n{text}"
            )

        context_block = "\n\n".join(context_parts)

        prompt = f"""Use the following context from our help documentation to answer the customer's question.
        
        CONTEXT:
        {context_block}
        
        QUESTION: {user_query}
        
        INSTRUCTIONS:
        
        1. Answer the question using ONLY information from the context above
        1. Reference specific sources by their ID (e.g., “According to baggage_001…”)
        1. If the context doesn’t fully answer the question, acknowledge what you can and cannot answer
        1. Be helpful, accurate, and concise
        1. If multiple sources provide relevant information, synthesize them clearly
        
        ANSWER:"""

        logger.debug(f"Generated prompt with {len(retrieved_contexts)} context chunks")
        return prompt

    @staticmethod
    def generate_system_prompt() -> str:
        return PromptService.SYSTEM_PROMPT
