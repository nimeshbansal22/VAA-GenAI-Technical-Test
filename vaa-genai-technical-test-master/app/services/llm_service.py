from typing import Optional
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from app.config import settings
from app.utils.logger import setup_logger
from app.utils.exceptions import OpenAIError

logger = setup_logger(__name__)


class LLMService:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or settings.openai_api_key
        try:
            self.client = OpenAI(api_key=self.api_key)
            logger.info("LLM service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise OpenAIError(f"OpenAI client initialization failed: {e}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )

    def generate_response(
            self,
            prompt: str,
            system_prompt: Optional[str] = None,
            temperature: float = None,
            max_tokens: int = None
    ) -> str:
        temperature = temperature if temperature is not None else settings.temperature
        max_tokens = max_tokens or settings.max_tokens

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            logger.info("Calling OpenAI API")
            completion = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )

            response = completion.choices[0].message.content
            logger.info(f"Generated response ({len(response)} chars)")
            return response

        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            raise OpenAIError(f"Failed to generate response: {e}")
