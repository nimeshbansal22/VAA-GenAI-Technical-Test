from pydantic_settings import BaseSettings
import os


class Settings(BaseSettings):
    openai_api_key: str

    app_name: str = "VAA RAG Help Assistant"
    app_version: str = "1.0.0"
    environment: str = "development"

    vector_store_path: str = "./data/chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50

    top_k_results: int = 3
    confidence_threshold: float = 0.5
    max_tokens: int = 250
    temperature: float = 0.3

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    class Config:
        env_file = env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
        case_sensitive = False


settings = Settings()
