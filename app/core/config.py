"""Application settings, loaded from environment variables / the .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "GraphRAG Demo"
    log_level: str = "INFO"

    # OpenAI
    openai_api_key: str
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_temperature: float | None = 0.0
    embedding_dimension: int = Field(default=1536, gt=0)

    # Pinecone
    pinecone_api_key: str
    pinecone_index_name: str = "graphrag-demo"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Ingestion
    chunk_size: int = Field(default=120, gt=0, description="Words per chunk")
    chunk_overlap: int = Field(default=20, ge=0, description="Words shared between chunks")
    extraction_concurrency: int = Field(default=4, gt=0)

    # Retrieval
    top_k: int = Field(default=3, gt=0)
    graph_hops: int = Field(default=2, ge=0)
    graph_max_relationships: int = Field(default=25, gt=0)
    graph_path: Path = Path("data/graph.json")
    documents_path: Path = Path("data/documents.json")

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
