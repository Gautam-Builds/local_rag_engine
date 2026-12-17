from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
    )

    # Storage paths
    chroma_dir: Path = Field(default=Path("data/chroma"))
    chroma_collection_name: str = Field(default="document_chunks")
    bm25_index_path: Path = Field(
        default=Path("data/index/bm25_chunks.json")
    )

    # Ollama endpoint and models
    ollama_base_url: str = Field(default="http://localhost:11434")
    embedding_model: str = Field(default="nomic-embed-text")
    llm_model: str = Field(default="qwen3:4b")

    # Retrieval and RRF parameters
    dense_top_k: int = Field(default=20, gt=0)
    sparse_top_k: int = Field(default=20, gt=0)
    hybrid_top_k: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    w_dense: float = Field(default=1.0, ge=0.0)
    w_sparse: float = Field(default=1.0, ge=0.0)

    # Reranker and confidence gate
    reranker_model: str = Field(default="BAAI/bge-reranker-base")
    rerank_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    rerank_top_n: int = Field(default=5, gt=0)

    # Chunking defaults
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    max_table_chars: int = Field(default=2500, gt=0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
