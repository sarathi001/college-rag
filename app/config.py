"""Central configuration, loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/college_rag"

    # DeepSeek generation
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_device: str = "cpu"

    # Reranking
    enable_rerank: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Retrieval
    retrieve_top_k: int = 20
    rerank_top_n: int = 5
    chunk_tokens: int = 600
    chunk_overlap_tokens: int = 80

    # Crawl
    max_pages_per_college: int = 400
    crawl_concurrency: int = 5
    request_timeout_seconds: int = 30

    # Auto-discovery
    # How many URLs to pull from sitemaps before filtering.
    max_crawl_candidates: int = 20000
    # Fetch this multiple of the page budget, since content filtering rejects
    # some pages. 1.5 means fetch up to 600 to keep 400.
    crawl_overfetch: float = 1.5
    # Minimum content relevance score to index a page. Lower keeps more.
    # 1.0 is permissive by design: missing an admission deadline costs more
    # than indexing a marginal page.
    min_relevance_score: float = 1.0

    colleges_file: Path = PROJECT_ROOT / "config" / "colleges.yaml"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
