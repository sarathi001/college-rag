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
    # Per attempt; three attempts in all. Normal answers take 2-5 s.
    deepseek_timeout_seconds: float = 45.0

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_device: str = "cpu"

    # Reranking
    enable_rerank: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # Reject a grounded answer if it states a number found in none of its
    # sources (app/query/verify.py). The student gets "couldn't find" plus
    # the source links instead of a possibly invented fee or date.
    verify_numbers: bool = True

    # Retrieval
    retrieve_top_k: int = 15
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

    # PDFs. Long ones are read for their first pages only (app/ingest/parser.py).
    # Most relevant PDFs are kept first until this many characters per college
    # (~1,250 chunks). Keeps one college's cost bounded and predictable.
    pdf_char_budget: int = 3_000_000
    # Skip PDFs whose URL or title names no year newer than this many years ago.
    pdf_max_age_years: int = 3

    # Colleges refreshed at once by `refresh --all`. Each runs its own browser,
    # and each site still gets only crawl_concurrency requests at a time.
    refresh_concurrency: int = 2

    # Where POST /refresh does its work.
    #   local: crawl inside this process (development, a single machine).
    #   queue: only add a job to refresh_requests; a separate worker machine
    #          runs it (`cli worker`). Use this on the public app server.
    refresh_mode: str = "local"

    # Worker safety limits (`cli worker --serve`), so a GPU machine can't run
    # and bill forever.
    # One college that takes longer than this is abandoned and marked failed.
    worker_college_timeout_minutes: int = 90
    # With nothing to do and nobody logged in for this long, power off.
    worker_idle_minutes: int = 120
    # Power off this long after boot, whatever is happening. Cancel on the
    # machine with `sudo shutdown -c` if you need longer.
    worker_max_hours: int = 12

    # Secret for admin endpoints (/refresh, /colleges/{id}/inspect), sent as
    # "Authorization: Bearer <token>". Empty disables those endpoints, so a
    # server that forgets to set it is closed rather than open.
    admin_token: str = ""

    colleges_file: Path = PROJECT_ROOT / "config" / "colleges.yaml"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
