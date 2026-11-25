"""Embeddings — BAAI/bge-m3 self-hosted, loaded once per process.

Self-hosted keeps college data on your own infrastructure and costs nothing
per token. Swapping models means changing EMBEDDING_DIM in .env AND
sql/schema.sql, then re-embedding everything: vectors from different models
are not comparable.
"""
from __future__ import annotations

import logging
import threading
from functools import lru_cache

from app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    logger.info("Loading embedding model %s on %s",
                settings.embedding_model, settings.embedding_device)
    return SentenceTransformer(settings.embedding_model,
                               device=settings.embedding_device)


def embed_documents(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Embed chunk texts for storage."""
    if not texts:
        return []
    model = _get_model()
    with _lock:
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a single student question for retrieval."""
    model = _get_model()
    with _lock:
        vector = model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
    return vector.tolist()


def warm_up() -> None:
    """Pre-load the model so the first real request isn't slow."""
    embed_query("warm up")
