"""Reranking — re-score retrieved candidates so the right 3-5 reach the model.

This is the accuracy lever for exact-fact questions ("what is the last date to
apply"). Retrieval casts a wide net; the reranker picks what actually answers
the question. BGE-reranker is free and self-hosted. If you later see misses in
testing, Cohere Rerank or Voyage rerank are drop-in upgrades here — swap the
body of `rerank()` and leave every caller unchanged.
"""
from __future__ import annotations

import logging
import threading
from functools import lru_cache

from app.config import get_settings
from app.query.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_reranker():
    from FlagEmbedding import FlagReranker

    settings = get_settings()
    logger.info("Loading reranker %s", settings.rerank_model)
    return FlagReranker(settings.rerank_model, use_fp16=False)


def rerank(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    top_n: int | None = None,
    force: bool = False,
) -> list[RetrievedChunk]:
    """`force` reranks even when ENABLE_RERANK is off, so eval can compare."""
    settings = get_settings()
    top_n = top_n or settings.rerank_top_n

    if not chunks:
        return []
    if not settings.enable_rerank and not force:
        return chunks[:top_n]

    try:
        reranker = _get_reranker()
        pairs = [[question, c.content] for c in chunks]
        with _lock:
            scores = reranker.compute_score(pairs, normalize=True)
        if not isinstance(scores, list):
            scores = [scores]
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)
        ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
        return ranked[:top_n]
    except Exception as exc:  # reranking is an optimisation, never a hard dep
        logger.warning("Rerank failed (%s); falling back to retrieval order", exc)
        return chunks[:top_n]
