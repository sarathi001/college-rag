"""Query orchestration: retrieve -> rerank -> generate."""
from __future__ import annotations

import logging
import time
from typing import Any

from app.colleges import get_college
from app.query.generator import generate_answer
from app.query.reranker import rerank
from app.query.retriever import retrieve

logger = logging.getLogger(__name__)


def answer_question(
    question: str,
    college_id: str,
    *,
    top_k: int | None = None,
    top_n: int | None = None,
    page_type: str | None = None,
    include_chunks: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    college = get_college(college_id)

    candidates = retrieve(question, college_id, top_k=top_k, page_type=page_type)
    selected = rerank(question, candidates, top_n=top_n)
    answer = generate_answer(question, selected, college_name=college.name)

    payload = answer.as_dict()
    payload.update(
        {
            "question": question,
            "college_id": college_id,
            "college_name": college.name,
            "retrieved": len(candidates),
            "used": len(selected),
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
    )
    if include_chunks:
        payload["chunks"] = [c.as_dict() for c in selected]
    return payload
