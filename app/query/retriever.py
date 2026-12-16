"""Retrieval: hybrid vector + keyword search, scoped to one college.

The college_id filter is not optional. It is what stops College A's deadline
from ever being offered as an answer about College B.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from app import db
from app.colleges import load_colleges
from app.config import get_settings
from app.ingest.embedder import embed_query

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=256)
def _college_name_words(college_id: str) -> frozenset[str]:
    """Words naming the college itself, which every one of its chunks shares.

    Retrieval is already scoped to the college, so "PES" or "University" in
    the question carries no signal. Left in an OR query they would match
    almost every chunk and drown out the words that matter.
    """
    from app.query.router import _acronyms

    college = load_colleges().get(college_id)
    if college is None:
        return frozenset({college_id.lower()})
    text = " ".join([college.id, college.name, *college.aliases]).lower()
    words = set(_WORD_RE.findall(text))
    words |= {a.lower() for a in _acronyms(college.name)}
    return frozenset(words)


def _keyword_text(question: str, college_id: str) -> str:
    """The question minus the college's own name, for the keyword search."""
    drop = _college_name_words(college_id)
    kept = []
    for word in question.split():
        tokens = set(_WORD_RE.findall(word.lower()))
        if tokens and not tokens <= drop:
            kept.append(word)
    return " ".join(kept)


@dataclass
class RetrievedChunk:
    content: str
    source_url: str
    page_title: str | None
    page_type: str
    source_kind: str
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "source_url": self.source_url,
            "page_title": self.page_title,
            "page_type": self.page_type,
            "source_kind": self.source_kind,
            "score": round(self.score, 4),
        }


def retrieve(
    question: str,
    college_id: str,
    *,
    top_k: int | None = None,
    page_type: str | None = None,
) -> list[RetrievedChunk]:
    """Hybrid search: vector similarity fused with full-text keyword match.

    Vector search handles paraphrase ("when can I apply" -> "application
    window"). Keyword search catches exact strings a vector can blur — a
    course code, a date, "B.Tech CSE". Reciprocal rank fusion merges them.
    """
    settings = get_settings()
    top_k = top_k or settings.retrieve_top_k

    query_vec = embed_query(question)
    type_filter = "AND page_type = %(page_type)s" if page_type else ""

    # Keyword half: OR the question's terms rather than AND them. The AND
    # form (websearch_to_tsquery) needs every word of a natural question to
    # appear in one chunk, so "When does the B.Tech orientation happen?"
    # failed on "happen" and the keyword search returned nothing at all.
    # plainto_tsquery still does the stemming and stop-word removal; ts_rank
    # then favours chunks matching more of the terms.
    sql = f"""
    WITH kw AS (
        SELECT replace(plainto_tsquery('english', %(keywords)s)::text,
                       ' & ', ' | ')::tsquery AS q
    ),
    vector_hits AS (
        SELECT id, content, source_url, page_title, page_type, source_kind,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %(qvec)s::vector) AS rank
        FROM chunks
        WHERE college_id = %(college_id)s
          AND embedding IS NOT NULL
          {type_filter}
        ORDER BY embedding <=> %(qvec)s::vector
        LIMIT %(top_k)s
    ),
    keyword_hits AS (
        SELECT id, content, source_url, page_title, page_type, source_kind,
               ROW_NUMBER() OVER (ORDER BY ts_rank(content_tsv, kw.q) DESC) AS rank
        FROM chunks, kw
        WHERE college_id = %(college_id)s
          AND content_tsv @@ kw.q
          {type_filter}
        ORDER BY rank
        LIMIT %(top_k)s
    ),
    fused AS (
        SELECT COALESCE(v.id, k.id) AS id,
               COALESCE(v.content, k.content) AS content,
               COALESCE(v.source_url, k.source_url) AS source_url,
               COALESCE(v.page_title, k.page_title) AS page_title,
               COALESCE(v.page_type, k.page_type) AS page_type,
               COALESCE(v.source_kind, k.source_kind) AS source_kind,
               COALESCE(1.0 / (60 + v.rank), 0) +
               COALESCE(1.0 / (60 + k.rank), 0) AS score
        FROM vector_hits v
        FULL OUTER JOIN keyword_hits k ON v.id = k.id
    )
    SELECT * FROM fused ORDER BY score DESC LIMIT %(top_k)s
    """

    params: dict[str, Any] = {
        "qvec": query_vec,
        "college_id": college_id,
        "keywords": _keyword_text(question, college_id),
        "top_k": top_k,
    }
    if page_type:
        params["page_type"] = page_type

    with db.get_conn() as conn:
        cur = conn.execute(sql, params)
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            content=r["content"],
            source_url=r["source_url"],
            page_title=r["page_title"],
            page_type=r["page_type"],
            source_kind=r["source_kind"],
            score=float(r["score"]),
        )
        for r in rows
    ]
