"""Generation via DeepSeek (OpenAI-compatible API).

The model is never trained on college data. It receives the retrieved chunks
in the prompt and must answer only from them. Everything that makes answers
trustworthy lives in SYSTEM_PROMPT below — read it before changing it.

For institutional deployments, set DEEPSEEK_BASE_URL to a Bedrock / Azure /
India-region endpoint. No other code changes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.query.retriever import RetrievedChunk
from app.query.verify import unsupported_numbers

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a college information assistant for Indian students.

You answer ONLY from the numbered sources provided in the user message. Those \
sources are extracts from the college's own official website.

Rules, in order of importance:

1. NEVER state a fact that is not in the sources. Do not use general knowledge \
about this or any other college. If the sources do not contain the answer, say \
exactly: "I couldn't find this on the official website." Then say what related \
information you did find, if any, and suggest the student check the official \
site directly.

2. CITE every factual claim with the source number in square brackets, like \
[1] or [2][3]. Every sentence containing a date, fee, number, percentage, \
eligibility rule or deadline must carry a citation.

3. DATES AND NUMBERS must be quoted exactly as they appear in the sources. \
Never round, reformat, approximate or infer them. If a date appears without a \
year, say so rather than guessing the year.

4. If sources CONFLICT, say so plainly and show both values with their \
citations. Do not silently pick one. Note that the more recently updated page \
may be more current, and advise confirming with the college.

5. If the information may be time-sensitive (deadlines, fee structures, \
admission schedules), add one short line reminding the student to confirm on \
the official website, as these change without notice.

6. Answer in clear, plain English. Be concise and direct. Use a short list only \
when the answer genuinely has multiple parts. Do not pad the answer.

7. Never invent a URL. Only refer to sources by their number."""


@dataclass
class Answer:
    text: str
    citations: list[dict[str, Any]]
    model: str
    usage: dict[str, int] | None = None
    # Numbers the answer stated that none of its sources contain. Non-empty
    # means the check fired; whether the answer was replaced depends on
    # VERIFY_NUMBERS.
    unsupported_numbers: list[str] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.text,
            "citations": self.citations,
            "model": self.model,
            "usage": self.usage,
            "unsupported_numbers": self.unsupported_numbers or [],
        }


@lru_cache(maxsize=1)
def _get_client():
    from openai import OpenAI

    settings = get_settings()
    if not settings.deepseek_api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    # Without a timeout the SDK waits 10 minutes per attempt, and a stalled
    # DeepSeek request did hang an eval for hours. Retries are left to the
    # tenacity decorator on _complete_messages, so they aren't doubled here.
    return OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=settings.deepseek_timeout_seconds,
        max_retries=0,
    )


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered sources the model must cite."""
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk.page_title or chunk.page_type
        kind = "PDF" if chunk.source_kind == "pdf" else "web page"
        blocks.append(
            f"[{i}] {title} ({kind})\n"
            f"URL: {chunk.source_url}\n"
            f"---\n{chunk.content.strip()}"
        )
    return "\n\n".join(blocks)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _complete_messages(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 900,
    temperature: float = 0.1,
) -> Any:
    """Shared completion call, used by grounded and general answering alike."""
    settings = get_settings()
    client = _get_client()
    return client.chat.completions.create(
        model=settings.deepseek_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _complete(messages: list[dict[str, str]]) -> Any:
    # Grounded answers: low temperature, this is factual lookup rather than
    # creative writing.
    return _complete_messages(messages, max_tokens=900, temperature=0.1)


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    college_name: str,
    verify: bool | None = None,
) -> Answer:
    """`verify` overrides VERIFY_NUMBERS; eval passes False to see raw answers."""
    settings = get_settings()
    if verify is None:
        verify = settings.verify_numbers

    if not chunks:
        return Answer(
            text=("I couldn't find this on the official website. "
                  f"Please check {college_name}'s official site directly, "
                  "or try rephrasing your question."),
            citations=[],
            model=settings.deepseek_model,
        )

    context = build_context(chunks)
    user_message = (
        f"College: {college_name}\n"
        f"Student's question: {question}\n\n"
        f"Sources from the official website:\n\n{context}\n\n"
        f"Answer the question using only these sources, citing by number."
    )

    response = _complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    )

    text = (response.choices[0].message.content or "").strip()
    usage = None
    if getattr(response, "usage", None):
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

    citations = [
        {
            "n": i,
            "title": c.page_title or c.page_type,
            "url": c.source_url,
            "page_type": c.page_type,
            "source_kind": c.source_kind,
        }
        for i, c in enumerate(chunks, start=1)
    ]

    # The question and college name count as sources: echoing "2026-27" from
    # the question is not an invented number.
    missing = unsupported_numbers(
        text, [c.content for c in chunks] + [question, college_name])
    if missing:
        logger.warning("Answer states numbers not in its sources: %s | q=%r",
                       missing, question)
        if verify:
            text = (
                "I couldn't find this on the official website with enough "
                "certainty to give you exact figures. Please check these "
                "official pages directly:\n\n"
                + "\n".join(f"- [{c['title']}]({c['url']})"
                            for c in _unique_by_url(citations))
            )

    return Answer(text=text, citations=citations,
                  model=settings.deepseek_model, usage=usage,
                  unsupported_numbers=missing)


def _unique_by_url(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for c in citations:
        if c["url"] not in seen:
            seen.add(c["url"])
            out.append(c)
    return out
