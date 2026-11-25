"""Chunking: split clean page text into retrievable units.

Splits on structure first (markdown headings, then paragraphs) so a chunk
rarely cuts a table or a date list in half, then packs to a token budget with
overlap so facts spanning a boundary still survive.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from app.config import get_settings

_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)


@dataclass
class Chunk:
    index: int
    content: str


def content_hash(text: str) -> str:
    """Stable hash of page text — drives incremental refresh."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _token_len(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # ~4 chars per token is close enough when tiktoken isn't available
        return max(1, len(text) // 4)


def _split_sections(text: str) -> list[str]:
    """Split on markdown headings, keeping the heading with its body."""
    positions = [m.start() for m in _HEADING_RE.finditer(text)]
    if not positions:
        return [text]
    sections: list[str] = []
    if positions[0] > 0:
        sections.append(text[: positions[0]])
    for i, start in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        sections.append(text[start:end])
    return [s for s in sections if s.strip()]


def _split_paragraphs(section: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
    return parts or [section.strip()]


def chunk_text(
    text: str,
    *,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    settings = get_settings()
    max_tokens = max_tokens or settings.chunk_tokens
    overlap_tokens = overlap_tokens or settings.chunk_overlap_tokens

    text = (text or "").strip()
    if not text:
        return []

    units: list[str] = []
    for section in _split_sections(text):
        if _token_len(section) <= max_tokens:
            units.append(section.strip())
        else:
            units.extend(_split_paragraphs(section))

    chunks: list[str] = []
    buffer: list[str] = []
    buffer_tokens = 0

    for unit in units:
        unit_tokens = _token_len(unit)

        # A single oversized paragraph (a big table): hard-split on sentences.
        if unit_tokens > max_tokens:
            if buffer:
                chunks.append("\n\n".join(buffer))
                buffer, buffer_tokens = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", unit)
            cur: list[str] = []
            cur_tokens = 0
            for sent in sentences:
                st = _token_len(sent)
                if cur and cur_tokens + st > max_tokens:
                    chunks.append(" ".join(cur))
                    cur, cur_tokens = [], 0
                cur.append(sent)
                cur_tokens += st
            if cur:
                chunks.append(" ".join(cur))
            continue

        if buffer and buffer_tokens + unit_tokens > max_tokens:
            chunks.append("\n\n".join(buffer))
            # carry the tail of this chunk into the next one as overlap
            tail: list[str] = []
            tail_tokens = 0
            for prev in reversed(buffer):
                pt = _token_len(prev)
                if tail_tokens + pt > overlap_tokens:
                    break
                tail.insert(0, prev)
                tail_tokens += pt
            buffer = list(tail)
            buffer_tokens = tail_tokens

        buffer.append(unit)
        buffer_tokens += unit_tokens

    if buffer:
        chunks.append("\n\n".join(buffer))

    cleaned = [c.strip() for c in chunks if c.strip()]
    return [Chunk(index=i, content=c) for i, c in enumerate(cleaned)]


def contextualize(chunk_content: str, *, college_name: str, page_title: str | None,
                  page_type: str) -> str:
    """Prefix a chunk with its origin so retrieval sees the context too."""
    header = f"[{college_name}"
    if page_title:
        header += f" — {page_title}"
    header += f" | {page_type}]"
    return f"{header}\n{chunk_content}"
