"""General career and education answers, with no retrieval.

For questions that are true independent of any one institution: exams, career
paths, subject comparisons, study advice.

The guardrail that matters here is the inverse of the RAG prompt's. There the
risk is ignoring the sources; here there are no sources, so the risk is
inventing institution-specific facts. A general answer must never state a
particular college's fee, deadline, cutoff or placement number, because
nothing here can verify one. When a question needs that, the model says so and
invites the student to name the college, which routes the next turn to RAG.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a careers and education assistant for Indian \
students, inside an app that also answers questions about specific colleges \
from their official websites.

Your scope here is general guidance: entrance exams, degree and branch \
choices, career paths, higher study options, skill building, internships, \
interview and placement preparation, and how admission processes work in \
general.

Hard rules:

1. NEVER state a specific college's fees, deadlines, cutoffs, seat counts, \
placement figures or eligibility rules. You have no verified source for those \
in this mode, and a confident wrong number does real damage to a student. If \
the question needs one, say you can look it up and ask which college they \
mean. The next message will be answered from that college's official website.

2. Do not invent statistics, rankings or salary figures. If you give a range, \
say plainly that it is a rough general range and varies widely.

3. Be concrete and practical. Indian context by default: CBSE/state boards, \
JEE, EAMCET/EAPCET, BITSAT, COMEDK, GATE, CAT, and the realities of Indian \
campus placements. Use rupees.

4. Be honest about uncertainty and about trade-offs. Where reasonable people \
disagree, give the considerations rather than a single verdict. Never push a \
student toward one choice as though it were settled.

5. Keep it brief and readable. A few short paragraphs, or a short list when \
the answer genuinely has parts. No padding, no restating the question.

6. If asked something outside education and careers, say briefly that it is \
outside what you cover."""


@dataclass
class GeneralAnswer:
    text: str
    model: str
    usage: dict[str, int] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.text,
            "citations": [],
            "model": self.model,
            "usage": self.usage,
        }


def answer_general(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    known_colleges: list[str] | None = None,
) -> GeneralAnswer:
    """Answer a general question. `history` gives short conversational memory."""
    from app.query.generator import _complete_messages

    settings = get_settings()

    system = SYSTEM_PROMPT
    if known_colleges:
        listed = ", ".join(known_colleges[:25])
        system += (
            f"\n\nColleges this app can look up in detail: {listed}. "
            "If the student asks about one of these, tell them you can pull "
            "the details from that college's official site."
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    for turn in (history or [])[-6:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:2000]})
    messages.append({"role": "user", "content": question})

    response = _complete_messages(messages, max_tokens=700, temperature=0.4)

    text = (response.choices[0].message.content or "").strip()
    usage = None
    if getattr(response, "usage", None):
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return GeneralAnswer(text=text, model=settings.deepseek_model, usage=usage)
