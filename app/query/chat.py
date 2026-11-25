"""Chat orchestration: one message in, one answer out.

    message -> route -> COLLEGE  : grounded RAG, with citations
                        GENERAL  : career/education answer, no retrieval
                        CONFIRM  : "did you mean X?"
                        CLARIFY  : "which college?"
                        UNKNOWN  : "I don't have that college indexed"

The college filter in retrieval is unchanged and still mandatory. All this
layer does is work out which college to pass it, so a student never has to
know an internal id.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from app import db
from app.colleges import load_colleges
from app.query.general import answer_general
from app.query.generator import generate_answer
from app.query.reranker import rerank
from app.query.retriever import retrieve
from app.query.router import Route, build_alias_index, route_message

logger = logging.getLogger(__name__)


def new_session_id() -> str:
    return uuid.uuid4().hex


def _options(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    """Clickable choices for the UI."""
    return [{"label": c["name"], "college_id": c["college_id"]} for c in candidates]


def handle_message(
    message: str,
    *,
    session_id: str | None = None,
    college_id: str | None = None,
    include_chunks: bool = False,
) -> dict[str, Any]:
    """Answer one chat message.

    `college_id` is optional and only used when the UI already knows the
    college, for instance right after the student taps a clarification button.
    """
    started = time.perf_counter()
    session_id = session_id or new_session_id()
    message = (message or "").strip()

    session = db.ensure_session(session_id)
    history_rows = db.get_chat_history(session_id, limit=12)
    history = [{"role": r["role"], "content": r["content"]} for r in history_rows]

    colleges = load_colleges()
    index = build_alias_index(colleges)
    known_names = [c.name for c in colleges.values()]

    db.add_chat_message(session_id, role="user", content=message)

    # An explicit college_id (clarification tap) short-circuits routing.
    if college_id and college_id in colleges:
        decision_dict = {
            "route": "college", "college_id": college_id,
            "college_name": colleges[college_id].name,
            "reason": "supplied by the client", "carried_forward": False,
            "candidates": [], "extracted_name": None, "confidence": 1.0,
        }
        route = Route.COLLEGE
        resolved_id: str | None = college_id
        resolved_name = colleges[college_id].name
        candidates: list[dict[str, str]] = []
        extracted = None
    else:
        decision = route_message(
            message,
            last_college_id=session.get("last_college_id"),
            index=index,
        )
        decision_dict = decision.as_dict()
        route = decision.route
        resolved_id = decision.college_id
        resolved_name = decision.college_name
        candidates = decision.candidates
        extracted = decision.extracted_name

    payload: dict[str, Any] = {
        "session_id": session_id,
        "question": message,
        "route": route.value,
        "college_id": resolved_id,
        "college_name": resolved_name,
        "routing": decision_dict,
        "citations": [],
        "options": [],
        "needs_input": False,
    }

    # ---------------- grounded, college-specific ----------------
    if route is Route.COLLEGE and resolved_id:
        candidates_chunks = retrieve(message, resolved_id)
        selected = rerank(message, candidates_chunks)
        answer = generate_answer(message, selected, college_name=resolved_name or "")

        payload.update(answer.as_dict())
        payload["retrieved"] = len(candidates_chunks)
        payload["used"] = len(selected)
        if include_chunks:
            payload["chunks"] = [c.as_dict() for c in selected]
        if decision_dict.get("carried_forward"):
            payload["note"] = f"Answering about {resolved_name}."
        db.set_session_college(session_id, resolved_id)

    # ---------------- near miss: did you mean ----------------
    elif route is Route.CONFIRM:
        payload["answer"] = (
            f"I don't have a college called \"{extracted}\". "
            f"Did you mean **{resolved_name}**?"
        )
        payload["options"] = _options(candidates)
        payload["needs_input"] = True

    # ---------------- needs a college ----------------
    elif route is Route.CLARIFY:
        if len(candidates) > 1 and decision_dict.get("reason", "").startswith("several"):
            payload["answer"] = ("That could apply to more than one college. "
                                 "Which one do you mean?")
        else:
            payload["answer"] = ("Which college are you asking about?")
        payload["options"] = _options(candidates)
        payload["needs_input"] = True

    # ---------------- college we have not indexed ----------------
    elif route is Route.UNKNOWN_COLLEGE:
        listed = ", ".join(c["name"] for c in candidates[:6])
        payload["answer"] = (
            f"I don't have **{extracted}** in my data yet, so I can't give you "
            f"figures for it without guessing, and guessing on fees or deadlines "
            f"is not worth it.\n\nI can answer in detail about: {listed}. "
            f"I'm also happy to help with general questions about courses, exams "
            f"and careers."
        )
        payload["options"] = _options(candidates)
        payload["needs_input"] = True

    # ---------------- general career / education ----------------
    else:
        general = answer_general(message, history=history,
                                 known_colleges=known_names)
        payload.update(general.as_dict())

    # What the conversation is currently scoped to, regardless of this turn's
    # route. The UI shows this, so the student can always see which college
    # a follow-up would be answered about.
    carried = resolved_id if route is Route.COLLEGE else session.get("last_college_id")
    payload["session_college_id"] = carried
    payload["session_college_name"] = colleges[carried].name if carried in colleges else None

    payload["latency_ms"] = int((time.perf_counter() - started) * 1000)

    db.add_chat_message(
        session_id,
        role="assistant",
        content=payload.get("answer", ""),
        college_id=resolved_id,
        route=route.value,
    )
    logger.info("chat[%s] route=%s college=%s %dms",
                session_id[:8], route.value, resolved_id, payload["latency_ms"])
    return payload


def reset_session(session_id: str) -> None:
    db.ensure_session(session_id)
    db.clear_session(session_id)
