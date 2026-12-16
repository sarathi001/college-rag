"""FastAPI service: /chat and /ask for students, /refresh for the refresh button.

Run:  uvicorn app.api:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import db
from app.colleges import load_colleges
from app.config import PROJECT_ROOT, get_settings
from app.ingest.pipeline import refresh_all, refresh_college
from app.query.chat import handle_message, new_session_id, reset_session
from app.query.pipeline import answer_question

STATIC_DIR = PROJECT_ROOT / "app" / "static"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Only one refresh at a time — crawling is I/O heavy and embedding is CPU heavy.
_refresh_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_schema()
    for cfg in load_colleges().values():
        db.upsert_college(cfg.id, cfg.name, cfg.base_url)
    logger.info("Startup complete")
    yield


app = FastAPI(
    title="College Information Assistant",
    description="Answers student questions from official college websites, with citations.",
    version="1.0.0",
    lifespan=lifespan,
)


def require_admin(authorization: str | None = Header(default=None)) -> None:
    """Gate for admin endpoints: needs "Authorization: Bearer <ADMIN_TOKEN>".

    With no ADMIN_TOKEN configured the endpoints are refused outright, so a
    deployment that forgets the setting is closed, not open to anyone.
    """
    expected = get_settings().admin_token
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Admin actions are disabled: set ADMIN_TOKEN in .env and restart.",
        )
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(
        token.strip().encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or wrong admin token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    college_id: str
    page_type: str | None = Field(
        default=None,
        description="Optional filter: admissions | placements | courses | fees | dates | facilities",
    )
    include_chunks: bool = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        description="Omit on the first message; reuse the one you get back.",
    )
    college_id: str | None = Field(
        default=None,
        description="Only set when the student has just picked a college from "
                    "the clarification options.",
    )
    include_chunks: bool = False


class RefreshRequest(BaseModel):
    college_id: str | None = Field(
        default=None, description="One college. Omit both this and college_ids "
                                  "to refresh every college."
    )
    college_ids: list[str] | None = Field(
        default=None, description="Several colleges at once."
    )
    force: bool = Field(
        default=False,
        description="Re-embed every page even if its content is unchanged.",
    )
    background: bool = Field(
        default=True,
        description="Return immediately and run the refresh in the background.",
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    """The student-facing chat page."""
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Chat UI not installed")
    return FileResponse(index)


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    """Main entry point for the chat UI.

    Works out for itself whether the message is about a specific college or is
    a general career question, so the caller never passes a college id. Returns
    `options` when it needs the student to pick a college.
    """
    try:
        return handle_message(
            req.message,
            session_id=req.session_id,
            college_id=req.college_id,
            include_chunks=req.include_chunks,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat/reset")
def chat_reset(session_id: str) -> dict[str, Any]:
    """Forget a conversation, including which college it was about."""
    reset_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/chat/session")
def chat_session() -> dict[str, str]:
    return {"session_id": new_session_id()}


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "model": settings.deepseek_model,
        "embedding_model": settings.embedding_model,
        "rerank_enabled": settings.enable_rerank,
    }


@app.get("/colleges")
def colleges() -> dict[str, Any]:
    """Colleges in the index, with page/chunk counts and last refresh time."""
    configured = load_colleges()
    indexed = {c["id"]: c for c in db.list_colleges()}
    rows = []
    for cid, cfg in configured.items():
        row = indexed.get(cid, {})
        rows.append(
            {
                "id": cid,
                "name": cfg.name,
                "base_url": cfg.base_url,
                "page_count": row.get("page_count", 0),
                "chunk_count": row.get("chunk_count", 0),
                "last_refresh_at": row.get("last_refresh_at"),
            }
        )
    return {"colleges": rows}


@app.get("/colleges/{college_id}/inspect", dependencies=[Depends(require_admin)])
async def inspect_college(college_id: str, limit: int = 40) -> dict[str, Any]:
    """Dry run: what auto-discovery found, without fetching page content.

    Use this before a first refresh to confirm the crawler can see the site.
    """
    from app.colleges import get_college
    from app.ingest.crawler import preview_college

    try:
        college = get_college(college_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return await preview_college(college, limit=limit)


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    """Answer a student's question about one college, grounded in its website."""
    try:
        return answer_question(
            req.question,
            req.college_id,
            page_type=req.page_type,
            include_chunks=req.include_chunks,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _run_refresh(college_ids: list[str] | None, force: bool) -> list[dict[str, Any]]:
    async with _refresh_lock:
        if college_ids and len(college_ids) == 1:
            return [(await refresh_college(college_ids[0], force=force)).as_dict()]
        return [r.as_dict() for r in await refresh_all(force=force, college_ids=college_ids)]


@app.post("/refresh", dependencies=[Depends(require_admin)])
async def refresh(req: RefreshRequest, background: BackgroundTasks) -> dict[str, Any]:
    """The refresh button. Re-crawls and re-indexes; never retrains anything.

    With REFRESH_MODE=queue (the AWS app server) this only queues a job; the
    worker machine runs it when started. With REFRESH_MODE=local it crawls in
    this process.
    """
    configured = load_colleges()
    requested = list(req.college_ids or []) + ([req.college_id] if req.college_id else [])
    unknown = [c for c in requested if c not in configured]
    if unknown:
        raise HTTPException(status_code=404,
                            detail=f"Unknown college(s): {', '.join(unknown)}")

    if get_settings().refresh_mode == "queue":
        job, created = db.enqueue_refresh(requested or list(configured),
                                          force=req.force, requested_by="api")
        return {
            "status": "queued" if created else "already_queued",
            "job_id": job["id"],
            "college_ids": job["college_ids"],
            "note": "Runs when the worker machine is started. "
                    "Poll /refresh/status for progress.",
        }

    if _refresh_lock.locked():
        raise HTTPException(status_code=409, detail="A refresh is already running.")

    if req.background:
        background.add_task(_run_refresh, requested or None, req.force)
        return {
            "status": "started",
            "college_ids": requested or "all",
            "note": "Poll /refresh/status for progress.",
        }

    results = await _run_refresh(requested or None, req.force)
    return {"status": "finished", "results": results}


@app.get("/refresh/status")
def refresh_status(college_id: str | None = None) -> dict[str, Any]:
    """Recent queued jobs, and the most recent refresh run per college.

    A college whose latest run has status "running" is being refreshed now;
    with several colleges in one job, that is the job's progress.
    """
    ids = [college_id] if college_id else list(load_colleges())
    jobs = db.list_refresh_requests(limit=10)
    return {
        "mode": get_settings().refresh_mode,
        "running": _refresh_lock.locked() or any(j["status"] == "running" for j in jobs),
        "jobs": jobs,
        "runs": {cid: db.latest_refresh(cid) for cid in ids},
    }
