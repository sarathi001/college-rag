"""Database access: connection pool, schema bootstrap, and chunk upserts."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            settings.database_url,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    return _pool


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        # register the pgvector adapter once per connection
        from pgvector.psycopg import register_vector

        try:
            register_vector(conn)
        except Exception:  # extension not present yet on first run
            pass
        yield conn


def init_schema(schema_path: Path | None = None) -> None:
    """Apply sql/schema.sql. Idempotent — safe to run on every boot."""
    path = schema_path or (PROJECT_ROOT / "sql" / "schema.sql")
    sql = path.read_text(encoding="utf-8")
    with get_conn() as conn:
        conn.execute(sql)
        conn.commit()
    logger.info("Schema applied from %s", path)


# --------------------------------------------------------------------------
# Colleges
# --------------------------------------------------------------------------
def upsert_college(college_id: str, name: str, base_url: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO colleges (id, name, base_url)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE
                SET name = EXCLUDED.name,
                    base_url = EXCLUDED.base_url
            """,
            (college_id, name, base_url),
        )
        conn.commit()


def list_colleges() -> list[dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT c.id, c.name, c.base_url, c.last_refresh_at,
                   (SELECT count(*) FROM pages p WHERE p.college_id = c.id)  AS page_count,
                   (SELECT count(*) FROM chunks k WHERE k.college_id = c.id) AS chunk_count
            FROM colleges c
            ORDER BY c.name
            """
        )
        return cur.fetchall()


def mark_college_refreshed(college_id: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE colleges SET last_refresh_at = now() WHERE id = %s",
            (college_id,),
        )
        conn.commit()


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def get_existing_page_hashes(college_id: str) -> dict[str, str]:
    """url -> content_hash, for deciding what actually changed this refresh."""
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT url, content_hash FROM pages WHERE college_id = %s",
            (college_id,),
        )
        return {row["url"]: row["content_hash"] for row in cur.fetchall()}


def get_existing_pdf_sources(college_id: str) -> dict[str, tuple[str | None, int]]:
    """url -> (source_hash, char_count) for PDFs, to skip re-parsing unchanged ones."""
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT url, source_hash, char_count FROM pages"
            " WHERE college_id = %s AND source_kind = 'pdf'",
            (college_id,),
        )
        return {r["url"]: (r["source_hash"], r["char_count"]) for r in cur.fetchall()}


def touch_pages(college_id: str, urls: Sequence[str]) -> None:
    """Mark pages as seen this refresh without rewriting them."""
    if not urls:
        return
    with get_conn() as conn:
        conn.execute(
            "UPDATE pages SET last_scraped_at = now()"
            " WHERE college_id = %s AND url = ANY(%s)",
            (college_id, list(urls)),
        )
        conn.commit()


def upsert_page(
    *,
    college_id: str,
    url: str,
    title: str | None,
    page_type: str,
    source_kind: str,
    content_hash: str,
    char_count: int,
    changed: bool,
    source_hash: str | None = None,
) -> int:
    """Insert or update a page row; returns its id."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO pages (college_id, url, title, page_type, source_kind,
                               content_hash, char_count, source_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (college_id, url) DO UPDATE
                SET title           = EXCLUDED.title,
                    page_type       = EXCLUDED.page_type,
                    source_kind     = EXCLUDED.source_kind,
                    content_hash    = EXCLUDED.content_hash,
                    char_count      = EXCLUDED.char_count,
                    source_hash     = EXCLUDED.source_hash,
                    last_scraped_at = now(),
                    last_changed_at = CASE WHEN %s THEN now()
                                           ELSE pages.last_changed_at END
            RETURNING id
            """,
            (college_id, url, title, page_type, source_kind,
             content_hash, char_count, source_hash, changed),
        )
        page_id = cur.fetchone()["id"]
        conn.commit()
        return page_id


def delete_pages_not_seen(college_id: str, seen_urls: Sequence[str]) -> int:
    """Remove pages that disappeared from the site (chunks cascade)."""
    if not seen_urls:
        return 0
    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM pages WHERE college_id = %s AND url <> ALL(%s)",
            (college_id, list(seen_urls)),
        )
        removed = cur.rowcount or 0
        conn.commit()
        return removed


# --------------------------------------------------------------------------
# Chunks
# --------------------------------------------------------------------------
def replace_chunks(page_id: int, college_id: str, chunks: Iterable[dict[str, Any]]) -> int:
    """Atomically swap a page's chunks for freshly embedded ones."""
    rows = list(chunks)
    with get_conn() as conn:
        with conn.transaction():
            conn.execute("DELETE FROM chunks WHERE page_id = %s", (page_id,))
            if rows:
                conn.cursor().executemany(
                    """
                    INSERT INTO chunks (page_id, college_id, chunk_index, content,
                                        source_url, page_title, page_type,
                                        source_kind, embedding)
                    VALUES (%(page_id)s, %(college_id)s, %(chunk_index)s, %(content)s,
                            %(source_url)s, %(page_title)s, %(page_type)s,
                            %(source_kind)s, %(embedding)s)
                    """,
                    [{**r, "page_id": page_id, "college_id": college_id} for r in rows],
                )
    return len(rows)


# --------------------------------------------------------------------------
# Chat sessions: conversational memory for carry-forward
# --------------------------------------------------------------------------
def ensure_session(session_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO chat_sessions (id) VALUES (%s)
            ON CONFLICT (id) DO UPDATE SET updated_at = now()
            RETURNING id, last_college_id
            """,
            (session_id,),
        )
        row = cur.fetchone()
        conn.commit()
        return row


def set_session_college(session_id: str, college_id: str | None) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE chat_sessions
               SET last_college_id = %s, updated_at = now()
             WHERE id = %s
            """,
            (college_id, session_id),
        )
        conn.commit()


def add_chat_message(
    session_id: str,
    *,
    role: str,
    content: str,
    college_id: str | None = None,
    route: str | None = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, college_id, route)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (session_id, role, content, college_id, route),
        )
        conn.commit()


def get_chat_history(session_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Most recent turns, oldest first."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT role, content, college_id, route, created_at
            FROM (
                SELECT * FROM chat_messages
                 WHERE session_id = %s
                 ORDER BY created_at DESC, id DESC
                 LIMIT %s
            ) t
            ORDER BY created_at ASC, id ASC
            """,
            (session_id, limit),
        )
        return cur.fetchall()


def clear_session(session_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM chat_messages WHERE session_id = %s", (session_id,))
        conn.execute("UPDATE chat_sessions SET last_college_id = NULL,"
                     " updated_at = now() WHERE id = %s", (session_id,))
        conn.commit()


# --------------------------------------------------------------------------
# Refresh audit
# --------------------------------------------------------------------------
def start_refresh_run(college_id: str) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO refresh_runs (college_id) VALUES (%s) RETURNING id",
            (college_id,),
        )
        run_id = cur.fetchone()["id"]
        conn.commit()
        return run_id


def finish_refresh_run(
    run_id: int,
    *,
    status: str,
    pages_seen: int = 0,
    pages_changed: int = 0,
    pages_removed: int = 0,
    chunks_written: int = 0,
    error: str | None = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE refresh_runs
               SET finished_at = now(), status = %s, pages_seen = %s,
                   pages_changed = %s, pages_removed = %s,
                   chunks_written = %s, error = %s
             WHERE id = %s
            """,
            (status, pages_seen, pages_changed, pages_removed,
             chunks_written, error, run_id),
        )
        conn.commit()


def latest_refresh(college_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT * FROM refresh_runs
             WHERE college_id = %s
             ORDER BY started_at DESC LIMIT 1
            """,
            (college_id,),
        )
        return cur.fetchone()


def fail_running_refresh_runs(college_id: str, error: str) -> None:
    """Close runs left 'running' by a refresh that was cancelled or killed."""
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE refresh_runs
               SET finished_at = now(), status = 'failed', error = %s
             WHERE college_id = %s AND status = 'running'
            """,
            (error, college_id),
        )
        conn.commit()


def refresh_started_within(minutes: int) -> bool:
    """True if any refresh run (queued or started by hand) is still running and
    began within the last `minutes`. Older 'running' rows are crash leftovers."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            SELECT 1 FROM refresh_runs
             WHERE status = 'running'
               AND started_at > now() - make_interval(mins => %s)
             LIMIT 1
            """,
            (minutes,),
        )
        return cur.fetchone() is not None


# --------------------------------------------------------------------------
# Refresh queue (refresh_requests): the app adds jobs, the worker runs them
# --------------------------------------------------------------------------
def enqueue_refresh(college_ids: Sequence[str], *, force: bool,
                    requested_by: str) -> tuple[dict[str, Any], bool]:
    """Queue a refresh job. Returns (job, created).

    An identical job that is still pending is returned instead of a duplicate,
    so pressing the button twice doesn't crawl twice.
    """
    ids = sorted(set(college_ids))
    with get_conn() as conn:
        with conn.transaction():
            # One enqueue at a time, so two clicks can't both miss each other.
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('refresh_requests'))")
            cur = conn.execute(
                """
                SELECT * FROM refresh_requests
                 WHERE status = 'pending' AND force = %s
                   AND college_ids = %s::text[]
                 ORDER BY id LIMIT 1
                """,
                (force, ids),
            )
            job, created = cur.fetchone(), False
            if job is None:
                cur = conn.execute(
                    """
                    INSERT INTO refresh_requests (college_ids, force, requested_by)
                    VALUES (%s, %s, %s) RETURNING *
                    """,
                    (ids, force, requested_by),
                )
                job, created = cur.fetchone(), True
        conn.commit()
        return job, created


def claim_next_refresh_request(worker: str) -> dict[str, Any] | None:
    """Take the oldest pending job and mark it running. SKIP LOCKED keeps two
    workers from taking the same job, should there ever be more than one."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE refresh_requests
               SET status = 'running', started_at = now(), worker = %s
             WHERE id = (
                   SELECT id FROM refresh_requests
                    WHERE status = 'pending'
                    ORDER BY id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1)
            RETURNING *
            """,
            (worker,),
        )
        job = cur.fetchone()
        conn.commit()
        return job


def finish_refresh_request(job_id: int, *, status: str,
                           results: list[dict[str, Any]] | None = None,
                           error: str | None = None) -> None:
    from psycopg.types.json import Jsonb

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE refresh_requests
               SET status = %s, finished_at = now(), results = %s, error = %s
             WHERE id = %s
            """,
            (status, Jsonb(results) if results is not None else None, error, job_id),
        )
        conn.commit()


def fail_abandoned_refresh_requests(worker: str) -> int:
    """Jobs this worker was running when it lost power (stopped mid-job, crash).
    Marked failed so they don't show as running forever; queue them again."""
    with get_conn() as conn:
        cur = conn.execute(
            """
            UPDATE refresh_requests
               SET status = 'failed', finished_at = now(),
                   error = 'Worker stopped before the job finished. Queue it again.'
             WHERE status = 'running' AND worker = %s
            """,
            (worker,),
        )
        count = cur.rowcount or 0
        conn.commit()
        return count


def list_refresh_requests(limit: int = 10) -> list[dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT * FROM refresh_requests ORDER BY id DESC LIMIT %s",
            (limit,),
        )
        return cur.fetchall()
