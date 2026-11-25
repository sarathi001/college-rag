"""Refresh orchestration — this is what the refresh button runs.

Crawl -> hash -> (only for changed pages) chunk -> embed -> upsert.

Pages whose content hash is unchanged are skipped entirely: no re-chunking,
no re-embedding, no write. That's what makes a refresh cheap enough to run
often. Nothing here trains or fine-tunes anything — the model's weights are
never touched; only the index changes.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass

from app import db
from app.colleges import CollegeConfig, get_college, load_colleges
from app.ingest.chunker import chunk_text, content_hash, contextualize
from app.ingest.crawler import CrawlStats, crawl_college
from app.ingest.embedder import embed_documents

logger = logging.getLogger(__name__)


@dataclass
class RefreshResult:
    college_id: str
    pages_seen: int = 0
    pages_changed: int = 0
    pages_skipped: int = 0
    pages_removed: int = 0
    chunks_written: int = 0
    status: str = "success"
    error: str | None = None
    discovery: str | None = None   # how the site structure was found

    def as_dict(self) -> dict:
        return asdict(self)


async def refresh_college(college: CollegeConfig | str,
                          *, force: bool = False) -> RefreshResult:
    """Re-crawl one college and update only what changed."""
    cfg = get_college(college) if isinstance(college, str) else college
    result = RefreshResult(college_id=cfg.id)

    db.upsert_college(cfg.id, cfg.name, cfg.base_url)
    run_id = db.start_refresh_run(cfg.id)

    try:
        known_hashes = {} if force else db.get_existing_page_hashes(cfg.id)
        crawl_stats = CrawlStats()
        pages = await crawl_college(cfg, stats=crawl_stats)
        result.pages_seen = len(pages)
        result.discovery = crawl_stats.summary()

        seen_urls: list[str] = []

        for page in pages:
            seen_urls.append(page.url)
            new_hash = content_hash(page.text)
            changed = known_hashes.get(page.url) != new_hash

            page_id = db.upsert_page(
                college_id=cfg.id,
                url=page.url,
                title=page.title,
                page_type=page.page_type,
                source_kind=page.source_kind,
                content_hash=new_hash,
                char_count=len(page.text),
                changed=changed,
            )

            if not changed:
                result.pages_skipped += 1
                continue

            chunks = chunk_text(page.text)
            if not chunks:
                db.replace_chunks(page_id, cfg.id, [])
                result.pages_changed += 1
                continue

            texts = [
                contextualize(
                    c.content,
                    college_name=cfg.name,
                    page_title=page.title,
                    page_type=page.page_type,
                )
                for c in chunks
            ]
            vectors = embed_documents(texts)

            rows = [
                {
                    "chunk_index": c.index,
                    "content": c.content,
                    "source_url": page.url,
                    "page_title": page.title,
                    "page_type": page.page_type,
                    "source_kind": page.source_kind,
                    "embedding": vec,
                }
                for c, vec in zip(chunks, vectors)
            ]
            written = db.replace_chunks(page_id, cfg.id, rows)

            result.pages_changed += 1
            result.chunks_written += written

        # Drop pages that vanished from the site so stale facts can't be cited.
        result.pages_removed = db.delete_pages_not_seen(cfg.id, seen_urls)

        db.mark_college_refreshed(cfg.id)
        db.finish_refresh_run(
            run_id,
            status="success",
            pages_seen=result.pages_seen,
            pages_changed=result.pages_changed,
            pages_removed=result.pages_removed,
            chunks_written=result.chunks_written,
        )
        logger.info(
            "Refreshed %s: %d seen, %d changed, %d skipped, %d removed, %d chunks",
            cfg.id, result.pages_seen, result.pages_changed,
            result.pages_skipped, result.pages_removed, result.chunks_written,
        )

    except Exception as exc:  # noqa: BLE001 - surface any failure to the caller
        logger.exception("Refresh failed for %s", cfg.id)
        result.status = "failed"
        result.error = str(exc)
        db.finish_refresh_run(
            run_id,
            status="failed",
            pages_seen=result.pages_seen,
            pages_changed=result.pages_changed,
            pages_removed=result.pages_removed,
            chunks_written=result.chunks_written,
            error=str(exc),
        )

    return result


async def refresh_all(*, force: bool = False) -> list[RefreshResult]:
    """Refresh every college in the registry, one at a time."""
    results: list[RefreshResult] = []
    for cfg in load_colleges().values():
        results.append(await refresh_college(cfg, force=force))
    return results


def refresh_college_sync(college_id: str, *, force: bool = False) -> RefreshResult:
    return asyncio.run(refresh_college(college_id, force=force))
