"""Site crawler: given a root URL, find and extract the pages worth indexing.

No per-college URL patterns required. The flow:

  1. DISCOVER   robots.txt -> sitemap(s) -> full URL inventory.
                Falls back to walking the link graph when no sitemap exists.
  2. PRIORITISE score every candidate URL and crawl the best first, so a
                limited page budget lands on admissions and fees rather than
                on the photo gallery.
  3. FETCH      Crawl4AI for HTML, httpx + Docling/PyMuPDF for PDFs.
  4. JUDGE      score the page's actual CONTENT and keep it only if it looks
                like something a student would ask about. This is what saves
                pages whose URLs say nothing, and drops pages whose URLs
                looked promising but whose bodies are empty.

Everything runs on your own infrastructure; no page content leaves the host.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import httpx

from app.colleges import CollegeConfig
from app.config import get_settings
from app.ingest.discovery import (
    SiteInventory,
    discover_site,
    is_noisy_subdomain,
    root_domain_of,
    same_institution,
)
from app.ingest.parser import parse_pdf_bytes
from app.ingest.relevance import classify, is_hard_blocked, score_url

logger = logging.getLogger(__name__)

PDF_RE = re.compile(r"\.pdf(\?|$)", re.IGNORECASE)

USER_AGENT = ("Mozilla/5.0 (compatible; CollegeInfoBot/1.0; "
              "+https://heydu.biz/bot)")


@dataclass
class CrawledPage:
    url: str
    title: str | None
    text: str
    source_kind: str      # "html" | "pdf"
    page_type: str
    score: float = 0.0


@dataclass
class CrawlStats:
    discovered: int = 0
    considered: int = 0
    fetched: int = 0
    kept: int = 0
    dropped_content: int = 0
    failed: int = 0
    pdfs: int = 0
    source: str = "none"

    def summary(self) -> str:
        return (f"discovered={self.discovered} considered={self.considered} "
                f"fetched={self.fetched} kept={self.kept} "
                f"dropped={self.dropped_content} failed={self.failed} "
                f"pdfs={self.pdfs} via={self.source}")


def _normalize(url: str) -> str:
    url, _ = urldefrag(url)
    if url.endswith("/") and len(urlparse(url).path) > 1:
        url = url.rstrip("/")
    return url


def _matches_any(url: str, patterns: list[str]) -> bool:
    lowered = url.lower()
    return any(p.lower() in lowered for p in patterns)


def _is_disallowed(url: str, disallowed: list[str]) -> bool:
    path = urlparse(url).path or "/"
    return any(path.startswith(d) for d in disallowed)


def is_crawlable(
    url: str,
    college: CollegeConfig,
    inventory: SiteInventory,
) -> bool:
    """Structural gate only. Relevance is judged separately."""
    if not url.startswith(("http://", "https://")):
        return False
    if is_hard_blocked(url):
        return False
    if not same_institution(url, inventory.root_domain):
        return False
    if is_noisy_subdomain(url, inventory.root_domain):
        return False
    if _is_disallowed(url, inventory.disallowed):
        return False
    # Optional per-college overrides, for the rare site that needs a nudge.
    if college.exclude_patterns and _matches_any(url, college.exclude_patterns):
        return False
    if college.include_patterns and not _matches_any(url, college.include_patterns):
        return False
    return True


def _extract_links(html: str, base_url: str) -> list[str]:
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', html or "", flags=re.IGNORECASE)
    return [urljoin(base_url, h) for h in hrefs]


def _page_text_and_title(resp) -> tuple[str, str | None]:
    markdown = ""
    md_obj = getattr(resp, "markdown", None)
    if md_obj is not None:
        markdown = getattr(md_obj, "fit_markdown", None) or str(md_obj)
    title = None
    meta = getattr(resp, "metadata", None) or {}
    if isinstance(meta, dict):
        title = meta.get("title")
    return (markdown or "").strip(), title


async def _fetch_pdf(url: str, client: httpx.AsyncClient) -> CrawledPage | None:
    try:
        resp = await client.get(url)
        resp.raise_for_status()
    except Exception as exc:
        logger.debug("PDF fetch failed %s: %s", url, exc)
        return None

    text, title = parse_pdf_bytes(resp.content, url)
    if not text.strip():
        return None

    settings = get_settings()
    keep, page_type, score = classify(url, text, title,
                                      min_score=settings.min_relevance_score)
    if not keep:
        return None
    return CrawledPage(url=url, title=title, text=text,
                       source_kind="pdf", page_type=page_type, score=score)


async def crawl_college(
    college: CollegeConfig,
    *,
    stats: CrawlStats | None = None,
) -> list[CrawledPage]:
    """Discover, prioritise, fetch and filter one college's site."""
    settings = get_settings()
    stats = stats or CrawlStats()
    max_pages = settings.max_pages_per_college

    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
    from crawl4ai.async_configs import CacheMode

    # ---------------- 1. discover ----------------
    inventory = await discover_site(
        college.base_url,
        timeout=settings.request_timeout_seconds,
        max_urls=settings.max_crawl_candidates,
    )
    stats.discovered = len(inventory.urls)
    stats.source = inventory.source

    # Always include the declared seeds, even if the sitemap missed them.
    candidates: list[str] = list(college.seed_urls()) + inventory.urls

    seen: set[str] = set()
    queue: list[str] = []
    for url in candidates:
        norm = _normalize(url)
        if norm in seen:
            continue
        seen.add(norm)
        if PDF_RE.search(url) or is_crawlable(url, college, inventory):
            queue.append(url)
    stats.considered = len(queue)

    # ---------------- 2. prioritise ----------------
    pdf_queue: list[str] = [u for u in queue if PDF_RE.search(u)]
    html_queue: list[str] = [u for u in queue if not PDF_RE.search(u)]
    html_queue.sort(key=lambda u: score_url(u).score, reverse=True)

    # Fetch more than the page budget, because content filtering rejects some.
    fetch_budget = int(max_pages * settings.crawl_overfetch)
    html_queue = html_queue[:fetch_budget]

    logger.info("Crawl plan for %s: %d html, %d pdf (source=%s)",
                college.id, len(html_queue), len(pdf_queue), inventory.source)

    results: list[CrawledPage] = []
    run_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        page_timeout=settings.request_timeout_seconds * 1000,
        word_count_threshold=20,
        user_agent=USER_AGENT,
    )

    link_walk = inventory.source != "sitemap"   # only expand links if needed

    # ---------------- 3. fetch html ----------------
    async with AsyncWebCrawler(verbose=False) as crawler:
        while html_queue and len(results) < max_pages:
            batch = html_queue[: settings.crawl_concurrency]
            html_queue = html_queue[settings.crawl_concurrency:]

            responses = await asyncio.gather(
                *[crawler.arun(url=u, config=run_config) for u in batch],
                return_exceptions=True,
            )

            for url, resp in zip(batch, responses):
                if isinstance(resp, Exception) or not getattr(resp, "success", False):
                    stats.failed += 1
                    logger.debug("Crawl failed %s", url)
                    continue

                stats.fetched += 1
                text, title = _page_text_and_title(resp)

                # ---------------- 4. judge by content ----------------
                if text:
                    keep, page_type, score = classify(
                        url, text, title, min_score=settings.min_relevance_score
                    )
                    if keep:
                        results.append(CrawledPage(url=url, title=title, text=text,
                                                   source_kind="html",
                                                   page_type=page_type, score=score))
                        stats.kept += 1
                    else:
                        stats.dropped_content += 1
                        logger.debug("Dropped (score %.1f) %s", score, url)

                # Harvest links: always for PDFs, and for pages when we have no
                # sitemap to work from.
                raw_html = getattr(resp, "html", "") or ""
                for link in _extract_links(raw_html, url):
                    norm = _normalize(link)
                    if norm in seen:
                        continue
                    if PDF_RE.search(link) and same_institution(link, inventory.root_domain):
                        seen.add(norm)
                        pdf_queue.append(link)
                    elif link_walk and is_crawlable(link, college, inventory):
                        seen.add(norm)
                        # keep the frontier ordered by promise
                        html_queue.append(link)
                        if len(html_queue) % 25 == 0:
                            html_queue.sort(key=lambda u: score_url(u).score,
                                            reverse=True)
                            html_queue = html_queue[:fetch_budget]

    # ---------------- 5. fetch pdfs ----------------
    pdf_queue.sort(key=lambda u: score_url(u).score, reverse=True)
    pdf_budget = max(0, max_pages - len(results))
    pdf_queue = pdf_queue[: pdf_budget + settings.crawl_concurrency]

    if pdf_queue:
        limits = httpx.Limits(max_connections=settings.crawl_concurrency)
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds,
            follow_redirects=True,
            limits=limits,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            for i in range(0, len(pdf_queue), settings.crawl_concurrency):
                if len(results) >= max_pages:
                    break
                chunk = pdf_queue[i: i + settings.crawl_concurrency]
                pages = await asyncio.gather(*[_fetch_pdf(u, client) for u in chunk])
                for p in pages:
                    if p is not None:
                        results.append(p)
                        stats.kept += 1
                        stats.pdfs += 1

    logger.info("Crawled %s: %s", college.id, stats.summary())
    return results[:max_pages]


async def preview_college(college: CollegeConfig, limit: int = 40) -> dict:
    """Dry run: what WOULD be crawled, without fetching any page content.

    Cheap sanity check before spending 15 minutes on a real crawl.
    """
    settings = get_settings()
    inventory = await discover_site(
        college.base_url,
        timeout=settings.request_timeout_seconds,
        max_urls=settings.max_crawl_candidates,
    )

    seen: set[str] = set()
    kept: list[tuple[float, str, str]] = []
    skipped: list[str] = []

    for url in list(college.seed_urls()) + inventory.urls:
        norm = _normalize(url)
        if norm in seen:
            continue
        seen.add(norm)
        if PDF_RE.search(url) or is_crawlable(url, college, inventory):
            rel = score_url(url)
            kept.append((rel.score, rel.page_type, url))
        else:
            skipped.append(url)

    kept.sort(key=lambda t: t[0], reverse=True)
    by_type: dict[str, int] = {}
    for _, ptype, _ in kept:
        by_type[ptype] = by_type.get(ptype, 0) + 1

    return {
        "college_id": college.id,
        "base_url": college.base_url,
        "discovery_source": inventory.source,
        "sitemaps_found": inventory.sitemaps_found,
        "subdomains": sorted(inventory.subdomains),
        "discovered": len(inventory.urls),
        "crawlable": len(kept),
        "skipped": len(skipped),
        "by_page_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "top_pages": [{"score": s, "page_type": t, "url": u}
                      for s, t, u in kept[:limit]],
    }
