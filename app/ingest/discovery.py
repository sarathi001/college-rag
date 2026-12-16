"""Automatic site structure discovery.

Given nothing but a root URL, work out what pages a site has. Three sources,
in order of reliability:

1. robots.txt  -> names the sitemap(s), and tells us what not to fetch.
2. sitemap.xml -> the site's own inventory of its pages. Most college sites
                  run on WordPress/Drupal and publish one whether they know
                  it or not. This is the single biggest win: a complete URL
                  list without crawling anything.
3. link graph  -> fallback. Walk links from the homepage when there is no
                  usable sitemap.

Nothing here is college-specific. There are no hand-written URL patterns.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree

import httpx

logger = logging.getLogger(__name__)

# Common sitemap locations to probe when robots.txt doesn't name one.
SITEMAP_GUESSES = (
    "/sitemap.xml",
    "/sitemap_index.xml",
    "/sitemap-index.xml",
    "/wp-sitemap.xml",          # WordPress 5.5+
    "/sitemap.xml.gz",
    "/sitemaps/sitemap.xml",
)

# Subdomains that are almost always high-volume and low-value for student
# questions. Generic across institutions, not tuned per college.
NOISY_SUBDOMAINS = frozenset({
    "news", "events", "blog", "mail", "webmail", "email", "smtp", "ftp",
    "alumni", "shop", "store", "payment", "pay", "erp", "lms",
    "moodle", "canvas", "library", "opac", "journal", "journals",
    "conference", "conferences", "git", "vpn", "remote",
})

_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


@dataclass
class SiteInventory:
    """Everything discovery could work out about a site."""
    base_url: str
    root_domain: str
    urls: list[str] = field(default_factory=list)
    disallowed: list[str] = field(default_factory=list)
    sitemaps_found: list[str] = field(default_factory=list)
    source: str = "none"          # sitemap | links | mixed
    subdomains: set[str] = field(default_factory=set)

    def summary(self) -> str:
        return (f"{len(self.urls)} urls via {self.source}, "
                f"{len(self.sitemaps_found)} sitemap(s), "
                f"{len(self.subdomains)} subdomain(s)")


def root_domain_of(url: str) -> str:
    """Registrable-ish domain: strips one leading label from known patterns.

    'www.pes.edu' -> 'pes.edu';  'admissions.pes.edu' -> 'pes.edu'
    'cbit.ac.in'  -> 'cbit.ac.in' (multi-part TLDs kept intact)
    """
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    parts = host.split(".")
    # Multi-part academic/country TLDs common in India: ac.in, edu.in, co.in
    if len(parts) >= 3 and parts[-2] in {"ac", "edu", "co", "org", "net", "gov"}:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def same_institution(url: str, root_domain: str) -> bool:
    """Any host on the institution's domain, including unknown subdomains."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return host == root_domain or host.endswith("." + root_domain)


def is_noisy_subdomain(url: str, root_domain: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host.endswith(root_domain):
        return False
    prefix = host[: -len(root_domain)].rstrip(".")
    if not prefix or prefix == "www":
        return False
    first_label = prefix.split(".")[0]
    return first_label in NOISY_SUBDOMAINS


async def fetch_robots(base_url: str, client: httpx.AsyncClient) -> tuple[list[str], list[str]]:
    """Return (sitemap_urls, disallowed_paths) from robots.txt."""
    robots_url = urljoin(base_url, "/robots.txt")
    sitemaps: list[str] = []
    disallowed: list[str] = []
    try:
        resp = await client.get(robots_url)
        if resp.status_code != 200:
            return sitemaps, disallowed
        for line in resp.text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition(":")
            key = key.strip().lower()
            value = value.strip()
            if key == "sitemap" and value:
                sitemaps.append(value)
            elif key == "disallow" and value and value != "/":
                disallowed.append(value)
    except Exception as exc:
        logger.debug("robots.txt unavailable at %s: %s", robots_url, exc)
    return sitemaps, disallowed


def _parse_sitemap(xml_text: str) -> tuple[list[str], list[str]]:
    """Return (page_urls, nested_sitemap_urls) from one sitemap document."""
    pages: list[str] = []
    nested: list[str] = []
    try:
        root = ElementTree.fromstring(xml_text.strip())
    except ElementTree.ParseError:
        # Some sites serve a plain-text sitemap: one URL per line.
        lines = [l.strip() for l in xml_text.splitlines() if l.strip().startswith("http")]
        return lines, []

    tag = root.tag.rsplit("}", 1)[-1]
    if tag == "sitemapindex":
        for loc in root.iterfind(".//sm:sitemap/sm:loc", _NS) or []:
            if loc.text:
                nested.append(loc.text.strip())
        if not nested:  # namespace-less documents
            nested = [e.text.strip() for e in root.iter()
                      if e.tag.endswith("loc") and e.text]
    else:
        for loc in root.iterfind(".//sm:url/sm:loc", _NS) or []:
            if loc.text:
                pages.append(loc.text.strip())
        if not pages:
            pages = [e.text.strip() for e in root.iter()
                     if e.tag.endswith("loc") and e.text]
    return pages, nested


async def fetch_sitemap_urls(
    seeds: list[str],
    client: httpx.AsyncClient,
    *,
    max_sitemaps: int = 40,
    max_urls: int = 20000,
) -> tuple[list[str], list[str]]:
    """Expand sitemaps (following indexes) into a flat URL list.

    Returns (page_urls, sitemaps_successfully_read).
    """
    queue = list(seeds)
    seen_sitemaps: set[str] = set()
    read: list[str] = []
    urls: list[str] = []

    while queue and len(seen_sitemaps) < max_sitemaps and len(urls) < max_urls:
        sm_url = queue.pop(0)
        if sm_url in seen_sitemaps:
            continue
        seen_sitemaps.add(sm_url)
        try:
            resp = await client.get(sm_url)
            if resp.status_code != 200:
                continue
            body = resp.text
            if sm_url.endswith(".gz") or resp.headers.get("content-encoding") == "gzip":
                import gzip
                try:
                    body = gzip.decompress(resp.content).decode("utf-8", "replace")
                except Exception:
                    pass
            pages, nested = _parse_sitemap(body)
            if pages or nested:
                read.append(sm_url)
            urls.extend(pages)
            queue.extend(n for n in nested if n not in seen_sitemaps)
            logger.info("sitemap %s -> %d urls, %d nested", sm_url, len(pages), len(nested))
        except Exception as exc:
            logger.debug("sitemap fetch failed %s: %s", sm_url, exc)

    # de-duplicate, preserve order
    out: list[str] = []
    seen: set[str] = set()
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:max_urls], read


async def discover_site(
    base_url: str,
    *,
    timeout: int = 20,
    max_urls: int = 20000,
) -> SiteInventory:
    """Work out a site's page inventory from its root URL alone."""
    root_domain = root_domain_of(base_url)
    inv = SiteInventory(base_url=base_url, root_domain=root_domain)

    headers = {
        "User-Agent": ("Mozilla/5.0 (compatible; CollegeInfoBot/1.0; "
                       "+https://heydu.biz/bot)")
    }
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True,
                                 headers=headers) as client:
        sitemap_seeds, disallowed = await fetch_robots(base_url, client)
        inv.disallowed = disallowed

        if not sitemap_seeds:
            sitemap_seeds = [urljoin(base_url, p) for p in SITEMAP_GUESSES]

        urls, read = await fetch_sitemap_urls(sitemap_seeds, client, max_urls=max_urls)
        inv.sitemaps_found = read

        # Keep only pages on this institution's domains.
        urls = [u for u in urls if same_institution(u, root_domain)]

        if urls:
            inv.urls = urls
            inv.source = "sitemap"
        else:
            inv.source = "links"   # crawler will fall back to link-walking

    inv.subdomains = {
        (urlparse(u).hostname or "").lower() for u in inv.urls
    } - {""}
    logger.info("Discovery for %s: %s", base_url, inv.summary())
    return inv


def discover_site_sync(base_url: str, **kwargs) -> SiteInventory:
    return asyncio.run(discover_site(base_url, **kwargs))
