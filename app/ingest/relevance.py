"""Relevance scoring: decide what is worth crawling and indexing.

This replaces per-college `include_patterns`. Instead of guessing a site's URL
vocabulary in advance, we score every candidate against a topic vocabulary that
holds across institutions, then let the page's own content make the final call.

Two stages, deliberately:

  score_url(...)   cheap, runs before fetching. Sets CRAWL ORDER, so a limited
                   page budget is spent on likely-useful pages first. Never the
                   sole reason to skip something.
  score_content()  runs after fetching. Decides whether to INDEX. This is what
                   rescues pages with meaningless URLs like /node/1423 whose
                   body is plainly about fees.

Being wrong in the two directions is not symmetric. Missing an admission
deadline is a product failure; indexing a slightly irrelevant page costs a
fraction of a cent. So the thresholds lean permissive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Hard blocks: never fetch. Assets, admin surfaces, infinite archives, junk
# query strings. Generic to all websites, not college-specific.
# ---------------------------------------------------------------------------
HARD_BLOCK_RE = re.compile(
    r"""(
        \.(jpe?g|png|gif|svg|webp|ico|bmp|tiff?|css|js|json|xml|rss|zip|rar|
           7z|tar|gz|mp[34]|avi|mov|wmv|flv|webm|woff2?|ttf|eot|exe|dmg|apk)(\?|$)
      | /wp-(admin|content/uploads/\d{4}|json|includes|login)
      | /(admin|administrator|dashboard|cpanel|webmail|phpmyadmin)(/|$)
      | /(login|signin|sign-in|logout|signout|register/?$|password|forgot)(/|$|\?)
      | /(cart|checkout|basket|payment-gateway)(/|$)
      | /(feed|rss|atom|comments)(/|$)
      | /(tag|tags|category|categories|author|topics)/
      | /page/([4-9]|\d{2,})(/|$)          # deep pagination
      | /\d{4}/\d{2}(/\d{2})?(/|$)          # dated archives
      | [?&](replytocom|share|print|utm_|fbclid|gclid)=
      | \#
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# ---------------------------------------------------------------------------
# Topic vocabulary. Each term maps to a page_type and a weight.
# Weights: 3 = unmistakable, 2 = strong, 1 = supporting.
# Terms cover the synonyms Indian college sites actually use.
# ---------------------------------------------------------------------------
TOPIC_TERMS: dict[str, tuple[str, int]] = {}


def _add(page_type: str, weight: int, *terms: str) -> None:
    for t in terms:
        TOPIC_TERMS[t] = (page_type, weight)


_add("admissions", 3, "admission", "admissions", "apply-now", "how-to-apply",
     "application-form", "entrance", "eligibility", "counselling", "counseling",
     "cutoff", "cut-off", "merit-list", "selection-criteria", "admission-process")
_add("admissions", 2, "apply", "applicant", "prospectus", "intake", "seat-matrix",
     "seats", "quota", "reservation", "domicile", "management-quota", "nri",
     "lateral-entry", "transfer", "enrol", "enroll", "enrolment", "enrollment")

_add("placements", 3, "placement", "placements", "placement-record",
     "placement-statistics", "recruiters", "top-recruiters", "campus-placement")
_add("placements", 2, "recruitment", "recruiter", "package", "ctc", "internship",
     "training-and-placement", "tnp", "career-services", "career-development",
     "higher-studies", "alumni-placement")

_add("courses", 3, "course", "courses", "programme", "programmes", "program",
     "programs", "curriculum", "syllabus", "specialisation", "specialization")
_add("courses", 2, "department", "departments", "branch", "branches", "faculty-of",
     "school-of", "undergraduate", "postgraduate", "doctoral", "diploma",
     "btech", "b-tech", "be-degree", "mtech", "m-tech", "mba", "bba", "bca",
     "mca", "msc", "bsc", "bcom", "mcom", "phd", "integrated", "honours")
_add("courses", 1, "academics", "academic", "education", "study", "discipline")

_add("fees", 3, "fee", "fees", "fee-structure", "tuition", "fee-details",
     "fee-payment", "refund-policy")
_add("fees", 2, "scholarship", "scholarships", "financial-aid", "stipend",
     "concession", "loan", "education-loan", "freeship", "installment")

_add("dates", 3, "important-date", "important-dates", "key-dates", "deadline",
     "deadlines", "academic-calendar", "admission-schedule", "last-date")
_add("dates", 2, "notice", "notices", "notification", "notifications", "circular",
     "circulars", "announcement", "announcements", "calendar", "schedule",
     "timetable", "time-table", "exam-date", "results", "result")

_add("facilities", 2, "hostel", "hostels", "accommodation", "mess", "canteen",
     "transport", "transportation", "bus-route", "campus-life", "infrastructure",
     "facilities", "facility", "laboratory", "laboratories", "sports-facility",
     "medical", "wifi")
_add("facilities", 1, "campus", "library", "amenities")

_add("general", 2, "ranking", "rankings", "nirf", "naac", "nba", "accreditation",
     "accredited", "affiliation", "approved", "ugc", "aicte", "recognition")
_add("general", 1, "about", "overview", "faq", "faqs", "contact", "vision",
     "mission", "history", "leadership", "governance", "documents-required",
     "brochure", "downloads")

# ---------------------------------------------------------------------------
# Soft noise: real pages, just rarely what a student is asking about. Scored
# down rather than blocked, so a page that is ALSO about admissions survives.
# ---------------------------------------------------------------------------
NOISE_TERMS: dict[str, int] = {}
for _t in ("gallery", "photo", "photos", "image", "images", "video", "videos",
           "media-coverage", "press-release", "press", "newsletter",
           "newsletters", "blog", "webinar", "seminar", "workshop",
           "conference", "symposium", "fest", "festival", "cultural",
           "celebration", "anniversary", "obituary", "condolence",
           "club", "clubs", "society", "chapter", "nss", "ncc",
           "privacy-policy", "terms", "disclaimer", "sitemap", "rti",
           "tender", "tenders", "procurement", "vendor", "recruitment-faculty",
           "job-opening", "vacancy", "vacancies", "careers-at", "walk-in",
           "publication", "publications", "journal", "patent", "conference-paper",
           "research-paper", "thesis", "grant", "consultancy",
           "tour", "virtual-tour", "donate", "donation", "give", "giving",
           "login-portal", "student-portal", "erp", "lms", "moodle"):
    NOISE_TERMS[_t] = 2

_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class Relevance:
    score: float
    page_type: str
    reason: str

    @property
    def is_relevant(self) -> bool:
        return self.score > 0


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD_SPLIT_RE.split(text.lower()) if t]


def _phrases(text: str) -> str:
    """Hyphen-normalised text so multi-word terms match either spelling."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower())


def is_hard_blocked(url: str) -> bool:
    return bool(HARD_BLOCK_RE.search(url))


def score_url(url: str) -> Relevance:
    """Cheap pre-fetch score. Sets crawl priority, never a hard veto."""
    parsed = urlparse(url)
    path = parsed.path or "/"
    hay = _phrases(path)
    toks = set(_tokens(path))

    hits: dict[str, int] = {}
    score = 0.0
    for term, (ptype, weight) in TOPIC_TERMS.items():
        if ("-" in term and term in hay) or (term in toks):
            score += weight
            hits[ptype] = hits.get(ptype, 0) + weight

    for term, penalty in NOISE_TERMS.items():
        if ("-" in term and term in hay) or (term in toks):
            score -= penalty

    # Shallow pages are usually hub pages worth having.
    depth = len([p for p in path.split("/") if p])
    if depth == 0:
        score += 3          # homepage
    elif depth == 1:
        score += 1.5
    elif depth >= 5:
        score -= 1          # deep leaves are often archive junk

    page_type = max(hits, key=lambda k: hits[k]) if hits else "general"
    return Relevance(score=score, page_type=page_type,
                     reason=f"url depth={depth} hits={hits or '-'}")


def score_content(
    text: str,
    title: str | None = None,
    *,
    url: str = "",
) -> Relevance:
    """Post-fetch score. This is what decides whether a page gets indexed."""
    body = (text or "")[:6000]
    hay = _phrases(f"{title or ''} {body}")
    toks = set(_tokens(f"{title or ''} {body}"))

    hits: dict[str, int] = {}
    score = 0.0
    for term, (ptype, weight) in TOPIC_TERMS.items():
        if ("-" in term and term in hay) or (term in toks):
            score += weight * 0.5      # content terms are noisier than URL terms
            hits[ptype] = hits.get(ptype, 0) + weight

    # Concrete facts are the whole point: dates, money, percentages.
    if re.search(r"\b(19|20)\d{2}\b", body):
        score += 1
    if re.search(r"(₹|rs\.?|inr)\s?[\d,]{3,}", body, re.IGNORECASE):
        score += 2
    if re.search(r"\b\d{1,2}\s*(st|nd|rd|th)?\s*"
                 r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", body,
                 re.IGNORECASE):
        score += 2
    if re.search(r"\b\d{1,3}(\.\d+)?\s*(%|percent|lpa|lakhs?|crore)", body,
                 re.IGNORECASE):
        score += 1.5

    for term, penalty in NOISE_TERMS.items():
        if ("-" in term and term in hay) or (term in toks):
            score -= penalty * 0.5

    # Thin pages carry no answers.
    words = len(body.split())
    if words < 40:
        score -= 4
    elif words > 250:
        score += 1

    page_type = max(hits, key=lambda k: hits[k]) if hits else "general"

    # A confident URL signal reinforces a borderline body.
    url_rel = score_url(url) if url else None
    if url_rel and url_rel.score >= 3:
        score += 2
        if page_type == "general":
            page_type = url_rel.page_type

    return Relevance(score=score, page_type=page_type,
                     reason=f"content words={words} hits={hits or '-'}")


def classify(
    url: str,
    text: str,
    title: str | None = None,
    *,
    min_score: float = 1.0,
) -> tuple[bool, str, float]:
    """Final index decision. Returns (keep, page_type, score)."""
    rel = score_content(text, title, url=url)
    return rel.score >= min_score, rel.page_type, rel.score
