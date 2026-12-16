"""Routing: work out what a message is about before answering it.

Every incoming message takes one of four routes:

  COLLEGE   a specific, indexed college was identified -> grounded RAG
  GENERAL   a career/education question with no particular college -> plain
            answer, no retrieval
  CONFIRM   a college-ish name was found but not matched exactly ->
            "did you mean X?"
  CLARIFY   the question needs a college and we don't have one -> ask

Resolution order for college questions:
  1. exact / alias / acronym match in the message
  2. fuzzy match against the registry  -> CONFIRM
  3. carry forward the college from earlier in the conversation
  4. CLARIFY

The hard case this is built around: "what is the fee?" is college-specific but
unanswerable without a college, while "how do I choose between CS and ECE?" is
general. Telling those apart is the whole job.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum

from app.colleges import CollegeConfig, load_colleges
from app.config import get_settings

logger = logging.getLogger(__name__)


class Route(str, Enum):
    COLLEGE = "college"
    GENERAL = "general"
    CONFIRM = "confirm"
    CLARIFY = "clarify"
    UNKNOWN_COLLEGE = "unknown_college"


@dataclass
class RouteDecision:
    route: Route
    college_id: str | None = None
    college_name: str | None = None
    candidates: list[dict[str, str]] = field(default_factory=list)
    extracted_name: str | None = None
    carried_forward: bool = False
    confidence: float = 0.0
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "route": self.route.value,
            "college_id": self.college_id,
            "college_name": self.college_name,
            "candidates": self.candidates,
            "extracted_name": self.extracted_name,
            "carried_forward": self.carried_forward,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Topic words that make a question college-SPECIFIC. If one of these shows up
# with no college named, the user means "at that college" and we need to know
# which. These are deliberately about an institution's own facts.
# ---------------------------------------------------------------------------
COLLEGE_SPECIFIC_TERMS = frozenset({
    "fee", "fees", "tuition", "hostel", "mess", "deadline", "last-date",
    "cutoff", "cut-off", "intake", "seats", "seat", "eligibility", "apply",
    "application", "admission", "admissions", "placement", "placements",
    "package", "recruiters", "scholarship", "scholarships", "campus",
    "department", "departments", "syllabus", "curriculum", "faculty",
    "ranking", "accreditation", "naac", "nba", "counselling", "counseling",
    "prospectus", "brochure", "quota", "transport", "library", "lab",
    "labs", "timetable", "calendar", "notice", "result", "results",
})

# Words that signal a general question even alongside the terms above.
# Kept narrow on purpose: broad phrasings like "what is" are not signals,
# since "what is the fee?" is college-specific while "what is GATE?" is not.
# That distinction is the LLM's job, not this list's.
GENERAL_SIGNALS = frozenset({
    "generally", "typically", "usually", "india", "indian", "nationwide",
    "difference", "between", "better", "career", "careers", "industry",
    "prepare", "preparation", "tips", "advice", "scope", "future",
    "worth", "versus", "vs", "compare", "choose", "choosing", "decide",
    "trends", "average-in", "across-colleges",
})

# Institution-type words that must never become a single-word alias: they are
# shared by most colleges, so "technology" matching two different institutes
# is a collision, not a hit.
GENERIC_INSTITUTION_WORDS = frozenset({
    "technology", "technologies", "engineering", "institute", "institutes",
    "university", "universities", "college", "colleges", "school", "schools",
    "science", "sciences", "management", "studies", "education", "academy",
    "research", "national", "international", "indian", "india", "group",
    "trust", "society", "autonomous", "deemed", "affiliated", "center",
    "centre", "campus", "faculty", "department", "women", "mens",
})

_STOP_WORDS = frozenset({
    "the", "of", "at", "in", "for", "and", "a", "an", "is", "to", "do",
    "does", "what", "when", "where", "which", "how", "much", "many", "are",
    "can", "i", "my", "me", "about", "tell", "give", "please", "college",
    "university", "institute", "institution", "school",
})

# College acronyms that are also everyday English words. Matched only when the
# student writes them in capitals: "fees at BIT" is the college, "explain a
# bit about GATE" is not. Add to this list when a new college's acronym
# collides with a common word.
COMMON_WORD_ACRONYMS = frozenset({
    "bit", "nit", "ace", "act", "aim", "arc", "art", "can", "cap", "cast",
    "core", "dial", "dit", "fit", "git", "hit", "kit", "lit", "mad", "met",
    "pit", "rit", "sit", "tip", "top", "vit", "wit",
})

_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _acronyms(name: str) -> set[str]:
    """Acronyms students actually type.

    Words already written in capitals are kept whole, which is what makes
    'PES University' -> 'pesu' and 'VNR Vignana Jyothi Institute of
    Engineering and Technology' -> 'vnrvjiet', while
    'Chaitanya Bharathi Institute of Technology' -> 'cbit'.
    """
    raw_words = [w for w in re.split(r"[^A-Za-z0-9]+", name or "") if w]
    skip = {"of", "and", "the", "for", "in", "at"}

    mixed: list[str] = []
    initials: list[str] = []
    for w in raw_words:
        if w.lower() in skip:
            continue
        initials.append(w[0].lower())
        # An all-caps token is itself an abbreviation: keep it intact.
        mixed.append(w.lower() if (w.isupper() and len(w) >= 2) else w[0].lower())

    out: set[str] = set()
    for candidate in ("".join(mixed), "".join(initials)):
        if len(candidate) >= 3:
            out.add(candidate)
    return out


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


@dataclass
class CollegeAliases:
    college_id: str
    name: str
    aliases: set[str] = field(default_factory=set)

    def best_match_score(self, text_norm: str, text_squashed: str = "",
                         raw: str = "") -> float:
        """Highest-confidence direct hit of any alias inside the message."""
        best = 0.0
        for alias in self.aliases:
            if not alias:
                continue
            hit = False
            if alias in COMMON_WORD_ACRONYMS:
                # Only "BIT" written in capitals, never "a bit".
                if re.search(rf"\b{re.escape(alias.upper())}\b", raw):
                    hit = True
            # Word-boundary containment, so "pes" does not match "types"
            elif re.search(rf"\b{re.escape(alias)}\b", text_norm):
                hit = True
            # Also catch run-together spellings like "vnrvjiet" or
            # "pesuniversity". Only for longer aliases, to avoid accidents.
            elif text_squashed and len(alias) >= 4:
                squashed_alias = _squash(alias)
                if len(squashed_alias) >= 4 and squashed_alias in text_squashed:
                    hit = True
            if hit:
                # Longer aliases are stronger evidence
                best = max(best, min(1.0, 0.55 + 0.05 * len(alias.split())
                                     + 0.01 * len(alias)))
        return best


def build_alias_index(colleges: dict[str, CollegeConfig] | None = None
                      ) -> list[CollegeAliases]:
    """Derive searchable aliases for every registered college.

    Automatic: full name, id, acronym, name without the institution-type
    suffix, and each significant word. Plus any `aliases:` listed in
    config/colleges.yaml.
    """
    colleges = colleges if colleges is not None else load_colleges()
    index: list[CollegeAliases] = []

    for cid, cfg in colleges.items():
        aliases: set[str] = set()
        name_norm = _norm(cfg.name)
        aliases.add(name_norm)
        aliases.add(_norm(cid.replace("-", " ")))

        aliases.update(_acronyms(cfg.name))

        # Name minus generic institution words, e.g. "pes" from "PES University"
        significant = [w for w in _tokens(cfg.name) if w not in _STOP_WORDS]
        if significant:
            aliases.add(" ".join(significant))
            # A single word is only a usable alias if it is distinctive.
            # "technology" belongs to half the colleges in India.
            for w in significant:
                if len(w) >= 3 and w not in GENERIC_INSTITUTION_WORDS:
                    aliases.add(w)

        for extra in getattr(cfg, "aliases", []) or []:
            aliases.add(_norm(extra))

        aliases = {a for a in aliases if len(a) >= 2}
        index.append(CollegeAliases(college_id=cid, name=cfg.name, aliases=aliases))

    return index


# ---------------------------------------------------------------------------
# Deterministic matching
# ---------------------------------------------------------------------------
def match_college(message: str, index: list[CollegeAliases]
                  ) -> tuple[str | None, float, list[dict[str, str]]]:
    """Direct alias match. Returns (college_id, confidence, ties)."""
    text_norm = " " + _norm(message) + " "
    text_squashed = _squash(message)
    scored: list[tuple[float, CollegeAliases]] = []
    for entry in index:
        s = entry.best_match_score(text_norm, text_squashed, raw=message)
        if s > 0:
            scored.append((s, entry))

    if not scored:
        return None, 0.0, []

    scored.sort(key=lambda t: t[0], reverse=True)
    top_score, top = scored[0]

    # Genuine ambiguity: two colleges matched about equally well.
    ties = [e for s, e in scored if abs(s - top_score) < 0.02]
    if len(ties) > 1:
        return None, top_score, [{"college_id": e.college_id, "name": e.name}
                                 for e in ties[:4]]

    return top.college_id, top_score, []


def fuzzy_candidates(name: str, index: list[CollegeAliases], *, limit: int = 3
                     ) -> list[tuple[float, CollegeAliases]]:
    """Near misses, for 'did you mean'. Handles typos and partial names."""
    target = _norm(name)
    if not target:
        return []
    out: list[tuple[float, CollegeAliases]] = []
    for entry in index:
        best = 0.0
        for alias in entry.aliases:
            best = max(best, difflib.SequenceMatcher(None, target, alias).ratio())
        if best > 0.55:
            out.append((best, entry))
    out.sort(key=lambda t: t[0], reverse=True)
    return out[:limit]


# ---------------------------------------------------------------------------
# Heuristic intent, used before spending an LLM call
# ---------------------------------------------------------------------------
def looks_college_specific(message: str) -> bool:
    hay = _norm(message).replace(" ", "-")
    toks = set(_tokens(message))
    specific = any(t in COLLEGE_SPECIFIC_TERMS for t in toks) or \
        any(term in hay for term in COLLEGE_SPECIFIC_TERMS if "-" in term)
    general = any(t in GENERAL_SIGNALS for t in toks) or \
        any(term in hay for term in GENERAL_SIGNALS if "-" in term)
    # A question with institution-fact words and no general framing is about
    # some particular college.
    return specific and not general


EXTRACT_PROMPT = """You classify questions from Indian students for a college \
information assistant.

Return ONLY a JSON object, no other text:
{"intent": "college_specific" | "general", "college_name": string or null}

Definitions:
- "college_specific": the answer depends on one particular institution's own \
facts (its fees, deadlines, placements, seats, eligibility, campus). This \
applies EVEN IF no college is named, e.g. "what is the hostel fee?".
- "general": careers, exams, study advice, subject comparisons, industry \
trends, or anything true independent of one institution, e.g. "how do I \
prepare for placements?" or "is CSE better than ECE?".

"college_name" is the institution named in the question, copied as written, or \
null if none is named. Extract the name even for a general question.

Question: {question}"""


def _llm_classify(message: str) -> tuple[str, str | None]:
    """One cheap call. Returns (intent, college_name). Degrades safely."""
    from app.query.generator import _get_client

    settings = get_settings()
    try:
        client = _get_client()
        resp = client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[{"role": "user",
                       "content": EXTRACT_PROMPT.replace("{question}", message)}],
            temperature=0,
            max_tokens=120,
        )
        raw = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"no json in response: {raw[:120]}")
        data = json.loads(match.group(0))
        intent = data.get("intent") or "general"
        name = data.get("college_name") or None
        if intent not in {"college_specific", "general"}:
            intent = "general"
        return intent, name
    except Exception as exc:
        logger.warning("Router LLM classification failed (%s); using heuristics", exc)
        return ("college_specific" if looks_college_specific(message) else "general",
                None)


# ---------------------------------------------------------------------------
# The router
# ---------------------------------------------------------------------------
def route_message(
    message: str,
    *,
    last_college_id: str | None = None,
    index: list[CollegeAliases] | None = None,
    use_llm: bool = True,
) -> RouteDecision:
    """Decide how to answer one message."""
    index = index if index is not None else build_alias_index()
    known = {e.college_id: e.name for e in index}

    if not index:
        return RouteDecision(route=Route.GENERAL,
                             reason="no colleges indexed yet")

    # ---- 1. a registered college named outright ----
    cid, conf, ties = match_college(message, index)
    if cid:
        return RouteDecision(route=Route.COLLEGE, college_id=cid,
                             college_name=known[cid], confidence=conf,
                             reason="alias match in message")
    if ties:
        return RouteDecision(route=Route.CLARIFY, candidates=ties,
                             confidence=conf,
                             reason="several colleges matched equally")

    # ---- 2. ask the model what this is and whether a name appears ----
    if use_llm:
        intent, extracted = _llm_classify(message)
    else:
        intent = "college_specific" if looks_college_specific(message) else "general"
        extracted = None

    # ---- 3. a name was mentioned but is not in our registry ----
    if extracted:
        cid2, conf2, _ = match_college(extracted, index)
        if cid2:
            return RouteDecision(route=Route.COLLEGE, college_id=cid2,
                                 college_name=known[cid2], confidence=conf2,
                                 extracted_name=extracted,
                                 reason="extracted name matched registry")

        near = fuzzy_candidates(extracted, index)
        if near:
            top_ratio, top_entry = near[0]
            return RouteDecision(
                route=Route.CONFIRM,
                college_id=top_entry.college_id,
                college_name=top_entry.name,
                extracted_name=extracted,
                confidence=top_ratio,
                candidates=[{"college_id": e.college_id, "name": e.name}
                            for _, e in near],
                reason=f"fuzzy match on '{extracted}'",
            )

        # Named a real college we simply have not indexed.
        return RouteDecision(
            route=Route.UNKNOWN_COLLEGE,
            extracted_name=extracted,
            candidates=[{"college_id": cid, "name": nm}
                        for cid, nm in list(known.items())[:8]],
            reason=f"'{extracted}' is not in the index",
        )

    # ---- 4. college-specific but no college in the message ----
    if intent == "college_specific":
        if last_college_id and last_college_id in known:
            return RouteDecision(route=Route.COLLEGE, college_id=last_college_id,
                                 college_name=known[last_college_id],
                                 carried_forward=True, confidence=0.6,
                                 reason="carried forward from conversation")
        return RouteDecision(
            route=Route.CLARIFY,
            candidates=[{"college_id": cid, "name": nm}
                        for cid, nm in list(known.items())[:8]],
            reason="needs a college, none given and none in history",
        )

    # ---- 5. general career / education question ----
    return RouteDecision(route=Route.GENERAL, reason="general question")
