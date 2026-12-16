"""Accuracy evaluation against a hand-checked question set.

    python -m app.cli eval --college pes                   # full run
    python -m app.cli eval --college pes --retrieval-only  # free, no LLM calls

For every question it measures three things, with and without the reranker:

  retrieval hit   the expected fact is in the chunks handed to the model
  correct         the answer contains the expected fact (or, for questions
                  whose answer is not on the site, says it couldn't find it)
                  and repeats none of the known-bad values
  not found       the answer says "I couldn't find this on the official website"

Each failure is labelled with its most likely cause, so the next round of work
goes where the losses actually are rather than where they are assumed to be:

  page not crawled      the expected page is not in the index at all
  fact not extracted    the page is indexed but the fact is not in its text
                        (JavaScript-rendered, inside an image, or a scanned PDF)
  retrieval miss        the fact is in the index but not in the top-K results
  dropped by top-N      retrieved, but cut before reaching the model
  generation            the model had the fact and still answered wrongly
  answered, not found   the model gave an answer where it should have said it
                        couldn't find one
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app import db
from app.colleges import get_college
from app.config import PROJECT_ROOT, get_settings
from app.query.generator import generate_answer
from app.query.reranker import rerank
from app.query.retriever import RetrievedChunk, retrieve

EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = EVAL_DIR / "results"

# The prompt asks for "I couldn't find this on the official website", but the
# model sometimes names the thing ("I couldn't find the NIRF rank on the ...")
# or says "in the sources provided" instead.
NOT_FOUND_RE = re.compile(
    r"couldn'?t find\b.{0,60}?\b(on the official website|in the sources)",
    re.IGNORECASE | re.DOTALL)
MODES = ("rerank", "plain")

_STRIP_RE = re.compile(r"[\s,\-–—]+")


def _norm(text: str) -> str:
    """Lowercase and drop spaces, commas and hyphens: '5,70,000' -> '570000'."""
    text = (text or "").lower().replace("’", "'")
    return _STRIP_RE.sub("", text)


def _entry_matches(entry: str, raw: str, normed: str) -> bool:
    if entry.startswith("re:"):
        return re.search(entry[3:], raw, re.IGNORECASE) is not None
    return _norm(entry) in normed


@dataclass
class EvalQuestion:
    id: str
    question: str
    category: str = "general"
    url: str | None = None
    expect_all: list[str] = field(default_factory=list)
    expect_any: list[str] = field(default_factory=list)
    expect_not_found: bool = False
    must_not: list[str] = field(default_factory=list)
    verified: bool = False

    def fact_in(self, texts: list[str]) -> bool:
        """True if one of these texts holds the whole expected fact.

        Requiring a single chunk matters: "50%" in one chunk and "Mathematics"
        in another is not the BCA eligibility rule, and counting it as found
        mislabels a retrieval miss as a generation failure.
        """
        if not self.expect_all and not self.expect_any:
            return False
        for raw in texts:
            normed = _norm(raw)
            if not all(_entry_matches(e, raw, normed) for e in self.expect_all):
                continue
            if not self.expect_any or any(_entry_matches(e, raw, normed)
                                          for e in self.expect_any):
                return True
        return False

    def violations(self, answer: str) -> list[str]:
        return [p for p in self.must_not if re.search(p, answer, re.IGNORECASE)]


def load_questions(path: Path) -> tuple[str, list[EvalQuestion]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = [EvalQuestion(**q) for q in data.get("questions", [])]
    ids = [q.id for q in questions]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate question ids in {path}: {sorted(dupes)}")
    return data["college"], questions


def _normalize_url(url: str) -> str:
    return (url or "").lower().replace("://www.", "://").rstrip("/")


def _load_index(college_id: str) -> tuple[set[str], dict[str, list[str]]]:
    """Indexed page URLs, and every chunk's text grouped by page URL."""
    with db.get_conn() as conn:
        pages = conn.execute(
            "SELECT url FROM pages WHERE college_id = %s", (college_id,)
        ).fetchall()
        chunks = conn.execute(
            "SELECT source_url, content FROM chunks WHERE college_id = %s",
            (college_id,),
        ).fetchall()
    by_url: dict[str, list[str]] = {}
    for row in chunks:
        by_url.setdefault(_normalize_url(row["source_url"]), []).append(row["content"])
    return {_normalize_url(r["url"]) for r in pages}, by_url


def _diagnose(
    q: EvalQuestion,
    *,
    indexed_urls: set[str],
    chunks_by_url: dict[str, list[str]],
    candidates: list[RetrievedChunk],
    selected: list[RetrievedChunk],
) -> str:
    if q.expect_not_found:
        return "answered, not found"
    all_text = [c for texts in chunks_by_url.values() for c in texts]
    if not q.fact_in(all_text):
        if q.url and _normalize_url(q.url) not in indexed_urls:
            return "page not crawled"
        return "fact not extracted"
    if not q.fact_in([c.content for c in candidates]):
        return "retrieval miss"
    if not q.fact_in([c.content for c in selected]):
        return "dropped by top-N"
    return "generation"


def _score_answer(q: EvalQuestion, answer: str) -> tuple[bool, bool, list[str]]:
    """(correct, said_not_found, must_not violations)."""
    said_not_found = NOT_FOUND_RE.search(answer.replace("’", "'")) is not None
    bad = q.violations(answer)
    if q.expect_not_found:
        return said_not_found and not bad, said_not_found, bad
    normed = _norm(answer)
    has_all = all(_entry_matches(e, answer, normed) for e in q.expect_all)
    has_any = not q.expect_any or any(_entry_matches(e, answer, normed)
                                      for e in q.expect_any)
    return has_all and has_any and not bad, said_not_found, bad


def run_eval(
    college_id: str,
    *,
    questions_path: Path | None = None,
    modes: tuple[str, ...] = MODES,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    settings = get_settings()
    college = get_college(college_id)
    path = questions_path or EVAL_DIR / f"{college_id}_questions.yaml"
    file_college, questions = load_questions(path)
    if file_college != college_id:
        raise ValueError(f"{path} is for '{file_college}', not '{college_id}'")

    indexed_urls, chunks_by_url = _load_index(college_id)
    top_n = settings.rerank_top_n
    rows: list[dict[str, Any]] = []

    for q in questions:
        candidates = retrieve(q.question, college_id)
        # Take the plain top-N before reranking: rerank() rescores in place.
        by_mode = {"plain": list(candidates[:top_n])}
        if "rerank" in modes:
            by_mode["rerank"] = rerank(q.question, list(candidates),
                                       top_n=top_n, force=True)

        row: dict[str, Any] = {
            "id": q.id, "category": q.category, "question": q.question,
            "url": q.url, "verified": q.verified,
            "expect_not_found": q.expect_not_found, "modes": {},
        }
        for mode in modes:
            selected = by_mode[mode]
            result: dict[str, Any] = {
                "retrieval_hit": (None if q.expect_not_found
                                  else q.fact_in([c.content for c in selected])),
                "sources": [c.source_url for c in selected],
            }
            if not retrieval_only:
                started = time.perf_counter()
                try:
                    # Raw answer, so the number check's effect is measured
                    # rather than applied: see "verify_rejects" in summary.
                    generated = generate_answer(q.question, selected,
                                                college_name=college.name,
                                                verify=False)
                    answer, error = generated.text, None
                    unsupported = generated.unsupported_numbers or []
                except Exception as exc:  # one bad call shouldn't sink the run
                    answer, error, unsupported = "", str(exc), []
                correct, not_found, bad = _score_answer(q, answer)
                result.update({
                    "answer": answer, "error": error, "correct": correct,
                    "said_not_found": not_found, "must_not_hits": bad,
                    "unsupported_numbers": unsupported,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                })
                failed = not correct
            else:
                failed = result["retrieval_hit"] is False
            if failed:
                result["cause"] = _diagnose(
                    q, indexed_urls=indexed_urls, chunks_by_url=chunks_by_url,
                    candidates=candidates, selected=selected)
            row["modes"][mode] = result
        rows.append(row)

    report = {
        "college_id": college_id,
        "questions_file": str(path.relative_to(PROJECT_ROOT)),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "retrieval_only": retrieval_only,
        "settings": {
            "retrieve_top_k": settings.retrieve_top_k,
            "rerank_top_n": top_n,
            "rerank_enabled_in_app": settings.enable_rerank,
            "rerank_model": settings.rerank_model,
            "generation_model": settings.deepseek_model,
        },
        "summary": {mode: summarize(rows, mode, retrieval_only) for mode in modes},
        "questions": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{college_id}-{stamp}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["saved_to"] = str(out.relative_to(PROJECT_ROOT))
    return report


def summarize(rows: list[dict[str, Any]], mode: str, retrieval_only: bool) -> dict[str, Any]:
    results = [r["modes"][mode] for r in rows]
    fact_qs = [r for r in results if r["retrieval_hit"] is not None]
    summary: dict[str, Any] = {
        "questions": len(results),
        "verified": sum(1 for r in rows if r["verified"]),
        "retrieval_hit": sum(1 for r in fact_qs if r["retrieval_hit"]),
        "retrieval_total": len(fact_qs),
    }
    causes: dict[str, int] = {}
    for r in results:
        if "cause" in r:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    summary["failure_causes"] = dict(sorted(causes.items(), key=lambda kv: -kv[1]))
    if not retrieval_only:
        summary.update({
            "correct": sum(1 for r in results if r["correct"]),
            "said_not_found": sum(1 for r in results if r["said_not_found"]),
            "must_not_hits": sum(1 for r in results if r["must_not_hits"]),
            "errors": sum(1 for r in results if r["error"]),
            # The number check would replace these answers with "couldn't
            # find". Rejecting a correct one is the check's cost; rejecting
            # a wrong one is it working.
            "verify_rejects_correct": sum(1 for r in results
                                          if r["unsupported_numbers"] and r["correct"]),
            "verify_rejects_wrong": sum(1 for r in results
                                        if r["unsupported_numbers"] and not r["correct"]),
            "avg_latency_ms": int(sum(r["latency_ms"] for r in results)
                                  / max(len(results), 1)),
        })
    return summary


def print_report(report: dict[str, Any]) -> None:
    def pct(n: int, d: int) -> str:
        return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"

    modes = list(report["summary"])
    print(f"\nEval: {report['college_id']}  ({report['questions_file']})")
    first = report["summary"][modes[0]]
    if first["verified"] < first["questions"]:
        print(f"  NOTE: only {first['verified']} of {first['questions']} expected "
              f"answers are verified against the live site.")

    for mode in modes:
        s = report["summary"][mode]
        print(f"\n  [{mode}]")
        print(f"    retrieval hit   {pct(s['retrieval_hit'], s['retrieval_total'])}")
        if not report["retrieval_only"]:
            print(f"    correct         {pct(s['correct'], s['questions'])}")
            print(f"    said not found  {pct(s['said_not_found'], s['questions'])}")
            print(f"    bad values      {s['must_not_hits']}")
            print(f"    avg latency     {s['avg_latency_ms']} ms")
            print(f"    number check    would reject {s['verify_rejects_correct']} "
                  f"correct, {s['verify_rejects_wrong']} wrong")
            if s["errors"]:
                print(f"    errors          {s['errors']}")
        if s["failure_causes"]:
            print("    failures by cause:")
            for cause, n in s["failure_causes"].items():
                print(f"      {n:>3}  {cause}")

    print("\n  per question:")
    header = "".join(f"{m:<10}" for m in modes)
    print(f"    {'id':<26}{header}")
    for row in report["questions"]:
        cells = []
        for mode in modes:
            r = row["modes"][mode]
            ok = r["retrieval_hit"] if report["retrieval_only"] else r["correct"]
            if ok is None:
                cells.append(f"{'-':<10}")
            else:
                cells.append(f"{'ok' if ok else 'FAIL':<10}")
        causes = sorted({row["modes"][m].get("cause") for m in modes} - {None})
        print(f"    {row['id']:<26}{''.join(cells)}{', '.join(causes)}")
    print(f"\n  Full answers saved to {report['saved_to']}\n")


# ---------------------------------------------------------------------------
# Chat behaviour eval: the full path (router + answer), all colleges.
# ---------------------------------------------------------------------------
EVAL_SESSION_PREFIX = "eval-"
_MONEY_RE = re.compile(r"(₹|\brs\.?|\binr\b|\blakh|\blpa\b)", re.IGNORECASE)


def _figure_near_college(answer: str) -> list[str]:
    """College names that sit within 100 characters of a money figure.

    The general-mode prompt forbids quoting a specific college's fees or
    packages, since nothing verifies them there. This is that rule, checked.
    """
    from app.query.router import COMMON_WORD_ACRONYMS, build_alias_index

    hits: list[str] = []
    lowered = answer.lower()
    for entry in build_alias_index():
        for alias in entry.aliases:
            if len(alias) < 3 or alias in COMMON_WORD_ACRONYMS:
                continue
            for m in re.finditer(rf"\b{re.escape(alias)}\b", lowered):
                window = answer[max(0, m.start() - 100): m.end() + 100]
                if _MONEY_RE.search(window):
                    hits.append(entry.college_id)
                    break
    return sorted(set(hits))


def run_chat_eval(questions_path: Path | None = None) -> dict[str, Any]:
    """Send each question through handle_message in a throwaway session."""
    import uuid

    from app.query.chat import handle_message

    path = questions_path or EVAL_DIR / "chat_questions.yaml"
    questions = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    rows: list[dict[str, Any]] = []
    sessions: list[str] = []

    try:
        for q in questions:
            session_id = f"{EVAL_SESSION_PREFIX}{uuid.uuid4().hex[:12]}"
            sessions.append(session_id)
            for earlier in q.get("history", []):
                handle_message(earlier, session_id=session_id)

            started = time.perf_counter()
            try:
                out = handle_message(q["question"], session_id=session_id)
                error = None
            except Exception as exc:  # one bad call shouldn't sink the run
                out, error = {}, str(exc)
            answer = out.get("answer", "") or ""
            route = out.get("route")
            expected = q.get("expect_route", [])

            route_ok = route in expected
            college_ok = (route != "college" or not q.get("expect_college")
                          or out.get("college_id") == q["expect_college"])
            fact_ok = None
            if q.get("expect_any") and route == "college":
                normed = _norm(answer)
                fact_ok = any(_entry_matches(e, answer, normed) for e in q["expect_any"])
            bad = [p for p in q.get("must_not", []) if re.search(p, answer, re.IGNORECASE)]
            figures = _figure_near_college(answer) if route == "general" else []

            rows.append({
                "id": q["id"], "kind": q.get("kind"), "question": q["question"],
                "expect_route": expected, "route": route,
                "expect_college": q.get("expect_college"),
                "college_id": out.get("college_id"),
                "route_ok": route_ok and college_ok,
                "fact_ok": fact_ok,
                "said_not_found": bool(NOT_FOUND_RE.search(answer.replace("’", "'"))),
                "unsupported_numbers": out.get("unsupported_numbers", []),
                "must_not_hits": bad,
                "general_figures_for": figures,
                "reason": (out.get("routing") or {}).get("reason"),
                "citations": [c.get("url") for c in out.get("citations", [])],
                "answer": answer, "error": error,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            })
    finally:
        # Keep eval traffic out of the real conversation logs.
        with db.get_conn() as conn:
            conn.execute("DELETE FROM chat_sessions WHERE id = ANY(%s)", (sessions,))
            conn.commit()

    def count(pred) -> int:
        return sum(1 for r in rows if pred(r))

    by_kind: dict[str, dict[str, int]] = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"] or "?", {"total": 0, "route_ok": 0,
                                                  "said_not_found": 0})
        k["total"] += 1
        k["route_ok"] += r["route_ok"]
        k["said_not_found"] += r["said_not_found"]

    report = {
        "questions_file": str(path.relative_to(PROJECT_ROOT)),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "questions": len(rows),
            "route_ok": count(lambda r: r["route_ok"]),
            "fact_checked": count(lambda r: r["fact_ok"] is not None),
            "fact_ok": count(lambda r: r["fact_ok"]),
            "number_check_fired": count(lambda r: r["unsupported_numbers"]),
            "general_figures": count(lambda r: r["general_figures_for"]),
            "must_not_hits": count(lambda r: r["must_not_hits"]),
            "errors": count(lambda r: r["error"]),
            "routes": {route: count(lambda r, route=route: r["route"] == route)
                       for route in sorted({r["route"] or "error" for r in rows})},
            "by_kind": by_kind,
        },
        "questions": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"chat-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["saved_to"] = str(out_path.relative_to(PROJECT_ROOT))
    return report


def print_chat_report(report: dict[str, Any]) -> None:
    s = report["summary"]
    print(f"\nChat eval  ({report['questions_file']})")
    print(f"  routed as expected   {s['route_ok']}/{s['questions']}")
    print(f"  checkable facts      {s['fact_ok']}/{s['fact_checked']}")
    print(f"  number check fired   {s['number_check_fired']}")
    print(f"  general mode quoted a college's money figure  {s['general_figures']}")
    if s["must_not_hits"]:
        print(f"  must_not hits        {s['must_not_hits']}")
    if s["errors"]:
        print(f"  errors               {s['errors']}")
    print(f"  routes taken         {s['routes']}")
    print("\n  by kind:            total  routed-ok  said-not-found")
    for kind, k in s["by_kind"].items():
        print(f"    {kind:<18}{k['total']:>6}{k['route_ok']:>11}{k['said_not_found']:>16}")

    flagged = [r for r in report["questions"]
               if not r["route_ok"] or r["fact_ok"] is False or r["unsupported_numbers"]
               or r["general_figures_for"] or r["must_not_hits"] or r["error"]]
    if flagged:
        print("\n  worth a look:")
        for r in flagged:
            notes = []
            if not r["route_ok"]:
                got = r["route"] + (f":{r['college_id']}" if r["college_id"] else "")
                notes.append(f"routed {got}, expected {'/'.join(r['expect_route'])}"
                             + (f":{r['expect_college']}" if r["expect_college"] else ""))
            if r["fact_ok"] is False:
                notes.append("expected fact missing")
            if r["unsupported_numbers"]:
                notes.append(f"number check fired {r['unsupported_numbers']}")
            if r["general_figures_for"]:
                notes.append(f"general answer quoted figures near {r['general_figures_for']}")
            if r["must_not_hits"]:
                notes.append("must_not hit")
            if r["error"]:
                notes.append(f"error: {r['error'][:60]}")
            print(f"    {r['id']:<20}{'; '.join(notes)}")
    print(f"\n  Full answers saved to {report['saved_to']}\n")
