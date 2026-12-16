"""Command line entry point.

    python -m app.cli init                      # create tables
    python -m app.cli inspect --college <id>    # dry run: what would be crawled
    python -m app.cli refresh --college <id>    # crawl + index one college
    python -m app.cli refresh --all             # every college
    python -m app.cli queue --college <id> ...  # queue a refresh for the worker
    python -m app.cli queue --list              # recent queued jobs
    python -m app.cli worker                    # run queued jobs, then exit
    python -m app.cli ask --college <id> "question"
    python -m app.cli status
    python -m app.cli eval --college <id>       # accuracy test, eval/<id>_questions.yaml
    python -m app.cli eval --chat               # behaviour test, eval/chat_questions.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from app import db
from app.colleges import get_college, load_colleges
from app.ingest.pipeline import refresh_all, refresh_college
from app.query.pipeline import answer_question

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def cmd_init(_: argparse.Namespace) -> int:
    db.init_schema()
    for cfg in load_colleges().values():
        db.upsert_college(cfg.id, cfg.name, cfg.base_url)
    print("Schema applied and colleges registered.")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Show what auto-discovery found, without fetching page content."""
    from app.ingest.crawler import preview_college

    college = get_college(args.college)
    result = asyncio.run(preview_college(college, limit=args.limit))

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"\n{college.name}  ({college.base_url})")
    print(f"  discovery source : {result['discovery_source']}")
    if result["sitemaps_found"]:
        for sm in result["sitemaps_found"][:5]:
            print(f"  sitemap          : {sm}")
    print(f"  urls discovered  : {result['discovered']}")
    print(f"  crawlable        : {result['crawlable']}")
    print(f"  filtered out     : {result['skipped']}")
    if result["subdomains"]:
        print(f"  subdomains       : {', '.join(result['subdomains'][:8])}")

    if result["by_page_type"]:
        print("\n  pages by type:")
        for ptype, count in result["by_page_type"].items():
            print(f"    {ptype:<12} {count}")

    print(f"\n  highest-scoring pages (crawled first):")
    for row in result["top_pages"]:
        print(f"    {row['score']:>5.1f}  {row['page_type']:<12} {row['url']}")

    if result["discovery_source"] != "sitemap":
        print("\n  No usable sitemap found, so the crawler will walk links from"
              "\n  the homepage instead. That works, but is slower and may miss"
              "\n  pages that are not linked from the nav. If coverage looks"
              "\n  thin after a refresh, add seed_paths for the missing sections.")
    print()
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    if args.all:
        results = asyncio.run(refresh_all(force=args.force))
    elif args.college and len(args.college) > 1:
        results = asyncio.run(refresh_all(force=args.force, college_ids=args.college))
    elif args.college:
        results = [asyncio.run(refresh_college(args.college[0], force=args.force))]
    else:
        print("Specify --college <id> or --all", file=sys.stderr)
        return 2

    for r in results:
        d = r.as_dict()
        print(
            f"{d['college_id']}: {d['status']} — "
            f"{d['pages_seen']} seen, {d['pages_changed']} changed, "
            f"{d['pages_skipped']} unchanged, {d['pages_removed']} removed, "
            f"{d['pages_failed']} failed, "
            f"{d['chunks_written']} chunks written"
        )
        if d.get("discovery"):
            print(f"  crawl: {d['discovery']}")
        if d["error"]:
            print(f"  error: {d['error']}", file=sys.stderr)
    return 0 if all(r.status == "success" for r in results) else 1


def cmd_queue(args: argparse.Namespace) -> int:
    """Queue a refresh for the worker machine, or list recent jobs."""
    if args.list:
        jobs = db.list_refresh_requests(limit=args.limit)
        if not jobs:
            print("No refresh jobs yet.")
            return 0
        for j in jobs:
            when = j["requested_at"].strftime("%Y-%m-%d %H:%M")
            print(f"#{j['id']:<5} {j['status']:<8} {when}  "
                  f"{', '.join(j['college_ids'])}{'  (force)' if j['force'] else ''}")
            if j["error"]:
                print(f"       {j['error']}")
        return 0

    colleges = load_colleges()
    if args.all:
        ids = list(colleges)
    elif args.college:
        unknown = [c for c in args.college if c not in colleges]
        if unknown:
            print(f"Unknown college id(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        ids = args.college
    else:
        print("Specify --college <id> ..., --all, or --list", file=sys.stderr)
        return 2

    job, created = db.enqueue_refresh(ids, force=args.force, requested_by="cli")
    verb = "Queued" if created else "Already queued"
    print(f"{verb}: job #{job['id']} for {', '.join(job['college_ids'])}.")
    print("Start the worker machine to run it (EC2 console -> worker -> Start).")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from app import worker

    if args.serve:
        return worker.serve(power_off=args.power_off)
    ran = worker.run_pending()
    print(f"Ran {ran} job(s). Queue is empty.")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    result = answer_question(
        args.question,
        args.college,
        include_chunks=args.show_chunks,
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0

    print(f"\n{result['answer']}\n")
    if result["citations"]:
        print("Sources:")
        for c in result["citations"]:
            print(f"  [{c['n']}] {c['title']} — {c['url']}")
    print(f"\n({result['used']} of {result['retrieved']} chunks used, "
          f"{result['latency_ms']} ms)")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    rows = db.list_colleges()
    if not rows:
        print("No colleges indexed yet. Run: python -m app.cli refresh --all")
        return 0
    for r in rows:
        last = r["last_refresh_at"] or "never"
        print(f"{r['id']:<28} {r['page_count']:>5} pages  "
              f"{r['chunk_count']:>6} chunks  last refresh: {last}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from pathlib import Path

    from app.eval import MODES, print_chat_report, print_report, run_chat_eval, run_eval

    if args.chat:
        print_chat_report(run_chat_eval(Path(args.file) if args.file else None))
        return 0
    if not args.college:
        print("Specify --college <id>, or --chat for the behaviour test", file=sys.stderr)
        return 2
    modes = MODES if args.mode == "both" else (args.mode,)
    report = run_eval(
        args.college,
        questions_path=Path(args.file) if args.file else None,
        modes=modes,
        retrieval_only=args.retrieval_only,
    )
    print_report(report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="college-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create database tables").set_defaults(func=cmd_init)

    p_inspect = sub.add_parser(
        "inspect", help="dry run: show what auto-discovery found")
    p_inspect.add_argument("--college", required=True)
    p_inspect.add_argument("--limit", type=int, default=40,
                           help="how many top pages to list")
    p_inspect.add_argument("--json", action="store_true")
    p_inspect.set_defaults(func=cmd_inspect)

    p_refresh = sub.add_parser("refresh", help="crawl and re-index")
    p_refresh.add_argument("--college", nargs="+",
                           help="college id(s) from config/colleges.yaml; several run in parallel")
    p_refresh.add_argument("--all", action="store_true", help="refresh every college")
    p_refresh.add_argument("--force", action="store_true",
                           help="re-embed unchanged pages too")
    p_refresh.set_defaults(func=cmd_refresh)

    p_queue = sub.add_parser("queue", help="queue a refresh for the worker machine")
    p_queue.add_argument("--college", nargs="+", help="college id(s)")
    p_queue.add_argument("--all", action="store_true", help="every college")
    p_queue.add_argument("--force", action="store_true",
                         help="re-embed unchanged pages too")
    p_queue.add_argument("--list", action="store_true", help="show recent jobs")
    p_queue.add_argument("--limit", type=int, default=10)
    p_queue.set_defaults(func=cmd_queue)

    p_worker = sub.add_parser("worker", help="run queued refresh jobs")
    p_worker.add_argument("--serve", action="store_true",
                          help="keep running and wait for jobs (the AWS service)")
    p_worker.add_argument("--power-off", action="store_true",
                          help="with --serve: power the machine off when done or idle")
    p_worker.set_defaults(func=cmd_worker)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--college", required=True)
    p_ask.add_argument("--show-chunks", action="store_true")
    p_ask.add_argument("--json", action="store_true")
    p_ask.set_defaults(func=cmd_ask)

    sub.add_parser("status", help="show index status").set_defaults(func=cmd_status)

    p_eval = sub.add_parser("eval", help="measure answer accuracy on a question set")
    p_eval.add_argument("--college", help="fact test for one college")
    p_eval.add_argument("--chat", action="store_true",
                        help="behaviour test across all colleges (eval/chat_questions.yaml)")
    p_eval.add_argument("--file", help="question set (default: eval/<college>_questions.yaml)")
    p_eval.add_argument("--mode", choices=["both", "rerank", "plain"], default="both",
                        help="compare with and without the reranker (default: both)")
    p_eval.add_argument("--retrieval-only", action="store_true",
                        help="skip generation: free, no API calls")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
