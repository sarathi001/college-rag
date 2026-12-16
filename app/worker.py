"""Refresh worker: runs queued refresh jobs on a separate (GPU) machine.

The public app server never crawls. POST /refresh and `cli queue` add a row
to refresh_requests; this worker takes pending rows, runs them, and records
the outcome. Two ways to run it:

    python -m app.cli worker                       # run what is queued, then exit
    python -m app.cli worker --serve --power-off   # the systemd service on AWS

In serve mode the machine is started by hand (EC2 console), and this loop
decides when to power it off, because a forgotten GPU machine bills by the
hour:

  * jobs ran and the queue is now empty, and nobody is logged in -> power off
  * nothing to do, nobody logged in, for WORKER_IDLE_MINUTES     -> power off
  * WORKER_MAX_HOURS after boot, no matter what                  -> power off
    (a backstop scheduled with `shutdown`; cancel with `sudo shutdown -c`)

On an EBS-backed EC2 instance, powering off from inside means *stop*, not
terminate: the disk, installed drivers and downloaded models are kept, and
the next start takes about a minute.
"""
from __future__ import annotations

import asyncio
import logging
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from app import db
from app.config import get_settings
from app.ingest.pipeline import refresh_college

logger = logging.getLogger(__name__)

POLL_SECONDS = 30


# ---------------------------------------------------------------------------
# Running one job
# ---------------------------------------------------------------------------
def _device_problem() -> str | None:
    """A clear message if the configured GPU isn't usable, else None."""
    device = get_settings().embedding_device
    if device != "cuda":
        return None
    try:
        import torch
    except ImportError:
        return "EMBEDDING_DEVICE=cuda but PyTorch is not installed."
    if not torch.cuda.is_available():
        return ("EMBEDDING_DEVICE=cuda but no GPU is visible to PyTorch. "
                "Check `nvidia-smi` on the worker, or set EMBEDDING_DEVICE=cpu.")
    return None


async def _refresh_colleges(college_ids: list[str], force: bool) -> list[dict[str, Any]]:
    """Like refresh_all, plus a time limit per college."""
    settings = get_settings()
    timeout_min = settings.worker_college_timeout_minutes
    gate = asyncio.Semaphore(max(1, settings.refresh_concurrency))

    async def one(cid: str) -> dict[str, Any]:
        async with gate:
            try:
                result = await asyncio.wait_for(
                    refresh_college(cid, force=force), timeout=timeout_min * 60)
                return result.as_dict()
            except asyncio.TimeoutError:
                msg = f"Timed out after {timeout_min} minutes"
                logger.error("%s: %s", cid, msg)
                db.fail_running_refresh_runs(cid, msg)
                return {"college_id": cid, "status": "failed", "error": msg}
            except Exception as exc:  # noqa: BLE001 - e.g. college removed from config
                logger.exception("Refresh of %s failed", cid)
                return {"college_id": cid, "status": "failed", "error": str(exc)}

    return list(await asyncio.gather(*[one(cid) for cid in college_ids]))


def run_job(job: dict[str, Any]) -> str:
    """Run one claimed job to completion and record it. Returns its status."""
    job_id, ids = job["id"], list(job["college_ids"])
    logger.info("Job %s: refreshing %s%s", job_id, ", ".join(ids),
                " (force)" if job["force"] else "")

    problem = _device_problem()
    if problem:
        logger.error("Job %s: %s", job_id, problem)
        db.finish_refresh_request(job_id, status="failed", error=problem)
        return "failed"

    started = time.monotonic()
    try:
        results = asyncio.run(_refresh_colleges(ids, job["force"]))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Job %s crashed", job_id)
        db.finish_refresh_request(job_id, status="failed", error=str(exc))
        return "failed"

    failed = [r["college_id"] for r in results if r.get("status") != "success"]
    status = "failed" if failed else "done"
    db.finish_refresh_request(
        job_id, status=status, results=results,
        error=f"Failed: {', '.join(failed)}" if failed else None,
    )
    minutes = (time.monotonic() - started) / 60
    logger.info("Job %s %s in %.1f min (%d/%d colleges succeeded)",
                job_id, status, minutes, len(ids) - len(failed), len(ids))
    return status


def run_pending(worker: str | None = None) -> int:
    """Run every pending job, then return how many ran."""
    worker = worker or socket.gethostname()
    count = 0
    while (job := db.claim_next_refresh_request(worker)) is not None:
        run_job(job)
        count += 1
    return count


# ---------------------------------------------------------------------------
# Serve mode: the systemd service on the AWS worker
# ---------------------------------------------------------------------------
def _someone_logged_in() -> bool:
    try:
        out = subprocess.run(["who"], capture_output=True, text=True, timeout=10)
        return bool(out.stdout.strip())
    except Exception:  # noqa: BLE001 - if unsure, assume someone is there
        return True


def _uptime_minutes() -> float:
    try:
        return float(Path("/proc/uptime").read_text().split()[0]) / 60
    except Exception:  # noqa: BLE001 - not Linux
        return 0.0


def _power_off(reason: str, when: str = "now") -> None:
    logger.warning("Powering off (%s): shutdown -h %s", reason, when)
    subprocess.run(["sudo", "-n", "/usr/sbin/shutdown", "-h", when, reason],
                   check=False)


def serve(*, power_off: bool) -> int:
    settings = get_settings()
    host = socket.gethostname()

    abandoned = db.fail_abandoned_refresh_requests(host)
    if abandoned:
        logger.warning("Marked %d job(s) failed: this worker stopped while "
                       "running them. Queue them again.", abandoned)

    problem = _device_problem()
    logger.info("Worker %s ready. Device: %s%s", host, settings.embedding_device,
                f" (PROBLEM: {problem})" if problem else "")

    if power_off:
        # Counted from boot, so a service restart can't push the deadline back.
        left = max(1, int(settings.worker_max_hours * 60 - _uptime_minutes()))
        _power_off(f"backstop: {settings.worker_max_hours} h since boot", f"+{left}")

    idle_limit = settings.worker_idle_minutes * 60
    last_activity = time.monotonic()
    ran_any = False

    while True:
        try:
            job = db.claim_next_refresh_request(host)
            if job:
                run_job(job)
                ran_any = True
                last_activity = time.monotonic()
                continue
            # A refresh started by hand (`cli refresh` over SSH) counts as busy.
            busy = _someone_logged_in() or db.refresh_started_within(
                settings.worker_college_timeout_minutes)
        except Exception:  # noqa: BLE001 - e.g. database briefly unreachable
            logger.exception("Worker loop error; retrying in %ss", POLL_SECONDS)
            busy = _someone_logged_in()

        now = time.monotonic()
        reason = None
        if busy:
            last_activity = now
        elif ran_any:
            reason = "queue empty"
        elif now - last_activity > idle_limit:
            reason = f"idle {settings.worker_idle_minutes} min"

        if reason:
            if not power_off:
                logger.info("Stopping (%s).", reason)
                return 0
            _power_off(reason)
            return 0

        time.sleep(POLL_SECONDS)
