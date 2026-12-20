"""Durable ingestion queue.

FastAPI's BackgroundTasks run in-process: a server restart silently kills any
job in flight, leaving its source stuck at 'processing' (previously papered
over by marking it 'failed' and asking the user to re-upload -- see git log
for fail_interrupted_sources). This persists each job in Postgres
(ingest_jobs) before returning 202, and runs one asyncio worker per process
that claims jobs with `FOR UPDATE SKIP LOCKED` -- safe even if more than one
worker is ever running. On startup, requeue_stuck_ingest_jobs() (called from
main.py's lifespan) puts any row still 'running' back to 'pending', so a
restart resumes the same job instead of failing it.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any
from uuid import UUID

from config import settings
from core.document_pipeline import ingest_document
from core.evaluator import evaluate_source
from core.source_index import clear_quietly
from core.video_pipeline import ingest_video, ingest_video_file
from db.postgres import (
    claim_next_ingest_job,
    complete_ingest_job,
    enqueue_ingest_job,
    fail_ingest_job,
    get_source,
    update_source_status,
)

POLL_INTERVAL_S = 2.0
# A job only reaches this many attempts by crashing the whole process on every
# retry (ordinary ingestion failures are caught inside the pipelines below and
# never raise) -- stop retrying so a bad file can't crash-loop the server.
MAX_ATTEMPTS = 3

_worker_task: asyncio.Task | None = None


async def enqueue(source_id: UUID, user_id: UUID | None, job_type: str, payload: dict[str, Any]) -> UUID:
    return await enqueue_ingest_job(source_id, user_id, job_type, payload)


async def _run_job(job: dict[str, Any]) -> None:
    source_id, user_id, payload, job_type = (
        job["source_id"], job["user_id"], job["payload"], job["job_type"],
    )

    if job_type == "document":
        await ingest_document(source_id, payload["pdf_path"], payload["filename"], user_id)
    elif job_type == "video":
        await ingest_video(source_id, payload["url"], user_id)
    elif job_type == "video_file":
        await ingest_video_file(source_id, payload["video_path"], payload["filename"], user_id)
    else:
        raise ValueError(f"Unknown ingest job type: {job_type}")


def _remove_upload(job: dict[str, Any]) -> None:
    """Delete the job's uploaded file, if any. Only called once the job is
    finished for good (done, or given up): until then a requeued run still
    needs it."""
    path = job["payload"].get("pdf_path") or job["payload"].get("video_path")
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError as e:
        print(f"[job_queue] could not remove upload {path}: {e}")


async def _auto_evaluate(source_id: UUID) -> None:
    """The post-ingest RAGAS self-check. Runs after the job is marked done, so
    a crash or failure here never causes the whole source to be re-ingested --
    the worst case is a missing evaluation, which the user can re-trigger."""
    if not settings.AUTO_EVAL_AFTER_INGEST:
        return
    # Each pipeline catches its own exceptions and sets the source's status
    # itself; only evaluate if ingestion actually reached 'ready'.
    src = await get_source(source_id)
    if not (src and src.get("status") == "ready"):
        return
    try:
        await evaluate_source(source_id)
    except Exception as e:
        print(f"[job_queue] auto-evaluation failed for source {source_id}: {e}")


async def _worker_loop() -> None:
    while True:
        job = await claim_next_ingest_job()
        if job is None:
            await asyncio.sleep(POLL_INTERVAL_S)
            continue

        if job["attempts"] > MAX_ATTEMPTS:
            msg = f"Ingestion crashed the server {MAX_ATTEMPTS} times; please re-upload."
            print(f"[job_queue] job {job['id']} ({job['job_type']}) exceeded {MAX_ATTEMPTS} attempts, giving up")
            await fail_ingest_job(job["id"], msg)
            await clear_quietly(job["source_id"], "job_queue")  # the crashed attempts' partial chunks
            await update_source_status(job["source_id"], status="failed", error_message=msg)
            _remove_upload(job)
            continue

        try:
            await _run_job(job)
            await complete_ingest_job(job["id"])
        except Exception as e:
            # Unexpected -- the pipelines themselves don't raise. Leave the
            # source's own status alone; requeue_stuck_ingest_jobs() (or the
            # attempts cap above) decides whether this job runs again.
            print(f"[job_queue] job {job['id']} ({job['job_type']}) failed: {e}")
            await fail_ingest_job(job["id"], str(e))
            continue

        _remove_upload(job)
        await _auto_evaluate(job["source_id"])


def start_worker() -> None:
    global _worker_task
    if _worker_task is None:
        _worker_task = asyncio.create_task(_worker_loop())


async def stop_worker() -> None:
    global _worker_task
    if _worker_task is not None:
        _worker_task.cancel()
        try:
            await _worker_task
        except asyncio.CancelledError:
            pass
        _worker_task = None
