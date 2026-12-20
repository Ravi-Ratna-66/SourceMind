"""Durable ingestion queue.

FastAPI's BackgroundTasks run in-process: a server restart silently kills any
job in flight, leaving its source stuck at 'processing' (previously papered
over by marking it 'failed' and asking the user to re-upload -- see git log
for fail_interrupted_sources). This persists each job in Postgres
(ingest_jobs) before returning 202. Workers claim jobs with
`FOR UPDATE SKIP LOCKED`, so any number of them can run at once: in-process
(the API's lifespan, when RUN_INGEST_WORKER -- local dev) or standalone
(`python worker.py` -- the prod stack's `worker` container).

Each running job holds a lease: its worker refreshes heartbeat_at every
HEARTBEAT_INTERVAL_S. Every worker periodically requeues jobs whose lease has
gone stale (STALE_AFTER_S) -- their worker died mid-job -- so the same upload
resumes on its own. A fresh lease is never touched, so restarting the API (or
one of several workers) can't requeue a job that is still being processed.
On a graceful stop the worker releases its job straight back to 'pending'.
"""
from __future__ import annotations

import logging

import asyncio
import os
from typing import Any
from uuid import UUID

from config import settings
from core.document_pipeline import ingest_document
from core.evaluator import evaluate_source
from core.logging_setup import bind
from core.source_index import clear_quietly
from core.video_pipeline import ingest_video, ingest_video_file
from db.postgres import (
    claim_next_ingest_job,
    complete_ingest_job,
    enqueue_ingest_job,
    fail_ingest_job,
    get_source,
    heartbeat_ingest_job,
    release_ingest_job,
    requeue_stuck_ingest_jobs,
    update_source_status,
)

log = logging.getLogger(__name__)

POLL_INTERVAL_S = 2.0
HEARTBEAT_INTERVAL_S = 30.0
# Several missed heartbeats before a job counts as abandoned.
STALE_AFTER_S = 120.0
REQUEUE_CHECK_INTERVAL_S = 60.0
# A job only reaches this many attempts by crashing the whole process on every
# retry (ordinary ingestion failures are caught inside the pipelines below and
# never raise) -- stop retrying so a bad file can't crash-loop the server.
MAX_ATTEMPTS = 3

_worker_task: asyncio.Task | None = None


def _touch_alive() -> None:
    """Liveness signal for the standalone worker's container healthcheck."""
    path = os.environ.get("WORKER_ALIVE_FILE")
    if path:
        try:
            with open(path, "w") as f:
                f.write("ok")
        except OSError:
            pass


async def _heartbeat(job_id: UUID) -> None:
    """Keep a running job's lease fresh until cancelled. The pipelines push
    their CPU-heavy steps to threads, so the event loop -- and this -- keeps
    ticking even during a long Whisper transcription."""
    while True:
        await asyncio.sleep(HEARTBEAT_INTERVAL_S)
        try:
            await heartbeat_ingest_job(job_id)
        except Exception as e:
            log.warning(f"heartbeat failed for job {job_id}: {e}")
        _touch_alive()


async def _requeue_abandoned() -> None:
    try:
        n = await requeue_stuck_ingest_jobs(STALE_AFTER_S)
        if n:
            log.info(f"requeued {n} ingestion job(s) whose worker stopped heartbeating")
    except Exception as e:
        log.warning(f"requeue check failed: {e}")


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
        log.warning(f"could not remove upload {path}: {e}")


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
        log.warning(f"auto-evaluation failed for source {source_id}: {e}")


async def _worker_loop() -> None:
    loop = asyncio.get_running_loop()
    next_requeue_check = 0.0
    while True:
        _touch_alive()
        if loop.time() >= next_requeue_check:
            await _requeue_abandoned()
            next_requeue_check = loop.time() + REQUEUE_CHECK_INTERVAL_S

        job = await claim_next_ingest_job()
        if job is None:
            await asyncio.sleep(POLL_INTERVAL_S)
            continue

        with bind(job_id=str(job["id"]), source_id=str(job["source_id"])):
            await _handle_job(job)


async def _handle_job(job: dict[str, Any]) -> None:
    """One claimed job. Runs inside bind(job_id, source_id): every log line from
    the pipelines, the heartbeat and the auto-eval carries both ids."""
    if job["attempts"] > MAX_ATTEMPTS:
        msg = f"Ingestion crashed the server {MAX_ATTEMPTS} times; please re-upload."
        log.warning(f"job ({job['job_type']}) exceeded {MAX_ATTEMPTS} attempts, giving up")
        await fail_ingest_job(job["id"], msg)
        await clear_quietly(job["source_id"], "job_queue")  # the crashed attempts' partial chunks
        await update_source_status(job["source_id"], status="failed", error_message=msg)
        _remove_upload(job)
        return

    log.info(f"starting {job['job_type']} job (attempt {job['attempts']})")
    beat = asyncio.create_task(_heartbeat(job["id"]))
    try:
        await _run_job(job)
        await complete_ingest_job(job["id"])
    except asyncio.CancelledError:
        # Graceful stop (deploy/restart): hand the job straight back so the
        # next worker resumes it now rather than after the lease expires.
        # Safe because every pipeline is idempotent (core/source_index.py).
        await asyncio.shield(release_ingest_job(job["id"]))
        log.info("released job back to the queue on shutdown")
        raise
    except Exception as e:
        # Unexpected -- the pipelines themselves don't raise. Leave the
        # source's own status alone; requeue_stuck_ingest_jobs() (or the
        # attempts cap above) decides whether this job runs again.
        log.error(f"job ({job['job_type']}) failed: {e}", exc_info=True)
        await fail_ingest_job(job["id"], str(e))
        return
    finally:
        beat.cancel()

    log.info("job done")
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
