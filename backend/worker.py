"""Standalone ingestion worker: `python worker.py` (from backend/).

The prod stack runs this as its own `worker` container and starts the API
with RUN_INGEST_WORKER=false. Transcription and embedding are CPU-heavy;
running them in a separate process keeps chat latency independent of
ingestion, and lets the worker be restarted or scaled on its own (jobs are
claimed with FOR UPDATE SKIP LOCKED and held by a heartbeat lease -- see
core/job_queue.py).
"""
from __future__ import annotations

import asyncio
import signal

from core import job_queue
from db.migrations import apply_migrations
from db.postgres import Database
from db.qdrant import QdrantStore


async def main() -> None:
    print("[worker] connecting to Postgres...")
    await Database.connect()
    async with Database.pool().acquire() as conn:
        applied = await apply_migrations(conn)  # advisory-locked: safe beside the API
    if applied:
        print(f"[worker] applied migrations: {', '.join(applied)}")
    print("[worker] connecting to Qdrant...")
    await QdrantStore.connect()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass  # Windows: Ctrl+C still raises KeyboardInterrupt

    job_queue.start_worker()
    print("[worker] ready -- waiting for ingestion jobs")
    try:
        await stop.wait()
    finally:
        print("[worker] shutting down...")
        await job_queue.stop_worker()  # releases an in-flight job back to the queue
        await QdrantStore.disconnect()
        await Database.disconnect()
        print("[worker] stopped.")


if __name__ == "__main__":
    asyncio.run(main())
