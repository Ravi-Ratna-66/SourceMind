"""The durable ingestion queue (core/job_queue.py + the ingest_jobs table):
enqueue -> claim (FOR UPDATE SKIP LOCKED) -> complete/fail, the
requeue-on-restart path, and the worker loop end to end. Needs a real
Postgres (skips if Docker isn't running) but never touches Qdrant,
embeddings or an LLM -- the document/video pipelines are monkeypatched.
"""
from __future__ import annotations

import asyncio
import os

import asyncpg
import pytest

from config import settings
from db.migrations import apply_migrations
from core import job_queue
from db.postgres import (
    Database,
    claim_next_ingest_job,
    complete_ingest_job,
    create_source,
    enqueue_ingest_job,
    fail_ingest_job,
    get_source,
    requeue_stuck_ingest_jobs,
)

TEST_DB = "sourcemind_test_jobs"


@pytest.fixture(scope="module")
def db():
    """Isolated Postgres DB with the real schema; skips if Docker isn't running."""
    base = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1).rsplit("/", 1)[0]
    loop = asyncio.new_event_loop()

    async def setup():
        admin = await asyncpg.connect(base + "/postgres", timeout=3)
        try:
            await admin.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')
            await admin.execute(f'CREATE DATABASE "{TEST_DB}"')
        finally:
            await admin.close()
        conn = await asyncpg.connect(f"{base}/{TEST_DB}")
        try:
            await apply_migrations(conn)
        finally:
            await conn.close()

    try:
        loop.run_until_complete(setup())
    except Exception as e:  # DB not running
        loop.close()
        pytest.skip(f"Postgres not available: {e}")

    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "DATABASE_URL", settings.DATABASE_URL.rsplit("/", 1)[0] + "/" + TEST_DB)

    # Database is a process-wide singleton other test modules' fixtures also
    # use (e.g. conftest.py's `live`, session-scoped) -- swap in our own pool
    # for this module only, and put theirs back afterward rather than calling
    # Database.disconnect() (which would close/null it out from under them).
    prev_pool = Database._pool

    async def connect():
        Database._pool = None
        await Database.connect()

    loop.run_until_complete(connect())

    class DB:
        @staticmethod
        def run(coro):
            return loop.run_until_complete(coro)

    yield DB

    async def teardown():
        await Database._pool.close()

    loop.run_until_complete(teardown())
    Database._pool = prev_pool
    loop.close()
    mp.undo()


@pytest.fixture(autouse=True)
def _clean_tables(db):
    db.run(Database.execute("TRUNCATE ingest_jobs, sources, users CASCADE"))


def _new_source(db) -> str:
    return db.run(create_source(source_type="document", title="t.pdf", filename="t.pdf"))


def test_claim_returns_none_when_queue_is_empty(db):
    assert db.run(claim_next_ingest_job()) is None


def test_enqueue_then_claim_returns_the_job_running_with_payload_intact(db):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document",
                                        {"pdf_path": "/tmp/x.pdf", "filename": "x.pdf"}))
    job = db.run(claim_next_ingest_job())
    assert job["id"] == job_id
    assert job["source_id"] == source_id
    assert job["status"] == "running"
    assert job["attempts"] == 1
    assert job["payload"] == {"pdf_path": "/tmp/x.pdf", "filename": "x.pdf"}


def test_claim_does_not_return_an_already_running_job(db):
    source_id = _new_source(db)
    db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    first = db.run(claim_next_ingest_job())
    second = db.run(claim_next_ingest_job())
    assert first is not None and second is None


def test_concurrent_claims_never_return_the_same_job(db):
    """The actual guarantee FOR UPDATE SKIP LOCKED exists for: N jobs,
    N concurrent claimers, every job claimed exactly once."""
    source_id = _new_source(db)
    n = 8
    for i in range(n):
        db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": str(i), "filename": str(i)}))

    async def claim_all():
        results = await asyncio.gather(*(claim_next_ingest_job() for _ in range(n)))
        return [r["id"] for r in results if r is not None]

    claimed = db.run(claim_all())
    assert len(claimed) == n
    assert len(set(claimed)) == n  # no duplicates


def test_requeue_stuck_jobs_puts_running_back_to_pending_and_reclaimable(db):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(claim_next_ingest_job())  # now 'running', simulating a crash mid-job

    requeued = db.run(requeue_stuck_ingest_jobs(0))  # lease already expired
    assert requeued == 1

    job = db.run(claim_next_ingest_job())
    assert job["id"] == job_id
    assert job["attempts"] == 2  # claimed twice now


def test_complete_and_fail_set_the_expected_status(db):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(claim_next_ingest_job())
    db.run(complete_ingest_job(job_id))
    row = db.run(Database.fetchrow("SELECT status FROM ingest_jobs WHERE id = $1", job_id))
    assert row["status"] == "done"

    job_id2 = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "b", "filename": "b"}))
    db.run(claim_next_ingest_job())
    db.run(fail_ingest_job(job_id2, "boom"))
    row2 = db.run(Database.fetchrow("SELECT status, error FROM ingest_jobs WHERE id = $1", job_id2))
    assert row2["status"] == "failed" and row2["error"] == "boom"


# -- worker loop end to end (pipelines monkeypatched -- no Qdrant/embeddings) ---


@pytest.fixture
def fast_pipelines(monkeypatch):
    """Replace the real pipelines with instant fakes that still exercise the
    worker's dispatch + status-driven eval trigger."""
    calls = {"document": [], "video": [], "video_file": [], "eval": []}

    async def fake_ingest_document(source_id, pdf_path, filename, user_id=None):
        calls["document"].append((source_id, pdf_path, filename, user_id))
        from db.postgres import update_source_status
        await update_source_status(source_id, status="ready")

    async def fake_ingest_video(source_id, url, user_id=None):
        calls["video"].append((source_id, url, user_id))
        from db.postgres import update_source_status
        await update_source_status(source_id, status="failed", error_message="no ffmpeg in tests")

    async def fake_ingest_video_file(source_id, video_path, filename, user_id=None):
        calls["video_file"].append((source_id, video_path, filename, user_id))

    async def fake_evaluate_source(source_id):
        # Record the job's status at eval time: it must already be 'done'.
        row = await Database.fetchrow("SELECT status FROM ingest_jobs WHERE source_id = $1", source_id)
        calls["eval"].append(source_id)
        calls.setdefault("job_status_at_eval", []).append(row["status"])
        if calls.get("eval_raises"):
            raise RuntimeError("judge LLM unavailable")

    async def fake_clear_quietly(source_id, who):
        calls.setdefault("cleared", []).append(source_id)

    monkeypatch.setattr(job_queue, "ingest_document", fake_ingest_document)
    monkeypatch.setattr(job_queue, "ingest_video", fake_ingest_video)
    monkeypatch.setattr(job_queue, "ingest_video_file", fake_ingest_video_file)
    monkeypatch.setattr(job_queue, "evaluate_source", fake_evaluate_source)
    monkeypatch.setattr(job_queue, "clear_quietly", fake_clear_quietly)
    monkeypatch.setattr(job_queue, "POLL_INTERVAL_S", 0.01)
    return calls


async def _run_worker_briefly(seconds: float = 0.3) -> None:
    job_queue.start_worker()
    await asyncio.sleep(seconds)
    await job_queue.stop_worker()


def test_worker_processes_a_document_job_and_triggers_eval_on_ready(db, fast_pipelines):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))

    db.run(_run_worker_briefly())

    assert len(fast_pipelines["document"]) == 1
    assert fast_pipelines["eval"] == [source_id]
    row = db.run(Database.fetchrow("SELECT status FROM ingest_jobs WHERE id = $1", job_id))
    assert row["status"] == "done"
    assert db.run(get_source(source_id))["status"] == "ready"


def test_worker_skips_eval_when_the_pipeline_itself_marks_the_source_failed(db, fast_pipelines):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "video", {"url": "https://youtu.be/x"}))

    db.run(_run_worker_briefly())

    assert len(fast_pipelines["video"]) == 1
    assert fast_pipelines["eval"] == []  # never evaluated -- source ended up 'failed'
    row = db.run(Database.fetchrow("SELECT status FROM ingest_jobs WHERE id = $1", job_id))
    assert row["status"] == "done"  # the queue job itself still "succeeded": no exception was raised
    assert db.run(get_source(source_id))["status"] == "failed"


def test_worker_gives_up_after_max_attempts_without_running_the_pipeline(db, fast_pipelines):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    # Simulate MAX_ATTEMPTS crash-restarts: claim then requeue, repeatedly.
    for _ in range(job_queue.MAX_ATTEMPTS + 1):
        db.run(claim_next_ingest_job())
        db.run(requeue_stuck_ingest_jobs(0))  # lease already expired

    db.run(_run_worker_briefly())

    assert fast_pipelines["document"] == []  # the pipeline was never actually invoked
    row = db.run(Database.fetchrow("SELECT status FROM ingest_jobs WHERE id = $1", job_id))
    assert row["status"] == "failed"
    assert db.run(get_source(source_id))["status"] == "failed"


def test_eval_runs_only_after_the_job_is_marked_done(db, fast_pipelines):
    # So a crash during the (slow, LLM-heavy) evaluation can never requeue and
    # re-ingest the whole source.
    source_id = _new_source(db)
    db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(_run_worker_briefly())
    assert fast_pipelines["job_status_at_eval"] == ["done"]


def test_an_eval_failure_does_not_fail_the_job_or_the_source(db, fast_pipelines):
    fast_pipelines["eval_raises"] = True
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(_run_worker_briefly())
    row = db.run(Database.fetchrow("SELECT status FROM ingest_jobs WHERE id = $1", job_id))
    assert row["status"] == "done"
    assert db.run(get_source(source_id))["status"] == "ready"


def test_auto_eval_can_be_switched_off(db, fast_pipelines, monkeypatch):
    monkeypatch.setattr(settings, "AUTO_EVAL_AFTER_INGEST", False)
    source_id = _new_source(db)
    db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(_run_worker_briefly())
    assert fast_pipelines["eval"] == []


def test_giving_up_clears_the_crashed_attempts_partial_chunks(db, fast_pipelines):
    source_id = _new_source(db)
    db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    for _ in range(job_queue.MAX_ATTEMPTS + 1):
        db.run(claim_next_ingest_job())
        db.run(requeue_stuck_ingest_jobs(0))  # lease already expired
    db.run(_run_worker_briefly())
    assert fast_pipelines["cleared"] == [source_id]


def test_upload_is_kept_until_the_job_is_done_then_removed(db, fast_pipelines, tmp_path):
    pdf = tmp_path / "upload.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    seen = []

    async def check_file_still_there(source_id, pdf_path, filename, user_id=None):
        seen.append(os.path.exists(pdf_path))  # the pipeline must still find its input

    job_queue_ingest = job_queue.ingest_document
    job_queue.ingest_document = check_file_still_there
    try:
        source_id = _new_source(db)
        db.run(enqueue_ingest_job(source_id, None, "document",
                                  {"pdf_path": str(pdf), "filename": "upload.pdf"}))
        db.run(_run_worker_briefly())
    finally:
        job_queue.ingest_document = job_queue_ingest
    assert seen == [True]
    assert not pdf.exists()


# -- leases: heartbeat, stale requeue, graceful release ------------------------


def _job_row(db, job_id):
    return db.run(Database.fetchrow(
        "SELECT status, attempts, heartbeat_at FROM ingest_jobs WHERE id = $1", job_id))


def test_a_job_with_a_fresh_heartbeat_is_never_requeued(db):
    # The case the lease exists for: the API (or another worker) restarting
    # while a separate worker is mid-job must not hand that job out twice.
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(claim_next_ingest_job())
    assert db.run(requeue_stuck_ingest_jobs(job_queue.STALE_AFTER_S)) == 0
    assert _job_row(db, job_id)["status"] == "running"


def test_a_job_whose_heartbeat_went_stale_is_requeued(db):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(claim_next_ingest_job())
    db.run(Database.execute(
        "UPDATE ingest_jobs SET heartbeat_at = NOW() - interval '10 minutes' WHERE id = $1", job_id))
    assert db.run(requeue_stuck_ingest_jobs(job_queue.STALE_AFTER_S)) == 1
    row = _job_row(db, job_id)
    assert row["status"] == "pending" and row["heartbeat_at"] is None


def test_the_worker_picks_up_a_job_abandoned_by_a_dead_worker(db, fast_pipelines):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))
    db.run(claim_next_ingest_job())  # "another worker" claims it, then dies
    db.run(Database.execute(
        "UPDATE ingest_jobs SET heartbeat_at = NOW() - interval '10 minutes' WHERE id = $1", job_id))

    db.run(_run_worker_briefly())

    assert len(fast_pipelines["document"]) == 1
    row = _job_row(db, job_id)
    assert row["status"] == "done" and row["attempts"] == 2


@pytest.fixture
def slow_pipeline(monkeypatch):
    """A document pipeline that takes a while, to observe a job mid-flight."""
    started = asyncio.Event()

    async def slow(source_id, pdf_path, filename, user_id=None):
        started.set()
        await asyncio.sleep(5)

    monkeypatch.setattr(job_queue, "ingest_document", slow)
    monkeypatch.setattr(job_queue, "POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(job_queue, "clear_quietly", lambda *a: asyncio.sleep(0))
    return started


def test_the_heartbeat_keeps_a_long_job_s_lease_fresh(db, slow_pipeline, monkeypatch):
    monkeypatch.setattr(job_queue, "HEARTBEAT_INTERVAL_S", 0.2)
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))

    async def go():
        job_queue.start_worker()
        await slow_pipeline.wait()
        first = (await Database.fetchrow("SELECT heartbeat_at FROM ingest_jobs WHERE id = $1", job_id))[0]
        await asyncio.sleep(0.7)
        later = (await Database.fetchrow("SELECT heartbeat_at FROM ingest_jobs WHERE id = $1", job_id))[0]
        await job_queue.stop_worker()
        return first, later

    first, later = db.run(go())
    assert later > first


def test_graceful_stop_releases_the_job_without_charging_an_attempt(db, slow_pipeline):
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))

    async def go():
        job_queue.start_worker()
        await slow_pipeline.wait()          # mid-job
        await job_queue.stop_worker()       # SIGTERM during a deploy

    db.run(go())
    row = _job_row(db, job_id)
    assert row["status"] == "pending"       # back in the queue immediately, no lease wait
    assert row["attempts"] == 0             # a deploy isn't a crash


def test_every_log_line_of_a_job_carries_its_job_and_source_ids(db, fast_pipelines, monkeypatch):
    """bind() in the worker loop tags lines from the pipeline AND the auto-eval."""
    import logging

    from core.logging_setup import current_context

    seen = []
    pipeline_log = logging.getLogger("core.document_pipeline")

    async def pipeline(source_id, pdf_path, filename, user_id=None):
        pipeline_log.info("chunking")
        seen.append(("pipeline", current_context()))
        from db.postgres import update_source_status
        await update_source_status(source_id, status="ready")

    async def evaluate(source_id):
        seen.append(("eval", current_context()))

    monkeypatch.setattr(job_queue, "ingest_document", pipeline)
    monkeypatch.setattr(job_queue, "evaluate_source", evaluate)
    source_id = _new_source(db)
    job_id = db.run(enqueue_ingest_job(source_id, None, "document", {"pdf_path": "a", "filename": "a"}))

    db.run(_run_worker_briefly())

    assert [where for where, _ in seen] == ["pipeline", "eval"]
    for _, ctx in seen:
        assert ctx == {"job_id": str(job_id), "source_id": str(source_id)}
    assert current_context() == {}  # nothing left bound after the job
