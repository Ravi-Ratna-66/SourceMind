-- 0002: a lease (heartbeat) on running ingestion jobs.
--
-- Until now "status = 'running' at startup" meant "the previous process died
-- mid-job", because the only worker lived inside the API process. With the
-- worker in its own container that's no longer true: restarting the API must
-- not requeue a job another process is still working on. A running job's
-- worker now refreshes heartbeat_at every ~30s; only jobs whose heartbeat
-- has gone stale are requeued (core/job_queue.py).
ALTER TABLE ingest_jobs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_ingest_jobs_running_heartbeat
    ON ingest_jobs(heartbeat_at) WHERE status = 'running';
