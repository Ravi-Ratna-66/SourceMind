-- 0001 baseline: the whole SourceMind schema as of the switch to migrations.
--
-- Applied automatically by db/migrations.py on backend startup. Written to be
-- idempotent (IF NOT EXISTS everywhere) so databases created earlier from
-- scripts/init_db.sql -- including ones that predate a later column -- converge
-- on this schema instead of failing. NEVER edit this file once it has shipped:
-- add a new numbered migration instead (the runner refuses an edited one).

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Users: account owning a private set of sources
CREATE TABLE IF NOT EXISTS users (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Sources: every ingested document/video. user_id is nullable so ownerless
-- (e.g. pre-auth or internal/MCP-created) sources stay valid; they're simply
-- invisible to every normal user, since "user_id = $1" never matches NULL.
CREATE TABLE IF NOT EXISTS sources (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       UUID REFERENCES users(id) ON DELETE CASCADE,
    source_type   VARCHAR(10) NOT NULL CHECK (source_type IN ('document', 'video')),
    title         TEXT NOT NULL,
    filename      TEXT,
    youtube_url   TEXT,
    page_count    INTEGER,
    duration_s    INTEGER,
    status        VARCHAR(20) DEFAULT 'processing',
    error_message TEXT,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Databases created before multi-user auth have no user_id column yet.
ALTER TABLE sources ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES users(id) ON DELETE CASCADE;

CREATE INDEX IF NOT EXISTS idx_sources_status ON sources(status);
CREATE INDEX IF NOT EXISTS idx_sources_user ON sources(user_id);

-- Parent chunks: large context for document RAG
CREATE TABLE IF NOT EXISTS parent_chunks (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id     UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    content       TEXT NOT NULL,
    page_start    INTEGER,
    page_end      INTEGER,
    chunk_index   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_parent_source ON parent_chunks(source_id);

-- BM25 index: sparse text per child chunk for hybrid search
CREATE TABLE IF NOT EXISTS bm25_index (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id     UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    chunk_id      TEXT NOT NULL,
    content       TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bm25_source ON bm25_index(source_id);
CREATE INDEX IF NOT EXISTS idx_bm25_chunk_id ON bm25_index(chunk_id);

-- Eval results: RAGAS scores per source
CREATE TABLE IF NOT EXISTS eval_results (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id           UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    faithfulness        FLOAT,
    answer_relevancy    FLOAT,
    context_recall      FLOAT,
    context_precision   FLOAT,
    overall_score       FLOAT,
    eval_questions      JSONB,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_source ON eval_results(source_id);

-- Ingestion jobs: a durable queue so an in-flight ingestion survives a server
-- restart. Claimed with `FOR UPDATE SKIP LOCKED` (see core/job_queue.py) --
-- one worker only, so a row stuck in 'running' always means a crashed
-- previous process, and is requeued rather than failed on the next startup.
CREATE TABLE IF NOT EXISTS ingest_jobs (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id   UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    user_id     UUID REFERENCES users(id) ON DELETE CASCADE,
    job_type    VARCHAR(20) NOT NULL CHECK (job_type IN ('document', 'video', 'video_file')),
    payload     JSONB NOT NULL,
    status      VARCHAR(20) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'done', 'failed')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ingest_jobs_status ON ingest_jobs(status);

-- Daily usage counters for per-user and global quotas (core/quota.py).
-- One row per user per UTC day per bucket ('chat', 'ingest', 'evaluate').
CREATE TABLE IF NOT EXISTS usage_daily (
    user_id  UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    day      DATE NOT NULL,
    bucket   VARCHAR(20) NOT NULL,
    count    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day, bucket)
);

CREATE INDEX IF NOT EXISTS idx_usage_daily_day_bucket ON usage_daily(day, bucket);

-- Chat history: per-source conversation memory
CREATE TABLE IF NOT EXISTS chat_history (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id   UUID REFERENCES sources(id) ON DELETE CASCADE,
    role        VARCHAR(10) NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_source ON chat_history(source_id);
