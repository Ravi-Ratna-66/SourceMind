"""Async PostgreSQL connection pool using asyncpg."""
from __future__ import annotations

import asyncpg
import json
import math
from typing import Any, Optional
from uuid import UUID

from config import settings


def _asyncpg_dsn() -> str:
    """Convert SQLAlchemy-style URL to asyncpg-compatible DSN."""
    url = settings.DATABASE_URL
    if url.startswith("postgresql+asyncpg://"):
        return url.replace("postgresql+asyncpg://", "postgresql://", 1)
    return url


class Database:
    _pool: Optional[asyncpg.Pool] = None

    @classmethod
    async def connect(cls) -> None:
        if cls._pool is None:
            cls._pool = await asyncpg.create_pool(
                dsn=_asyncpg_dsn(),
                min_size=2,
                max_size=10,
                command_timeout=60,
            )

    @classmethod
    async def disconnect(cls) -> None:
        if cls._pool is not None:
            await cls._pool.close()
            cls._pool = None

    @classmethod
    def pool(cls) -> asyncpg.Pool:
        if cls._pool is None:
            raise RuntimeError("Database not initialized. Call Database.connect() first.")
        return cls._pool

    @classmethod
    async def fetch(cls, query: str, *args) -> list[asyncpg.Record]:
        async with cls.pool().acquire() as conn:
            return await conn.fetch(query, *args)

    @classmethod
    async def fetchrow(cls, query: str, *args) -> Optional[asyncpg.Record]:
        async with cls.pool().acquire() as conn:
            return await conn.fetchrow(query, *args)

    @classmethod
    async def execute(cls, query: str, *args) -> str:
        async with cls.pool().acquire() as conn:
            return await conn.execute(query, *args)

    @classmethod
    async def executemany(cls, query: str, args: list[tuple]) -> None:
        async with cls.pool().acquire() as conn:
            await conn.executemany(query, args)


# -- Users ------------------------------------------------------------------

async def create_user(email: str, password_hash: str) -> UUID:
    row = await Database.fetchrow(
        "INSERT INTO users (email, password_hash) VALUES ($1, $2) RETURNING id",
        email, password_hash,
    )
    return row["id"]


async def get_user_by_email(email: str) -> Optional[dict[str, Any]]:
    row = await Database.fetchrow("SELECT * FROM users WHERE email = $1", email)
    return dict(row) if row else None


async def get_user_by_id(user_id: UUID) -> Optional[dict[str, Any]]:
    row = await Database.fetchrow("SELECT * FROM users WHERE id = $1", user_id)
    return dict(row) if row else None


# -- Daily usage quotas (core/quota.py) -------------------------------------

_TODAY_UTC = "(now() AT TIME ZONE 'utc')::date"


async def increment_daily_usage(user_id: UUID, bucket: str, limit: int) -> Optional[int]:
    """Atomically count one use of `bucket` for today (UTC), unless the user is
    already at `limit`. Returns the new count, or None if the limit was hit.

    One statement, so two concurrent requests can't both slip past the limit:
    the ON CONFLICT update only fires while count < limit, and RETURNING yields
    no row when it doesn't.
    """
    row = await Database.fetchrow(
        f"""
        INSERT INTO usage_daily (user_id, day, bucket, count)
        VALUES ($1, {_TODAY_UTC}, $2, 1)
        ON CONFLICT (user_id, day, bucket)
            DO UPDATE SET count = usage_daily.count + 1
            WHERE usage_daily.count < $3
        RETURNING count
        """,
        user_id, bucket, limit,
    )
    return row["count"] if row else None


async def get_global_daily_usage(bucket: str) -> int:
    """Today's (UTC) total use of `bucket` across every user."""
    row = await Database.fetchrow(
        f"SELECT COALESCE(SUM(count), 0) AS total FROM usage_daily "
        f"WHERE day = {_TODAY_UTC} AND bucket = $1",
        bucket,
    )
    return int(row["total"])


async def get_user_daily_usage(user_id: UUID) -> dict[str, int]:
    """Today's (UTC) count per bucket for one user."""
    rows = await Database.fetch(
        f"SELECT bucket, count FROM usage_daily WHERE user_id = $1 AND day = {_TODAY_UTC}",
        user_id,
    )
    return {r["bucket"]: r["count"] for r in rows}


# -- Convenience helpers ---------------------------------------------------

async def create_source(
    source_type: str,
    title: str,
    filename: str | None = None,
    youtube_url: str | None = None,
    user_id: UUID | None = None,
) -> UUID:
    row = await Database.fetchrow(
        """
        INSERT INTO sources (source_type, title, filename, youtube_url, status, user_id)
        VALUES ($1, $2, $3, $4, 'processing', $5)
        RETURNING id
        """,
        source_type, title, filename, youtube_url, user_id,
    )
    return row["id"]


async def update_source_status(
    source_id: UUID,
    status: str,
    error_message: str | None = None,
    page_count: int | None = None,
    duration_s: int | None = None,
    title: str | None = None,
) -> None:
    await Database.execute(
        """
        UPDATE sources
        SET status = $2,
            error_message = COALESCE($3, error_message),
            page_count = COALESCE($4, page_count),
            duration_s = COALESCE($5, duration_s),
            title = COALESCE($6, title)
        WHERE id = $1
        """,
        source_id, status, error_message, page_count, duration_s, title,
    )


async def enqueue_ingest_job(
    source_id: UUID, user_id: UUID | None, job_type: str, payload: dict[str, Any],
) -> UUID:
    row = await Database.fetchrow(
        """
        INSERT INTO ingest_jobs (source_id, user_id, job_type, payload)
        VALUES ($1, $2, $3, $4::jsonb)
        RETURNING id
        """,
        source_id, user_id, job_type, json.dumps(payload),
    )
    return row["id"]


async def claim_next_ingest_job() -> Optional[dict[str, Any]]:
    """Atomically pick the oldest pending job and mark it 'running', skipping
    rows any other worker already has locked. Safe to call concurrently."""
    row = await Database.fetchrow(
        """
        UPDATE ingest_jobs
        SET status = 'running', attempts = attempts + 1, heartbeat_at = NOW(), updated_at = NOW()
        WHERE id = (
            SELECT id FROM ingest_jobs
            WHERE status = 'pending'
            ORDER BY created_at
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING *
        """
    )
    if not row:
        return None
    d = dict(row)
    if isinstance(d.get("payload"), str):
        d["payload"] = json.loads(d["payload"])
    return d


async def complete_ingest_job(job_id: UUID) -> None:
    await Database.execute(
        "UPDATE ingest_jobs SET status = 'done', updated_at = NOW() WHERE id = $1", job_id,
    )


async def fail_ingest_job(job_id: UUID, error: str) -> None:
    await Database.execute(
        "UPDATE ingest_jobs SET status = 'failed', error = $2, updated_at = NOW() WHERE id = $1",
        job_id, error,
    )


async def heartbeat_ingest_job(job_id: UUID) -> None:
    """Renew a running job's lease (see core/job_queue.py)."""
    await Database.execute(
        "UPDATE ingest_jobs SET heartbeat_at = NOW() WHERE id = $1 AND status = 'running'", job_id,
    )


async def release_ingest_job(job_id: UUID) -> None:
    """Hand a running job back to the queue on a graceful shutdown. Not a
    crash, so the attempt it was charged on claim is given back."""
    await Database.execute(
        """
        UPDATE ingest_jobs
        SET status = 'pending', attempts = GREATEST(attempts - 1, 0), heartbeat_at = NULL, updated_at = NOW()
        WHERE id = $1 AND status = 'running'
        """,
        job_id,
    )


async def requeue_stuck_ingest_jobs(stale_after_s: float) -> int:
    """Put 'running' jobs whose worker has stopped heartbeating back in the
    queue: their worker died mid-job (crash, OOM kill, lost machine). A job
    whose heartbeat is fresh is left alone -- some worker is still on it.
    Safe to call from any number of processes, at any time."""
    res = await Database.execute(
        """
        UPDATE ingest_jobs SET status = 'pending', heartbeat_at = NULL, updated_at = NOW()
        WHERE status = 'running'
          AND (heartbeat_at IS NULL OR heartbeat_at < NOW() - make_interval(secs => $1))
        """,
        float(stale_after_s),
    )
    try:
        return int(res.split()[-1])
    except (ValueError, IndexError):
        return 0


async def get_source(source_id: UUID, user_id: UUID | None = None) -> Optional[dict[str, Any]]:
    """`user_id=None` (MCP / internal tooling) looks up any source; a real
    user_id scopes the lookup to that owner, returning None (a 404 to the
    caller) rather than leaking whether another user's source exists."""
    if user_id is None:
        row = await Database.fetchrow("SELECT * FROM sources WHERE id = $1", source_id)
    else:
        row = await Database.fetchrow(
            "SELECT * FROM sources WHERE id = $1 AND user_id = $2", source_id, user_id,
        )
    return dict(row) if row else None


async def list_sources(user_id: UUID | None = None) -> list[dict[str, Any]]:
    import math
    where = "" if user_id is None else "WHERE s.user_id = $1"
    args = () if user_id is None else (user_id,)
    rows = await Database.fetch(
        f"""
        SELECT s.*, e.overall_score AS eval_score
        FROM sources s
        -- latest evaluation only: re-running an eval adds a row, and a plain join
        -- listed the source once per evaluation
        LEFT JOIN LATERAL (
            SELECT overall_score FROM eval_results
            WHERE source_id = s.id ORDER BY created_at DESC LIMIT 1
        ) e ON TRUE
        {where}
        ORDER BY s.created_at DESC
        """,
        *args,
    )
    result = []
    for r in rows:
        d = dict(r)
        score = d.get("eval_score")
        if score is not None and isinstance(score, float) and math.isnan(score):
            d["eval_score"] = None
        result.append(d)
    return result


async def delete_source(source_id: UUID, user_id: UUID | None = None) -> None:
    """Cascade deletes parent_chunks, bm25_index, eval_results, chat_history.
    `user_id=None` (MCP / internal tooling) deletes unconditionally; a real
    user_id restricts the delete to that owner's own row."""
    if user_id is None:
        await Database.execute("DELETE FROM sources WHERE id = $1", source_id)
    else:
        await Database.execute(
            "DELETE FROM sources WHERE id = $1 AND user_id = $2", source_id, user_id,
        )


async def delete_source_chunks(source_id: UUID) -> None:
    """Remove a source's parent chunks and BM25 rows (not the source itself),
    in one transaction. See core/source_index.py."""
    async with Database.pool().acquire() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM bm25_index WHERE source_id = $1", source_id)
            await conn.execute("DELETE FROM parent_chunks WHERE source_id = $1", source_id)


async def insert_parent_chunks(source_id: UUID, parents: list[dict[str, Any]]) -> dict[int, UUID]:
    """
    Inserts parent chunks. Returns mapping from chunk_index -> parent UUID.
    `parents` items: { content, page_start, page_end, chunk_index }
    """
    if not parents:
        return {}
    rows = await Database.fetch(
        """
        INSERT INTO parent_chunks (source_id, content, page_start, page_end, chunk_index)
        SELECT $1, unnest($2::text[]), unnest($3::int[]), unnest($4::int[]), unnest($5::int[])
        RETURNING id, chunk_index
        """,
        source_id,
        [p["content"] for p in parents],
        [p.get("page_start") for p in parents],
        [p.get("page_end") for p in parents],
        [p["chunk_index"] for p in parents],
    )
    return {r["chunk_index"]: r["id"] for r in rows}


async def fetch_parent_chunks(parent_ids: list[UUID]) -> dict[UUID, dict[str, Any]]:
    if not parent_ids:
        return {}
    rows = await Database.fetch(
        "SELECT * FROM parent_chunks WHERE id = ANY($1::uuid[])",
        parent_ids,
    )
    return {r["id"]: dict(r) for r in rows}


async def insert_bm25_rows(source_id: UUID, rows: list[dict[str, Any]]) -> None:
    """rows items: { chunk_id, content, chunk_index }"""
    if not rows:
        return
    await Database.executemany(
        """
        INSERT INTO bm25_index (source_id, chunk_id, content, chunk_index)
        VALUES ($1, $2, $3, $4)
        """,
        [(source_id, r["chunk_id"], r["content"], r["chunk_index"]) for r in rows],
    )


def _bm25_scope(source_id: UUID | None, user_id: UUID | None) -> tuple[str, tuple]:
    """Shared WHERE-clause builder for the BM25 corpus/fingerprint queries.
    bm25_index has no user_id column (every row is only ever looked up
    through its source), so scoping by owner joins against sources."""
    if source_id is not None and user_id is not None:
        return "JOIN sources s ON s.id = b.source_id WHERE b.source_id = $1 AND s.user_id = $2", (source_id, user_id)
    if source_id is not None:
        return "WHERE b.source_id = $1", (source_id,)
    if user_id is not None:
        return "JOIN sources s ON s.id = b.source_id WHERE s.user_id = $1", (user_id,)
    return "", ()


async def fetch_bm25_corpus(
    source_id: UUID | None = None, user_id: UUID | None = None,
) -> list[dict[str, Any]]:
    """Pull the BM25 corpus. `user_id=None` (MCP / internal tooling, or when
    `source_id` already pins a single owned source) applies no owner filter;
    a real user_id scopes an otherwise-global (`source_id=None`) search to
    that user's own sources."""
    clause, args = _bm25_scope(source_id, user_id)
    rows = await Database.fetch(
        f"SELECT b.chunk_id, b.content, b.source_id FROM bm25_index b {clause}", *args,
    )
    return [dict(r) for r in rows]


async def fetch_bm25_fingerprint(
    source_id: UUID | None = None, user_id: UUID | None = None,
) -> tuple[int, int]:
    """Cheap (count, checksum) of the BM25 corpus, used to detect a stale cached index.
    Changes whenever rows are added or removed (ingest / delete), in any process."""
    clause, args = _bm25_scope(source_id, user_id)
    row = await Database.fetchrow(
        "SELECT count(*) AS n, coalesce(sum(hashtext(b.chunk_id)::bigint), 0) AS h "
        f"FROM bm25_index b {clause}",
        *args,
    )
    return int(row["n"]), int(row["h"])


async def insert_eval_result(source_id: UUID, result: dict[str, Any]) -> None:
    def safe(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return v

    await Database.execute(
        """
        INSERT INTO eval_results
            (source_id, faithfulness, answer_relevancy, context_recall,
             context_precision, overall_score, eval_questions)
        VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
        """,
        source_id,
        safe(result.get("faithfulness")),
        safe(result.get("answer_relevancy")),
        safe(result.get("context_recall")),
        safe(result.get("context_precision")),
        safe(result.get("overall_score")),
        json.dumps(result.get("eval_questions", [])),
    )


async def get_eval_result(source_id: UUID) -> Optional[dict[str, Any]]:
    row = await Database.fetchrow(
        "SELECT * FROM eval_results WHERE source_id = $1 ORDER BY created_at DESC LIMIT 1",
        source_id,
    )
    if not row:
        return None
    d = dict(row)
    if isinstance(d.get("eval_questions"), str):
        d["eval_questions"] = json.loads(d["eval_questions"])
    return d


async def insert_chat_message(source_id: UUID | None, role: str, content: str) -> None:
    await Database.execute(
        "INSERT INTO chat_history (source_id, role, content) VALUES ($1, $2, $3)",
        source_id, role, content,
    )
