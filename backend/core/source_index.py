"""Clearing a source's indexed content, so ingestion can safely run again.

The job queue is at-least-once: a crash after a pipeline has written chunks
but before its job is marked done re-runs the job on restart. Without this,
that re-run would add a second copy of every parent chunk, Qdrant point and
BM25 row -- so every passage would reach the LLM twice. Each pipeline calls
clear_source_index() before writing anything (making a re-run start from a
clean slate) and again when it fails (so a half-finished attempt doesn't
leave orphaned chunks behind a 'failed' source).

Postgres and Qdrant have no shared transaction, so this is two steps. Both
are idempotent, so if one fails, the next attempt simply clears again.
"""
from __future__ import annotations

import logging

from uuid import UUID

from db.postgres import delete_source_chunks
from db.qdrant import QdrantStore

log = logging.getLogger(__name__)


async def clear_source_index(source_id: UUID) -> None:
    await QdrantStore.delete_by_source(source_id)
    await delete_source_chunks(source_id)


async def clear_quietly(source_id: UUID, who: str) -> None:
    """Best-effort cleanup on a failure path: never mask the original error."""
    try:
        await clear_source_index(source_id)
    except Exception as e:
        log.warning(f"cleanup after {who} failure also failed for source_id={source_id}: {e}")
