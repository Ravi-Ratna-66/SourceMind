"""Re-running ingestion for the same source must not duplicate its content,
and a failure part-way must not leave orphaned chunks behind. Runs the REAL
document pipeline against the isolated test Postgres + Qdrant (conftest's
`live` fixture; skips if Docker isn't running).
"""
from __future__ import annotations

import pytest
from qdrant_client.http import models as qm

from config import settings
from core import document_pipeline
from db.postgres import Database, get_source
from db.qdrant import QdrantStore
from tests.conftest import DOC_A, _make_pdf


async def _counts(source_id) -> dict[str, int]:
    parents = await Database.fetchrow(
        "SELECT count(*) AS n FROM parent_chunks WHERE source_id = $1", source_id)
    bm25 = await Database.fetchrow(
        "SELECT count(*) AS n FROM bm25_index WHERE source_id = $1", source_id)
    points = await QdrantStore.client().count(
        collection_name=settings.QDRANT_COLLECTION,
        count_filter=qm.Filter(must=[qm.FieldCondition(
            key="source_id", match=qm.MatchValue(value=str(source_id)))]),
        exact=True,
    )
    return {"parents": parents["n"], "bm25": bm25["n"], "points": points.count}


def _reingest(live, tmp_path, name: str) -> None:
    # The pipeline deletes its input file when done, so each run needs a fresh copy.
    pdf = tmp_path / name
    _make_pdf(pdf, DOC_A)
    live.run(document_pipeline.ingest_document(live.a, str(pdf), "doc_a.pdf"))


def test_reingesting_a_source_replaces_its_chunks_instead_of_duplicating(live, tmp_path):
    before = live.run(_counts(live.a))
    assert before["parents"] > 0 and before["bm25"] == before["points"] > 0

    _reingest(live, tmp_path, "again.pdf")   # e.g. the job requeued after a crash
    _reingest(live, tmp_path, "again2.pdf")

    assert live.run(_counts(live.a)) == before
    assert live.run(get_source(live.a))["status"] == "ready"


def test_a_failure_part_way_leaves_no_orphaned_chunks(live, tmp_path, monkeypatch):
    async def boom(*a, **kw):
        raise RuntimeError("bm25 insert failed")

    # Parents and Qdrant points are written before this step -- they must not survive.
    monkeypatch.setattr(document_pipeline, "insert_bm25_rows", boom)
    _reingest(live, tmp_path, "fails.pdf")

    src = live.run(get_source(live.a))
    assert src["status"] == "failed" and "bm25 insert failed" in src["error_message"]
    assert live.run(_counts(live.a)) == {"parents": 0, "bm25": 0, "points": 0}

    # Restore the shared fixture's source for the other live tests.
    monkeypatch.undo()
    _reingest(live, tmp_path, "restore.pdf")
    assert live.run(get_source(live.a))["status"] == "ready"
    assert live.run(_counts(live.a))["points"] > 0


@pytest.fixture(autouse=True)
def _other_source_untouched(live):
    """Clearing one source must never touch another's chunks."""
    before = live.run(_counts(live.b))
    yield
    assert live.run(_counts(live.b)) == before
