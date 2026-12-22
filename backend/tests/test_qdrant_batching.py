"""A large document must reach Qdrant in batches: one request over 32 MB is rejected."""
import asyncio

from db import qdrant
from db.qdrant import QdrantStore


class _FakeClient:
    def __init__(self):
        self.batches = []

    async def upsert(self, collection_name, points):
        self.batches.append(len(points))


def test_upsert_splits_into_batches(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(QdrantStore, "client", classmethod(lambda cls: fake))
    monkeypatch.setattr(qdrant, "UPSERT_BATCH_SIZE", 100)

    n = 250
    ids = asyncio.run(QdrantStore.upsert([[0.1, 0.2]] * n, [{"i": i} for i in range(n)]))

    assert fake.batches == [100, 100, 50]
    assert len(ids) == n and len(set(ids)) == n
