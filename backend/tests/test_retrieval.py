import asyncio

import pytest

from core import bm25_index, rag_engine
from core.hybrid_search import reciprocal_rank_fusion


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _gate_passes(monkeypatch):
    """The fusion tests below aren't about the off-topic gate: let every
    question through without touching the embedder or Qdrant."""
    async def high(question, source_id=None, user_id=None):
        return 0.9

    monkeypatch.setattr(rag_engine, "top_dense_score", high)


def chunk(cid):
    return {"id": cid, "payload": {"source_id": "s1"}, "content": f"text {cid}"}


def test_rrf_rewards_agreement_across_lists():
    fused = reciprocal_rank_fusion([[chunk("a"), chunk("b")], [chunk("b"), chunk("c")]])
    assert [c["id"] for c in fused][0] == "b"
    assert {c["id"] for c in fused} == {"a", "b", "c"}


def test_retrieve_fuses_variant_lists(monkeypatch):
    lists = {
        "q": [chunk("a"), chunk("b"), chunk("c")],
        "r1": [chunk("b"), chunk("d")],
        "hyde": [chunk("b"), chunk("a")],
    }

    async def fake_search(q, source_id=None, user_id=None):
        return lists[q]

    async def fake_mq(q):
        return ["r1"]

    async def fake_hyde(q):
        return "hyde"

    monkeypatch.setattr(rag_engine, "hybrid_search", fake_search)
    monkeypatch.setattr(rag_engine, "generate_multi_queries", fake_mq)
    monkeypatch.setattr(rag_engine, "generate_hyde", fake_hyde)
    out = run(rag_engine.retrieve("q"))
    ids = [c["id"] for c in out]
    assert ids[0] == "b"                       # appears in all three lists
    assert len(ids) == len(set(ids))           # deduped
    assert set(ids) == {"a", "b", "c", "d"}


def test_retrieve_records_failed_expansions(monkeypatch):
    async def fake_search(q, source_id=None, user_id=None):
        return [chunk("a")]

    async def failed(q):
        return None

    monkeypatch.setattr(rag_engine, "hybrid_search", fake_search)
    monkeypatch.setattr(rag_engine, "generate_multi_queries", failed)
    monkeypatch.setattr(rag_engine, "generate_hyde", failed)
    diag = {}
    out = run(rag_engine.retrieve("q", diagnostics=diag))
    assert [c["id"] for c in out] == ["a"]
    assert sorted(diag["degraded"]) == ["hyde", "multi_query"]


def test_retrieve_passes_source_filter(monkeypatch):
    seen = []

    async def fake_search(q, source_id=None, user_id=None):
        seen.append(source_id)
        return []

    monkeypatch.setattr(rag_engine, "hybrid_search", fake_search)
    run(rag_engine.retrieve("q", source_id="SRC", use_multi_query=False, use_hyde=False))
    assert seen == ["SRC"]


def test_retrieve_raises_if_main_query_search_fails(monkeypatch):
    async def boom(q, source_id=None, user_id=None):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(rag_engine, "hybrid_search", boom)
    with pytest.raises(RuntimeError):
        run(rag_engine.retrieve("q", use_multi_query=False, use_hyde=False))


def test_bm25_cache_rebuilds_only_when_corpus_changes(monkeypatch):
    state = {"fp": (2, 7), "fetches": 0}
    rows = [
        {"chunk_id": "c1", "content": "retrieval augmented generation", "source_id": "s1"},
        {"chunk_id": "c2", "content": "cooking pasta at home", "source_id": "s1"},
        {"chunk_id": "x1", "content": "weather report for monday", "source_id": "s1"},
        {"chunk_id": "x2", "content": "football match highlights", "source_id": "s1"},
        {"chunk_id": "x3", "content": "stock market summary", "source_id": "s1"},
    ]

    async def fp(source_id=None, user_id=None):
        return state["fp"]

    async def corpus(source_id=None, user_id=None):
        state["fetches"] += 1
        return rows

    monkeypatch.setattr(bm25_index, "fetch_bm25_fingerprint", fp)
    monkeypatch.setattr(bm25_index, "fetch_bm25_corpus", corpus)
    bm25_index.clear_cache()

    r1 = run(bm25_index.bm25_search("retrieval generation", "s1"))
    r2 = run(bm25_index.bm25_search("pasta", "s1"))
    assert r1[0]["chunk_id"] == "c1" and r2[0]["chunk_id"] == "c2"
    assert state["fetches"] == 1               # second search used the cache

    state["fp"] = (3, 9)                       # a source was ingested
    rows.append({"chunk_id": "c3", "content": "pasta sauce recipe", "source_id": "s1"})
    run(bm25_index.bm25_search("pasta", "s1"))
    assert state["fetches"] == 2               # rebuilt after the change


# -- off-topic relevance gate ------------------------------------------------------


@pytest.fixture
def expansions(monkeypatch):
    calls = []

    async def fake_mq(q):
        calls.append("multi_query")
        return ["r1"]

    async def fake_hyde(q):
        calls.append("hyde")
        return "hyde"

    async def fake_search(q, source_id=None, user_id=None):
        calls.append(f"search:{q}")
        return [chunk("a")]

    monkeypatch.setattr(rag_engine, "generate_multi_queries", fake_mq)
    monkeypatch.setattr(rag_engine, "generate_hyde", fake_hyde)
    monkeypatch.setattr(rag_engine, "hybrid_search", fake_search)
    monkeypatch.setattr(rag_engine.settings, "RELEVANCE_MIN_SCORE", 0.15)
    return calls


def _score(monkeypatch, value, seen=None):
    async def fake_top(question, source_id=None, user_id=None):
        if seen is not None:
            seen.append((source_id, user_id))
        return value

    monkeypatch.setattr(rag_engine, "top_dense_score", fake_top)


def test_off_topic_question_returns_nothing_and_makes_no_llm_calls(monkeypatch, expansions):
    _score(monkeypatch, 0.07)
    diag = {}
    assert run(rag_engine.retrieve("how do I boil pasta?", diagnostics=diag)) == []
    assert expansions == []                      # no multi-query, no HyDE, no search
    assert diag["below_relevance_threshold"] == 0.07


def test_on_topic_question_runs_the_full_pipeline(monkeypatch, expansions):
    _score(monkeypatch, 0.21)                    # just above the gate, like the weakest pilot question
    out = run(rag_engine.retrieve("q"))
    assert [c["id"] for c in out] == ["a"]
    assert "multi_query" in expansions and "hyde" in expansions


def test_gate_checks_within_the_same_source_and_user_scope(monkeypatch, expansions):
    seen = []
    _score(monkeypatch, 0.5, seen)
    run(rag_engine.retrieve("q", source_id="SRC", user_id="U1"))
    assert seen == [("SRC", "U1")]


def test_gate_can_be_disabled(monkeypatch, expansions):
    _score(monkeypatch, 0.0)
    monkeypatch.setattr(rag_engine.settings, "RELEVANCE_MIN_SCORE", 0)
    assert [c["id"] for c in run(rag_engine.retrieve("q"))] == ["a"]
