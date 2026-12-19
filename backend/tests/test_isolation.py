"""Source isolation on real data: searching one source never returns another's chunks."""
from core.bm25_index import bm25_search
from core.hybrid_search import hybrid_search
from core.rag_engine import hydrate_contexts, retrieve


def sids(chunks):
    return {str(c.get("payload", {}).get("source_id") or c.get("source_id")) for c in chunks}


def test_ingest_produced_chunks(live):
    res = live.run(hybrid_search("zorblax enzymes photosynthesis", source_id=live.a))
    assert res, "no chunks retrieved"
    assert any("zorblax" in (c.get("content") or "").lower() for c in res)


def test_source_filter_isolates_dense_and_sparse(live):
    # Ask source A about source B's topic: nothing from B may come back.
    for q in ("quantum lattice tariff percent", "zorblax"):
        assert sids(live.run(hybrid_search(q, source_id=live.a))) <= {str(live.a)}
        assert sids(live.run(hybrid_search(q, source_id=live.b))) <= {str(live.b)}
        assert sids(live.run(bm25_search(q, source_id=live.a))) <= {str(live.a)}


def test_global_search_spans_sources(live):
    res = live.run(hybrid_search("zorblax enzymes and quantum lattice tariffs"))
    assert {str(live.a), str(live.b)} <= sids(res)


def test_parent_hydration_keeps_page_numbers(live):
    res = live.run(hydrate_contexts(live.run(hybrid_search("lattice exemption kilograms", source_id=live.b))))
    top = res[0]
    assert "200 kilograms" in top["content"]
    assert top["payload"]["page_number"] in (1, 2)


def test_global_search_scoped_to_a_user_never_sees_ownerless_sources(live):
    """live.a / live.b are ingested without an owner (user_id=NULL in Postgres,
    no "user_id" key in the Qdrant payload). A brand-new real user, who owns
    nothing, must see nothing from them -- this is the cross-tenant leak that
    making global chat user_id-scoped closes (previously source_id=None, with
    no owner filter at all, searched the entire collection)."""
    import uuid

    from db.postgres import create_user

    lonely_user = live.run(create_user(f"isolated-{uuid.uuid4().hex[:8]}@example.com", "not-a-real-hash"))

    res = live.run(hybrid_search("zorblax enzymes and quantum lattice tariffs", user_id=lonely_user))
    assert sids(res) == set()

    res = live.run(bm25_search("zorblax enzymes photosynthesis", user_id=lonely_user))
    assert res == []

    chunks = live.run(retrieve(
        "zorblax enzymes and quantum lattice tariffs",
        user_id=lonely_user, use_multi_query=False, use_hyde=False,
    ))
    assert chunks == []
