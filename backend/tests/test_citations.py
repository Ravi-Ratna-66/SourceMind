"""Citation correctness and the insufficient-evidence path, through the real LangGraph."""
import asyncio

from core import agent_router, rag_engine
from core.rag_engine import (
    NOT_FOUND_ANSWER,
    build_citations,
    extract_citation_refs,
    format_context_for_llm,
    validate_citations,
)


def doc_chunk(cid, page, title="Paper A", sid="s1"):
    return {"id": cid, "content": f"content of {cid}",
            "payload": {"source_id": sid, "source_type": "document",
                        "source_title": title, "page_number": page}}


# -- pure functions -----------------------------------------------------------

def test_extract_refs_handles_common_formats():
    assert extract_citation_refs("A [1]. B [2][3]. C [1, 4]. D [5-7].") == [1, 2, 3, 4, 5, 6, 7]
    assert extract_citation_refs("no citations here") == []
    assert extract_citation_refs("year [2019] style [12]") == [2019, 12]  # caller validates range


def test_native_gpt_oss_citations_are_understood():
    # Found in the live Groq run: gpt-oss wrote "29.3 % 【6】" and was wrongly flagged uncited
    assert extract_citation_refs("ChatGPT reaches 29.3 %【6】.") == [6]
    assert extract_citation_refs("See 【2†L4-L9】 and 【3】") == [2, 3]
    assert rag_engine.normalize_citations("A【6】 B【2†L1-L3】") == "A[6] B[2]"
    assert validate_citations("Accuracy is 29.3【6】.", 6)["status"] == "supported"


def test_validate_drops_invented_refs():
    v = validate_citations("Fact one [2]. Fact two [9].", n_chunks=3)
    assert v == {"status": "supported", "valid": [2], "invalid": [9]}


def test_validate_classifies_abstention_and_uncited():
    assert validate_citations(NOT_FOUND_ANSWER, 4)["status"] == "insufficient"
    assert validate_citations("A confident answer with no sources.", 4)["status"] == "uncited"
    assert validate_citations("Only an invented one [7].", 4)["status"] == "uncited"


def test_build_citations_returns_only_cited_in_order():
    chunks = [doc_chunk("a", 1), doc_chunk("b", 5), doc_chunk("c", 9)]
    cards = build_citations(chunks, cited=[3, 1, 8])
    assert [(c["ref"], c["page_number"]) for c in cards] == [(3, 9), (1, 1)]
    assert len(build_citations(chunks)) == 3          # uncited form = full context


def test_context_is_numbered_with_titles_and_pages():
    ctx = format_context_for_llm([doc_chunk("a", 4, "NIST CSF"), doc_chunk("b", 12, "RAGAS")])
    assert "[1] NIST CSF - page 4" in ctx and "[2] RAGAS - page 12" in ctx


# -- full graph with a fake LLM ------------------------------------------------

class FakeChunk:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    async def astream(self, messages):
        for word in self.answer.split(" "):
            yield FakeChunk(word + " ")

    async def ainvoke(self, prompt):
        return FakeChunk("simple")


def collect(monkeypatch, answer, chunks, classify="simple", rewrite=None):
    async def fake_classify(q):
        return classify

    async def fake_retrieve(q, source_id=None, diagnostics=None, **kw):
        return chunks

    async def fake_hydrate(c):
        return c

    async def fake_rewrite_query(q):
        return rewrite

    monkeypatch.setattr(agent_router, "classify_query", fake_classify)
    monkeypatch.setattr(agent_router, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_router, "hydrate_contexts", fake_hydrate)
    # Default: rewrite "fails" (returns None), same as a real LLM miss -- keeps
    # every pre-CRAG test's empty-retrieval behavior unchanged and, crucially,
    # keeps these fake-LLM tests from making a real get_fast_llm() network call.
    monkeypatch.setattr(agent_router, "rewrite_query", fake_rewrite_query)
    calls = {"llm": 0}

    def fake_main_llm(streaming=False):
        calls["llm"] += 1
        return FakeLLM(answer)

    monkeypatch.setattr(rag_engine, "get_main_llm", fake_main_llm)

    async def run():
        return [ev async for ev in agent_router.route_and_stream("q?", "s1", [])]

    events = asyncio.run(run())
    by_type = {}
    for ev in events:
        by_type.setdefault(ev["type"], []).append(ev["value"])
    return events, by_type, calls


def test_graph_emits_only_cited_passages(monkeypatch):
    chunks = [doc_chunk("a", 1), doc_chunk("b", 5), doc_chunk("c", 9)]
    events, ev, _ = collect(monkeypatch, "The answer is X [2]. Also Y [5].", chunks)
    assert len(ev["context"][0]) == 3                         # model saw 3 passages
    assert [c["ref"] for c in ev["citations"][0]] == [2]      # but cited only #2; #5 invented
    assert ev["citations"][0][0]["page_number"] == 5
    assert ev["evidence"][0]["status"] == "supported"
    assert ev["evidence"][0]["invalid_refs"] == [5]
    types = [e["type"] for e in events]
    assert types.index("citations") > max(i for i, t in enumerate(types) if t == "token")
    assert types[-1] == "done" and "error" not in types


def test_graph_abstains_without_llm_when_nothing_retrieved(monkeypatch):
    _, ev, calls = collect(monkeypatch, "should not be used", [])
    assert "".join(ev["token"]).strip() == NOT_FOUND_ANSWER
    assert ev["citations"] == [[]]
    assert ev["evidence"][0]["status"] == "insufficient"
    assert calls["llm"] == 0


def test_crag_retries_once_with_rewritten_query_on_empty_retrieval(monkeypatch):
    good_chunks = [doc_chunk("a", 1)]
    seen_queries = []

    async def fake_classify(q):
        return "simple"

    async def fake_retrieve(q, source_id=None, diagnostics=None, **kw):
        seen_queries.append(q)
        return good_chunks if q == "rewritten query" else []

    async def fake_hydrate(c):
        return c

    async def fake_rewrite_query(q):
        return "rewritten query"

    monkeypatch.setattr(agent_router, "classify_query", fake_classify)
    monkeypatch.setattr(agent_router, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_router, "hydrate_contexts", fake_hydrate)
    monkeypatch.setattr(agent_router, "rewrite_query", fake_rewrite_query)
    monkeypatch.setattr(rag_engine, "get_main_llm", lambda streaming=False: FakeLLM("X [1]."))

    async def run():
        return [ev async for ev in agent_router.route_and_stream("original query", "s1", [])]

    events = asyncio.run(run())
    by_type = {}
    for ev in events:
        by_type.setdefault(ev["type"], []).append(ev["value"])

    assert seen_queries == ["original query", "rewritten query"]
    assert by_type["warning"][0] == {
        "corrective_retry": {"original": "original query", "rewritten": "rewritten query"}
    }
    assert len(by_type["context"][0]) == len(good_chunks)
    assert by_type["evidence"][0]["status"] == "supported"


def test_crag_does_not_retry_when_rewrite_fails(monkeypatch):
    _, ev, calls = collect(monkeypatch, "should not be used", [], rewrite=None)
    assert "".join(ev["token"]).strip() == NOT_FOUND_ANSWER
    assert "warning" not in ev
    assert calls["llm"] == 0


def test_graph_model_refusal_shows_no_citations(monkeypatch):
    _, ev, _ = collect(monkeypatch, NOT_FOUND_ANSWER, [doc_chunk("a", 1)])
    assert ev["citations"] == [[]]
    assert ev["evidence"][0]["status"] == "insufficient"


async def _on_topic(question, source_id=None, user_id=None):
    return 0.9


def test_graph_reports_degraded_retrieval(monkeypatch):
    async def fake_classify(q):
        return "simple"

    async def search(q, source_id=None, user_id=None):
        return [doc_chunk("a", 1)]

    async def failed(q):
        return None

    async def fake_hydrate(c):
        return c

    monkeypatch.setattr(agent_router, "classify_query", fake_classify)
    monkeypatch.setattr(agent_router, "hydrate_contexts", fake_hydrate)
    monkeypatch.setattr(rag_engine, "hybrid_search", search)
    monkeypatch.setattr(rag_engine, "generate_multi_queries", failed)
    monkeypatch.setattr(rag_engine, "generate_hyde", failed)
    monkeypatch.setattr(rag_engine, "top_dense_score", _on_topic)
    monkeypatch.setattr(rag_engine, "get_main_llm", lambda streaming=False: FakeLLM("X [1]."))

    async def run():
        return [ev async for ev in agent_router.route_and_stream("q?", "s1", [])]

    events = asyncio.run(run())
    warnings = [e["value"] for e in events if e["type"] == "warning"]
    assert warnings and sorted(warnings[0]["degraded"]) == ["hyde", "multi_query"]


def test_off_topic_question_gets_not_found_after_one_rewrite_without_the_main_model(monkeypatch):
    """The relevance gate end to end through the graph: the gate empties
    retrieval, the CRAG retry rewrites once (and is gated again), and the
    answer is NOT_FOUND with no expansion calls and no main-model call."""
    calls = []

    async def fake_classify(q):
        return "simple"

    async def low(question, source_id=None, user_id=None):
        calls.append(f"gate:{question}")
        return 0.05

    async def fake_rewrite(q):
        calls.append("rewrite")
        return "how to cook pasta"

    async def must_not_run(*a, **kw):
        raise AssertionError("expansion/search must not run for an off-topic question")

    def no_main_llm(streaming=False):
        raise AssertionError("the main model must not be called")

    monkeypatch.setattr(agent_router, "classify_query", fake_classify)
    monkeypatch.setattr(agent_router, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(rag_engine, "top_dense_score", low)
    monkeypatch.setattr(rag_engine, "generate_multi_queries", must_not_run)
    monkeypatch.setattr(rag_engine, "generate_hyde", must_not_run)
    monkeypatch.setattr(rag_engine, "hybrid_search", must_not_run)
    monkeypatch.setattr(rag_engine, "get_main_llm", no_main_llm)
    monkeypatch.setattr(rag_engine.settings, "RELEVANCE_MIN_SCORE", 0.15)

    async def run():
        return [ev async for ev in agent_router.route_and_stream("pasta?", "s1", [])]

    events = asyncio.run(run())
    answer = "".join(e["value"] for e in events if e["type"] == "token")
    assert answer == rag_engine.NOT_FOUND_ANSWER
    assert calls == ["gate:pasta?", "rewrite", "gate:how to cook pasta"]
    assert any("corrective_retry" in (e["value"] or {}) for e in events if e["type"] == "warning")
    assert not [e for e in events if e["type"] == "error"]


def test_graph_error_is_reported_not_swallowed(monkeypatch):
    async def fake_classify(q):
        return "simple"

    async def boom(q, source_id=None, diagnostics=None, **kw):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr(agent_router, "classify_query", fake_classify)
    monkeypatch.setattr(agent_router, "retrieve", boom)

    async def run():
        return [ev async for ev in agent_router.route_and_stream("q?", "s1", [])]

    events = asyncio.run(run())
    errors = [e["value"] for e in events if e["type"] == "error"]
    assert errors and "RuntimeError" in errors[0]
    assert events[-1]["type"] == "done"


def test_rate_limit_error_is_short_and_hides_account_details():
    err = RuntimeError("Error code: 429 - {'error': {'message': 'Rate limit reached for model "
                       "`openai/gpt-oss-120b` in organization `org_01secret` on tokens per day'}}")
    msg = agent_router.user_facing_error(err)
    assert "rate limit" in msg and "org_01secret" not in msg
