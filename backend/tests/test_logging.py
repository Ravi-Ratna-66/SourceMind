"""Structured logging: request ids, context propagation, no query strings in logs."""
from __future__ import annotations

import asyncio
import io
import json
import logging

import pytest
from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from core import logging_setup
from core.logging_setup import (
    JsonFormatter,
    RequestContextMiddleware,
    TextFormatter,
    annotate,
    bind,
)


@pytest.fixture
def captured():
    """Collect JSON lines from the root logger (as configured in prod)."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        yield lambda: [json.loads(line) for line in buf.getvalue().splitlines() if line]
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


def _user_dep() -> str:
    annotate(user_id="u-123")  # what core.auth.get_current_user does (also a sync dep)
    return "u-123"


def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    inner = logging.getLogger("sourcemind.test")

    @app.get("/api/thing")
    async def thing(user: str = Depends(_user_dep)):
        inner.info("inside the handler")
        return {"ok": True}

    @app.get("/api/stream")
    async def stream():
        async def gen():
            for i in range(3):
                inner.info("token %s", i)
                yield f"data: {i}\n\n"
                await asyncio.sleep(0)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/api/boom")
    async def boom():
        raise RuntimeError("kaboom")

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    return app


def test_request_id_generated_and_on_every_line(captured):
    r = TestClient(_app()).get("/api/thing")
    rid = r.headers["x-request-id"]
    assert len(rid) == 32
    lines = captured()
    handler_line = next(x for x in lines if x["msg"] == "inside the handler")
    access = next(x for x in lines if x["logger"] == "sourcemind.http")
    assert handler_line["request_id"] == rid == access["request_id"]
    # Set by a sync dependency running in a worker thread -- still reaches the access line.
    assert handler_line["user_id"] == "u-123" and access["user_id"] == "u-123"
    assert access["status"] == 200 and access["method"] == "GET"
    assert isinstance(access["duration_ms"], float)


def test_incoming_request_id_reused_only_when_well_formed(captured):
    c = TestClient(_app())
    assert c.get("/api/thing", headers={"X-Request-ID": "nginx-abc_123.4"}).headers["x-request-id"] == "nginx-abc_123.4"
    for bad in ("has space", "x" * 65, "evil\"}{json", ""):
        rid = c.get("/api/thing", headers={"X-Request-ID": bad}).headers["x-request-id"]
        assert rid != bad and len(rid) == 32


def test_query_string_never_logged(captured):
    secret = "my private question about my divorce"
    TestClient(_app()).get("/api/thing", params={"question": secret, "history": "[...]"})
    ours = [x for x in captured() if x["logger"].startswith("sourcemind")]  # not the test client's httpx line
    raw = json.dumps(ours)
    assert ours and "divorce" not in raw and "history" not in raw
    access = next(x for x in captured() if x["logger"] == "sourcemind.http")
    assert access["path"] == "/api/thing"


def test_streaming_response_keeps_context_and_streams(captured):
    r = TestClient(_app()).get("/api/stream")
    assert r.text == "data: 0\n\ndata: 1\n\ndata: 2\n\n"
    tokens = [x for x in captured() if x["msg"].startswith("token")]
    assert len(tokens) == 3 and {t["request_id"] for t in tokens} == {r.headers["x-request-id"]}


def test_unhandled_error_logged_with_traceback(captured):
    r = TestClient(_app(), raise_server_exceptions=False).get("/api/boom")
    assert r.status_code == 500
    err = next(x for x in captured() if x["msg"] == "unhandled error")
    assert "kaboom" in err["exc"] and err["level"] == "ERROR"
    access = next(x for x in captured() if x["logger"] == "sourcemind.http" and "status" in x)
    assert access["status"] == 500 and access["request_id"] == err["request_id"]


def test_health_checks_logged_at_debug_only(captured):
    TestClient(_app()).get("/health")
    access = next(x for x in captured() if x["logger"] == "sourcemind.http")
    assert access["level"] == "DEBUG"


def test_no_context_leaks_between_requests(captured):
    c = TestClient(_app())
    c.get("/api/thing")
    c.get("/health")
    health = [x for x in captured() if x.get("path") == "/health"][0]
    assert "user_id" not in health  # the previous request's user didn't stick


def test_bind_nests_and_restores_and_follows_tasks(captured):
    log = logging.getLogger("sourcemind.test")

    async def run():
        with bind(job_id="j1", source_id="s1"):
            async def child():
                log.info("in child task")
            await asyncio.create_task(child())  # tasks copy the context
            with bind(step="embed"):
                log.info("nested")
            log.info("after nested")
        log.info("outside")

    asyncio.run(run())
    by_msg = {x["msg"]: x for x in captured()}
    assert by_msg["in child task"]["job_id"] == "j1"
    assert by_msg["nested"]["step"] == "embed" and by_msg["nested"]["source_id"] == "s1"
    assert "step" not in by_msg["after nested"] and by_msg["after nested"]["job_id"] == "j1"
    assert "job_id" not in by_msg["outside"]


def test_annotate_outside_context_is_noop():
    annotate(user_id="x")  # must not raise or create a context
    assert logging_setup.current_context() == {}


def test_extra_fields_and_text_format():
    rec = logging.makeLogRecord({"name": "n", "levelname": "INFO", "msg": "hello %s", "args": ("w",),
                                 "status": 201})
    out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello w" and out["status"] == 201 and out["ts"].endswith("+00:00")
    with bind(request_id="r1"):
        line = TextFormatter().format(rec)
    assert "hello w" in line and "request_id=r1" in line and "status=201" in line


def test_configure_logging_routes_uvicorn_and_disables_access_log():
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        logging_setup.configure_logging("INFO", "json")
        logging_setup.configure_logging("INFO", "json")  # idempotent
        assert len(root.handlers) == 1 and isinstance(root.handlers[0].formatter, JsonFormatter)
        assert logging.getLogger("uvicorn.error").propagate
        assert logging.getLogger("uvicorn.access").disabled
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        root.handlers[:], _ = saved[0], root.setLevel(saved[1])
        logging.getLogger("uvicorn.access").disabled = False
