"""Structured logging for the API and the worker.

One call to configure_logging() at process start routes everything --
our own modules, uvicorn, and libraries -- through a single stdout handler:

- LOG_FORMAT=json (the prod stack): one JSON object per line, ready for any
  log shipper (CloudWatch, Cloud Logging, Loki, ...). Text mode (the dev
  default) prints the same information in a readable line.
- Every line carries the context of the work it belongs to: the request id
  for an HTTP request (and the user, once authenticated), or the job and
  source id inside the ingestion worker. Context lives in a ContextVar, so
  it follows the request across awaits and into worker threads without
  being passed around.

RequestContextMiddleware gives each request an id (reusing a well-formed
incoming X-Request-ID, e.g. nginx's, so proxy and backend lines can be
joined), echoes it in the response, and writes ONE access line per request
with method, path, status and duration. It replaces uvicorn's access log,
which logs the full query string: the chat stream carries the question and
the conversation history in the URL, so that would put users' conversations
in the logs. Only the path is logged here.
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

# The current context's fields. Each request/job gets its own dict; annotate()
# mutates that dict in place, so a value added deep inside a request (e.g. the
# user id, set by the auth dependency in a worker thread, which runs in a
# *copy* of the context) is still visible to the middleware's access line.
_context: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "log_context", default=None
)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName",
                                                           "color_message"}  # uvicorn: ANSI-colored copy of msg


@contextmanager
def bind(**fields: Any) -> Iterator[None]:
    """Run a block with these fields added to every log line inside it."""
    token = _context.set({**(_context.get() or {}), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def annotate(**fields: Any) -> None:
    """Add fields to the current request/job's context (no-op outside one)."""
    ctx = _context.get()
    if ctx is not None:
        ctx.update(fields)


def current_context() -> dict[str, Any]:
    return dict(_context.get() or {})


def _fields(record: logging.LogRecord) -> dict[str, Any]:
    out = current_context()
    for key, value in vars(record).items():
        if key not in _STANDARD_ATTRS and not key.startswith("_"):
            out[key] = value
    return out


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in _fields(record).items():
            entry.setdefault(key, value)
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        fields = _fields(record)
        if fields:
            # super().format() appends the traceback; keep fields on the message line.
            head, sep, tail = line.partition("\n")
            line = head + "  " + " ".join(f"{k}={v}" for k, v in fields.items()) + sep + tail
        return line


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Idempotent: safe to call from both main.py and worker.py, and on reload."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if fmt.lower() == "json" else TextFormatter())

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Library DeprecationWarnings etc. become log records instead of raw stderr
    # text (which a JSON log shipper would ingest as junk lines).
    logging.captureWarnings(True)

    # uvicorn installs its own handlers before importing the app; send its
    # lines through ours instead, so they get the same format.
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    # Replaced by RequestContextMiddleware (it logs query strings -- see above).
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True

    # Libraries that log every outbound HTTP call or model-loading step at INFO.
    for name in ("httpx", "httpcore", "urllib3", "sentence_transformers", "faster_whisper",
                 "openai", "groq", "langchain", "ragas"):
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))


log = logging.getLogger("sourcemind.http")


class RequestContextMiddleware:
    """Pure ASGI (not BaseHTTPMiddleware), so streamed SSE responses pass through untouched."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = next((v.decode("latin-1") for k, v in scope.get("headers", [])
                         if k == b"x-request-id"), "")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        status = 500  # if the app raises before starting a response
        start = time.perf_counter()

        async def send_wrapper(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [(b"x-request-id", request_id.encode())]
            await send(message)

        token = _context.set({"request_id": request_id})
        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            log.exception("unhandled error", extra={"method": scope["method"], "path": scope["path"]})
            raise
        finally:
            path = scope["path"]
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
            # Container healthchecks hit /health every few seconds: keep them out of INFO.
            level = logging.DEBUG if path == "/health" and status < 400 else logging.INFO
            log.log(level, "%s %s %s %.0fms", scope["method"], path, status, duration_ms,
                    extra={"method": scope["method"], "path": path, "status": status,
                           "duration_ms": duration_ms})
            _context.reset(token)
