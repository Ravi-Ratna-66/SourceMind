"""SourceMind backend entry point."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from config import settings
from core.logging_setup import RequestContextMiddleware, configure_logging

# Before anything heavy is imported: libraries (ragas, langchain) emit warnings
# at import time, and they should come out as log records, not raw stderr.
configure_logging(settings.LOG_LEVEL, settings.LOG_FORMAT)

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from api.routes import auth, chat, evaluate, global_chat, ingest, sources, usage  # noqa: E402
from core import job_queue  # noqa: E402
from db.migrations import apply_migrations  # noqa: E402
from db.postgres import Database  # noqa: E402
from db.qdrant import QdrantStore  # noqa: E402

log = logging.getLogger("sourcemind.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    log.info("connecting to Postgres")
    await Database.connect()
    async with Database.pool().acquire() as conn:
        applied = await apply_migrations(conn)
    log.info(f"applied migrations: {', '.join(applied)}" if applied else "schema is up to date")
    log.info("connecting to Qdrant")
    await QdrantStore.connect()
    if settings.RUN_INGEST_WORKER:
        job_queue.start_worker()  # local dev; the prod stack runs worker.py instead
    log.info("ready")
    yield
    # Shutdown
    log.info("shutting down")
    await job_queue.stop_worker()
    await Database.disconnect()
    await QdrantStore.disconnect()


app = FastAPI(
    title="SourceMind",
    description="Multi-modal RAG over documents and YouTube videos.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Added last = outermost: the request id and access line cover CORS responses too.
app.add_middleware(RequestContextMiddleware)


# Routes
app.include_router(auth.router)
app.include_router(ingest.router)
app.include_router(sources.router)
app.include_router(chat.router)
app.include_router(global_chat.router)
app.include_router(evaluate.router)
app.include_router(usage.router)


@app.get("/")
async def root():
    return {
        "service": "SourceMind",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    from core.llm_providers import describe
    return {"status": "healthy", "llm": describe()}
