"""SourceMind backend entry point."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import auth, chat, evaluate, global_chat, ingest, sources, usage
from config import settings
from core import job_queue
from db.migrations import apply_migrations
from db.postgres import Database, requeue_stuck_ingest_jobs
from db.qdrant import QdrantStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[lifespan] connecting to Postgres...")
    await Database.connect()
    async with Database.pool().acquire() as conn:
        applied = await apply_migrations(conn)
    print(f"[lifespan] applied migrations: {', '.join(applied)}" if applied
          else "[lifespan] schema is up to date")
    requeued = await requeue_stuck_ingest_jobs()
    if requeued:
        print(f"[lifespan] requeued {requeued} ingestion job(s) interrupted by the last restart")
    print("[lifespan] connecting to Qdrant...")
    await QdrantStore.connect()
    job_queue.start_worker()
    print("[lifespan] ready.")
    yield
    # Shutdown
    print("[lifespan] shutting down...")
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
