"""Centralized config loaded from env."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    # LLM provider for the app: "groq" | "deepseek" | "cloudflare" | "gemini".
    # Exactly one provider is used; there is no automatic fallback, so answers never
    # silently come from a different model.
    LLM_PROVIDER: str = "groq"

    # Logging (core/logging_setup.py). "json" = one JSON object per line, for a
    # log shipper (the prod stack sets it); "text" = readable lines for dev.
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["text", "json"] = "text"

    # Groq
    GROQ_API_KEY: str = ""
    # Extra Groq keys (comma-separated), each with its own separate 200K-tokens/day
    # quota. make_llm_with_fallback() tries GROQ_API_KEY, then each of these in
    # order, before moving on to the other free providers.
    GROQ_API_KEYS_EXTRA: str = ""
    GROQ_MODEL_MAIN: str = "openai/gpt-oss-120b"
    GROQ_MODEL_FAST: str = "openai/gpt-oss-20b"

    # DeepSeek (OpenAI-compatible API). Thinking mode is turned off: it adds latency
    # and billed reasoning tokens that a RAG answer does not need.
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL_MAIN: str = "deepseek-flash"
    DEEPSEEK_MODEL_FAST: str = "deepseek-flash"

    # Cloudflare Workers AI (OpenAI-compatible API, free daily Neuron allowance)
    CLOUDFLARE_ACCOUNT_ID: str = ""
    CLOUDFLARE_API_TOKEN: str = ""
    CLOUDFLARE_MODEL_MAIN: str = "@cf/openai/gpt-oss-120b"
    CLOUDFLARE_MODEL_FAST: str = "@cf/openai/gpt-oss-20b"

    # Gemini (Google AI Studio API key). Pro-tier models (e.g. gemini-2.5-pro) 404
    # for new/free-tier API keys until billing is enabled — "-latest" aliases track
    # Google's current best model in each tier without hardcoding a version string.
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL_MAIN: str = "gemini-flash-latest"
    GEMINI_MODEL_FAST: str = "gemini-3.1-flash-lite"

    # Mistral (used as the RAGAS evaluator LLM — higher free-tier limits than Groq)
    MISTRAL_API_KEY: str = ""
    MISTRAL_MODEL_EVAL: str = "mistral-small-latest"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://sourcemind:sourcemind_secret@localhost:5432/sourcemind"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "sourcemind"

    # Whisper
    WHISPER_MODEL: str = "small"

    # Translate non-English sources to English at ingestion (chat is English-only).
    # Videos use Whisper's built-in translate task; PDFs are translated via Groq 8B.
    TRANSLATE_TO_ENGLISH: bool = True

    # Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_DIM: int = 384

    # Hybrid search
    MMR_LAMBDA: float = 0.5
    MMR_FETCH_K: int = 20
    MMR_FINAL_K: int = 6
    # Off-topic gate (core/rag_engine.py): if the question's best dense match
    # scores below this cosine, retrieval returns nothing -- no query-expansion
    # calls, and the router answers "not found" without the main model.
    # Calibrated in eval/results/relevance_gate/calibration.json: 0.15 blocks
    # none of the pilot's answerable questions (lowest: 0.209) and ~45% of
    # off-topic ones per document. 0 disables it.
    RELEVANCE_MIN_SCORE: float = 0.15
    BM25_TOP_K: int = 10
    DENSE_TOP_K: int = 10

    # Chunking
    PARENT_CHUNK_SIZE: int = 1500
    PARENT_CHUNK_OVERLAP: int = 200
    CHILD_CHUNK_SIZE: int = 300
    CHILD_CHUNK_OVERLAP: int = 30
    VIDEO_CHUNK_WORDS: int = 400

    # App
    MAX_PDF_SIZE_MB: int = 100
    MAX_VIDEO_SIZE_MB: int = 500
    MAX_VIDEO_DURATION_MIN: int = 120
    UPLOAD_DIR: str = "./uploads"
    BACKEND_CORS_ORIGINS: str = "http://localhost:5173"

    # Run the ingestion worker inside the API process (local dev). The prod
    # stack sets this false and runs `python worker.py` as its own container,
    # so Whisper/embedding CPU never competes with chat requests.
    RUN_INGEST_WORKER: bool = True

    # RAGAS
    RAGAS_NUM_QUESTIONS: int = 10
    # Every ingest runs a RAGAS self-check afterwards: ~RAGAS_NUM_QUESTIONS full
    # RAG runs plus judge calls per upload. Turn off on a public deployment to
    # keep uploads cheap; users can still trigger it via POST /api/evaluate.
    AUTO_EVAL_AFTER_INGEST: bool = True

    # Daily quotas (core/quota.py), per UTC day, stored in Postgres so they
    # survive restarts and are shared across workers. 0 = unlimited.
    # Per user:
    DAILY_QUOTA_CHAT: int = 100
    DAILY_QUOTA_INGEST: int = 20
    DAILY_QUOTA_EVALUATE: int = 10
    # Across all users combined -- caps what open signup can cost you:
    GLOBAL_DAILY_QUOTA_CHAT: int = 1000
    GLOBAL_DAILY_QUOTA_INGEST: int = 200
    GLOBAL_DAILY_QUOTA_EVALUATE: int = 50

    # Who may register: open (anyone) | invite (needs SIGNUP_INVITE_CODE) |
    # closed (no new accounts). invite with an empty code behaves as closed.
    SIGNUP_MODE: Literal["open", "invite", "closed"] = "open"
    SIGNUP_INVITE_CODE: str = ""

    # Auth. SECRET_KEY signs session JWTs; like the LLM provider keys above, it
    # defaults to empty and core/auth.py raises clearly if it's used while unset
    # -- generate one with `python -c "import secrets; print(secrets.token_hex(32))"`.
    SECRET_KEY: str = ""
    ACCESS_TOKEN_EXPIRE_DAYS: int = 7
    COOKIE_NAME: str = "sourcemind_token"
    # Browsers refuse a Secure cookie over plain HTTP, so local dev needs this off;
    # the production .env must set it to true (served over HTTPS).
    COOKIE_SECURE: bool = False

    # Rate limiting (per-process, in-memory -- see core/ratelimit.py). Protects
    # the shared LLM provider quota/bill and the CPU-heavy ingest pipeline from
    # a single account; a multi-worker deployment would need a shared backend
    # (e.g. Redis) instead, since these counters aren't shared across processes.
    RATE_LIMIT_CHAT_PER_5MIN: int = 20
    RATE_LIMIT_INGEST_PER_HOUR: int = 10
    RATE_LIMIT_EVALUATE_PER_HOUR: int = 5
    RATE_LIMIT_AUTH_PER_MINUTE: int = 10

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.BACKEND_CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
