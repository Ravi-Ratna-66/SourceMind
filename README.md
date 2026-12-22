<div align="center">

# SourceMind

**Chat with your documents and videos — in any language — with answers cited back to the exact page or timestamp.**

**Live demo: [15-252-148-65.sslip.io](https://15-252-148-65.sslip.io)** (open sign-up). It runs on a single AWS EC2 instance that is stopped between sessions to save cost, so it may occasionally be offline.

A multi-modal **RAG** platform: ingest PDFs or videos (YouTube, Google Drive, or a file upload — video is handled via transcription), then interrogate them in natural language over real-time streamed answers with page/segment citations.

> **SourceMind 2.0** adds **validated citations** (only passages the answer actually cites are shown; invented citation numbers are dropped), an **insufficient-evidence answer** ("I could not find this in the provided sources"), retrieval and security fixes, multi-user auth with per-user isolation, a choice of **LLM provider** (Groq / DeepSeek / Cloudflare / Gemini), an **MCP server**, an evaluation harness, 161 backend tests, and a production deployment on **AWS** with continuous deployment. See [Current limitations](#current-limitations) for what is *not* done.

<br>

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![Qdrant](https://img.shields.io/badge/Qdrant-vectors-DC244C)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## Why this exists

Most RAG demos split a document into fixed chunks, embed them, retrieve the top-k by cosine similarity, and call it a day. That falls apart in practice: short chunks lose context, query phrasing rarely matches the source, exact keywords get missed by vector search, multiple sources bleed into each other, and complex questions need more than one retrieval step. **SourceMind is built to fix each of those failure modes** — and to *measure* whether it worked.

| Problem with naïve RAG | How SourceMind solves it |
|---|---|
| Short chunks lose context | Hierarchical parent/child chunking |
| Query ↔ document phrasing mismatch | Multi-query rephrasing + HyDE |
| Vector search misses exact keywords | Hybrid search (BM25 + dense) via Reciprocal Rank Fusion |
| Redundant retrieved chunks | MMR reranking for diversity |
| Cross-source contamination | Per-source metadata filtering in Qdrant |
| Complex / comparative questions | LangGraph query router (simple / comparative / multi-hop) |
| Citations that don't match the answer | Numbered passages; the server keeps only cited, valid passage numbers |
| Confident answers with no evidence | "Not found" answer + an `evidence` status (supported / insufficient / uncited) |
| "Is my retrieval any good?" | Evaluation harness with page-level gold labels ([`eval/`](eval/)); a RAGAS self-check per source |

---

## Features

**Ingestion**
- **PDFs** — drag & drop, up to 100 MB / 500+ pages (PyMuPDF, page numbers preserved)
- **Videos, three ways** — paste a **YouTube** link, paste a public **Google Drive** link, or **drag & drop a video file** (mp4/mov/mkv/webm/avi/m4v)
- **Any language → English** — non-English sources are translated at ingestion (Whisper's translate task for video, Groq for PDFs), so you always chat in English
- **Non-blocking** — an upload returns immediately; a durable Postgres job queue hands it to a separate worker process, which does the CPU-heavy work (Whisper, embeddings, PDF parsing), so chat never slows down

**Retrieval & generation**
- **Hierarchical chunking** — small ~300-*character* children are embedded/searched; larger ~1500-character parents are what the LLM actually reads (token-aware sizing is a 2.0 fix)
- **Hybrid search** — dense (Qdrant cosine) + sparse (BM25, cached in memory per source) fused with **Reciprocal Rank Fusion**, then **MMR**-reranked for diversity
- **Multi-query + HyDE** — the query is auto-expanded with rephrasings and a hypothetical answer; the per-variant result lists are fused with RRF. If an expansion step fails (e.g. a rate limit) the UI shows "reduced retrieval" instead of silently answering with a weaker pipeline
- **Validated citations** — context passages are numbered `[1]…[n]` with their source title and page/segment; the answer cites them, and the server returns only the passages that were both shown and cited (invented numbers are reported, not displayed)
- **Insufficient evidence** — if nothing relevant is retrieved the app answers "I could not find this in the provided sources" without calling the LLM; if the model finds the passages don't answer the question it says so, and no citations are shown
- **Query router** — a compiled **LangGraph `StateGraph`** classifies each question and dispatches to `simple`, `comparative` (decompose → parallel retrieve → synthesize), or `multi_hop` (retrieve → reason → retrieve → synthesize)
- **Streaming** — tokens stream to the UI over Server-Sent Events in real time
- **Cross-document chat** — a global endpoint answers across your *entire* library at once

**Evaluation & UX**
- **RAGAS self-check** runs after each ingestion (faithfulness, answer relevancy, context recall, context precision), scored by Mistral to stay within free-tier limits. The questions are LLM-generated from the source's *opening chunks*, so treat these scores as a smoke test, not a benchmark
- **Editorial UI** — a warm, light "library" theme (React + Tailwind + Framer Motion) with Markdown-rendered answers and collapsible, numbered citations
- **MCP server** — `list_sources`, `search_sources`, `get_passage`, `ask_sources` for Claude Desktop, MCP Inspector or any agent ([details](#mcp-server))
- **Free model stack by default** — Groq LLMs + local HuggingFace embeddings + local faster-whisper; DeepSeek or Cloudflare Workers AI selectable with one setting

---

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | React 18 · Vite · TailwindCSS · Framer Motion · React Query · React Router · EventSource (SSE) · react-markdown |
| Backend | FastAPI (async) · asyncpg · Pydantic v2 |
| Vector DB | Qdrant (cosine, metadata-filtered) |
| Relational DB | PostgreSQL 16 (parent chunks · BM25 corpus · eval results · chat history) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` — local, 384-dim, CPU |
| LLMs | Groq — `openai/gpt-oss-120b` (answers), `openai/gpt-oss-20b` (auxiliary); or DeepSeek `deepseek-flash`; or Cloudflare Workers AI |
| MCP | official Python MCP SDK (`mcp` 1.12, stdio transport) |
| Tests | pytest (fake LLM; real Postgres + Qdrant for isolation/MCP tests) · ruff · GitHub Actions |
| Evaluator LLM | Mistral `mistral-small-latest` (falls back to the Groq fast model) |
| Transcription | faster-whisper (`small` by default, `base` on the AWS deployment) — local, CTranslate2 int8 |
| Agent / RAG | LangChain + a compiled LangGraph `StateGraph` |
| Evaluation | RAGAS |
| Infra | Docker Compose · Caddy (automatic HTTPS) · AWS (EC2, S3, CloudWatch, Systems Manager) · GitHub Actions CI/CD |

---

## Architecture

```mermaid
flowchart TD
    UI["React UI<br/>(Vite · Tailwind · Framer Motion)"] -->|REST + SSE| API[FastAPI]

    API -->|upload / link| QUEUE[("Job queue<br/>(Postgres)")]
    QUEUE --> WORKER["Ingestion worker<br/>(separate process)"]
    WORKER -->|PDF| DOC["Document pipeline<br/>PyMuPDF → translate? → hierarchical chunk"]
    WORKER -->|YouTube / Drive link| VURL["Video pipeline<br/>yt-dlp → audio"]
    WORKER -->|Video file upload| VFILE["Video pipeline<br/>ffmpeg → audio"]

    VURL --> WHISPER["faster-whisper<br/>(translate → English)"]
    VFILE --> WHISPER
    WHISPER --> SEG[Segment chunking]

    DOC --> EMB["Embed (MiniLM) + BM25 rows"]
    SEG --> EMB
    EMB --> QD[(Qdrant<br/>vectors)]
    EMB --> PG[(PostgreSQL<br/>parents · corpus)]

    API -->|"/api/chat/stream"| ROUTER["LangGraph router<br/>classify → simple | comparative | multi_hop"]
    MCP["MCP server (stdio)<br/>list · search · get_passage · ask"] --> TOOLS["core/source_tools.py"]
    TOOLS --> RETR
    TOOLS --> ROUTER
    ROUTER --> RETR["retrieve()<br/>multi-query + HyDE → hybrid search → RRF across variants → parent hydrate"]
    RETR --> QD
    RETR --> PG
    ROUTER --> ANS["stream_grounded_answer()<br/>numbered context → LLM (Groq / DeepSeek / Cloudflare)"]
    ANS --> VAL["citation check<br/>keep cited + valid refs · evidence status"]
    VAL -->|"SSE: tokens → citations → evidence"| UI

    WORKER -.->|after ingest| RAGAS["RAGAS self-check<br/>(Mistral)"] --> PG
```

**Request path for a chat query:** `GET /api/chat/stream` → LangGraph router → `retrieve()` → hybrid search → `stream_grounded_answer()`, streamed back as SSE. Retrieved child chunks are swapped for their full parent chunks before the model sees them, and every retrieval is filtered by `source_id` (omitted for global chat). After the last token, the server parses the `[n]` citations, drops numbers that don't point at a passage the model was shown, and sends only the cited passages plus an `evidence` status. All three strategies (simple, comparative, multi-hop) share this one answer path.

---

## Results

Measured with the evaluation harness ([method](docs/EVALUATION.md), [full report](eval/REPORT.md)) on a 43-question pilot set over 12 public documents: factoid, exact-ID, paraphrased, comparative, multi-hop, follow-up and 10 unanswerable questions, each with a gold page. Groq `gpt-oss-120b` / `gpt-oss-20b`, judged by DeepSeek. Numbers in brackets are 95% bootstrap confidence intervals.

| Metric | Result |
|---|---|
| Answer correct | 79% (64–91) |
| Correct refusals on unanswerable questions | 90% (70–100) |
| False refusals on answerable questions | 12% |
| Gold page in the top 5 retrieved (hit@5) | 76% (61–91) |
| Inline citation precision | 74% |
| Latency, median / p95 | 15.2 s / 33.3 s |

This is a small pilot set I wrote and labelled myself, so the intervals are wide; paraphrased and follow-up questions are the weakest categories. Source: [`eval/results/v2_crag_groq/scores.json`](eval/results/v2_crag_groq/scores.json).

---

## Quick start (Docker)

**Prerequisites:** Docker + Docker Compose, a free [Groq API key](https://console.groq.com/keys), and optionally a free [Mistral API key](https://console.mistral.ai) (used as the RAGAS evaluator; falls back to Groq without it).

```bash
git clone https://github.com/Ravi-Ratna-66/SourceMind.git
cd SourceMind
cp .env.example .env      # docker compose reads ./.env (repo root) -- set GROQ_API_KEY, POSTGRES_PASSWORD, SECRET_KEY
docker compose up --build
```

First boot downloads the embedder (~90 MB) and the Whisper model (~460 MB); later boots are fast thanks to persistent volumes.

- **App** → http://localhost:5173
- **API docs** → http://localhost:8000/docs
- **Qdrant dashboard** → http://localhost:6333/dashboard

This `docker-compose.yml` is for local development (`--reload`, mounted source, Vite dev server). For a production-shaped build — no `--reload`, no source mounts, the frontend compiled and served by nginx, Postgres/Qdrant ports not published — use `docker-compose.prod.yml` instead:

```bash
cp .env.example .env      # set real secrets, and SITE_ADDRESS=yourdomain.com for HTTPS
docker compose -f docker-compose.prod.yml up --build -d
```

Only one container is published: **Caddy** on ports 80/443. It terminates TLS (a Let's Encrypt certificate for `SITE_ADDRESS`, obtained and renewed automatically) and forwards to the frontend's nginx, which serves the compiled app and proxies `/api`, `/docs` and `/health` to the backend on the internal Docker network. The browser therefore sees a single origin: no CORS, and the session cookie is first-party and marked `Secure` automatically over HTTPS. With `SITE_ADDRESS` unset it serves plain HTTP on :80, for local testing.

Read "Before you deploy anywhere public" below first — a production compose file alone doesn't make a deployment safe.

---

## Local development (without Docker)

Run the two databases in Docker and the app on the host.

```bash
# 1. Databases
docker run -d --name sourcemind-postgres -e POSTGRES_USER=sourcemind \
  -e POSTGRES_PASSWORD=sourcemind_secret -e POSTGRES_DB=sourcemind \
  -p 5432:5432 postgres:16-alpine
docker run -d --name sourcemind-qdrant -p 6333:6333 qdrant/qdrant

# 2. Schema: nothing to do -- the backend applies backend/migrations/ on startup
#    (or run `python -m db.migrations` from backend/ yourself).

# 3. Backend  (.env must live in backend/)
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example .env            # set GROQ_API_KEY (+ optional MISTRAL_API_KEY)
python -m uvicorn main:app --reload --port 8000

# 4. Frontend (new terminal)
cd frontend && npm install && npm run dev
```

> **Note:** `ffmpeg` must be on your PATH (required by Whisper, yt-dlp, and video-file ingestion).

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/ingest/document` | Upload a PDF (202, processed in background) |
| `POST` | `/api/ingest/video` | Ingest a YouTube **or public Google Drive** link |
| `POST` | `/api/ingest/video-file` | Upload a video file (mp4/mov/mkv/webm/avi/m4v) |
| `GET` | `/api/sources` | List all sources with eval scores |
| `GET` | `/api/sources/{id}` | Source detail + full RAGAS results |
| `DELETE` | `/api/sources/{id}` | Delete a source (cascades to Qdrant + Postgres) |
| `GET` | `/api/chat/stream` | **SSE** per-source streaming chat |
| `GET` | `/api/chat/global/stream` | **SSE** cross-document chat |
| `POST` | `/api/evaluate/{id}` | Manually (re)run RAGAS evaluation |
| `GET` | `/api/evaluate/{id}` | Fetch latest RAGAS results |

**SSE event stream:**
```
data: {"type": "query_type",  "value": "comparative"}
data: {"type": "sub_queries", "value": ["...", "..."]}           // comparative / multi-hop only
data: {"type": "warning",     "value": {"degraded": ["hyde"]}}  // only if an expansion step failed
data: {"type": "context",     "value": [{"ref": 1, ...}, ...]}   // every passage the model was shown
data: {"type": "token",       "value": "The limit is 30 days [2]."}
data: {"type": "citations",   "value": [{"ref": 2, "type": "document", "page_number": 4, "excerpt": "..."}]}
data: {"type": "evidence",    "value": {"status": "supported", "invalid_refs": [], "n_context": 6}}
data: {"type": "done",        "value": null}
```
`citations` holds only passages the answer cited; `evidence.status` is `supported` (at least one valid citation), `insufficient` (the "not found" answer) or `uncited` (an answer with no valid citation, shown with a warning badge). `GET /health` reports the active LLM provider and models.

---

## Model routing (free-tier strategy)

Quality where it matters, speed everywhere else — this split is what keeps the whole thing on free tiers.

| Task | Model |
|---|---|
| Final answer + comparative synthesis | Groq **`openai/gpt-oss-120b`** |
| Classification · multi-query · HyDE · decomposition · multi-hop reasoning · titles · QA generation | Groq **`openai/gpt-oss-20b`** |
| RAGAS evaluator | **Mistral** `mistral-small-latest` (→ Groq fast-model fallback) |
| Embeddings | local `all-MiniLM-L6-v2` (CPU) |
| Transcription | local faster-whisper `small` (CPU, int8) |

### Choosing the LLM provider

Set `LLM_PROVIDER` in `backend/.env` and restart the backend to pick the **primary** provider. The app automatically chains that primary with every other provider in `FREE_PROVIDERS` (`groq` → `cloudflare` → `gemini`, in that fixed order, via LangChain's `.with_fallbacks()`): if a call fails for any reason — rate limit, invalid key, quota, timeout — it's silently retried on the next configured free provider. `deepseek` is paid and is **never** auto-selected; switch to it by hand in `LLM_PROVIDER` if every free provider is exhausted for the day. `/health` reports only the configured primary, not which provider actually answered a given request.

| `LLM_PROVIDER` | Models (main / fast) | Cost | Notes |
|---|---|---|---|
| `groq` (default) | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | free tier, 200K tokens/day per model | about 50 questions/day on the free tier |
| `deepseek` | `deepseek-flash` / `deepseek-flash` | ~$0.001 per question (measured) | thinking mode disabled; no daily cap; paid-only, never an automatic fallback |
| `cloudflare` | `@cf/openai/gpt-oss-120b` / `-20b` | free 10,000 Neurons/day (~280 Neurons per question measured, so ~35 questions/day) | same models as Groq; streaming works; keep the account on the Free plan so going over the allowance fails instead of billing |
| `gemini` | `gemini-flash-latest` / `gemini-3.1-flash-lite` | free tier (rate-limited) | Pro-tier Gemini models (e.g. `gemini-2.5-pro`) 404 for new/free-tier API keys until billing is enabled |

**Measured on 5 benchmark questions, all three providers** (factoid, exact ID, comparative, multi-hop, unanswerable; full pipeline, no cache; [`eval/results/v2_*_compare5`](eval/results/)): both providers answered the factoid, exact-ID and comparative questions correctly and refused the unanswerable one. DeepSeek used 19.4K input / 1.4K output tokens in total (about **$0.004**, off-peak price) with a 10.9 s median latency; Groq used 20.8K / 5.6K tokens (gpt-oss reasoning tokens count as output) with a 17.8 s median. On the multi-hop question neither had the second page in context: Groq refused and DeepSeek gave the half it could cite and said the rest was missing. Cloudflare (same gpt-oss models) also answered the factoid, exact-ID and comparative questions correctly and refused the unanswerable one, using 33.2K input / 5.1K output tokens (about 750–1,400 Neurons, within the free tier) with a 22.1 s median latency; it routed the multi-hop question as simple and refused it. Five questions is a smoke test, not a benchmark.

---

## Project structure

```
sourcemind/
├── backend/
│   ├── main.py               # FastAPI app + lifespan (migrations, DB connections)
│   ├── worker.py             # ingestion worker (its own container in prod)
│   ├── mcp_server.py         # MCP server (stdio)        mcp_demo_client.py  # stdio client demo
│   ├── api/routes/           # ingest · chat · global_chat · sources · evaluate
│   ├── core/
│   │   ├── document_pipeline.py   video_pipeline.py   chunker.py
│   │   ├── embedder.py            bm25_index.py       hybrid_search.py
│   │   ├── rag_engine.py          agent_router.py     evaluator.py
│   │   ├── llm_providers.py       source_tools.py     # provider selection · MCP tool layer
│   │   └── job_queue.py   quota.py   ratelimit.py   logging_setup.py
│   ├── db/                   # postgres.py · qdrant.py · migrations.py (runner)
│   ├── migrations/           # numbered schema migrations, applied on startup
│   ├── utils/                # audio.py · streaming.py · url_safety.py
│   ├── tests/                # pytest: citations, retrieval, security, auth, quotas, job queue, isolation, MCP
│   └── requirements.txt
├── eval/                     # benchmark harness: corpus manifest, question pipeline, runner, scorer
├── docs/                     # roadmap · decisions · progress · evaluation method · demo script
├── frontend/src/             # pages · components · hooks · api client
├── backup/                   # backup / restore scripts (Postgres dump + Qdrant snapshot, S3 copy)
├── deploy/aws/               # EC2 setup script, CloudWatch overlay, SSM deploy document
├── .github/workflows/        # ci.yml (tests, lint, build) · deploy.yml (OIDC + SSM deploy)
├── docker-compose.yml        # local development
└── docker-compose.prod.yml   # production: Caddy → nginx → backend + worker
```

---

## MCP server

`backend/mcp_server.py` exposes the library to MCP clients over stdio. It reuses the same retrieval code as the web app (`core/source_tools.py`).

| Tool | What it does | Uses the LLM? |
|---|---|---|
| `list_sources` | ids, titles, types and status of everything ingested | no |
| `search_sources(query, source_id?, top_k=6, expand_query=false)` | hybrid search; passages with page or timestamp | only if `expand_query` |
| `get_passage(source_id, page? \| at_seconds?)` | full text of a document page, or the video segment at a time | no |
| `ask_sources(question, source_id?)` | the full pipeline: cited answer, `evidence` status, or "not found" | yes |

Document text is returned under `untrusted_content`: it comes from uploaded files and the calling model should treat it as data, not instructions. Bad ids or empty queries return `{"error": "..."}`. The server is local and single-user: it can read every source in the configured database.

```bash
# from backend/, venv active, Postgres + Qdrant running
python mcp_demo_client.py "What is MLOps?"            # launches the server over stdio, calls all 4 tools
python mcp_demo_client.py "What is MLOps?" --no-ask   # skip the LLM call
npx @modelcontextprotocol/inspector python mcp_server.py   # browse the tools interactively
```

**Claude Desktop** (`claude_desktop_config.json`; use your own absolute paths):
```json
{
  "mcpServers": {
    "sourcemind": {
      "command": "C:/path/to/sourcemind/backend/.venv/Scripts/python.exe",
      "args": ["C:/path/to/sourcemind/backend/mcp_server.py"],
      "cwd": "C:/path/to/sourcemind/backend"
    }
  }
}
```
The stdio demo client run is verified; MCP Inspector and Claude Desktop use the same stdio launch but were not run as part of this release.

---

## Tests

```bash
cd backend && python -m pip install -r ../requirements-dev.txt
python -m pytest tests -q          # 161 tests (the real-database ones skip without Docker)
python -m ruff check . ../eval
```

- **Citations and abstention:** reference parsing (`[1]`, `[1, 3]`, `[2-4]`, gpt-oss's native `【6】`), invented references are dropped, only cited passages are emitted after the answer, a "not found" answer with no LLM call when nothing is retrieved, errors reported (not swallowed), all through the real LangGraph with a fake LLM.
- **Retrieval:** RRF fusion of query variants, failed expansions are reported, BM25 cache invalidation.
- **Security:** SSRF URL cases (e.g. `http://169.254.169.254/?x=youtube.com`), server-chosen upload names, PDF magic bytes, and API-level rejection.
- **Source isolation, MCP and data layer (real Postgres + Qdrant):** two tiny PDFs are ingested through the real pipeline into a throwaway database and collection. The tests check that searching one source never returns the other's chunks, cover each MCP tool, and run a real MCP client session. They skip automatically if Docker isn't running.

These are unit and integration tests with a fake LLM. Answer quality is measured separately by the [evaluation harness](eval/) ([method](docs/EVALUATION.md)).

---

## Demo

[docs/DEMO.md](docs/DEMO.md) has a 5-minute demo script with a public, redistributable demo corpus (NIST, arXiv CC-BY papers, an MIT OpenCourseWare lecture) and questions whose answers and pages have been checked.

---

## Current limitations

- **No comparison against a baseline yet.** The as-shipped baseline this was meant to compare against no longer exists in this repo's history (its `v1-as-shipped` tag was lost), so the only measurement is the current 2.0 pipeline alone on the 43-question pilot set ([Results](#results)); the frozen test set has not been run. The per-source RAGAS scores are a synthetic self-check, not a benchmark.
- **`docker-compose.yml` is for local development** (`--reload`, mounted source, the Vite dev server). `docker-compose.prod.yml` is the production-shaped build (compiled frontend served by nginx, no source mounts, DB ports not published) — see "Before you deploy anywhere public" below before putting either on the internet.
- **MCP (`mcp_server.py`) has no per-user auth.** It's a local stdio tool with unrestricted access to every source, by design — not yet part of the authenticated web app surface.
- **Automatic fallback covers only the free providers** (groq, cloudflare, gemini), chained via LangChain's `.with_fallbacks()`. DeepSeek (paid) is never auto-selected — if every free provider is exhausted, the chat shows a clear error and you switch `LLM_PROVIDER` to `deepseek` by hand. `/health` also still reports only the configured primary, not which provider actually answered.
- **Chunk sizes are in characters**, not tokens.
- **Ingestion runs through a durable Postgres-backed queue** (`ingest_jobs`, `backend/core/job_queue.py`), not a FastAPI `BackgroundTask`. A job interrupted by a crash is requeued once its heartbeat lease expires, instead of being failed. It's at-least-once, and re-runs are idempotent: each pipeline first clears any earlier attempt's chunks (Postgres + Qdrant), so a re-run after a crash never duplicates content, and a failure part-way leaves no orphaned chunks. The upload is deleted only once the job is recorded as done, and the post-ingest RAGAS check runs after that, so a crash during evaluation never re-ingests the source. In the prod stack the worker is its own container (`backend/worker.py`), so transcription and embedding never slow down chat; local dev runs it inside the API (`RUN_INGEST_WORKER`). Each running job holds a heartbeat lease: only a job whose worker stopped heartbeating for 2 minutes is requeued, so restarting the API never hands out a job that's still in progress, and a graceful worker stop releases its job immediately. Tested by restarting the API, stopping the worker, and `docker kill`-ing it mid-ingest: every job finished exactly once with no duplicate chunks.
- **The off-topic gate is partial, by measurement.** `RELEVANCE_MIN_SCORE=0.15` (MiniLM cosine of the question's best match) short-circuits about 45% of clearly off-topic questions asked of a single document, before any LLM call, and blocks none of the pilot's answerable questions (`eval/results/relevance_gate/calibration.json`, from `python -m eval.tools.relevance_calibration`). It can't go higher yet: follow-up questions are the lowest-scoring real ones (0.21) because retrieval doesn't see chat history. In global chat over many documents it catches almost nothing. Everything it lets through still gets the LLM's own "not found" abstention.
- **Schema changes are versioned migrations** (`backend/migrations/NNNN_*.sql`, runner in `backend/db/migrations.py`), applied automatically on backend startup under a Postgres advisory lock, each in its own transaction. An applied migration is checksummed and must never be edited; the backend refuses to start if one was, or if the database is newer than the code.
- **Daily quotas live in Postgres** (`usage_daily`, `backend/core/quota.py`): per user and globally, per UTC day, for chat, ingest and evaluate, so they survive restarts. The per-user check is atomic; the global cap is a soft cap that can overshoot by a few requests under heavy concurrency.
- **Rate limiting is in-memory and per-process.** `core/ratelimit.py` caps chat/ingest/evaluate per user and auth per IP, but counters reset on restart and aren't shared across workers — fine for the single-process deployment this runs as today; a multi-worker deployment would need a shared backend (e.g. Redis) instead.
- **The eval smoke gate isn't in CI yet.** A full run through the real pipeline (needs a `GROQ_API_KEY` secret) is still manual; CI runs lint, backend + eval unit tests, dataset validation and the frontend build.

## Backups

`docker-compose.prod.yml` runs a `backup` service: every `BACKUP_INTERVAL_HOURS` (default 24) it writes a Postgres dump **and** a Qdrant collection snapshot to `./backups/<UTC timestamp>/` (override with `BACKUP_DIR`), with a checksummed manifest, and prunes backups older than `BACKUP_KEEP_DAYS` (default 7). Both halves are needed: Qdrant holds the vectors and chunk metadata (pages, timestamps), which can't be rebuilt from Postgres. It never writes a backup of an empty database (so a stack brought back up empty after a disaster can't overwrite your newest real backup), and its healthcheck turns unhealthy if no backup has succeeded for 1.5 intervals.

**Off-site copy:** set `BACKUP_S3_BUCKET` and each backup is also uploaded to S3, with credentials from the EC2 instance's IAM role (no keys on the server) and a put-only policy, so a compromised server can't delete the copies already there. A backup only counts as successful once it's off the machine; failed uploads are retried. Setup: [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md#5-off-site-backups-to-s3-iam-role-no-keys). Without a bucket, copy `./backups` off the server yourself: a backup on the same disk doesn't survive losing the machine.

Restore (replaces the current data):

```bash
docker compose -f docker-compose.prod.yml stop backend
docker compose -f docker-compose.prod.yml run --rm --no-deps backup restore.sh            # list backups
docker compose -f docker-compose.prod.yml run --rm --no-deps backup restore.sh 20261220T030000Z --yes
docker compose -f docker-compose.prod.yml start backend
```

`--no-deps` matters: without it, `run` starts the backend again and the restore would write into a live database. Without `--yes`, the script only verifies the checksums. The two halves are taken seconds apart, not atomically: re-upload any source that isn't `ready` after a restore. Tested by a full drill: ingest, back up, `down -v` (all volumes deleted), restore into a fresh stack, then log in and get the same cited answers.

## Before you deploy anywhere public

**Step-by-step AWS guide**: [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md). One EC2 instance set up by [deploy/aws/setup.sh](deploy/aws/setup.sh), free HTTPS hostname (no domain needed), off-site backups to S3 and logs to CloudWatch through the instance's IAM role, and continuous deployment: every green CI run on `main` is deployed by GitHub Actions through AWS Systems Manager, signed in with OIDC (no SSH, no stored AWS keys).

This started as a local, single-user project; multi-user auth (below) closed the
biggest gap, but a few things still need attention before putting it on the
open internet:

1. **Generate real secrets.** `POSTGRES_PASSWORD` and `SECRET_KEY` in `.env` /
   `backend/.env` default to placeholders in `.env.example` — `docker-compose.yml`
   now refuses to start without `POSTGRES_PASSWORD` set, but still pick your own
   value, and generate `SECRET_KEY` with
   `python -c "import secrets; print(secrets.token_hex(32))"`.
2. **Never publish the Postgres (`5432`) or Qdrant (`6333`) ports** to anything
   but the Docker network. `docker-compose.yml`'s port mappings are for local
   `psql`/dashboard access only — use `docker-compose.prod.yml` instead, which
   doesn't publish them at all.
3. **Serve over HTTPS.** Set `SITE_ADDRESS` to your domain in `.env` and the
   prod stack's Caddy handles certificates, the HTTP→HTTPS redirect and HSTS;
   the session cookie becomes `Secure` on its own (via the trusted
   `X-Forwarded-Proto`), so `COOKIE_SECURE` doesn't need setting.
4. **Keep one origin.** Leave `VITE_API_URL` empty so the app calls `/api` on
   its own host. Splitting the API onto another domain means configuring
   `BACKEND_CORS_ORIGINS` and cross-site cookies yourself.
5. **Decide who can sign up, and cap the daily cost.** `SIGNUP_MODE` is
   `open`, `invite` (requires `SIGNUP_INVITE_CODE`) or `closed`. Daily quotas
   (`DAILY_QUOTA_*` per user, `GLOBAL_DAILY_QUOTA_*` across everyone, stored in
   Postgres) stop one account — or a wave of new ones — from exhausting your
   free LLM quota for the day; set `AUTO_EVAL_AFTER_INGEST=false` so each
   upload doesn't also run a full RAGAS evaluation.
6. **Rate limiting is per-process, in-memory.** It's on by default (chat,
   ingest, evaluate per user; register/login per IP — see
   `backend/core/ratelimit.py`), but if you ever run more than one backend
   worker/process, put a shared backend (e.g. Redis) behind it first, since
   each process currently counts independently.

## Logs

The backend and the worker log to stdout. Locally that's readable text; the prod stack sets `LOG_FORMAT=json`, one JSON object per line, ready for whatever log service your cloud has (CloudWatch, Cloud Logging, Loki…). Every line carries the context of the work it belongs to:

- **HTTP requests**: a `request_id` (nginx generates it and passes it on as `X-Request-ID`; it's also returned to the browser in the response header) and, once logged in, the `user_id`. Each request writes one access line with method, path, status and `duration_ms`.
- **Ingestion jobs**: `job_id` and `source_id`, on every line from the pipeline, the heartbeat and the auto-evaluation.

Query strings are never logged, by the backend or by nginx: the chat stream carries the user's question and conversation history in its URL. Container logs are rotated (10 MB × 5 files per service), so they can't fill the disk. On AWS they can go to **CloudWatch Logs** instead, searchable with Logs Insights ([docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md#6-logs-in-cloudwatch)).

```bash
# everything one request did (the id is in the response's X-Request-ID header)
docker compose -f docker-compose.prod.yml logs backend | grep <request_id>
# errors only
docker compose -f docker-compose.prod.yml logs backend worker | grep '"level": "ERROR"'
```

## Roadmap

Done in 2.0: evaluation harness · retrieval fixes (variant fusion, cached BM25) · validated citations + insufficient-evidence answer · SSRF / upload hardening · provider selection · corrective re-retrieval (CRAG) · MCP server · backend tests · backend tests in CI · multi-user auth with per-user retrieval isolation · per-user/per-IP rate limiting on chat, ingest, evaluate and auth · a production (non-dev) Docker Compose file · a durable ingestion job queue with a separate worker · structured JSON logging · versioned migrations · backups with an off-site S3 copy · AWS deployment with continuous deployment (OIDC + Systems Manager) and CloudWatch logs.

Next: run the full benchmark (2.0 alone, or against a rebuilt as-shipped baseline) · cross-encoder reranker ablation · an eval smoke gate in CI · a measured tool-calling agent compared against the fixed pipeline.

---

## Troubleshooting

- **`.env` not picked up** → it must live in `backend/`, not the repo root (config loads it relative to the backend's working directory).
- **`yt-dlp` "Requested format is not available"** → YouTube changed formats; run `pip install -U yt-dlp`.
- **Google Drive link fails** → the video must be shared as *"Anyone with the link."*
- **Model downloads look stuck** → first run pulls ~600 MB of models; subsequent runs use the cache/volumes.
- **Scanned PDF returns empty pages** → PyMuPDF can't read image-only PDFs; OCR them first (`ocrmypdf`).

---

## Project docs

[docs/](docs/) holds the 2.0 roadmap, the decision log, a progress log and the evaluation methodology.

## License

MIT — see [LICENSE](LICENSE).
