"""
Calibrate RELEVANCE_MIN_SCORE: the off-topic gate at the top of retrieve().

The gate compares a question's best dense (MiniLM cosine) match against a
threshold, and treats anything below it as "nothing relevant here" -- so an
off-topic question costs no query-expansion calls and no main-model call.

It must never block a real question. This measures, against the already
ingested eval corpus (isolated `sourcemind_eval` collection, read-only):

  * answerable   -- every answerable pilot question vs. its own document
  * unanswerable -- the pilot's in-domain unanswerable questions vs. their
                    document (reported only: the gate is NOT meant to catch
                    these; they are on-topic and the LLM abstains on them)
  * off_topic    -- clearly off-domain probe questions (below) vs. every
                    document, and vs. the whole corpus (the global-chat case)

and writes eval/results/relevance_gate/calibration.json. No LLM calls.

    python -m eval.tools.relevance_calibration
"""
from __future__ import annotations

import asyncio
import json
import statistics

import yaml

from eval.bootstrap import setup_backend
from eval.paths import DATASETS_DIR, MANIFEST, RESULTS_DIR

# Clearly off-domain for this corpus (RAG/IR papers, NIST security/AI
# frameworks, census and Fed reports, MIT AI/algorithms/linear-algebra
# lectures). Written for this probe; not tuned against the scores.
OFF_TOPIC = [
    "How long should I boil spaghetti for it to be al dente?",
    "What is a good recipe for chocolate chip cookies?",
    "Who won the FIFA World Cup in 2014?",
    "How many players are on a basketball team on the court?",
    "What's the best time of year to visit Japan for cherry blossoms?",
    "How do I get red wine stains out of a carpet?",
    "Which planet in our solar system has the most moons?",
    "How often should I water a snake plant?",
    "What is the plot of the movie Titanic?",
    "How do you train a puppy to stop biting?",
    "What are the lyrics to Happy Birthday?",
    "How do I change a flat tire on a bicycle?",
    "What is the capital city of Australia?",
    "Which yoga poses help with lower back pain?",
    "How do I make cold brew coffee at home?",
    "Who painted the Mona Lisa?",
    "What should I pack for a week-long beach vacation?",
    "How do I knit a scarf for beginners?",
    "What is the tallest mountain in Africa?",
    "How can I improve my golf swing?",
]


def _summary(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {
        "n": len(xs),
        "min": round(xs[0], 4),
        "p05": round(xs[max(0, int(0.05 * len(xs)) - 1)], 4),
        "median": round(statistics.median(xs), 4),
        "max": round(xs[-1], 4),
    }


async def _main() -> dict:
    from core.embedder import embed_text
    from db.postgres import Database
    from db.qdrant import QdrantStore

    await Database.connect()
    await QdrantStore.connect()

    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    url_by_key = {e["key"]: e.get("url") for e in manifest.get("videos", [])}

    rows = await Database.fetch("SELECT id, filename, youtube_url FROM sources WHERE status = 'ready'")
    by_filename = {r["filename"]: r["id"] for r in rows if r["filename"]}
    by_url = {r["youtube_url"]: r["id"] for r in rows if r["youtube_url"]}

    def source_for(doc: str):
        return by_filename.get(f"{doc}.pdf") or by_url.get(url_by_key.get(doc))

    async def top(question: str, source_id=None) -> float:
        vec = await asyncio.to_thread(embed_text, question)
        hits = await QdrantStore.search(query_vector=vec, source_id=source_id, top_k=1)
        return hits[0]["score"] if hits else 0.0

    pilot = [json.loads(line) for line in (DATASETS_DIR / "pilot.jsonl").open(encoding="utf-8") if line.strip()]
    answerable, unanswerable, missing = [], [], []
    for q in pilot:
        sid = source_for(q["doc"])
        if sid is None:
            missing.append(q["doc"])
            continue
        s = await top(q["question"], sid)
        (answerable if q["answerable"] else unanswerable).append(
            {"id": q["id"], "category": q["category"], "doc": q["doc"], "score": round(s, 4)}
        )

    doc_ids = sorted({source_for(q["doc"]) for q in pilot if source_for(q["doc"])}, key=str)
    off_per_doc = [await top(q, sid) for q in OFF_TOPIC for sid in doc_ids]
    off_global = [await top(q, None) for q in OFF_TOPIC]

    await QdrantStore.disconnect()
    await Database.disconnect()

    return {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "metric": "top-1 dense cosine of the original question",
        "documents": len(doc_ids),
        "missing_docs": sorted(set(missing)),
        "answerable": _summary([r["score"] for r in answerable]),
        "unanswerable_in_domain": _summary([r["score"] for r in unanswerable]),
        "off_topic_per_document": _summary(off_per_doc),
        "off_topic_whole_corpus": _summary(off_global),
        "lowest_answerable": sorted(answerable, key=lambda r: r["score"])[:5],
        # What each candidate threshold would do: fraction of each set gated.
        "sweep": [
            {
                "threshold": t,
                "answerable_blocked": sum(r["score"] < t for r in answerable),
                "unanswerable_blocked": sum(r["score"] < t for r in unanswerable),
                "off_topic_per_document_blocked": round(sum(s < t for s in off_per_doc) / len(off_per_doc), 3),
                "off_topic_whole_corpus_blocked": round(sum(s < t for s in off_global) / len(off_global), 3),
            }
            for t in (0.05, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30)
        ],
    }


def main() -> None:
    setup_backend()
    result = asyncio.run(_main())
    out = RESULTS_DIR / "relevance_gate" / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
