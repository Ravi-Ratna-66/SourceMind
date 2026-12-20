"""HuggingFace embedding wrapper (sentence-transformers all-MiniLM-L6-v2)."""
from __future__ import annotations

import logging

import threading
import time
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import settings

log = logging.getLogger(__name__)


_LOAD_LOCK = threading.Lock()
_LOAD_RETRIES = 3


def get_embedder() -> SentenceTransformer:
    """Load the embedding model once. The first query embeds several query variants
    in parallel threads; without the lock each one loaded its own copy of the model."""
    with _LOAD_LOCK:
        return _load_embedder()


@lru_cache(maxsize=1)
def _load_embedder() -> SentenceTransformer:
    log.info(f"loading model: {settings.EMBEDDING_MODEL} on {settings.EMBEDDING_DEVICE}")
    # On a cold cache (first run on a fresh machine/CI runner) this is a HuggingFace
    # Hub download; a transient network blip can leave a partial snapshot (e.g. a
    # missing 1_Pooling/config.json) that raises here. Retrying re-runs the whole
    # snapshot download rather than reusing the broken partial one.
    last_exc: Exception | None = None
    for attempt in range(1, _LOAD_RETRIES + 1):
        try:
            model = SentenceTransformer(settings.EMBEDDING_MODEL, device=settings.EMBEDDING_DEVICE)
            log.info("model loaded.")
            return model
        except Exception as e:
            last_exc = e
            log.warning(f"load attempt {attempt}/{_LOAD_RETRIES} failed: {e}")
            if attempt < _LOAD_RETRIES:
                time.sleep(2 * attempt)
    assert last_exc is not None
    raise last_exc


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return [v.tolist() for v in vectors]


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
