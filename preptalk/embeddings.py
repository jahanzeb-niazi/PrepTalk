"""Sentence-BERT wrapper with an offline hashing fallback so the demo never hard-fails."""
from __future__ import annotations

import logging
import threading

import numpy as np

from . import config

log = logging.getLogger(__name__)
_lock = threading.Lock()
_model = None
_backend = None  # "sbert" | "hashing"


def _load():
    global _model, _backend
    with _lock:
        if _backend:
            return
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(config.SBERT_MODEL, device="cpu")
            _backend = "sbert"
        except Exception as exc:  # no network / package missing
            log.warning("SBERT unavailable (%s); using hashing fallback", exc)
            from sklearn.feature_extraction.text import HashingVectorizer

            _model = HashingVectorizer(n_features=2048, ngram_range=(1, 2), stop_words="english", norm="l2", alternate_sign=False)
            _backend = "hashing"


def backend() -> str:
    _load()
    return _backend


def embed(texts: list[str] | str, batch_size: int = 64) -> np.ndarray:
    """L2-normalised embeddings, shape (n, d). Dot product == cosine similarity."""
    if isinstance(texts, str):
        texts = [texts]
    _load()
    texts = [t if isinstance(t, str) and t.strip() else " " for t in texts]
    if _backend == "sbert":
        return np.asarray(
            _model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
    return _model.transform(texts).toarray().astype(np.float32)


def cosine(a: str, b: str) -> float:
    va, vb = embed([a, b])
    return float(np.clip(va @ vb, -1.0, 1.0))


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(a @ b.T, -1.0, 1.0)
