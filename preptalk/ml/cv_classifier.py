"""Loads the trained CV field classifier and predicts the professional field of a CV."""
from __future__ import annotations

import logging
import re
from functools import lru_cache

import numpy as np

from .. import config, embeddings

log = logging.getLogger(__name__)
MODEL_PATH = config.ROOT / "models" / "cv_classifier.joblib"


def clean_resume(text: str) -> str:
    """Same cleaning as in training: collapse whitespace, drop very long tokens (URLs, IDs)."""
    text = re.sub(r"\S{40,}", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def sbert_document_embedding(texts: list[str], words_per_chunk: int = 180, max_chunks: int = 8) -> np.ndarray:
    """Embed long documents: split into chunks that fit MiniLM's 256-token window, embed, average.

    MiniLM truncates input at 256 word pieces, so embedding a whole CV directly would only see its first
    paragraph. Averaging chunk embeddings uses the whole document.
    """
    chunks, owner = [], []
    for i, t in enumerate(texts):
        words = t.split()
        pieces = [" ".join(words[j : j + words_per_chunk]) for j in range(0, len(words), words_per_chunk)][:max_chunks] or [" "]
        chunks += pieces
        owner += [i] * len(pieces)
    vecs = embeddings.embed(chunks)
    owner = np.asarray(owner)
    out = np.vstack([vecs[owner == i].mean(axis=0) for i in range(len(texts))])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def load():
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib

        return joblib.load(MODEL_PATH)
    except Exception as exc:
        log.warning("Could not load %s: %s", MODEL_PATH, exc)
        return None


def available() -> bool:
    return load() is not None


def pretty(label: str) -> str:
    return label.replace("-", " ").title().replace("Hr", "HR").replace("Bpo", "BPO")


def predict(text: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Return the top-k (field, probability) pairs, most likely first. Empty list if no model."""
    bundle = load()
    if bundle is None:
        return []
    doc = clean_resume(text)
    if bundle["input"] == "sbert":
        X = sbert_document_embedding([doc])
    else:
        X = [doc]
    proba = bundle["model"].predict_proba(X)[0]
    classes = bundle["model"].classes_
    order = np.argsort(-proba)[:top_k]
    return [(pretty(str(classes[i])), float(proba[i])) for i in order]
