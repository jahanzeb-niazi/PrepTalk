"""Trained question difficulty classifier (Easy / Medium / Hard), used to label the expanded question bank."""
from __future__ import annotations

import logging
from functools import lru_cache

from .. import config, embeddings

log = logging.getLogger(__name__)
MODEL_PATH = config.ROOT / "models" / "question_difficulty.joblib"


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


def predict(questions: list[str]) -> list[str]:
    """Difficulty for each question ("Medium" for all if the model is not trained)."""
    bundle = load()
    if bundle is None or not questions:
        return ["Medium"] * len(questions)
    X = embeddings.embed(list(questions)) if bundle["input"] == "sbert" else list(questions)
    return [str(p) for p in bundle["model"].predict(X)]
