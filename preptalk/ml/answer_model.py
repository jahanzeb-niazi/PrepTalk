"""Loads the trained answer-quality model and turns its prediction into a 0-10 score."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from .. import config
from .answer_features import FEATURE_NAMES, features

log = logging.getLogger(__name__)
MODEL_PATH = config.ROOT / "models" / "answer_scorer.joblib"


@lru_cache(maxsize=1)
def load():
    """Return the saved bundle {"model", "feature_names", "metrics", ...} or None if not trained yet."""
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib

        bundle = joblib.load(MODEL_PATH)
        if bundle.get("feature_names") != FEATURE_NAMES:
            log.warning("answer_scorer.joblib was trained with different features; retrain it")
            return None
        return bundle
    except Exception as exc:
        log.warning("Could not load %s: %s", MODEL_PATH, exc)
        return None


def available() -> bool:
    return load() is not None


def predict(answer: str, reference: str) -> tuple[float, np.ndarray]:
    """Return (predicted quality in 0..1, feature vector). Raises RuntimeError if no model is trained."""
    bundle = load()
    if bundle is None:
        raise RuntimeError("Answer scorer model not trained. Run: python scripts/train_answer_scorer.py")
    x = features(answer, reference)
    y = float(bundle["model"].predict(x.reshape(1, -1))[0])
    return float(np.clip(y, 0.0, 1.0)), x


def uncertainty(x: np.ndarray) -> float | None:
    """Spread (standard deviation, 0..1 scale) of the Random Forest's trees for this answer: high = the model is unsure.

    Used to decide when a second opinion (LLM fact-check) is worth its cost. None for models without trees."""
    bundle = load()
    model = bundle["model"] if bundle else None
    trees = getattr(model, "estimators_", None)
    if trees is None or not hasattr(trees[0], "predict"):
        return None
    preds = np.array([t.predict(x.reshape(1, -1))[0] for t in trees])
    return float(preds.std())
