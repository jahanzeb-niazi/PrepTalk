"""Trained answer-type classifier (SciEntsBank + Beetle): correct | incomplete | contradictory | off_topic.

PrepTalk's interviewer uses the predicted type to decide what to do after an answer:
correct -> move on, incomplete -> probe what is missing, contradictory -> challenge, off_topic -> easier related question.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from .. import config
from .answer_features import FEATURE_NAMES, features

log = logging.getLogger(__name__)
MODEL_PATH = config.ROOT / "models" / "answer_type.joblib"


@lru_cache(maxsize=1)
def load():
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib

        bundle = joblib.load(MODEL_PATH)
        return bundle if bundle.get("feature_names") == FEATURE_NAMES else None
    except Exception as exc:
        log.warning("Could not load %s: %s", MODEL_PATH, exc)
        return None


def available() -> bool:
    return load() is not None


def predict(answer: str, reference: str) -> tuple[str, dict[str, float]]:
    """Return (most likely type, probability per type)."""
    bundle = load()
    if bundle is None:
        raise RuntimeError("Answer-type model not trained. Run: python scripts/train_answer_type.py")
    proba = bundle["model"].predict_proba(features(answer, reference).reshape(1, -1))[0]
    probs = {str(c): float(p) for c, p in zip(bundle["model"].classes_, proba)}
    return max(probs, key=probs.get), probs
