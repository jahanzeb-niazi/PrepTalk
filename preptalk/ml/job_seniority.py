"""Trained job seniority classifier (LinkedIn Job Postings): predicts entry / associate / senior for a posting."""
from __future__ import annotations

import logging
import re
from functools import lru_cache

from .. import config

log = logging.getLogger(__name__)
MODEL_PATH = config.ROOT / "models" / "job_seniority.joblib"
CLASSES = ["entry", "associate", "senior"]


def job_text(title: str, description: str) -> str:
    """Same text representation in training and in the app: the title repeated (it carries most signal) + description."""
    title = re.sub(r"\s+", " ", str(title)).strip()
    desc = re.sub(r"\s+", " ", str(description)).strip()[:3000]
    return f"{title}. {title}. {desc}"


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


def predict(titles: list[str], descriptions: list[str]) -> list[dict[str, float]]:
    """Per posting: {"entry": p, "associate": p, "senior": p, "suitability": P(entry) + 0.5 P(associate)}."""
    bundle = load()
    if bundle is None or not titles:
        return [{} for _ in titles]
    proba = bundle["model"].predict_proba([job_text(t, d) for t, d in zip(titles, descriptions)])
    classes = list(bundle["model"].classes_)
    out = []
    for row in proba:
        p = {c: float(row[classes.index(c)]) for c in CLASSES}
        p["suitability"] = p["entry"] + 0.5 * p["associate"]
        out.append(p)
    return out
