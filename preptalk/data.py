"""Dataset access. Uses prepared Kaggle data when present, otherwise the small bundled samples."""
from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import pandas as pd

from . import config, embeddings

log = logging.getLogger(__name__)

JOB_COLS = ["job_id", "title", "company", "location", "experience_level", "description"]
QUESTION_COLS = ["question", "answer", "category", "difficulty"]


def using_real_data() -> dict[str, bool]:
    return {
        "jobs": (config.PROCESSED / "jobs.csv").exists(),
        "questions": (config.PROCESSED / "questions.csv").exists(),
        "resumes": (config.PROCESSED / "sample_resumes.csv").exists(),
        "cv_classifier": (config.ROOT / "models" / "cv_classifier.joblib").exists(),
        "answer_scorer": (config.ROOT / "models" / "answer_scorer.joblib").exists(),
    }


def _read(name: str, cols: list[str]) -> pd.DataFrame:
    processed = config.PROCESSED / f"{name}.csv"
    if processed.exists():
        df = pd.read_csv(processed)
    else:
        df = pd.DataFrame(json.loads((config.SAMPLE / f"{name}.json").read_text()))
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols].fillna("").astype(str).reset_index(drop=True)


def load_jobs() -> pd.DataFrame:
    return _read("jobs", JOB_COLS)


def load_questions() -> pd.DataFrame:
    df = _read("questions", QUESTION_COLS)
    df["difficulty"] = df["difficulty"].str.strip().str.title().replace({"": "Medium"})
    return df[df["question"].str.len() > 8].reset_index(drop=True)


def load_sample_resumes() -> pd.DataFrame:
    """Hand-written student CVs first (the target users), then a few anonymised Kaggle Resume Dataset CVs."""
    cols = ["id", "category", "text"]
    bundled = pd.DataFrame(json.loads((config.SAMPLE / "sample_resumes.json").read_text()))[cols]
    kaggle = config.PROCESSED / "sample_resumes.csv"
    if kaggle.exists():
        k = pd.read_csv(kaggle).fillna("").astype(str)[cols]
        k["id"] = "kaggle-" + k["id"]
        bundled = pd.concat([bundled, k], ignore_index=True)
    return bundled.reset_index(drop=True)


def cached_embeddings(name: str, texts: list[str]) -> np.ndarray:
    """Embed ``texts`` once and reuse; the cache key covers content, order and backend."""
    digest = hashlib.sha1(("\x1f".join(texts) + embeddings.backend() + config.SBERT_MODEL).encode("utf-8", "ignore")).hexdigest()[:16]
    for folder in (config.PROCESSED, config.CACHE):
        path = folder / f"{name}_{digest}.npy"
        if path.exists():
            return np.load(path)
    vectors = embeddings.embed(texts)
    try:
        config.CACHE.mkdir(parents=True, exist_ok=True)
        np.save(config.CACHE / f"{name}_{digest}.npy", vectors)
    except OSError as exc:
        log.warning("Could not cache embeddings: %s", exc)
    return vectors


def job_text(row) -> str:
    return f"{row['title']}. {row['description']}"[:2000]


def predict_resume_category(text: str) -> tuple[str, float]:
    """Most likely professional field of a CV, from the trained classifier (see preptalk/ml/cv_classifier.py)."""
    from .ml import cv_classifier

    top = cv_classifier.predict(text, top_k=1)
    return top[0] if top else ("", 0.0)
