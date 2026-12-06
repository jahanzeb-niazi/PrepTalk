"""Loaders for the graded-answer datasets used to train the answer-quality scorer and the answer-type classifier.

Every loader returns one row per student answer with the columns:
    dataset, group (question id), question, reference, answer,
    y      quality in [0, 1] (for the scorer),
    label  answer type for the classifier: correct | incomplete | contradictory | off_topic  ("" if unknown)

  mohler       Mohler et al. 2011 (HF nkazi/MohlerASAG, CC-BY-4.0): data-structures answers graded 0-5 -> y = grade / 5
  scientsbank  SemEval-2013 Task 7 (HF nkazi/SciEntsBank, CC-BY-4.0): science answers with 5-way labels
  beetle       SemEval-2013 Task 7 (HF nkazi/Beetle, CC-BY-4.0): electronics tutoring answers with 5-way labels
SemEval 5-way labels: 0 correct, 1 contradictory, 2 partially_correct_incomplete, 3 irrelevant, 4 non_domain.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .. import config

SRA_LABELS = {0: "correct", 1: "contradictory", 2: "incomplete", 3: "off_topic", 4: "off_topic"}
SRA_QUALITY = {0: 1.0, 1: 0.0, 2: 0.5, 3: 0.0, 4: 0.0}
TYPES = ["correct", "incomplete", "contradictory", "off_topic"]
SPLITS = {"train": "train-00001", "test_ua": "test-ua-00001", "test_uq": "test-uq-00001", "test_ud": "test-ud-00001"}


def _clean_mohler(text: str) -> str:
    text = re.sub(r"\s*<STOP>\s*", ". ", str(text)).strip()
    return re.sub(r"([.!?])\.\s*", r"\1 ", text).strip(" .") + "."


def load_mohler() -> pd.DataFrame:
    raw = pd.read_parquet(config.RAW / "mohler" / "cleaned-oe-00001.parquet")
    df = pd.DataFrame({
        "dataset": "mohler", "group": "mohler:" + raw["id"].str.rsplit(".", n=1).str[0], "question": raw["question"].map(_clean_mohler),
        "reference": raw["instructor_answer"].map(_clean_mohler), "answer": raw["student_answer"].map(_clean_mohler),
        "y": raw["score_avg"].astype(float) / 5.0, "label": "",
        "unit": raw["id"].str.split(".").str[0], "score": raw["score_avg"].astype(float),
        "human1": np.where(~raw["id"].str.startswith(("E11", "E12")), np.floor(raw["score_grader_1"] + 0.5), np.nan),
        "human2": np.where(~raw["id"].str.startswith(("E11", "E12")), np.floor(raw["score_grader_2"] + 0.5), np.nan),
    })
    return df[df["answer"].str.len() > 1].reset_index(drop=True)


def load_sra(name: str, split: str = "train") -> pd.DataFrame:
    """SciEntsBank or Beetle split: train, test_ua (unseen answers), test_uq (unseen questions), test_ud (unseen domains)."""
    path = config.RAW / name / f"{SPLITS[split]}.parquet"
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_parquet(path)
    df = pd.DataFrame({
        "dataset": name, "group": f"{name}:" + raw["question"].astype(str).str.strip().str.lower(), "question": raw["question"].astype(str),
        "reference": raw["reference_answer"].astype(str), "answer": raw["student_answer"].astype(str),
        "y": raw["label"].map(SRA_QUALITY).astype(float), "label": raw["label"].map(SRA_LABELS),
    })
    return df[df["answer"].str.strip().str.len() > 0].reset_index(drop=True)


def feature_cache(df: pd.DataFrame, tag: str) -> np.ndarray:
    """Answer features for ``df``, cached on disk (the NLI model makes them slow to compute)."""
    import hashlib

    from .answer_features import FEATURE_NAMES, features_batch

    key = hashlib.sha1(("|".join(FEATURE_NAMES) + "".join(df["answer"]) + "".join(df["reference"])).encode("utf-8", "ignore")).hexdigest()[:12]
    path = config.PROCESSED / f"answer_features_{tag}_{key}.npy"
    if path.exists():
        return np.load(path)
    X = features_batch(df["answer"].tolist(), df["reference"].tolist())
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X
