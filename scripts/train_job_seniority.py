"""Train and evaluate the job seniority classifier on the LinkedIn Job Postings dataset.

Task      : posting title + description -> entry | associate | senior
            Used to rank and filter currently open jobs for students and fresh graduates (live job APIs rarely state
            the seniority, and title keywords such as "Senior" miss most cases).
Data      : Kaggle arshkon/linkedin-job-postings, postings.csv. Target = formatted_experience_level:
            Internship + Entry level -> entry; Associate -> associate; Mid-Senior level + Director + Executive -> senior.
            Postings without a level are dropped; duplicate descriptions removed.
Candidates: majority baseline, keyword rules (PrepTalk v1: "senior/lead/head..." vs "junior/intern/graduate..."),
            TF-IDF + Logistic Regression, TF-IDF + Linear SVM (calibrated), TF-IDF + Complement Naive Bayes.
Evaluation: stratified 80/20 split; model selection by 3-fold CV on the training part (macro-F1); test set used once.
            Also reports how well P(entry) + 0.5 P(associate) separates entry-friendly from senior jobs (ROC-AUC).
Outputs   : models/job_seniority.joblib, reports/job_seniority_metrics.json, reports/figures/job_seniority_*.png

    python scripts/train_job_seniority.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import config  # noqa: E402
from preptalk.ml.job_seniority import CLASSES, MODEL_PATH, job_text  # noqa: E402

SEED = 42
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
LEVELS = {"Internship": "entry", "Entry level": "entry", "Associate": "associate", "Mid-Senior level": "senior", "Director": "senior",
          "Executive": "senior"}


class KeywordRules(BaseEstimator, ClassifierMixin):
    """PrepTalk v1 rule: title keywords. Not trained; kept as a baseline."""

    senior = re.compile(r"\b(senior|sr\.?|lead|principal|head|director|manager|staff|architect|vp|chief)\b", re.I)
    junior = re.compile(r"\b(junior|jr\.?|graduate|intern|internship|entry|trainee)\b", re.I)

    def fit(self, X, y):
        self.classes_ = np.array(CLASSES)
        return self

    def predict(self, X):
        out = []
        for t in X:
            title = t.split(".")[0]
            out.append("senior" if self.senior.search(title) else "entry" if self.junior.search(title) else "associate")
        return np.array(out)

    def predict_proba(self, X):
        p = self.predict(X)
        return np.array([[1.0 * (c == k) for k in CLASSES] for c in p])


def candidates() -> dict:
    tfidf = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=80000, stop_words="english")
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Keyword rules (v1, untrained)": KeywordRules(),
        "TF-IDF + Logistic Regression": make_pipeline(TfidfVectorizer(**tfidf), LogisticRegression(C=4, max_iter=2000, class_weight="balanced")),
        "TF-IDF + Linear SVM": make_pipeline(TfidfVectorizer(**tfidf), CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3)),
        "TF-IDF + Complement Naive Bayes": make_pipeline(TfidfVectorizer(**tfidf), ComplementNB(alpha=0.3)),
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(config.RAW / "jobs" / "postings.csv", usecols=["title", "description", "formatted_experience_level"], low_memory=False)
    raw = raw.dropna(subset=["title", "description", "formatted_experience_level"])
    raw = raw[raw["formatted_experience_level"].isin(LEVELS)].drop_duplicates("description")
    raw = raw[raw["description"].str.len() > 200]
    df = pd.DataFrame({"text": [job_text(t, d) for t, d in zip(raw["title"], raw["description"])], "label": raw["formatted_experience_level"].map(LEVELS)})
    print(f"{len(df)} labelled postings: {df['label'].value_counts().to_dict()}")
    tr, te = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    # Model selection on a 30k sample of the training part keeps CV affordable on a laptop.
    sel = tr.sample(min(30000, len(tr)), random_state=SEED)
    rows = []
    for name, est in candidates().items():
        cv = cross_validate(est, sel["text"].to_numpy(), sel["label"].to_numpy(), cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                            scoring=["accuracy", "f1_macro"])
        rows.append({"model": name, "cv_accuracy": round(float(cv["test_accuracy"].mean()), 4), "cv_macro_f1": round(float(cv["test_f1_macro"].mean()), 4)})
        print(f"{name:34s} CV acc {rows[-1]['cv_accuracy']:.3f}  macro-F1 {rows[-1]['cv_macro_f1']:.3f}")
    best = max((r for r in rows if "baseline" not in r["model"] and "rules" not in r["model"]), key=lambda r: r["cv_macro_f1"])["model"]
    print("Selected by CV macro-F1:", best)

    for r in rows:
        m = candidates()[r["model"]].fit(tr["text"].to_numpy(), tr["label"].to_numpy())
        pred = m.predict(te["text"].to_numpy())
        r["test_accuracy"] = round(float(accuracy_score(te["label"], pred)), 4)
        r["test_macro_f1"] = round(float(f1_score(te["label"], pred, average="macro")), 4)
        proba = m.predict_proba(te["text"].to_numpy())
        cls = list(m.classes_)
        suit = proba[:, cls.index("entry")] + 0.5 * proba[:, cls.index("associate")]
        mask = te["label"] != "associate"
        r["entry_vs_senior_auc"] = round(float(roc_auc_score((te["label"][mask] == "entry").astype(int), suit[mask.to_numpy()])), 4)
        if r["model"] == best:
            final, best_pred = m, pred
    report = classification_report(te["label"], best_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(te["label"], best_pred, labels=CLASSES)
    b = next(r for r in rows if r["model"] == best)
    print(f"Test: acc {b['test_accuracy']:.3f}  macro-F1 {b['test_macro_f1']:.3f}  entry-vs-senior AUC {b['entry_vs_senior_auc']:.3f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4), dpi=150)
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#333")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("LinkedIn experience level")
    ax.set_title("Job seniority, held-out postings", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "job_seniority_confusion.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    names, vals = [r["model"] for r in rows], [r["test_macro_f1"] for r in rows]
    ax.barh(range(len(names)), vals, color=["#2a78d6" if n == best else "#a3a29b" for n in names], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 on held-out LinkedIn postings")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "job_seniority_comparison.png")
    plt.close(fig)

    import joblib

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best}, MODEL_PATH, compress=3)
    out = {"task": "job title + description -> entry | associate | senior", "dataset": "Kaggle LinkedIn Job Postings (arshkon), postings.csv",
           "label_mapping": LEVELS, "n_total": len(df), "n_train": len(tr), "n_test": len(te), "class_distribution": df["label"].value_counts().to_dict(),
           "model_selection": "3-fold stratified CV on a 30k sample of the training split, macro-F1", "candidates": rows, "selected_model": best,
           "per_class": {c: {"precision": round(report[c]["precision"], 3), "recall": round(report[c]["recall"], 3), "f1": round(report[c]["f1-score"], 3)}
                         for c in CLASSES}, "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()}}
    (REPORTS / "job_seniority_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved models/job_seniority.joblib and reports/job_seniority_metrics.json")


if __name__ == "__main__":
    main()
