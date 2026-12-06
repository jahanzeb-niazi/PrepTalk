"""Train and evaluate the CV field classifier on the Kaggle Resume Dataset.

Task      : multi-class text classification, CV text -> one of 24 job categories
Data      : data/raw/resumes/Resume/Resume.csv  (columns ID, Resume_str, Resume_html, Category)
Protocol  : stratified 80/20 train/test split (seed 42); model selection by 5-fold stratified
            cross-validation on the training part only; the test part is used once, at the end.
Candidates: majority-class baseline, TF-IDF + Logistic Regression, TF-IDF + Linear SVM,
            SBERT embeddings + Logistic Regression, SBERT embeddings + MLP neural network
Metrics   : accuracy, macro-F1 (every category counts equally), weighted-F1, top-3 accuracy
Outputs   : models/cv_classifier.joblib, reports/cv_classifier_metrics.json,
            reports/figures/cv_confusion_matrix.png, reports/figures/cv_model_comparison.png

    python scripts/train_cv_classifier.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import config, embeddings  # noqa: E402
from preptalk.ml.cv_classifier import MODEL_PATH, clean_resume, sbert_document_embedding  # noqa: E402

SEED = 42
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def load_data() -> pd.DataFrame:
    path = config.RAW / "resumes" / "Resume" / "Resume.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run: python scripts/download_data.py resumes")
    df = pd.read_csv(path)[["ID", "Resume_str", "Category"]].dropna()
    df["text"] = df["Resume_str"].map(clean_resume)
    before = len(df)
    df = df[df["text"].str.split().str.len() >= 50].drop_duplicates("text").reset_index(drop=True)
    print(f"Loaded {before} resumes, kept {len(df)} after removing near-empty and duplicate texts; {df['Category'].nunique()} categories")
    return df


def candidates() -> dict[str, tuple[str, object]]:
    """name -> (input type, unfitted estimator). Input type is 'text' (raw string) or 'sbert' (embedding)."""
    tfidf = dict(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=60000, stop_words="english")
    return {
        "Majority-class baseline": ("text", DummyClassifier(strategy="most_frequent")),
        "TF-IDF + Logistic Regression": ("text", make_pipeline(TfidfVectorizer(**tfidf), LogisticRegression(C=10, max_iter=3000))),
        # LinearSVC has no probabilities; calibration adds them (needed for top-3 and the app's confidence).
        "TF-IDF + Linear SVM": ("text", make_pipeline(TfidfVectorizer(**tfidf), CalibratedClassifierCV(LinearSVC(C=0.5), cv=3))),
        "SBERT + Logistic Regression": ("sbert", LogisticRegression(C=10, max_iter=3000)),
        "SBERT + MLP (neural network)": ("sbert", MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True,
                                                                  max_iter=500, random_state=SEED)),
    }


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if norm[i, j] > 0.55 else "#333")
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title("CV field classifier - confusion matrix on the held-out test set\n(cell = count, colour = share of the true category)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_comparison(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"] for r in rows]
    vals = [r["cv_macro_f1_mean"] for r in rows]
    errs = [r["cv_macro_f1_std"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    y = np.arange(len(names))
    ax.barh(y, vals, xerr=errs, color="#2a78d6", height=0.55, error_kw=dict(ecolor="#52514e", capsize=3))
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1, 5-fold cross-validation on the training set (mean ± std)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_data()
    train, test = train_test_split(df, test_size=0.2, stratify=df["Category"], random_state=SEED)
    y_train, y_test = train["Category"].to_numpy(), test["Category"].to_numpy()
    print(f"Train {len(train)}  Test {len(test)}")

    if embeddings.backend() != "sbert":
        sys.exit("Sentence-BERT could not be loaded; it is required for the SBERT candidates.")
    t = time.time()
    emb_train = sbert_document_embedding(train["text"].tolist())
    emb_test = sbert_document_embedding(test["text"].tolist())
    print(f"SBERT document embeddings: {emb_train.shape} in {time.time() - t:.0f}s")
    inputs = {"text": (train["text"].to_numpy(), test["text"].to_numpy()), "sbert": (emb_train, emb_test)}

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, (kind, est) in candidates().items():
        t = time.time()
        cv = cross_validate(est, inputs[kind][0], y_train, cv=folds, scoring=["accuracy", "f1_macro"], n_jobs=1)
        rows.append({
            "model": name, "input": kind,
            "cv_accuracy_mean": round(float(cv["test_accuracy"].mean()), 4),
            "cv_macro_f1_mean": round(float(cv["test_f1_macro"].mean()), 4),
            "cv_macro_f1_std": round(float(cv["test_f1_macro"].std()), 4),
        })
        print(f"{name:32s} CV acc {rows[-1]['cv_accuracy_mean']:.3f}  macro-F1 {rows[-1]['cv_macro_f1_mean']:.3f} ± {rows[-1]['cv_macro_f1_std']:.3f}  ({time.time() - t:.0f}s)")

    best = max((r for r in rows if "baseline" not in r["model"]), key=lambda r: r["cv_macro_f1_mean"])
    kind, model = candidates()[best["model"]]
    print(f"\nSelected by CV macro-F1: {best['model']}")

    # Final evaluation on the untouched test set, for every candidate (reported) and the selected one (saved).
    for r in rows:
        k, est = candidates()[r["model"]]
        est.fit(inputs[k][0], y_train)
        pred = est.predict(inputs[k][1])
        r["test_accuracy"] = round(accuracy_score(y_test, pred), 4)
        r["test_macro_f1"] = round(f1_score(y_test, pred, average="macro"), 4)
        if r["model"] == best["model"]:
            model = est
    pred = model.predict(inputs[kind][1])
    proba = model.predict_proba(inputs[kind][1])
    labels = list(model.classes_)
    test_metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, pred, average="weighted"), 4),
        "top3_accuracy": round(top_k_accuracy_score(y_test, proba, k=3, labels=labels), 4),
    }
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    per_class = {c: {"precision": round(report[c]["precision"], 3), "recall": round(report[c]["recall"], 3),
                     "f1": round(report[c]["f1-score"], 3), "support": int(report[c]["support"])} for c in labels}
    print("Test:", test_metrics)
    print(classification_report(y_test, pred, zero_division=0))

    cm = confusion_matrix(y_test, pred, labels=labels)
    pretty = [c.replace("-", " ").title() for c in labels]
    plot_confusion(cm, pretty, FIGURES / "cv_confusion_matrix.png")
    plot_comparison(rows, FIGURES / "cv_model_comparison.png")
    confusions = sorted(((int(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]), reverse=True)[:8]

    # Refit the selected model on all data (train + test) for use in the app; metrics above stay test-set numbers.
    all_X = np.vstack([emb_train, emb_test]) if kind == "sbert" else np.concatenate(inputs["text"])
    final = candidates()[best["model"]][1].fit(all_X, np.concatenate([y_train, y_test]))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    import joblib

    joblib.dump({"model": final, "input": kind, "name": best["model"], "test_metrics": test_metrics}, MODEL_PATH)

    out = {
        "task": "CV text -> job category (24 classes)", "dataset": "Kaggle Resume Dataset (snehaanbhawal/resume-dataset)",
        "n_total": len(df), "n_train": len(train), "n_test": len(test), "seed": SEED,
        "model_selection": "5-fold stratified CV on the training split, criterion macro-F1",
        "candidates": rows, "selected_model": best["model"], "test_metrics": test_metrics,
        "per_class": per_class, "top_confusions": [{"count": c, "true": a, "predicted": b} for c, a, b in confusions],
        "class_distribution": df["Category"].value_counts().to_dict(),
    }
    (REPORTS / "cv_classifier_metrics.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} and reports/cv_classifier_metrics.json")


if __name__ == "__main__":
    main()
