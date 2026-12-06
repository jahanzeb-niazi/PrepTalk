"""Train and evaluate the question difficulty classifier, then use it to label the expanded question bank.

Task      : interview question text -> Easy | Medium | Hard
            The expanded bank (5,000+ questions) has no difficulty labels for most questions; the predictions let the
            interview respect the chosen difficulty and let follow-ups go easier after a weak answer or harder after a strong one.
Data      : questions with expert difficulty labels from three sources
              - AskedBefore CS Interview Questions (HF adithegod, CC-BY-4.0): 1,500 technical questions (aptitude/verbal excluded)
              - juasdexter Interview Questions (HF, Apache-2.0): 444 unique Java/PHP questions
              - Kaggle Software Engineering Interview Questions (syedmharis): 174 unique questions
Candidates: majority baseline, length-only logistic regression, TF-IDF (word + character) + Logistic Regression,
            TF-IDF + Linear SVM, Sentence-BERT + Logistic Regression.
Evaluation: stratified 5-fold CV (macro-F1) and leave-one-source-out (train on two sources, test on the third), which
            measures how well it transfers to a new question source such as the unlabelled bank.
Outputs   : models/question_difficulty.joblib, reports/difficulty_metrics.json, reports/figures/difficulty_comparison.png

    python scripts/train_difficulty.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import config, embeddings  # noqa: E402
from preptalk.ml.difficulty import MODEL_PATH  # noqa: E402

SEED = 42
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
EXTRA = config.RAW / "extra_questions"
NON_TECH = {"Quantitative Aptitude", "Logical Reasoning", "Verbal Ability", "Guesstimates & Case Studies"}


def load_labelled() -> pd.DataFrame:
    a = pd.read_csv(EXTRA / "askedbefore_cs_interview_questions.csv")
    a = a[~a["subject"].isin(NON_TECH)]
    j = pd.read_csv(EXTRA / "juasdexter_interview_questions.csv")
    k = pd.read_csv(config.RAW / "questions" / "Software Questions.csv", encoding="latin-1")
    df = pd.concat([pd.DataFrame({"question": a["question"], "label": a["difficulty"], "source": "AskedBefore"}),
                    pd.DataFrame({"question": j["question"], "label": j["level"], "source": "juasdexter"}),
                    pd.DataFrame({"question": k["Question"], "label": k["Difficulty"], "source": "Kaggle SE"})], ignore_index=True)
    df["question"] = df["question"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.title()
    df = df[df["label"].isin(["Easy", "Medium", "Hard"]) & (df["question"].str.len() > 8)]
    return df.drop_duplicates("question").reset_index(drop=True)


def length_features(texts):
    return np.array([[len(t.split()), t.count(",") + t.count(" and "), len(t)] for t in texts], dtype=float)


def candidates() -> dict:
    words = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    chars = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    return {
        "Majority-class baseline": ("text", DummyClassifier(strategy="most_frequent")),
        "Length-only logistic regression": ("text", make_pipeline(FunctionTransformer(length_features), LogisticRegression(max_iter=1000,
                                                                                                                       class_weight="balanced"))),
        "TF-IDF + Logistic Regression": ("text", make_pipeline(FeatureUnion([("w", words), ("c", chars)]),
                                                               LogisticRegression(C=4, max_iter=3000, class_weight="balanced"))),
        "TF-IDF + Linear SVM": ("text", make_pipeline(FeatureUnion([("w", clone(words)), ("c", clone(chars))]), LinearSVC(C=0.5, class_weight="balanced"))),
        "Sentence-BERT + Logistic Regression": ("sbert", LogisticRegression(C=2, max_iter=3000, class_weight="balanced")),
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_labelled()
    print(f"{len(df)} labelled questions: {df['label'].value_counts().to_dict()}  by source: {df['source'].value_counts().to_dict()}")
    texts, y = df["question"].to_numpy(), df["label"].to_numpy()
    emb = embeddings.embed(list(texts))
    inputs = {"text": texts, "sbert": emb}
    rows = []
    for name, (kind, est) in candidates().items():
        pred = cross_val_predict(est, inputs[kind], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        loso = {}
        for src in df["source"].unique():
            test = (df["source"] == src).to_numpy()
            m = clone(est).fit(inputs[kind][~test], y[~test])
            loso[src] = round(float(f1_score(y[test], m.predict(inputs[kind][test]), average="macro")), 4)
        rows.append({"model": name, "input": kind, "cv_accuracy": round(float(accuracy_score(y, pred)), 4),
                     "cv_macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "leave_one_source_out_macro_f1": loso,
                     "loso_mean": round(float(np.mean(list(loso.values()))), 4)})
        print(f"{name:38s} CV acc {rows[-1]['cv_accuracy']:.3f} macro-F1 {rows[-1]['cv_macro_f1']:.3f} | new-source macro-F1 {rows[-1]['loso_mean']:.3f} {loso}")
    best = max((r for r in rows if "baseline" not in r["model"]), key=lambda r: r["cv_macro_f1"] + r["loso_mean"])["model"]
    print("Selected (CV + new-source macro-F1):", best)
    kind, est = candidates()[best]
    final = est.fit(inputs[kind], y)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    yy = np.arange(len(rows))
    ax.barh(yy - 0.2, [r["cv_macro_f1"] for r in rows], 0.38, color="#2a78d6", label="5-fold CV")
    ax.barh(yy + 0.2, [r["loso_mean"] for r in rows], 0.38, color="#a3a29b", label="new question source")
    ax.set_yticks(yy, [r["model"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (Easy / Medium / Hard)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "difficulty_comparison.png")
    plt.close(fig)

    import joblib

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best, "input": kind}, MODEL_PATH, compress=3)
    out = {"task": "question text -> Easy | Medium | Hard", "datasets": ["AskedBefore (HF adithegod, CC-BY-4.0)", "juasdexter (HF, Apache-2.0)",
                                                                       "Kaggle Software Engineering Interview Questions"],
           "n": len(df), "label_distribution": df["label"].value_counts().to_dict(), "by_source": df["source"].value_counts().to_dict(),
           "candidates": rows, "selected_model": best}
    (REPORTS / "difficulty_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved models/question_difficulty.joblib and reports/difficulty_metrics.json")


if __name__ == "__main__":
    main()
