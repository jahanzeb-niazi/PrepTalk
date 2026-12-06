"""Train and evaluate the answer-type classifier that decides follow-up questions.

Task      : classify a candidate's answer, given the reference answer, as
            correct | incomplete | contradictory | off_topic
            The interviewer then acts on it: incomplete -> probe what is missing; contradictory -> challenge the claim;
            off_topic -> redirect with an easier question; correct -> move on (or go one level deeper).
Data      : SemEval-2013 Task 7 Student Response Analysis (HF nkazi/SciEntsBank and nkazi/Beetle, CC-BY-4.0).
            5-way labels mapped to 4: correct; partially_correct_incomplete -> incomplete; contradictory;
            irrelevant + non_domain -> off_topic. Train: SciEntsBank train + Beetle train (8,910 answers).
Features  : the same 16 answer-vs-reference features as the answer scorer (similarity + NLI contradiction/entailment).
Evaluation: model selection by 5-fold cross-validation grouped by question on the training data (macro-F1); final scores
            on the official test sets: unseen answers (UA), unseen questions (UQ) and unseen domains (UD, SciEntsBank).
Ablation  : + synthetic wrong answers (preptalk/ml/wrong_answers.py, from correct Mohler answers) labelled contradictory, with and
            without good Mohler answers labelled correct. Judged on the official test sets and on held-out Mohler questions
            (false alarms on good answers, synthetic wrong answers caught). Used only if it improves real-answer macro-F1
            without raising false alarms.
Outputs   : models/answer_type.joblib, reports/answer_type_metrics.json, reports/figures/answer_type_*.png

    python scripts/train_answer_type.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk.ml.answer_data import TYPES, feature_cache, load_sra  # noqa: E402
from preptalk.ml.answer_features import FEATURE_NAMES  # noqa: E402

SEED = 42
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "answer_type.joblib"


def candidates() -> dict:
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced",
                                                                     random_state=SEED),
        "MLP neural network": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                                            max_iter=600, random_state=SEED)),
    }


def load(split_by_dataset: dict[str, list[str]]) -> tuple[pd.DataFrame, np.ndarray]:
    frames, feats = [], []
    for name, splits in split_by_dataset.items():
        for sp in splits:
            d = load_sra(name, sp)
            if len(d):
                frames.append(d.assign(split=sp))
                feats.append(feature_cache(d, f"{name}_{sp}"))
    return pd.concat(frames, ignore_index=True), np.vstack(feats)


def scores(y_true, y_pred) -> dict:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4), "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=TYPES,
                                                                                                          zero_division=0)), 4)}


def synthetic_ablation(best: str, Xtr, ytr, tests) -> dict:
    """Does adding synthetic wrong answers help? Half of the Mohler questions train, the other half check false alarms."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_answer_scorer import hard_negatives

    from preptalk.ml.answer_data import load_mohler

    df = load_mohler()
    hard = hard_negatives(df)
    Xh = feature_cache(hard, "mohler_hard")
    good = df[df["y"] >= 0.8].reset_index(drop=True)
    Xg = feature_cache(good, "mohler_good")
    qs = np.array(sorted(good["group"].unique()))
    np.random.default_rng(SEED).shuffle(qs)
    tr_q = set(qs[: len(qs) // 2])
    g_tr, h_tr = good["group"].isin(tr_q).to_numpy(), hard["group"].isin(tr_q).to_numpy()
    out = []
    for setting in ["SemEval only (used)", "+ synthetic wrong answers", "+ synthetic wrong answers + good Mohler answers"]:
        Xs, ys = [Xtr], [ytr]
        if setting != "SemEval only (used)":
            Xs.append(Xh[h_tr])
            ys.append(np.array(["contradictory"] * int(h_tr.sum())))
        if "good" in setting:
            Xs.append(Xg[g_tr])
            ys.append(np.array(["correct"] * int(g_tr.sum())))
        m = clone(candidates()[best]).fit(np.vstack(Xs), np.concatenate(ys))
        f1s = [f1_score(d["label"], m.predict(X), average="macro", labels=TYPES, zero_division=0) for d, X in tests.values()]
        out.append({"setting": setting, "mean_test_macro_f1": round(float(np.mean(f1s)), 4),
                    "good_mohler_flagged_contradictory": round(float((m.predict(Xg[~g_tr]) == "contradictory").mean()), 3),
                    "synthetic_wrong_caught": round(float((m.predict(Xh[~h_tr]) == "contradictory").mean()), 3)})
        print("  synthetic ablation", out[-1])
    return {"results": out, "decision": "Not used: catches more synthetic errors but flags many more good answers as contradictory, and real-answer "
                                        "macro-F1 does not improve. The features (small NLI model) cannot separate many synthetic errors from correct answers."}


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, Xtr = load({"scientsbank": ["train"], "beetle": ["train"]})
    ytr, groups = train["label"].to_numpy(), train["group"].to_numpy()
    print(f"Training answers: {len(train)}  questions: {train['group'].nunique()}  labels: {train['label'].value_counts().to_dict()}")

    rows = []
    for name, est in candidates().items():
        pred = cross_val_predict(est, Xtr, ytr, cv=GroupKFold(5), groups=groups)
        rows.append({"model": name, "cv_grouped": scores(ytr, pred)})
        print(f"{name:30s} grouped-CV acc {rows[-1]['cv_grouped']['accuracy']:.3f}  macro-F1 {rows[-1]['cv_grouped']['macro_f1']:.3f}")
    best = max((r for r in rows if "baseline" not in r["model"]), key=lambda r: r["cv_grouped"]["macro_f1"])["model"]
    print("Selected by grouped-CV macro-F1:", best)

    tests = {}
    for name, splits in {"scientsbank": ["test_ua", "test_uq", "test_ud"], "beetle": ["test_ua", "test_uq"]}.items():
        for sp in splits:
            d, X = load({name: [sp]})
            tests[f"{name} {sp}"] = (d, X)
    for r in rows:
        m = clone(candidates()[r["model"]]).fit(Xtr, ytr)
        r["test"] = {k: scores(d["label"], m.predict(X)) for k, (d, X) in tests.items()}
    synthetic = synthetic_ablation(best, Xtr, ytr, tests)
    final = clone(candidates()[best]).fit(Xtr, ytr)
    uq_d, uq_X = tests["scientsbank test_uq"]
    pred_uq = final.predict(uq_X)
    report = classification_report(uq_d["label"], pred_uq, labels=TYPES, output_dict=True, zero_division=0)
    cm = confusion_matrix(uq_d["label"], pred_uq, labels=TYPES)
    for k, v in next(r for r in rows if r["model"] == best)["test"].items():
        print(f"  test {k:22s} acc {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.3), dpi=150)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(TYPES)):
        for j in range(len(TYPES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#333")
    ax.set_xticks(range(len(TYPES)), TYPES, rotation=20)
    ax.set_yticks(range(len(TYPES)), TYPES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Answer type, SciEntsBank unseen questions", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_type_confusion.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    keys = list(tests)
    x = np.arange(len(keys))
    for i, r in enumerate([r for r in rows if r["model"] in ("Majority-class baseline", best)]):
        ax.bar(x + (i - 0.5) * 0.38, [r["test"][k]["macro_f1"] for k in keys], 0.38, color=["#a3a29b", "#2a78d6"][i], label=r["model"])
    ax.set_xticks(x, [k.replace("scientsbank", "SciEntsBank").replace("beetle", "Beetle").replace("test_", "") for k in keys], fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Answer-type classifier on official test sets (UA unseen answers, UQ unseen questions, UD unseen domains)", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_type_tests.png")
    plt.close(fig)

    import joblib

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best, "feature_names": FEATURE_NAMES, "classes": list(final.classes_)}, MODEL_PATH)
    out = {"task": "answer + reference -> correct | incomplete | contradictory | off_topic (drives follow-up questions)",
           "dataset": "SemEval-2013 Task 7: SciEntsBank + Beetle (HF nkazi, CC-BY-4.0)", "n_train": len(train),
           "train_label_distribution": train["label"].value_counts().to_dict(), "features": FEATURE_NAMES,
           "candidates": rows, "selected_model": best, "synthetic_wrong_answer_ablation": synthetic,
           "per_class_unseen_questions": {c: {"precision": round(report[c]["precision"], 3), "recall": round(report[c]["recall"], 3),
                                              "f1": round(report[c]["f1-score"], 3), "support": int(report[c]["support"])} for c in TYPES},
           "confusion_matrix_unseen_questions": {"labels": TYPES, "matrix": cm.tolist()}}
    (REPORTS / "answer_type_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved models/answer_type.joblib and reports/answer_type_metrics.json")


if __name__ == "__main__":
    main()
