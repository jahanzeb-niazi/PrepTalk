"""Train and evaluate the answer-quality scorer (regression: answer + reference answer -> quality 0..1).

Data
  Mohler ASAG (HF nkazi/MohlerASAG, CC-BY-4.0): 2,273 data-structures answers graded 0-5 by two graders  -> y = grade / 5
  SciEntsBank + Beetle train (HF nkazi, CC-BY-4.0, SemEval-2013 Task 7): 8,910 more answers with 5-way labels mapped to
      correct = 1, partially correct = 0.5, contradictory / irrelevant / non-domain = 0. Tested as extra training data in the
      ablation: it raised correlation slightly but lowered agreement (QWK), because these datasets grade on a much harsher
      scale than Mohler; the final scorer therefore does not use them (they train the answer-type classifier instead).
  Off-topic pairs: an answer to a different Mohler question scored against this question's reference, label 0.
  Hard negatives (preptalk/ml/wrong_answers.py): synthetic factually wrong answers made from correct Mohler answers (antonym,
      negation, key-term reversal), label 0.1. How many to add is chosen on REAL contradictions (SciEntsBank + Beetle train),
      under the constraint that agreement with human grades on unseen Mohler questions (QWK) drops by at most 0.02.
Features (preptalk/ml/answer_features.py): 12 similarity features + 4 whole-answer and 4 sentence-level contradiction/entailment
probabilities from a pretrained NLI cross-encoder, so the model can penalise fluent answers that contradict the reference.
Wrong-answer evaluation: SciEntsBank / Beetle test splits (never used for training or selection): average score of answers that
human annotators labelled "contradictory" vs "correct", and AUC of telling them apart.

Evaluation (the interview situation: questions the model has never seen)
  Main:     GroupKFold(10) over Mohler questions; the extra datasets are always in the training folds, never in test.
  External: SciEntsBank test_uq (15 unseen science questions), mapped to 3 levels (0 / 0.5 / 1).
  Ablation: similarity only -> + whole-answer NLI -> + sentence NLI -> + hard negatives; and + extra datasets.
Metrics: QWK and accuracy on the 0-5 grade scale (rounded), Pearson r, RMSE; human-human agreement as the ceiling.
Outputs: models/answer_scorer.joblib, reports/answer_scorer_metrics.json, reports/figures/answer_*.png

    python scripts/train_answer_scorer.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import embeddings  # noqa: E402
from preptalk.ml.answer_data import feature_cache, load_mohler, load_sra  # noqa: E402
from preptalk.ml.answer_features import FEATURE_NAMES, features_batch  # noqa: E402
from preptalk.ml.answer_model import MODEL_PATH  # noqa: E402

SEED, N_FOLDS, NEG_RATIO = 42, 10, 0.25
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
from preptalk.ml.answer_features import N_SIMILARITY  # noqa: E402
from preptalk.ml import wrong_answers  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

BASE = N_SIMILARITY  # the 12 similarity features (without NLI)
WHOLE_NLI = BASE + 4  # + the 4 whole-answer NLI features
HARD_COUNTS = [0, 300, 600, None]  # None = all generated hard negatives
WRONG_SETS = [("scientsbank", "test_uq"), ("scientsbank", "test_ua"), ("beetle", "test_uq"), ("beetle", "test_ua")]
COSINE, COVERAGE = FEATURE_NAMES.index("sbert_cosine"), FEATURE_NAMES.index("coverage_mean")
HAND_SET = "Hand-set formula (v1, untrained)"


class HandSetFormula:
    """PrepTalk v1 scorer, kept as a baseline. Not trained."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        cov = np.clip((X[:, COVERAGE] - 0.45) / 0.35, 0, 1)
        return 0.65 * np.interp(X[:, COSINE], [0.30, 0.50, 0.65, 0.75, 0.85, 0.92], [0.0, 0.15, 0.40, 0.60, 0.85, 1.0]) + 0.35 * cov


def candidates() -> dict:
    return {
        "Mean baseline": DummyRegressor(),
        HAND_SET: HandSetFormula(),
        "Cosine-only linear regression": make_pipeline(FunctionTransformer(lambda X: X[:, [COSINE]]), LinearRegression()),
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "Gradient Boosting (HistGB)": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                                    random_state=SEED),
        "MLP neural network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                                           max_iter=500, random_state=SEED)),
    }


NOT_SELECTABLE = {"Mean baseline", HAND_SET, "Cosine-only linear regression"}


def metrics(y01: np.ndarray, pred01: np.ndarray, scale: int = 5) -> dict:
    """QWK/accuracy/macro-F1 on the rounded grade scale, Pearson r and RMSE on the continuous scale."""
    pred01 = np.clip(pred01, 0, 1)
    true_lv, pred_lv = np.floor(y01 * scale + 0.5).astype(int), np.floor(pred01 * scale + 0.5).astype(int)
    qwk = cohen_kappa_score(true_lv, pred_lv, weights="quadratic")
    r = np.corrcoef(y01, pred01)[0, 1] if np.std(pred01) > 1e-9 else 0.0
    return {"qwk": round(float(np.nan_to_num(qwk)), 4), "pearson": round(float(r), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y01 * scale, pred01 * scale))), 4),
            "accuracy": round(float(accuracy_score(true_lv, pred_lv)), 4),
            "macro_f1": round(float(f1_score(true_lv, pred_lv, average="macro", zero_division=0)), 4)}


def negatives(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Off-topic training pairs: answers of other Mohler questions scored against each reference, label 0."""
    rng = np.random.default_rng(SEED)
    refs = rng.choice(len(df), size=int(len(df) * NEG_RATIO), replace=False)
    srcs = []
    for r in refs:
        c = int(rng.integers(len(df)))
        while df["group"].iat[c] == df["group"].iat[r]:
            c = int(rng.integers(len(df)))
        srcs.append(c)
    neg = pd.DataFrame({"ref_group": df["group"].to_numpy()[refs], "src_group": df["group"].to_numpy()[srcs]})
    Xn = features_batch(df["answer"].iloc[srcs].tolist(), df["reference"].iloc[refs].tolist())
    return neg, Xn


def hard_negatives(df: pd.DataFrame) -> pd.DataFrame:
    """Synthetic wrong answers from each question's reference and its answers graded >= 4/5 (one per source text)."""
    refs = df.drop_duplicates("group")
    good = df[df["y"] >= 0.8].drop_duplicates("answer")
    src = pd.concat([refs.assign(answer=refs["reference"]), good], ignore_index=True)
    made = wrong_answers.generate(src["answer"].tolist(), src["reference"].tolist(), seed=SEED)
    rows = src.iloc[[m["index"] for m in made]]
    hard = pd.DataFrame({"group": rows["group"].to_numpy(), "reference": rows["reference"].to_numpy(),
                         "answer": [m["answer"] for m in made], "kind": [m["kind"] for m in made], "y": wrong_answers.LABEL})
    return hard.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # random order: the first k are a random subset


def unseen_mohler(est, X, df, Xn, neg, Xextra, yextra, cols, Xh=None, hard=None, n_hard=0) -> tuple[np.ndarray, float, float]:
    """Out-of-fold predictions for Mohler answers; every fold trains on other Mohler questions (+ negatives + extra data).

    Returns (predictions, mean grade of off-topic answers, mean grade of synthetic wrong answers) on held-out questions."""
    pred, off, wrong = np.zeros(len(df)), [], []
    use_h = None
    if hard is not None:
        use_h = np.zeros(len(hard), bool)
        use_h[: (len(hard) if n_hard is None else n_hard)] = True  # the first k (hard is in random order)
    for tr, te in GroupKFold(N_FOLDS).split(X, groups=df["group"]):
        groups = set(df["group"].iloc[tr])
        use = neg["ref_group"].isin(groups).to_numpy() & neg["src_group"].isin(groups).to_numpy()
        parts_X = [X[tr][:, cols], Xn[use][:, cols]] + ([Xextra[:, cols]] if Xextra is not None else [])
        parts_y = [df["y"].to_numpy()[tr], np.zeros(use.sum())] + ([yextra] if yextra is not None else [])
        if hard is not None:
            h_tr = use_h & hard["group"].isin(groups).to_numpy()
            parts_X.append(Xh[h_tr][:, cols])
            parts_y.append(hard["y"].to_numpy()[h_tr])
        m = est if isinstance(est, HandSetFormula) else clone(est).fit(np.vstack(parts_X), np.concatenate(parts_y))
        pred[te] = m.predict(X[te][:, cols])
        test_groups = set(df["group"].iloc[te])
        held = neg["ref_group"].isin(test_groups).to_numpy()
        if held.any():
            off += list(np.clip(m.predict(Xn[held][:, cols]), 0, 1) * 5)
        if hard is not None:
            h_te = hard["group"].isin(test_groups).to_numpy()
            if h_te.any():
                wrong += list(np.clip(m.predict(Xh[h_te][:, cols]), 0, 1) * 10)
    return pred, (float(np.mean(off)) if off else float("nan")), (float(np.mean(wrong)) if wrong else float("nan"))


def wrong_answer_report(model, sets, cols=None) -> dict:
    """Scores (0-10) of human-labelled correct / incomplete / contradictory answers, and correct-vs-contradictory AUC."""
    out = {}
    for name, split in sets:
        d = load_sra(name, split)
        if d.empty:
            continue
        Xs = feature_cache(d, f"{name}_{split}")
        p = np.clip(model.predict(Xs if cols is None else Xs[:, cols]), 0, 1) * 10
        lab = d["label"].to_numpy()
        mask = np.isin(lab, ["correct", "contradictory"])
        out[f"{name}_{split}"] = {"n": int(len(d)), **{f"mean_{k}": round(float(p[lab == k].mean()), 2) for k in ("correct", "incomplete", "contradictory")},
                                  "auc_correct_vs_contradictory": round(float(roc_auc_score(lab[mask] == "correct", p[mask])), 3)}
    return out


def _avg(rep: dict, key: str) -> float:
    return round(float(np.mean([v[key] for v in rep.values()])), 3)


def wrong_plot(before: dict, after: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(after)
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 3.2), dpi=150, sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        x = np.arange(2)
        ax.bar(x - 0.18, [before[k]["mean_correct"], before[k]["mean_contradictory"]], 0.34, color="#a3a29b", label="previous model")
        ax.bar(x + 0.18, [after[k]["mean_correct"], after[k]["mean_contradictory"]], 0.34, color="#2a78d6", label="new model")
        ax.set_xticks(x, ["correct", "contradictory"], fontsize=8)
        ax.set_title(k.replace("_", " "), fontsize=8)
        ax.set_ylim(0, 10)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Average score /10")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Human-labelled answers on unseen questions / answers (never used in training)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_wrong_answers.png")
    plt.close(fig)


def plots(rows, ablation, human, selected, cm, labels, importance):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, grey, orange = "#2a78d6", "#a3a29b", "#eb6834"
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    names, vals = [r["model"] for r in rows], [r["unseen"]["qwk"] for r in rows]
    y = np.arange(len(names))
    ax.barh(y, vals, color=[blue if n == selected else grey for n in names], height=0.55)
    for i, v in enumerate(vals):
        ax.text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(human["qwk"], color=orange, ls="--", lw=1.5)
    ax.text(human["qwk"], -0.6, f" human-human {human['qwk']:.2f}", color=orange, fontsize=8, va="bottom")
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("QWK on unseen Mohler questions (10-fold, grouped by question; Mohler + contradiction features)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_model_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    names, vals = [a["setting"] for a in ablation], [a["unseen"]["qwk"] for a in ablation]
    ax.barh(range(len(names)), vals, color=[blue if a.get("selected") else grey for a in ablation], height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("QWK on unseen Mohler questions")
    ax.set_title("What the contradiction features, hard negatives and extra data add", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_ablation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#333")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("Human grade (rounded)")
    ax.set_title("Selected model, unseen Mohler questions", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_confusion_matrix.png")
    plt.close(fig)

    items = sorted(importance.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.5, 4.4), dpi=150)
    ax.barh([k for k, _ in items], [v for _, v in items], color=blue, height=0.55)
    ax.set_xlabel("Permutation importance (drop in R² when shuffled)")
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "answer_feature_importance.png")
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if embeddings.backend() != "sbert":
        sys.exit("Sentence-BERT could not be loaded; it is required.")
    df = load_mohler()
    h = df.dropna(subset=["human1", "human2"])
    human = {"qwk": round(float(cohen_kappa_score(h["human1"].astype(int), h["human2"].astype(int), weights="quadratic")), 4),
             "pearson": round(float(np.corrcoef(h["human1"], h["human2"])[0, 1]), 4), "n": int(len(h))}
    t = time.time()
    X = feature_cache(df, "mohler")
    neg, Xn = negatives(df)
    extra = pd.concat([load_sra("scientsbank", "train"), load_sra("beetle", "train")], ignore_index=True)
    Xe = np.vstack([feature_cache(load_sra("scientsbank", "train"), "scientsbank_train"), feature_cache(load_sra("beetle", "train"), "beetle_train")])
    ye = extra["y"].to_numpy()
    print(f"Mohler {len(df)} answers, {df['group'].nunique()} questions; extra training answers {len(extra)}; features in {time.time() - t:.0f}s")
    print("Human agreement:", human)

    all_cols, base_cols, whole_cols = list(range(len(FEATURE_NAMES))), list(range(BASE)), list(range(WHOLE_NLI))
    hard = hard_negatives(df)
    Xh = feature_cache(hard, "mohler_hard")
    print(f"Hard negatives: {len(hard)} ({hard['kind'].value_counts().to_dict()})")
    sra_val = pd.concat([load_sra("scientsbank", "train"), load_sra("beetle", "train")], ignore_index=True)  # real contradictions, selection only
    Xval = np.vstack([feature_cache(load_sra("scientsbank", "train"), "scientsbank_train"), feature_cache(load_sra("beetle", "train"), "beetle_train")])
    val_mask = sra_val["label"].isin(["correct", "contradictory"]).to_numpy()
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)

    def fit_all(est, cols, n_hard):
        k = len(hard) if n_hard is None else n_hard
        return clone(est).fit(np.vstack([X[:, cols], Xn[:, cols], Xh[:k][:, cols]]),
                              np.concatenate([df["y"].to_numpy(), np.zeros(len(Xn)), hard["y"].to_numpy()[:k]]))

    # How many hard negatives: chosen on real contradictions (SRA train), keeping QWK on unseen Mohler questions within 0.02.
    sweep = []
    for n_hard in HARD_COUNTS:
        pred, off, wrong = unseen_mohler(rf, X, df, Xn, neg, None, None, all_cols, Xh, hard, n_hard)
        m = fit_all(rf, all_cols, n_hard)
        pv = np.clip(m.predict(Xval[val_mask]), 0, 1) * 10
        lab = sra_val["label"].to_numpy()[val_mask]
        sweep.append({"n_hard": len(hard) if n_hard is None else n_hard, "arg": n_hard, "qwk": metrics(df["y"].to_numpy(), pred)["qwk"],
                      "synthetic_wrong_mean": round(wrong, 2), "val_auc": round(float(roc_auc_score(lab == "correct", pv)), 3),
                      "val_contradictory_mean": round(float(pv[lab == "contradictory"].mean()), 2), "val_correct_mean": round(float(pv[lab == "correct"].mean()), 2)})
        print("  hard-negative sweep", {k: v for k, v in sweep[-1].items() if k != "arg"})
    floor = sweep[0]["qwk"] - 0.02
    chosen = max((r for r in sweep if r["qwk"] >= floor), key=lambda r: r["val_auc"])
    N_HARD = chosen["arg"]
    print(f"Chosen number of hard negatives: {chosen['n_hard']}")

    ablation = []
    for setting, cols, use_extra, n_hard in [("Similarity features only", base_cols, False, 0),
                                             ("+ whole-answer contradiction (NLI) features", whole_cols, False, 0),
                                             ("+ sentence-level NLI features", all_cols, False, 0),
                                             (f"+ {chosen['n_hard']} synthetic wrong answers (selected)", all_cols, False, N_HARD),
                                             ("+ SciEntsBank + Beetle as training data", all_cols, True, N_HARD)]:
        pred, off, wrong = unseen_mohler(rf, X, df, Xn, neg, Xe if use_extra else None, ye if use_extra else None, cols, Xh, hard, n_hard)
        entry = {"setting": setting, "selected": "(selected)" in setting,
                 "unseen": {**metrics(df["y"].to_numpy(), pred), "off_topic_mean_grade": round(off, 3), "synthetic_wrong_mean_score10": round(wrong, 2)}}
        if not use_extra:
            entry["real_wrong_answers"] = wrong_answer_report(fit_all(rf, cols, n_hard), WRONG_SETS, cols)
            entry["avg_auc_correct_vs_contradictory"] = _avg(entry["real_wrong_answers"], "auc_correct_vs_contradictory")
            entry["avg_contradictory_score"] = _avg(entry["real_wrong_answers"], "mean_contradictory")
            entry["avg_correct_score"] = _avg(entry["real_wrong_answers"], "mean_correct")
        ablation.append(entry)
        print(f"  ablation | {setting:52s} QWK {entry['unseen']['qwk']:.3f}  synthetic-wrong {wrong:.2f}/10  "
              f"real AUC {entry.get('avg_auc_correct_vs_contradictory', '-')}  contradictory {entry.get('avg_contradictory_score', '-')}")

    rows, preds = [], {}
    for name, est in candidates().items():
        t = time.time()
        pred, off, wrong = unseen_mohler(est, X, df, Xn, neg, None, None, all_cols, Xh, hard, N_HARD)
        preds[name] = pred
        rows.append({"model": name, "unseen": {**metrics(df["y"].to_numpy(), pred), "off_topic_mean_grade": round(off, 3),
                                               "synthetic_wrong_mean_score10": round(wrong, 2)}})
        u = rows[-1]["unseen"]
        print(f"{name:34s} QWK {u['qwk']:.3f}  r {u['pearson']:.3f}  RMSE {u['rmse']:.3f}  acc {u['accuracy']:.3f}  off-topic {off:.2f}  wrong {wrong:.2f}  ({time.time() - t:.0f}s)")
    best = max((r for r in rows if r["model"] not in NOT_SELECTABLE), key=lambda r: r["unseen"]["qwk"])["model"]
    print(f"Selected by unseen-question QWK: {best}")

    # Final model: all Mohler answers + off-topic pairs, with the contradiction features (the best setting in the ablation)
    final = fit_all(candidates()[best], all_cols, N_HARD)
    previous = fit_all(rf, whole_cols, 0)  # the previous model's setting, for the before/after wrong-answer figure
    before_rep, after_rep = wrong_answer_report(previous, WRONG_SETS, whole_cols), wrong_answer_report(final, WRONG_SETS)
    wrong_plot(before_rep, after_rep)
    print("Real wrong answers, previous:", before_rep)
    print("Real wrong answers, new:     ", after_rep)
    # External check on SciEntsBank unseen questions (3 levels: 0, 0.5, 1)
    uq = load_sra("scientsbank", "test_uq")
    Xuq = feature_cache(uq, "scientsbank_test_uq")
    external = metrics(uq["y"].to_numpy(), final.predict(Xuq), scale=2)
    print("SciEntsBank unseen questions:", external)

    labels = list(range(6))
    true_lv = np.floor(df["y"].to_numpy() * 5 + 0.5).astype(int)
    cm = confusion_matrix(true_lv, np.floor(np.clip(preds[best], 0, 1) * 5 + 0.5).astype(int), labels=labels)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(df))
    cut = int(len(df) * 0.8)
    imp_model = clone(candidates()[best]).fit(X[idx[:cut]], df["y"].to_numpy()[idx[:cut]])
    pi = permutation_importance(imp_model, X[idx[cut:]], df["y"].to_numpy()[idx[cut:]], n_repeats=10, random_state=SEED)
    importance = {f: round(float(v), 4) for f, v in zip(FEATURE_NAMES, pi.importances_mean)}
    plots(rows, ablation, human, best, cm, labels, importance)

    import joblib

    MODEL_PATH.parent.mkdir(exist_ok=True)
    sel = next(r for r in rows if r["model"] == best)
    joblib.dump({"model": final, "name": best, "feature_names": FEATURE_NAMES,
                 "dataset": "Mohler ASAG + synthetic wrong answers", "unseen_question_metrics": sel["unseen"]}, MODEL_PATH)
    out = {
        "task": "(answer, reference answer) -> quality in [0,1]", "dataset": "Mohler ASAG (training and evaluation); SciEntsBank + Beetle tested in the ablation",
        "decision": "Final model: Mohler + off-topic pairs + synthetic wrong answers + whole-answer and sentence-level contradiction features. Adding SciEntsBank/Beetle raised Pearson r slightly but "
                    "lowered QWK and accuracy because of their harsher grading scale (also with sample weights 0.1-0.5), so they are not used here.",
        "hard_negatives": {"n_generated": len(hard), "n_used": chosen["n_hard"], "kinds": hard["kind"].value_counts().to_dict(),
                           "label": wrong_answers.LABEL, "sweep": [{k: v for k, v in r.items() if k != "arg"} for r in sweep],
                           "rule": "max real-contradiction AUC (SciEntsBank+Beetle train) with unseen-Mohler QWK >= no-hard QWK - 0.02",
                           "examples": hard.head(6)[["kind", "answer"]].to_dict("records")},
        "real_wrong_answers_previous_model": before_rep, "real_wrong_answers_new_model": after_rep,
        "n_answers": len(df), "n_questions": int(df["group"].nunique()), "n_extra_training_answers": len(extra), "n_off_topic_pairs": len(Xn),
        "protocol": f"GroupKFold({N_FOLDS}) over Mohler questions; extra data only in training folds", "features": FEATURE_NAMES,
        "human_agreement": human, "ablation": ablation, "candidates": rows, "selected_model": best,
        "external_scientsbank_unseen_questions": external,
        "confusion_matrix_unseen": {"labels": labels, "matrix": cm.tolist()},
        "label_distribution": {int(k): int(v) for k, v in pd.Series(true_lv).value_counts().sort_index().items()},
        "permutation_importance": importance,
    }
    (REPORTS / "answer_scorer_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved models/answer_scorer.joblib and reports/answer_scorer_metrics.json")


if __name__ == "__main__":
    main()
