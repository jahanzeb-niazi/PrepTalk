"""Train and evaluate the delivery model (fluency and prosody of spoken English) on speechocean762.

Task      : 16 acoustic features of a spoken answer -> expert fluency score (0-10) and prosody score (0-10)
            Replaces PrepTalk's earlier hand-weighted "confidence index" with models trained on expert ratings.
Data      : speechocean762 (HF mispeech/speechocean762, Apache-2.0): 5,000 English utterances by 250 non-native speakers,
            each rated by five experts. Only the fluency and prosodic scores are used; the pronunciation-accuracy score is
            deliberately not used, so accent is not judged. Official split: 2,500 train / 2,500 test (different speakers).
Features  : preptalk.voice.delivery_features - 12 length-independent features: speech ratio, pause rate and length, syllable
            and articulation rate, pitch range and variability, loudness variability, rhythm (nPVI). No speech recognition.
            The 4 length-dependent features (duration, span, leading silence, pause count) are excluded: on these short read
            sentences duration alone predicts fluency, a shortcut that fails on interview answers (the comparison is saved).
Candidates: mean baseline, Ridge, Random Forest, Histogram Gradient Boosting, MLP; selection by 5-fold CV grouped by speaker.
Metrics   : Pearson correlation with the expert score (the standard metric for this dataset), RMSE, and accuracy within 1 point.
Outputs   : models/delivery_model.joblib, reports/delivery_metrics.json, reports/figures/delivery_*.png

    python scripts/train_delivery.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import config  # noqa: E402
from preptalk.voice import ACOUSTIC_FEATURES, DELIVERY_FEATURES, acoustic_features, decode  # noqa: E402

SEED = 42
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "delivery_model.joblib"
TARGETS = ["fluency", "prosodic"]


def candidates() -> dict:
    return {
        "Mean baseline": DummyRegressor(),
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=4, n_jobs=-1, random_state=SEED),
        "Gradient Boosting (HistGB)": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED),
        "MLP neural network": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=800,
                                                                           random_state=SEED)),
    }


def load(split: str) -> tuple[pd.DataFrame, np.ndarray]:
    cache = config.PROCESSED / f"delivery_features_{split}.npz"
    df = pd.read_parquet(config.RAW / "speechocean762" / f"{split}.parquet", columns=["fluency", "prosodic", "speaker", "age", "audio"])
    if cache.exists():
        X = np.load(cache)["X"]
    else:
        t = time.time()
        X = np.vstack([acoustic_features(decode(a["bytes"])) for a in df["audio"]])
        np.savez(cache, X=X)
        print(f"  {split}: features for {len(df)} clips in {time.time() - t:.0f}s")
    df = df.drop(columns=["audio"])
    for c in TARGETS:
        df[c] = df[c].astype(float)
    return df, X


def metrics(y, p) -> dict:
    return {"pearson": round(float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-9 else 0.0, 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 4), "within_1": round(float(np.mean(np.abs(y - p) <= 1)), 4)}


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tr, Xall_tr = load("train")
    te, Xall_te = load("test")
    sub = [ACOUSTIC_FEATURES.index(f) for f in DELIVERY_FEATURES]
    Xtr, Xte = Xall_tr[:, sub], Xall_te[:, sub]
    # Feature-set comparison (Random Forest): all 16 features vs the 12 length-independent ones
    comparison = {}
    for name, cols in [("all 16 features (incl. duration)", list(range(len(ACOUSTIC_FEATURES)))), ("12 length-independent features", sub)]:
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=4, n_jobs=-1, random_state=SEED).fit(Xall_tr[:, cols], tr["fluency"])
        imp = sorted(zip([ACOUSTIC_FEATURES[c] for c in cols], rf.feature_importances_), key=lambda x: -x[1])[:3]
        comparison[name] = {"test_pearson_fluency": metrics(te["fluency"].to_numpy(), rf.predict(Xall_te[:, cols]))["pearson"],
                            "top_features": [(f, round(float(v), 3)) for f, v in imp]}
        print(f"  feature set | {name:36s} fluency test r {comparison[name]['test_pearson_fluency']:.3f}  top {comparison[name]['top_features']}")
    print(f"train {len(tr)} clips ({tr['speaker'].nunique()} speakers), test {len(te)} clips ({te['speaker'].nunique()} speakers)")
    out = {"task": "acoustic features -> expert fluency and prosody scores (0-10)", "dataset": "speechocean762 (HF mispeech/speechocean762, Apache-2.0)",
           "n_train": len(tr), "n_test": len(te), "features": DELIVERY_FEATURES, "feature_set_comparison": comparison,
           "note": "Length-dependent features were excluded: with them the model relied mostly on clip duration (a dataset shortcut) and "
                   "ranked a hesitant spoken answer above a fluent one; without them the order is correct at a small cost in test correlation.",
           "targets": {}}
    bundle = {"features": DELIVERY_FEATURES, "models": {}, "names": {}}
    for target in TARGETS:
        rows = []
        for name, est in candidates().items():
            pred = cross_val_predict(est, Xtr, tr[target], cv=GroupKFold(5), groups=tr["speaker"])
            m = clone(est).fit(Xtr, tr[target])
            rows.append({"model": name, "cv": metrics(tr[target].to_numpy(), pred), "test": metrics(te[target].to_numpy(), m.predict(Xte))})
            print(f"{target:9s} {name:28s} CV r {rows[-1]['cv']['pearson']:.3f} | test r {rows[-1]['test']['pearson']:.3f}  RMSE {rows[-1]['test']['rmse']:.3f}")
        best = max((r for r in rows if r["model"] != "Mean baseline"), key=lambda r: r["cv"]["pearson"])["model"]
        bundle["models"][target] = clone(candidates()[best]).fit(Xtr, tr[target])
        bundle["names"][target] = best
        out["targets"][target] = {"candidates": rows, "selected_model": best, "label_distribution": tr[target].value_counts().sort_index().to_dict()}
        print(f"  -> {target}: selected {best}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), dpi=150)
    for ax, target in zip(axes, TARGETS):
        pred = bundle["models"][target].predict(Xte)
        jitter = np.random.default_rng(SEED).uniform(-0.2, 0.2, len(te))
        ax.scatter(te[target] + jitter, pred, s=4, alpha=0.25, color="#2a78d6")
        ax.plot([0, 10], [0, 10], color="#a3a29b", lw=1)
        r = out["targets"][target]["candidates"]
        best = next(x for x in r if x["model"] == bundle["names"][target])
        ax.set_title(f"{target.capitalize()}: r = {best['test']['pearson']:.2f} (test speakers)", fontsize=9)
        ax.set_xlabel("Expert score")
        ax.set_ylabel("Predicted score")
        ax.set_xlim(0, 10.5)
        ax.set_ylim(0, 10.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "delivery_scatter.png")
    plt.close(fig)

    import joblib

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    (REPORTS / "delivery_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved models/delivery_model.joblib and reports/delivery_metrics.json")


if __name__ == "__main__":
    main()
