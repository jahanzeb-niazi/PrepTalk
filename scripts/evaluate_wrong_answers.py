"""Tune and evaluate the contradiction gate (score cap) and the trigger of the selective LLM fact-check.

The gate caps the content score when BOTH trained signals say the answer contradicts the reference:
  P(contradictory) from the answer-type classifier (model 3)  >=  p_type
  strongest sentence-level NLI contradiction                  >=  nli
Risk of a cap: a correct answer worded differently gets capped (false penalty). So the thresholds are chosen to catch as
many human-labelled contradictory answers as possible while capping at most MAX_FALSE_CAP of human-labelled correct answers.

Data (human labels, never used to train the answer scorer):
  tuning:  SciEntsBank + Beetle test_ua (unseen answers to known questions) + good Mohler answers of half the questions
  report:  SciEntsBank + Beetle test_uq (unseen questions), good Mohler answers (graded >= 4/5) of the other half of the questions as a false-cap check, and the
           synthetic wrong answers of preptalk/ml/wrong_answers.py
Outputs: models/contradiction_gate.json (chosen thresholds), reports/wrong_answer_metrics.json, reports/figures/wrong_answer_gate.png

    python scripts/evaluate_wrong_answers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import scorer  # noqa: E402
from preptalk.ml import answer_model, answer_type  # noqa: E402
from preptalk.ml.answer_data import feature_cache, load_mohler, load_sra  # noqa: E402
from preptalk.ml.answer_features import FEATURE_NAMES  # noqa: E402

MAX_FALSE_CAP = 0.05
P_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
NLI_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
REPORTS, FIGURES = ROOT / "reports", ROOT / "reports" / "figures"


def signals(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    X = feature_cache(df, tag)
    score = np.clip(answer_model.load()["model"].predict(X), 0, 1) * 10
    tm = answer_type.load()["model"]
    p = tm.predict_proba(X)[:, list(tm.classes_).index("contradictory")]
    nli = np.maximum(X[:, FEATURE_NAMES.index("nli_sent_contra_max")], X[:, FEATURE_NAMES.index("nli_match_contra_max")])
    trees = answer_model.load()["model"].estimators_
    unc = np.std(np.stack([t.predict(X) for t in trees]), axis=0)
    return pd.DataFrame({"label": df["label"].to_numpy(), "score": score, "p_type": p, "nli": nli, "uncertainty": unc})


def apply_gate(s: pd.DataFrame, g: dict) -> np.ndarray:
    fire = (s["p_type"] >= g["p_type"]) & (s["nli"] >= g["nli"])
    return np.where(fire, np.minimum(s["score"], g["cap"]), s["score"]), fire.to_numpy()


def summary(s: pd.DataFrame, g: dict) -> dict:
    capped, fire = apply_gate(s, g)
    lab = s["label"].to_numpy()
    trig = ((s["p_type"] >= g["check_p_type"]) | (s["nli"] >= g["check_nli"]) | (s["uncertainty"] >= g["check_uncertainty"])).to_numpy()
    out = {"n": int(len(s)), "fact_check_trigger_rate": round(float(trig.mean()), 3)}
    for k in ("correct", "incomplete", "contradictory"):
        m = lab == k
        if m.any():
            out[k] = {"n": int(m.sum()), "mean_score_before": round(float(s["score"][m].mean()), 2), "mean_score_after": round(float(capped[m].mean()), 2),
                      "capped_rate": round(float(fire[m].mean()), 3), "fact_check_rate": round(float(trig[m].mean()), 3)}
    return out


def main() -> None:
    if not (answer_model.available() and answer_type.available()):
        sys.exit("Train the answer scorer and the answer-type model first.")
    moh = load_mohler()
    good = moh[moh["y"] >= 0.8].assign(label="correct").reset_index(drop=True)
    qs = np.array(sorted(good["group"].unique()))
    np.random.default_rng(0).shuffle(qs)
    tune_q = set(qs[: len(qs) // 2])  # half of the CS questions tune the false-cap limit, the other half reports it
    good_sig = signals(good, "mohler_good")
    in_tune = good["group"].isin(tune_q).to_numpy()
    tune = pd.concat([signals(load_sra(n, "test_ua"), f"{n}_test_ua") for n in ("scientsbank", "beetle")] + [good_sig[in_tune]], ignore_index=True)
    base = dict(scorer.GATE_DEFAULTS)
    grid = []
    for p in P_GRID:
        for t in NLI_GRID:
            g = {**base, "p_type": p, "nli": t}
            _, fire = apply_gate(tune, g)
            lab = tune["label"].to_numpy()
            grid.append({"p_type": p, "nli": t, "caught": round(float(fire[lab == "contradictory"].mean()), 3),
                         "false_cap": round(float(fire[lab == "correct"].mean()), 3)})
    ok = [r for r in grid if r["false_cap"] <= MAX_FALSE_CAP]
    best = max(ok, key=lambda r: (r["caught"], -r["false_cap"])) if ok else {"p_type": 0.7, "nli": 0.9}
    g = {**base, "p_type": best["p_type"], "nli": best["nli"]}
    # fact-check trigger: the uncertainty threshold is the 80th percentile on tuning data, so roughly 1 answer in 5 is checked for that reason
    g["check_uncertainty"] = round(float(np.quantile(tune["uncertainty"], 0.8)), 3)
    print("Chosen gate:", g)

    report = {"rule": f"max share of contradictory answers capped with <= {MAX_FALSE_CAP:.0%} of correct answers capped (tuned on test_ua)",
              "settings": g, "tuning_grid": grid, "tuning": summary(tune, g)}
    for n in ("scientsbank", "beetle"):
        report[f"{n}_test_uq"] = summary(signals(load_sra(n, "test_uq"), f"{n}_test_uq"), g)
    report["mohler_good_answers_heldout_questions"] = summary(good_sig[~in_tune].reset_index(drop=True), g)
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_answer_scorer import hard_negatives

    hard = hard_negatives(moh).assign(label="contradictory")
    report["synthetic_wrong_answers"] = summary(signals(hard, "mohler_hard"), g)
    for k, v in report.items():
        if k not in ("tuning_grid", "rule", "settings"):
            print(k, json.dumps(v))

    (ROOT / "models" / "contradiction_gate.json").write_text(json.dumps({"settings": g, "source": "scripts/evaluate_wrong_answers.py"}, indent=1))
    (REPORTS / "wrong_answer_metrics.json").write_text(json.dumps(report, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [k for k in report if k.endswith("test_uq")]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.4 * len(sets), 3.2), dpi=150, sharey=True)
    for ax, k in zip(np.atleast_1d(axes), sets):
        labels = ["correct", "incomplete", "contradictory"]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, [report[k][lb]["mean_score_before"] for lb in labels], 0.34, color="#a3a29b", label="model score")
        ax.bar(x + 0.18, [report[k][lb]["mean_score_after"] for lb in labels], 0.34, color="#2a78d6", label="+ contradiction gate")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(k.replace("_", " "), fontsize=8)
        ax.set_ylim(0, 10)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Average score /10")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "wrong_answer_gate.png")
    plt.close(fig)
    print("Saved models/contradiction_gate.json and reports/wrong_answer_metrics.json")


if __name__ == "__main__":
    main()
