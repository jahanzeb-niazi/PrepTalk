"""Draw the system pipeline and the ML training pipeline diagrams used in the report and slides.

    python scripts/make_diagrams.py   ->  reports/figures/pipeline_system.png, reports/figures/pipeline_training.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "reports" / "figures"
INK, MUTED = "#0b0b0b", "#52514e"
FILL = {"input": "#eef0f2", "ml": "#d6e6fb", "model": "#2a78d6", "pre": "#fdf3d8", "out": "#e3f3ea"}


def box(ax, x, y, w, h, title, sub="", kind="pre"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=FILL[kind],
                                ec="#1c5cab" if kind in ("ml", "model") else "#a3a29b", lw=1.2))
    color = "white" if kind == "model" else INK
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=color)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=6.8, color="white" if kind == "model" else MUTED)


def arrow(ax, a, b, label=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=MUTED, shrinkA=2, shrinkB=2))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, label, ha="center", fontsize=6.5, color=MUTED)


def legend(ax, x, y):
    items = [("input", "User input / data"), ("pre", "Processing"), ("ml", "Pretrained model (used, not trained)"),
             ("model", "Model trained in this project"), ("out", "Output")]
    for k, t in items:
        ax.add_patch(FancyBboxPatch((x, y), 0.35, 0.25, boxstyle="round,pad=0.01", fc=FILL[k], ec="#a3a29b"))
        ax.text(x + 0.5, y + 0.12, t, va="center", fontsize=6.8, color=MUTED)
        x += 0.95 + 0.075 * len(t)  # advance by the label's approximate width


def system():
    fig, ax = plt.subplots(figsize=(15, 8.6), dpi=170)
    ax.set_xlim(0, 16.2)
    ax.set_ylim(-0.1, 9.4)
    ax.axis("off")
    ax.text(0.2, 9.1, "PrepTalk - system architecture: hands-free interview loop (Streamlit app)", fontsize=12, fontweight="bold")
    W, H = 2.35, 0.95
    # row 1: CV understanding - three analysers side by side in one column, all feeding the profile
    box(ax, 0.2, 7.1, W, H, "CV upload", "PDF / DOCX / TXT", "input")
    box(ax, 3.0, 7.1, W, H, "Text extraction", "pdfplumber, python-docx")
    for y, title, sub, kind in [(8.05, "BERT-NER", "names, organisations", "ml"),
                                (7.25, "Skill taxonomy", "130 skills + aliases", "pre"),
                                (6.45, "CV field classifier", "TF-IDF + Linear SVM", "model")]:
        box(ax, 5.8, y, W, 0.66, title, sub, kind)
        arrow(ax, (5.35, 7.57), (5.8, y + 0.33))
        arrow(ax, (8.15, y + 0.33), (8.6, 7.57))
    box(ax, 8.6, 7.1, W, H, "Candidate profile", "skills, education, field")
    arrow(ax, (2.55, 7.57), (3.0, 7.57))
    # row 2: role and question plan
    box(ax, 0.2, 5.0, W, H, "Open jobs (live APIs)", "JSearch, Jooble, Himalayas,\nJobicy, Remotive / pasted JD", "input")
    box(ax, 3.0, 5.0, W, H, "Job seniority classifier", "LinkedIn-trained;\n+ SBERT ranking", "model")
    box(ax, 5.8, 5.0, W, H, "Job match + skill gap", "cosine + skill coverage")
    box(ax, 8.6, 5.0, W, H, "Question bank (3,293)", "difficulty classifier;\nSBERT retrieval", "model")
    box(ax, 11.4, 5.0, W, H, "LLM question writer", "Gemini (writes text only)", "ml")
    box(ax, 13.9, 5.0, 1.9, H, "Interview plan", "main questions\n+ follow-ups")
    arrow(ax, (2.55, 5.47), (3.0, 5.47))
    arrow(ax, (5.35, 5.47), (5.8, 5.47))
    arrow(ax, (8.15, 5.47), (8.6, 5.47))
    arrow(ax, (10.95, 5.47), (11.4, 5.47))
    arrow(ax, (13.75, 5.47), (13.9, 5.47))
    arrow(ax, (9.77, 7.1), (7.0, 5.95), "profile")
    # row 3: voice loop and scoring
    box(ax, 13.9, 2.9, 1.9, H, "Edge-TTS", "pyttsx3 offline", "ml")
    box(ax, 11.4, 2.9, W, H, "Candidate speaks", "browser microphone", "input")
    box(ax, 8.6, 2.9, W, H, "Faster-Whisper", "speech to text (CPU)", "ml")
    box(ax, 5.8, 2.9, W, H, "Answer features", "12 similarity + 4 NLI\n(contradiction model)")
    box(ax, 3.0, 3.45, W, 0.85, "Answer-quality scorer", "Mohler; 70% of the score", "model")
    box(ax, 3.0, 2.35, W, 0.85, "LLM rubric", "30% + written feedback", "ml")
    box(ax, 0.2, 2.9, W, H, "Hybrid score", "0.7 ML + 0.3 LLM")
    arrow(ax, (14.85, 5.0), (14.85, 3.85), "question audio")
    arrow(ax, (13.9, 3.37), (13.75, 3.37))
    arrow(ax, (11.4, 3.37), (10.95, 3.37), "audio")
    arrow(ax, (8.6, 3.37), (8.15, 3.37), "transcript")
    arrow(ax, (5.8, 3.6), (5.35, 3.85))
    arrow(ax, (7.0, 2.9), (5.35, 2.75), "")
    arrow(ax, (3.0, 3.85), (2.55, 3.6))
    arrow(ax, (3.0, 2.75), (2.55, 3.1))
    # row 4: output
    box(ax, 0.2, 0.8, 4.0, H, "Feedback & report", "content score, voice & confidence,\nmodel answers, coach summary", "out")
    arrow(ax, (1.37, 2.9), (1.37, 1.75))
    box(ax, 8.6, 0.8, W, H, "Delivery model", "fluency + prosody\n(speechocean762)", "model")
    arrow(ax, (9.77, 2.9), (9.77, 1.75), "audio + word timings")
    arrow(ax, (8.6, 1.27), (4.2, 1.27))
    box(ax, 13.9, 0.8, 1.9, H, "Answer-type classifier", "decides follow-up\n(SciEntsBank+Beetle)", "model")
    arrow(ax, (10.95, 3.05), (13.9, 1.5), "")
    arrow(ax, (15.85, 1.75), (15.85, 5.0))
    ax.text(16.0, 2.3, "next question", rotation=90, fontsize=6.5, color=MUTED, va="bottom")
    legend(ax, 0.3, 0.15)
    fig.savefig(OUT / "pipeline_system.png", bbox_inches="tight")
    plt.close(fig)


def training():
    """One row per trained model: data -> features -> candidates -> evaluation -> result."""
    import json

    def res(name, fn):
        try:
            return fn(json.loads((OUT.parent / name).read_text()))
        except Exception:
            return "see reports/"

    rows = [
        ("1 CV field", "Resume Dataset\n2,481 CVs, 24 fields", "TF-IDF / SBERT", "5 models,\n5-fold CV", "held-out CVs",
         res("cv_classifier_metrics.json", lambda m: f"acc {m['test_metrics']['accuracy']:.0%}, top-3 {m['test_metrics']['top3_accuracy']:.0%}")),
        ("2 Answer score", "Mohler ASAG\n2,273 graded answers", "12 similarity\n+ 4 NLI", "7 models,\nablation", "unseen questions",
         res("answer_scorer_metrics.json", lambda m: f"QWK {next(r for r in m['candidates'] if r['model'] == m['selected_model'])['unseen']['qwk']:.2f} "
                                                     f"(human {m['human_agreement']['qwk']:.2f})")),
        ("3 Answer type", "SciEntsBank + Beetle\n8,910 labelled answers", "12 similarity\n+ 4 NLI", "5 models,\ngrouped CV",
         "unseen Qs / domains", res("answer_type_metrics.json", lambda m: "macro-F1 " + f"{next(r for r in m['candidates'] if r['model'] == m['selected_model'])['test']['scientsbank test_uq']['macro_f1']:.2f}")),
        ("4 Job seniority", "LinkedIn postings\n80,347 labelled", "TF-IDF 1-2 grams", "5 incl. rules,\n3-fold CV", "held-out postings",
         res("job_seniority_metrics.json", lambda m: (lambda b: f"acc {b['test_accuracy']:.0%}, AUC {b['entry_vs_senior_auc']:.2f}")(next(r for r in m['candidates'] if r['model'] == m['selected_model'])))),
        ("5 Delivery", "speechocean762\n5,000 rated clips", "12 acoustic\n(length-free)", "5 models,\nspeaker CV", "unseen speakers",
         res("delivery_metrics.json", lambda m: "r " + " / ".join(f"{next(r for r in m['targets'][t]['candidates'] if r['model'] == m['targets'][t]['selected_model'])['test']['pearson']:.2f}" for t in ('fluency', 'prosodic')))),
        ("6 Difficulty", "3 question sets\n2,104 labelled", "TF-IDF words\n+ characters", "5 models,\n5-fold CV", "new question source",
         res("difficulty_metrics.json", lambda m: (lambda b: f"F1 {b['cv_macro_f1']:.2f} (new source {b['loso_mean']:.2f})")(next(r for r in m['candidates'] if r['model'] == m['selected_model'])))),
    ]
    fig, ax = plt.subplots(figsize=(15, 8.4), dpi=170)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.text(0.2, 8.25, "PrepTalk - training and evaluation of the six machine-learning models (offline scripts)", fontsize=12, fontweight="bold")
    xs, ws = [0.2, 2.3, 5.0, 7.3, 9.6, 11.9], [1.9, 2.5, 2.1, 2.1, 2.1, 3.9]
    heads = ["Model", "Data", "Features", "Candidates", "Evaluated on", "Result (selected model)"]
    for x, w, h in zip(xs, ws, heads):
        ax.text(x + w / 2, 7.75, h, ha="center", fontsize=8.5, color=MUTED, fontweight="bold")
    for i, row in enumerate(rows):
        y = 6.75 - i * 1.15
        kinds = ["model", "input", "pre", "pre", "pre", "out"]
        for j, (x, w, text) in enumerate(zip(xs, ws, row)):
            box(ax, x, y, w, 0.85, text.split("\n")[0], "\n".join(text.split("\n")[1:]), kinds[j])
            if j < 5:
                arrow(ax, (x + w, y + 0.42), (xs[j + 1], y + 0.42))
    fig.savefig(OUT / "pipeline_training.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    system()
    training()
    print("Saved", OUT / "pipeline_system.png", "and", OUT / "pipeline_training.png")
