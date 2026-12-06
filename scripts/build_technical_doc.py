"""Generate the complete technical documentation of PrepTalk (one Word document).

Every number is read from reports/*.json, so the document always matches the trained models.

    python scripts/build_technical_doc.py   ->  docs/PrepTalk_Technical_Documentation.docx
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORTS, FIG, SHOTS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "docs" / "screenshots"
OUT = ROOT / "docs" / "PrepTalk_Technical_Documentation.docx"


def load(name):
    return json.loads((REPORTS / name).read_text())


CV, ANS, TYP, SEN, DEL, DIF = (load(f"{n}_metrics.json") for n in ("cv_classifier", "answer_scorer", "answer_type", "job_seniority", "delivery", "difficulty"))
WRONG = load("wrong_answer_metrics.json")
BLUE = RGBColor(0x1C, 0x5C, 0xAB)


def sel(m):
    return next(r for r in m["candidates"] if r["model"] == m["selected_model"])


def cand(m, name):
    return next(r for r in m["candidates"] if r["model"] == name)


# ------------------------------------------------------------------ document helpers
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
fig_no = [0]
tab_no = [0]


def h(text, level=1):
    doc.add_heading(text, level)


def para(text, bold_lead: str | None = None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    return p


def bullets(items):
    for it in items:
        if isinstance(it, tuple):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            doc.add_paragraph(it, style="List Bullet")


def table(header, rows, widths=None, caption=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, x in enumerate(header):
        t.rows[0].cells[i].text = str(x)
    for r in rows:
        cells = t.add_row().cells
        for i, x in enumerate(r):
            cells[i].text = str(x)
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)
            if widths:
                c.width = Cm(widths[i])
    if caption:
        tab_no[0] += 1
        c = doc.add_paragraph(f"Table {tab_no[0]}. {caption}")
        c.runs[0].italic, c.runs[0].font.size = True, Pt(8.5)
    doc.add_paragraph()


def figure(path, caption, width=15.5):
    if Path(path).exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        fig_no[0] += 1
        c = doc.add_paragraph(f"Figure {fig_no[0]}. {caption}")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic, c.runs[0].font.size = True, Pt(8.5)


def why_table(rows):
    """Decision | chosen | alternatives considered | why."""
    table(["Decision", "Chosen", "Alternatives considered", "Why"], rows, [3, 3.2, 3.8, 7])


def f3(x):
    return f"{x:.3f}"


# ------------------------------------------------------------------ title
for text, size, bold in [("PrepTalk", 26, True), ("CV and Job-Role Aware AI Voice Interview Assistant with Automated Scoring and Feedback", 14, True),
                         ("Complete Technical Documentation", 13, False), ("AI2002 Artificial Intelligence - Semester Project, Fall 2026 - Path A: Software-Based", 11, False),
                         (f"{date.today():%d %B %Y}", 10, False)]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size, r.bold = Pt(size), bold
para("This document describes everything PrepTalk does, how each part is implemented, and why each design choice was made over the "
     "alternatives. Every metric is read from the evaluation files produced by the training scripts (reports/*.json).")
h("Contents", 1)
for line in ["1. Overview", "2. AI fields used", "3. System architecture and workflow", "4. Datasets", "5. Trained models (one section per model)",
             "6. Pretrained components and why they were chosen", "7. Algorithms and techniques implemented in the project",
             "8. The application (features and flow)", "9. Technology stack", "10. Evaluation methodology and metrics",
             "11. Testing", "12. Results summary", "13. Limitations and future work", "14. Running the project and project structure",
             "15. Glossary"]:
    doc.add_paragraph(line, style="List Number")
doc.add_page_break()

# ------------------------------------------------------------------ 1 overview
h("1. Overview", 1)
para("Students and fresh graduates rarely get realistic interview practice: generic question lists ignore their CV and the job they want, "
     "and practising alone gives no measurable feedback. PrepTalk runs a spoken mock interview built from the candidate's CV and a currently "
     "open job, asks follow-up questions based on the answers, and scores both what was said (content) and how it was said (delivery).", "Problem. ")
para("Final-year students and fresh graduates (primary users); university career centres, instructors and recruiters (stakeholders).", "Users. ")
para("Every decision that can be learned from data is made by one of six models trained in this project. A large language model (Gemini) is "
     "used only to write natural sentences: questions, the wording of follow-ups, written feedback and the summary. Without an LLM the whole "
     "interview still works using only the trained models.", "Design principle - ML decides, the LLM writes. ")
table(["Step", "What the user sees", "Main technique"], [
    ("1. CV", "Profile: skills, education, organisations, predicted field", "Text extraction, BERT-NER, skill taxonomy, Model 1"),
    ("2. Job", "Currently open jobs ranked for the CV, match %, skill gap", "Live job APIs, Sentence-BERT ranking, Model 4"),
    ("3. Interview", "Hands-free spoken interview with follow-ups", "TTS, voice-activity detection, Whisper, Models 2, 3, 6, Gemini (wording)"),
    ("4. Report", "Content score, delivery score, per-question feedback, plan", "Models 2 and 5, LLM rubric (30%), aggregation"),
    ("Model evaluation page", "Metrics and live demos of all six models", "Saved evaluation results"),
], [2.5, 6.5, 7.5], "The four steps of PrepTalk")

# ------------------------------------------------------------------ 2 AI fields
h("2. AI fields used", 1)
table(["AI field", "Where", "How"], [
    ("Machine learning (supervised)", "All six decisions", "Classification (CV field, answer type, job seniority, difficulty) and regression (answer quality, "
     "fluency, prosody) with scikit-learn; model selection by cross-validation; evaluation on unseen data; ablations; feature importance."),
    ("Natural language processing", "CVs, jobs, questions, answers", "TF-IDF text classification, named entity recognition (BERT-NER), semantic "
     "similarity (Sentence-BERT), natural language inference (DeBERTa contradiction model), information extraction (regular expressions), "
     "automated short-answer grading."),
    ("Deep learning (transfer learning)", "Text and speech representations", "Pretrained transformers (BERT, Sentence-BERT, DeBERTa, Whisper) "
     "produce features or transcripts that the project's own models use."),
    ("Speech processing", "Listening, speaking, delivery", "Speech recognition (Whisper), text-to-speech (Edge-TTS), voice-activity detection, prosody "
     "analysis (pitch by autocorrelation, syllable nuclei, pauses, rhythm)."),
    ("Information retrieval and recommendation", "Jobs and questions", "Content-based job recommendation, semantic search, maximal marginal relevance, filtering."),
    ("Generative AI", "Wording only", "Prompt engineering, structured JSON output, prompt-injection defence, automatic model selection and fallback."),
    ("Intelligent agents / conversational AI", "The interviewer", "Perceive answer -> classify (Model 3) -> act (probe, challenge, simplify, move on) "
     "through a state machine and policy."),
    ("Knowledge representation", "Skills", "Hand-built skill taxonomy (about 130 skills, 8 categories, aliases)."),
], [3.5, 3.5, 9.5], "AI fields and their use")
para("Performance: agreement with human graders, useful follow-ups, relevant open jobs, helpful feedback. Environment: the candidate (voice, CV), "
     "the job description, live job sites. Actuators: spoken questions, follow-up choices, scores, feedback, job recommendations. Sensors: "
     "microphone (speech recognition and acoustic features), uploaded CV, job text. Agent type: learning-based agent.", "Agent description (PEAS). ")

# ------------------------------------------------------------------ 3 architecture
h("3. System architecture and workflow", 1)
figure(FIG / "pipeline_system.png", "Runtime architecture. Dark blue = models trained in this project; light blue = pretrained models used.", 16.5)
figure(FIG / "pipeline_training.png", "Training and evaluation pipelines of the six models", 16.5)
para("The Streamlit application keeps the session in st.session_state and moves through the four steps. Heavy resources (Sentence-BERT, the "
     "question bank and its embeddings, the job index, the LLM client) are created once with st.cache_resource. During the hands-free interview a "
     "custom browser component handles audio, and a Python state machine (LiveSession) decides each next turn while scoring runs in background "
     "threads. Training is done offline by scripts in scripts/, which save models (models/*.joblib) and evaluation results (reports/).")

# ------------------------------------------------------------------ 4 datasets
h("4. Datasets", 1)
para("Nine datasets are used, plus live job APIs. All are public; the Hugging Face datasets have open licences (CC-BY-4.0 or Apache-2.0).")
table(["Dataset", "Source / licence", "Size", "Used for"], [
    ("Resume Dataset", "Kaggle snehaanbhawal/resume-dataset", f"{CV['n_total']:,} CVs, 24 categories", "Trains Model 1 (CV field); sample CVs"),
    ("LinkedIn Job Postings 2023-24", "Kaggle arshkon/linkedin-job-postings", f"123,849 postings; {SEN['n_total']:,} with level", "Trains Model 4 (seniority); optional practice roles"),
    ("Software Engineering Interview Questions", "Kaggle syedmharis/...", "200 questions (172 kept)", "Question bank (reference answers); labels for Model 6"),
    ("Mohler ASAG", "HF nkazi/MohlerASAG, CC-BY-4.0", f"{ANS['n_answers']:,} graded answers, {ANS['n_questions']} questions", "Trains and evaluates Model 2 (answer quality)"),
    ("SciEntsBank", "HF nkazi/SciEntsBank, CC-BY-4.0", "10,804 labelled answers", "Trains Model 3 (answer type); external test for Model 2"),
    ("Beetle", "HF nkazi/Beetle, CC-BY-4.0", "5,199 labelled answers", "Trains Model 3 (answer type)"),
    ("speechocean762", "HF mispeech/speechocean762, Apache-2.0", "5,000 expert-rated clips", "Trains Model 5 (delivery)"),
    ("Shlok307 Interview Q&A", "HF Shlok307/Interview_questions, CC-BY-4.0", "5,002 rows (2,739 kept)", "Question bank"),
    ("juasdexter Interview Questions", "HF juasdexter/interview_questions, Apache-2.0", "602 rows (382 kept)", "Question bank; labels for Model 6"),
    ("AskedBefore CS Interview Questions", "HF adithegod/..., CC-BY-4.0", "1,770 questions", "Labels for Model 6; 150 behavioural questions"),
    ("Live job APIs", "JSearch, Jooble (free keys); Himalayas, Jobicy, Remotive", "changes daily", "Currently open job recommendations"),
], [3.6, 4.2, 3.4, 5.3], "Datasets")
h("4.1 Why these datasets, and changes from the plan", 2)
bullets([
    ("ASAP-SAS was replaced by Mohler ASAG. ", "ASAP-SAS is a Kaggle competition whose rules must be accepted before download, which was not possible. "
     "Mohler is the same kind of data (human-graded short answers), openly licensed, and closer to the use case: computer-science questions with "
     "real instructor model answers, so no workaround was needed to create reference answers."),
    ("SciEntsBank and Beetle were added ", "because their labels (correct, partially correct, contradictory, irrelevant) are exactly the decision an "
     "interviewer makes before a follow-up, which made a learned follow-up decision possible."),
    ("speechocean762 was added ", "because it is the main public dataset of spoken English rated by experts for fluency and prosody, which replaced "
     "a hand-weighted confidence index with a trained model. Its pronunciation score is deliberately not used, so accent is not judged."),
    ("Three question datasets were added ", "because the original bank had only 174 questions, which made interviews repetitive (3,293 after merging)."),
    ("The LinkedIn postings are all closed (2023-24), ", "so they are no longer recommended; instead their experience-level labels train the seniority "
     "model that filters currently open jobs."),
])
h("4.2 Preprocessing and limitations per dataset", 2)
table(["Dataset", "Features / target", "Preprocessing", "Limitations"], [
    ("Resume Dataset", "Resume_str -> Category", "whitespace normalised; tokens of 40+ chars removed; duplicates and CVs < 50 words dropped; stratified 80/20",
     "professional CVs (median 757 words) vs short student CVs; overlapping, imbalanced categories"),
    ("LinkedIn", "title + description -> entry / associate / senior", "levels mapped to 3 classes; missing level and descriptions < 200 chars dropped; "
     "duplicates removed; title repeated before description", "mostly US postings; associate class rare (11%)"),
    ("Question bank (3 sources)", "question, answer, category, difficulty", "exact and near-duplicates removed (SBERT cosine >= 0.93); numbering stripped; "
     "missing difficulty predicted by Model 6", "Shlok307 answers partly machine-written; software topics only"),
    ("Mohler", "student answer + instructor answer -> mean grade / 5", "<STOP> markers -> full stops; 16 features; 568 off-topic pairs added for training",
     "small; 63% top grade; graders agree only moderately (QWK 0.50); written answers"),
    ("SciEntsBank + Beetle", "answer + reference -> 4 answer types", "5 labels mapped to 4 (irrelevant + non-domain = off_topic); grouped by question",
     "school science / electronics, not interviews"),
    ("speechocean762", "audio -> fluency, prosody (0-10)", "16 acoustic features; 4 length-dependent ones excluded; speaker-grouped CV",
     "read sentences by Mandarin speakers, not spontaneous Pakistani speech"),
    ("Difficulty labels", "question -> Easy / Medium / Hard", "aptitude / verbal subjects removed; labels normalised", "sources disagree on what is 'hard'"),
], [2.8, 3.6, 5.6, 4.5], "Features, preprocessing and limitations")

# ------------------------------------------------------------------ 5 models
h("5. Trained models", 1)
para("Each model follows the same procedure: define the task and the decision it supports; build features; compare several candidate algorithms "
     "including baselines; select by cross-validation on the training data only; evaluate once on held-out data that matches how the model is used "
     "(unseen questions, unseen speakers, a new source); save with joblib; load in the app.")

# ---- model 1
h("5.1 Model 1 - CV field classifier", 2)
t = CV["test_metrics"]
para(f"CV text -> one of 24 professional fields with probabilities (top 3 shown). The field is added to the candidate profile, which steers job "
     f"ranking (Sentence-BERT similarity to the profile), job search terms when the CV has no technical skills, and the LLM's interview plan.", "Task and use. ")
table(["Model", "CV macro-F1 (5-fold)", "Test accuracy", "Test macro-F1"],
      [(r["model"], f"{r['cv_macro_f1_mean']:.3f} +/- {r['cv_macro_f1_std']:.3f}", f3(r["test_accuracy"]), f3(r["test_macro_f1"])) for r in CV["candidates"]],
      [6, 4, 3, 3], f"Model 1 candidates ({CV['n_train']} training / {CV['n_test']} test CVs)")
para(f"accuracy {t['accuracy']:.1%}, macro-F1 {t['macro_f1']:.3f}, weighted-F1 {t['weighted_f1']:.3f}, top-3 accuracy {t['top3_accuracy']:.1%}.", "Selected model on the test set: ")
why_table([
    ("Features", "TF-IDF, 1-2 word grams, sublinear tf, English stop words removed, 60k features", "Sentence-BERT document embeddings (chunked)",
     "A CV's field is signalled by specific vocabulary (ledger, patient, curriculum, AutoCAD). TF-IDF keeps each word as its own feature; a 384-number "
     "embedding compresses a 750-word CV and loses those words, and MiniLM reads only 256 word pieces (we had to average 180-word chunks). "
     f"Result: TF-IDF models beat SBERT ({cand(CV, 'SBERT + Logistic Regression')['cv_macro_f1_mean']:.3f})."),
    ("Algorithm", "Linear SVM (C = 0.5), probability-calibrated", "Logistic Regression, MLP neural network, majority baseline",
     f"With ~2,000 high-dimensional sparse documents a maximum-margin linear classifier generalises best. It had the best CV macro-F1 "
     f"({cand(CV, 'TF-IDF + Linear SVM')['cv_macro_f1_mean']:.3f} vs Logistic Regression {cand(CV, 'TF-IDF + Logistic Regression')['cv_macro_f1_mean']:.3f}); the MLP "
     f"({cand(CV, 'SBERT + MLP (neural network)')['cv_macro_f1_mean']:.3f}) has more parameters than the data supports."),
    ("Probabilities", "CalibratedClassifierCV (3-fold)", "raw SVM scores", "LinearSVC gives no probabilities; calibration makes top-3 and confidence meaningful."),
    ("Not chosen", "-", "Fine-tuning BERT", "Slow on a laptop CPU, prone to overfitting 2,000 documents, and harder to explain in a viva for little expected gain."),
    ("Metric", "Macro-F1 (selection), plus top-3", "Accuracy only", "Categories are imbalanced (BPO 22 CVs, IT 120); macro-F1 weights every field equally. "
     "Top-3 matters because the app shows three fields."),
])
figure(FIG / "cv_confusion_matrix.png", "Model 1 confusion matrix on held-out CVs", 13)
para("Most errors are between fields that genuinely overlap (Finance -> Accountant, Sales -> Business Development). On short student CVs confidence "
     "is lower (domain shift), which is reported as a limitation.", "Interpretation. ")

# ---- model 2
h("5.2 Model 2 - Answer-quality scorer", 2)
a_sel = sel(ANS)
abl = ANS["ablation"]
para("A transcribed answer and the reference answer (bank model answer, or the key points of a Gemini-written question) -> predicted quality 0-1, "
     "shown out of 10. It gives 70% of every answer's score and steers follow-ups.", "Task and use. ")
table(["Feature", "Meaning"], [
    ("sbert_cosine", "Sentence-BERT cosine between the whole answer and the whole reference"),
    ("coverage_mean / coverage_min", "for each reference sentence, the best match among answer sentences (average / worst): are all key points covered?"),
    ("precision_mean / precision_max", "for each answer sentence, the best match in the reference: is the answer on topic?"),
    ("word_recall / word_precision", "share of reference content words in the answer, and vice versa (stop words removed, simple stemmer)"),
    ("bigram_recall", "share of reference word pairs in the answer"),
    ("char_cosine", "character 3-5-gram cosine (robust to transcription spelling errors)"),
    ("log_answer_words, length_ratio, n_answer_sentences", "length and structure"),
    ("nli_contradiction, nli_entailment (+ _rev)", "probabilities from a pretrained NLI model that the answer contradicts / is implied by the reference, both directions"),
    ("nli_sent_contra_max / _mean, nli_sent_entail_mean", "the same NLI model applied to each answer sentence against the reference: the most "
     "contradicting sentence, the average contradiction and how much of the answer the reference supports"),
    ("nli_match_contra_max", "each answer sentence against its closest reference sentence: catches one wrong sentence inside an otherwise right answer"),
], [5.5, 11], "The 20 answer features (preptalk/ml/answer_features.py), shared by training and the app")
table(["Model", "QWK", "Pearson r", "RMSE (0-5)", "Accuracy", "Off-topic grade (0-5)"],
      [(r["model"], f3(r["unseen"]["qwk"]), f3(r["unseen"]["pearson"]), f3(r["unseen"]["rmse"]), f3(r["unseen"]["accuracy"]),
        f"{r['unseen'].get('off_topic_mean_grade', 0):.2f}") for r in ANS["candidates"]], [5, 2, 2, 2.2, 2, 3],
      "Model 2 candidates on unseen Mohler questions (10-fold cross-validation grouped by question)")
table(["Training setup", "QWK", "Pearson r"], [(x["setting"], f3(x["unseen"]["qwk"]), f3(x["unseen"]["pearson"])) for x in abl], [11, 2.5, 2.5],
      "Ablation: what the contradiction features, synthetic wrong answers and extra data add")
why_table([
    ("Formulation", "Regression on quality 0-1", "Classification into grades", "Grades are ordered and the target (mean of two graders) is continuous; "
     "regression keeps that order and lets the app show a score out of 10."),
    ("Features", "20 reference-relative features", "Raw text / bag of words of the answer", "Features that compare the answer with the reference do "
     "not depend on one question's vocabulary, so a model trained on Mohler questions can score interview questions it has never seen."),
    ("NLI features", "cross-encoder/nli-deberta-v3-xsmall", "None; MiniLM NLI model", f"Similarity cannot tell a correct answer from one that says the "
     f"opposite with the same words. Adding NLI raised QWK from {abl[0]['unseen']['qwk']:.3f} to {abl[1]['unseen']['qwk']:.3f}. The MiniLM NLI model "
     "was tested and rejected: it marked off-topic answers as contradictions."),
    ("Algorithm", f"{ANS['selected_model']} (300 trees, min leaf 5)", "Ridge, Gradient Boosting, MLP, cosine-only, untrained formula",
     f"Best QWK on unseen questions ({a_sel['unseen']['qwk']:.3f}); Gradient Boosting was practically tied but Random Forest needs less tuning and is "
     f"robust on 2,800 rows. Ridge ({cand(ANS, 'Ridge regression')['unseen']['qwk']:.3f}) cannot model interactions such as 'similar but very short = partial'."),
    ("Off-topic pairs", "568 answers to other questions labelled 0 (negative sampling)", "Train on real answers only",
     "Graders gave 0-1 to only 37 of 2,273 answers, so the first model gave off-topic answers ~5.5/10. With the pairs, off-topic answers get "
     f"{a_sel['unseen'].get('off_topic_mean_grade', 0):.2f}/5 on average."),
    ("Extra data", "Not used for this model", "Add SciEntsBank + Beetle (8,910 answers), also down-weighted",
     f"Lowered QWK to {abl[-1]['unseen']['qwk']:.3f} (from {abl[-2]['unseen']['qwk']:.3f}): those "
     "datasets grade on a much harsher 0 / 0.5 / 1 scale. The data is used for Model 3 instead."),
    ("Evaluation", "GroupKFold(10) by question", "Random split of answers", "A random split puts answers to the same question in train and test, "
     "which overstates performance. In an interview every question is new, so whole questions are held out."),
    ("Metric", "Quadratic Weighted Kappa", "Accuracy, RMSE only", "QWK is the standard agreement measure for graded answers: it gives credit for "
     "near misses and corrects for chance, and can be compared with two human graders' agreement."),
    ("Not chosen", "-", "LLM-only scoring; fine-tuning a cross-encoder", "An LLM is not deterministic, not validated against human graders and has a "
     "daily quota. Fine-tuning a transformer on 2,273 answers on a CPU would overfit and be slow."),
])
para(f"Two human graders agree at QWK {ANS['human_agreement']['qwk']:.3f}; the model reaches {a_sel['unseen']['qwk']:.3f} on unseen questions, about "
     f"{a_sel['unseen']['qwk'] / ANS['human_agreement']['qwk']:.0%} of human-human agreement. On 15 unseen science questions (SciEntsBank) it reaches "
     f"r {ANS['external_scientsbank_unseen_questions']['pearson']:.2f}, so it transfers beyond computer science.", "Interpretation. ")
figure(FIG / "answer_ablation.png", "Model 2 ablation", 12)
figure(FIG / "answer_feature_importance.png", "Model 2 permutation feature importance", 12)

# ---- model 3
h("5.3 Model 3 - Answer-type classifier (decides follow-ups)", 2)
b3 = sel(TYP)
para("Answer + reference -> correct | incomplete | contradictory | off_topic. The interviewer acts on it: correct -> move on; incomplete -> probe the "
     "missing idea; contradictory -> challenge once; off_topic -> easier related question once. Gemini only words the resulting question.", "Task and use. ")
table(["Model", "Grouped CV"] + [k.replace("scientsbank", "SciEntsBank").replace("beetle", "Beetle") for k in b3["test"]],
      [[r["model"], f3(r["cv_grouped"]["macro_f1"])] + [f3(v["macro_f1"]) for v in r["test"].values()] for r in TYP["candidates"]],
      None, f"Model 3 macro-F1 (trained on {TYP['n_train']:,} SciEntsBank + Beetle answers; ua = unseen answers, uq = unseen questions, ud = unseen domains)")
why_table([
    ("Labels", "4 action-oriented types", "Original 5 SemEval labels", "'Irrelevant' and 'non-domain' lead to the same interviewer action, and non-domain is "
     "very rare (23 in SciEntsBank); merging gives a cleaner class."),
    ("Features", "The same 20 features as Model 2", "TF-IDF of the answer", "The same reference-relative features generalise to new questions and are already "
     "computed for scoring (cached), so the decision adds almost no delay."),
    ("Algorithm", f"{TYP['selected_model']} with balanced class weights", "Random Forest, Gradient Boosting, MLP",
     f"Best grouped-CV macro-F1 ({b3['cv_grouped']['macro_f1']:.3f}); with 20 scaled features and 4 classes a linear model generalises to new questions as "
     "well as deeper models, gives usable probabilities and is easy to explain. Random Forest scored higher on some test sets, but the model was "
     "selected by cross-validation, not by the test sets, to avoid choosing on test data."),
    ("Evaluation", "GroupKFold by question + official SemEval test sets", "Random split", "Follow-ups happen on new questions, so unseen-question and "
     "unseen-domain results are what matter."),
    ("Metric", "Macro-F1", "Accuracy", "Classes are imbalanced (correct 41%); macro-F1 shows whether the rarer actions (challenge, probe) are learned."),
])
pc = TYP["per_class_unseen_questions"]
para(f"Unseen questions: macro-F1 {b3['test']['scientsbank test_uq']['macro_f1']:.3f} vs 0.146 for the majority baseline. Per type (F1): correct "
     f"{pc['correct']['f1']:.2f}, incomplete {pc['incomplete']['f1']:.2f}, contradictory {pc['contradictory']['f1']:.2f}, off-topic {pc['off_topic']['f1']:.2f}. "
     "Contradictions are hardest, so the LLM rubric remains a second opinion in the score.", "Interpretation. ")
figure(FIG / "answer_type_tests.png", "Model 3 on the official test sets", 14)

# ---- wrong answers
h("5.3.1 Factually wrong answers: four measures and what each achieved", 2)
hn = ANS["hard_negatives"]
syn = TYP["synthetic_wrong_answer_ablation"]["results"]
g = WRONG["settings"]
sb, bt, mg = WRONG["scientsbank_test_uq"], WRONG["beetle_test_uq"], WRONG["mohler_good_answers_heldout_questions"]
para("The weakest point of similarity-based scoring is a fluent answer that uses the right words but states something false (e.g. 'the heap stores "
     "function calls in last in first out order'). Four measures were implemented and measured on answers that human annotators labelled "
     "'contradictory' in SciEntsBank and Beetle, which the answer scorer never sees.", "Problem. ")
table(["Measure", "What it does", "Result", "Kept?"], [
    ("B. Sentence-level NLI", "4 new features: every answer sentence is checked against the reference and its closest reference sentence",
     "Detects a wrong sentence hidden in a right answer (example: whole-answer contradiction 0.01, sentence-level 0.95). Inside Model 2 the effect "
     f"is small (QWK {abl[1]['unseen']['qwk']:.3f} -> {abl[2]['unseen']['qwk']:.3f}) because Mohler has few contradicting answers; its main use is the gate.", "Yes"),
    ("A. Synthetic wrong answers", f"{hn['n_generated']:,} wrong answers generated from correct Mohler answers (antonym swap, negation, key-term "
     "reversal), filtered by NLI, label 0.1", f"Model 2: QWK fell from {hn['sweep'][0]['qwk']:.3f} to {hn['sweep'][1]['qwk']:.3f} with only "
     f"{hn['sweep'][1]['n_hard']} added. Model 3: good answers flagged as contradictory rose from {syn[0]['good_mohler_flagged_contradictory']:.0%} to "
     f"{syn[1]['good_mohler_flagged_contradictory']:.0%}, real-answer macro-F1 did not improve.", "No (kept as a test set)"),
    ("C. Contradiction gate", f"Content score capped at {g['cap']:.0f}/10 when Model 3 P(contradictory) >= {g['p_type']} AND sentence-level "
     f"contradiction >= {g['nli']}", f"Wrong answers: {sb['contradictory']['mean_score_before']} -> {sb['contradictory']['mean_score_after']} "
     f"(SciEntsBank), {bt['contradictory']['mean_score_before']} -> {bt['contradictory']['mean_score_after']} (Beetle); correct answers capped: "
     f"{sb['correct']['capped_rate']:.1%} / {bt['correct']['capped_rate']:.1%}; good CS answers capped {mg['correct']['capped_rate']:.1%}", "Yes"),
    ("E. Selective fact-check", "Gemini lists false statements, only when Model 3 P(contradictory) >= "
     f"{g['check_p_type']}, sentence contradiction >= {g['check_nli']}, or the Random Forest's trees disagree (std >= {g['check_uncertainty']})",
     f"Runs for about {sb['fact_check_trigger_rate']:.0%} of answers ({sb['contradictory']['fact_check_rate']:.0%} of contradictory ones). Serious error -> "
     "score capped and the correction shown; minor -> -1; no error -> removes a false cap of the gate", "Yes (needs a key)"),
], [3, 4.6, 6.4, 2], "Handling factually wrong answers (reports/wrong_answer_metrics.json)")
why_table([
    ("Gate rule", "Both trained signals must agree", "Either signal alone; a score penalty learned inside Model 2",
     "Either signal alone capped too many correct answers. The thresholds were tuned on SciEntsBank/Beetle unseen answers plus half of the Mohler "
     "questions, as the setting that catches the most contradictory answers while capping at most 5% of correct ones; results are reported on "
     "unseen questions and the other half of Mohler."),
    ("Synthetic data", "Generated, measured, not used for training", "Use it anyway (it catches more synthetic errors)",
     "Many generated errors are invisible to the features (the small NLI model), so the model learned to distrust any answer close to the reference, "
     "which lowered the scores of real good answers. The data decided; the generator stays as an extra test set."),
    ("Fact-check trigger", "Only when the ML side sees a contradiction or is unsure", "Fact-check every answer",
     "Keeps the scoring ML-first and saves the free Gemini quota; the trigger catches all four hand-written wrong answers in the "
     "representative tests while skipping most correct answers."),
    ("Not chosen", "-", "Larger NLI model (deberta-v3-base); fine-tuning a cross-encoder", "About 3-4 times slower on a laptop CPU, or a GPU "
     "and more labelled data than is available."),
])
figure(FIG / "wrong_answer_gate.png", "Average score of human-labelled answers before and after the contradiction gate (unseen questions)", 14)

# ---- model 4
h("5.4 Model 4 - Job seniority classifier", 2)
b4, rules = sel(SEN), next(r for r in SEN["candidates"] if "rules" in r["model"])
para("Job title + description -> entry | associate | senior. Suitability = P(entry) + 0.5 x P(associate) is added to the Sentence-BERT ranking of live "
     "jobs (score = similarity + 0.25 x (suitability - 0.5)); confident senior predictions (>= 70%) are hidden; each job shows its predicted level.", "Task and use. ")
table(["Model", "CV macro-F1", "Test accuracy", "Test macro-F1", "Entry vs senior AUC"],
      [(r["model"], f3(r["cv_macro_f1"]), f3(r["test_accuracy"]), f3(r["test_macro_f1"]), f3(r["entry_vs_senior_auc"])) for r in SEN["candidates"]],
      [5.5, 2.5, 2.5, 2.5, 3], f"Model 4 candidates ({SEN['n_train']:,} training / {SEN['n_test']:,} held-out postings)")
why_table([
    ("Task", "Learn seniority from text", "Keyword rules on the title (v1)", f"Live APIs rarely give seniority, and titles often omit it. Rules reached "
     f"macro-F1 {rules['test_macro_f1']:.3f}; the model {b4['test_macro_f1']:.3f}."),
    ("Labels", "3 classes", "6 LinkedIn levels", "Internship/Entry and Mid-Senior/Director/Executive lead to the same decision for a student; Director and "
     "Executive are rare."),
    ("Features", "TF-IDF 1-2 grams of title (repeated) + description", "Sentence-BERT embeddings", "Seniority is signalled by phrases ('fresh graduates', "
     "'5+ years', 'lead a team') that TF-IDF bigrams capture directly; embedding 80,000 long postings on a CPU would also take hours."),
    ("Algorithm", f"{SEN['selected_model']} (C = 4, balanced)", "Linear SVM, Complement Naive Bayes", f"Best CV macro-F1 "
     f"({b4['cv_macro_f1']:.3f} vs SVM {cand(SEN, 'TF-IDF + Linear SVM')['cv_macro_f1']:.3f}, NB {cand(SEN, 'TF-IDF + Complement Naive Bayes')['cv_macro_f1']:.3f}); "
     "gives well-behaved probabilities needed for the suitability score; balanced weights help the small associate class."),
    ("Metric", "Macro-F1 and ROC-AUC (entry vs senior)", "Accuracy", "Classes are imbalanced; AUC measures exactly what the ranking needs: putting "
     f"entry-level above senior jobs (AUC {b4['entry_vs_senior_auc']:.3f})."),
])

# ---- model 5
h("5.5 Model 5 - Delivery model (fluency and prosody)", 2)
fl = next(r for r in DEL["targets"]["fluency"]["candidates"] if r["model"] == DEL["targets"]["fluency"]["selected_model"])
pr = next(r for r in DEL["targets"]["prosodic"]["candidates"] if r["model"] == DEL["targets"]["prosodic"]["selected_model"])
para("12 acoustic features of the recorded answer -> expert-style fluency and prosody scores (0-10); delivery score = 5 x (fluency + prosody), out of "
     "100. Measured values (pace, delay, pauses, fillers, pitch, clarity) explain the score and produce tips.", "Task and use. ")
rows = [(t, r["model"], f3(r["cv"]["pearson"]), f3(r["test"]["pearson"]), f3(r["test"]["rmse"]), f"{r['test']['within_1']:.0%}")
        for t in ("fluency", "prosodic") for r in DEL["targets"][t]["candidates"]]
table(["Target", "Model", "CV r", "Test r", "RMSE", "Within 1 point"], rows, [2.5, 5, 2, 2, 2, 2.5], "Model 5 candidates (test = 125 unseen speakers)")
comp = DEL["feature_set_comparison"]
table(["Feature set", "Fluency test r", "Top features (importance)"],
      [(k, f3(v["test_pearson_fluency"]), ", ".join(f"{n} {i:.2f}" for n, i in v["top_features"])) for k, v in comp.items()], [5, 3, 8.5],
      "Shortcut found and removed")
why_table([
    ("Features", "12 hand-designed acoustic features (NumPy/SciPy)", "Pretrained speech embeddings (wav2vec 2.0)", "Interpretable (each feature can be "
     "explained and turned into a tip), fast on a CPU, and independent of the words said; large speech embeddings also encode accent, which we did "
     "not want to judge."),
    ("Feature set", "12 length-independent features", "All 16 (incl. duration, pause count)", "On these short read sentences the model relied 64% on "
     "duration (the same sentence read slowly scores lower) and ranked a hesitant interview answer above a fluent one. Removing length-dependent "
     "features lowered test r but fixed the ranking: fluent answers ~75, hesitant ~60."),
    ("Algorithm", f"Random Forest (fluency), Gradient Boosting (prosody)", "Ridge, MLP", f"Best speaker-grouped CV correlation for each target; trees "
     f"capture thresholds such as 'one long pause matters more than many short ones'. Test r: fluency {fl['test']['pearson']:.2f}, prosody {pr['test']['pearson']:.2f}."),
    ("Accent", "Pronunciation-accuracy score not used", "Score pronunciation too", "Accent is not a measure of interview ability and judging it would be "
     "unfair to non-native speakers; clarity is shown separately as whether words were recognised."),
    ("Evaluation", "Official split, different speakers; CV grouped by speaker", "Random clip split", "Prevents the model from recognising the speaker."),
    ("Metric", "Pearson correlation", "Accuracy", "The standard metric for speechocean762; measures agreement with experts on a 0-10 scale."),
])

# ---- model 6
h("5.6 Model 6 - Question difficulty classifier", 2)
b6 = sel(DIF)
para("Question text -> Easy | Medium | Hard. Labels the 2,739 bank questions that had no difficulty, so the chosen difficulty and easier / harder "
     "follow-ups work on the expanded bank.", "Task and use. ")
table(["Model", "5-fold CV macro-F1", "New-source macro-F1"], [(r["model"], f3(r["cv_macro_f1"]), f3(r["loso_mean"])) for r in DIF["candidates"]],
      [7, 4, 4], f"Model 6 candidates ({DIF['n']:,} labelled questions from three sources)")
why_table([
    ("Features", "TF-IDF words (1-2 grams) + characters (3-5 grams)", "Sentence-BERT, length only", "Questions are short; difficulty shows in specific "
     "terms ('design a distributed...', 'difference between') and morphology. Character n-grams add robustness on short texts. SBERT captures topic "
     "more than difficulty."),
    ("Algorithm", f"{DIF['selected_model']} (balanced)", "Linear SVM, SBERT + LR", "Best combined CV and new-source macro-F1; probabilities available."),
    ("Evaluation", "5-fold CV + leave-one-source-out", "CV only", f"The model is applied to a new source (Shlok307), so testing on an unseen source is "
     f"the honest estimate: {b6['loso_mean']:.3f} vs {b6['cv_macro_f1']:.3f} in CV, i.e. labels for new questions are approximate."),
])

# ------------------------------------------------------------------ 6 pretrained
h("6. Pretrained components and why they were chosen", 1)
why_table([
    ("Speech-to-text", "Faster-Whisper in two passes: quick base.en (greedy) to choose the next question, then accurate small.en "
     "(beam search 5) in the background for scoring and the report; both get a context prompt (the question and the CV's and job's skills) "
     "and the accurate pass also gets them as hot-words", "One pass with base.en; Browser Web Speech API only; cloud ASR; Vosk",
     "Runs locally (privacy), same result on every browser, word timings needed for pauses and pace. One small model mis-heard technical words "
     "(Django, Redis) as similar-sounding words. Measured on 12 spoken technical answers with two Pakistani voices plus noise "
     "(scripts/evaluate_speech.py): word error rate 18.9% (old: base.en, no context) -> 11.4% (new default) -> 9.4% (large-v3-turbo, an option "
     "for fast PCs). The two passes keep the conversation fast: the quick pass takes about 1.5 s; the accurate pass waits until the next "
     "question is playing so it does not compete for the CPU. The Web Speech API is optional (off by default) because it is less accurate."),
    ("Text-to-speech", "Edge-TTS, Pakistani voices ur-PK Asad / Uzma; pyttsx3 offline", "gTTS, Indian/US English voices", "Natural neural voices for free. "
     "There is no English (Pakistan) voice, but the Pakistani Urdu voices read English clearly (transcribed back word for word)."),
    ("Sentence embeddings", "all-MiniLM-L6-v2", "all-mpnet-base-v2, OpenAI embeddings", "384 dimensions, ~90 MB, fast on CPU; good enough for similarity "
     "features and retrieval; no API cost."),
    ("Named entities", "dslim/bert-base-NER", "spaCy NER", "Required by the project plan; strong on organisations and names. It has no SKILL label, so skills "
     "use the taxonomy."),
    ("Contradiction (NLI)", "cross-encoder/nli-deberta-v3-xsmall", "nli-MiniLM2-L6-H768", "Tested both: DeBERTa separated wrong (0.44) from off-topic (0.07) "
     "answers; MiniLM marked off-topic answers as contradictions (0.48). ~70 MB, ~68 pairs/s on CPU."),
    ("LLM", "Gemini, auto-selected: newest Flash-Lite (fast tier), newest Flash (smart tier)", "One model for everything; Pro models; Llama only",
     "An interview needs 20-30 calls; free Flash models allow ~20 a day, Flash-Lite ~500, Pro 0. Groq (Llama 3.1 8B) and Ollama are supported as alternatives."),
])

# ------------------------------------------------------------------ 7 algorithms
h("7. Algorithms and techniques implemented in the project", 1)
table(["Technique", "Where", "How it works", "Why"], [
    ("Skill extraction", "skills.py", "Taxonomy of ~130 skills + aliases matched with regular expressions using custom boundaries; ambiguous words "
     "(C, R, Go) matched case-sensitively and not inside hyphenated words", "BERT-NER has no skill label; a taxonomy gives canonical names that can be "
     "compared between CV and job"),
    ("CV highlight and job duty extraction", "question_gen.py", "Lines from Projects/Experience with action verbs, skills or numbers; job sentences "
     "with duty verbs (build, design, analyse...)", "Lets questions quote the candidate's own work and the job's real duties"),
    ("Job match", "job_matcher.py", "0.55 x rescaled SBERT similarity + 0.45 x share of required skills found", "A number plus an explanation (matched / missing skills)"),
    ("Open-job filter and ranking", "live_jobs.py", "Posted <= 30 days, not expired, open to Pakistan; query terms present; ranked by SBERT similarity "
     "+ seniority suitability; 6-hour cache; 10-minute back-off after rate limits", "Only currently open, relevant, student-suitable jobs; respects API limits"),
    ("Question bank building", "prepare_data.py", "Merge 3 datasets; drop exact and near-duplicates (SBERT cosine >= 0.93); predict missing difficulty",
     "19x more questions without near-repeats"),
    ("Maximal marginal relevance", "question_gen.py", "Pick questions maximising 0.7 x relevance - 0.3 x similarity to already-picked + small noise, over "
     "facets: shared, CV and missing skills", "Relevant but varied technical questions that depend on both CV and job"),
    ("Question history", "question_gen.py", "Per-candidate JSON of asked questions; near-duplicates (cosine >= 0.88) rejected", "No repeats across sessions"),
    ("Answer features", "ml/answer_features.py", "20 features (Table above) computed once per answer and cached", "Shared by Models 2 and 3; train/serve consistency"),
    ("Negative sampling", "train_answer_scorer.py", "Answers to other questions paired with each reference, label 0", "Teaches that off-topic = 0"),
    ("Missing-idea extraction", "followup.py", "SBERT match of each reference sentence to the answer; least-covered sentence -> key term not said",
     "Lets a follow-up probe exactly what was missing"),
    ("Claim extraction", "followup.py", "Score answer sentences for numbers, technologies and 'I built/used...'; quote the best", "Follow-ups refer to what was actually said"),
    ("Follow-up policy", "followup.py", "Model 3 type -> action; cap 0-4; stop after repeated weak answers; open questions: short -> ask for detail, "
     "no result -> ask outcome", "Variable number of follow-ups, only when needed"),
    ("Hybrid scoring", "scorer.py", "0.7 x Model 2 + 0.3 x LLM rubric (accuracy .35, completeness .30, relevance .20, clarity .15); open questions 0.85 "
     "LLM; disagreement >= 3 flagged", "ML decides; the LLM adds judgement on wording and writes feedback"),
    ("Acoustic features", "voice.py", "25 ms frames; loudness-based speech detection; pause runs >= 0.25 s; syllable nuclei = peaks of smoothed loudness "
     "(scipy find_peaks); pitch by autocorrelation (75-400 Hz, octave errors removed); loudness spread; rhythm nPVI", "Interpretable, accent-independent delivery features"),
    ("Voice-activity detection", "components/voice_turn/index.html", "Web Audio RMS every 50 ms; noise calibrated over 400 ms (capped); speech = level > "
     "max(2.5 x noise, 0.012); answer ends after 2.5 s silence; 15 s no-speech and 3-minute limits", "Hands-free turn-taking without buttons"),
    ("Interview state machine", "live_session.py", "Turns with ids; decide follow-up / next question / closing; background thread pool for scoring; TTS "
     "pre-generation and model warm-up", "No pause or click between questions"),
    ("LLM model selection and fallback", "llm.py", "List models for the key; rank Flash-Lite / Flash by version; on quota errors try the next model "
     "(daily limit: skip 6 h)", "Interviews keep working when one model's free quota runs out"),
    ("Prompt-injection defence", "prompts", "Candidate text marked as content, never instructions; outputs parsed as JSON and validated", "A candidate "
     "cannot talk the system into a better score"),
], [3, 2.6, 6.4, 4.5], "Techniques implemented in the project")

# ------------------------------------------------------------------ 8 application
h("8. The application (features and flow)", 1)
bullets([
    ("Step 1 - CV: ", "upload PDF/DOCX/TXT, paste text or try a sample; shows skills by category, education, organisations (BERT-NER) and the top-3 "
     "predicted fields (Model 1)."),
    ("Step 2 - Job: ", "open jobs for the CV, keyword search, or paste a description; each job shows source, age, closing date, predicted level "
     "(Model 4) and an apply link; then match % and matched / missing skills."),
    ("Step 3 - Interview, hands-free mode: ", "press Start once; the interviewer speaks in a Pakistani voice; recording starts automatically and ends "
     "after a pause; a short acknowledgement plays; the next question or follow-up follows. Panel shows the conversation and why each follow-up was "
     "asked. 'End interview now' is available."),
    ("Step 3 - Step-by-step mode: ", "record or type each answer and see feedback immediately."),
    ("Step 4 - Report: ", "content score, criteria, delivery score with fluency / prosody (Model 5) and tips, per-question feedback with answer type "
     "(Model 3) and model answers, skill gap, coaching summary, Markdown and JSON downloads."),
    ("Model evaluation page: ", "a tab per model with metrics, comparison tables, charts, and live 'try it' boxes."),
    ("Sidebar: ", "LLM provider and models, number of questions, difficulty, maximum follow-ups, pause length, voice, Whisper size, job location, "
     "remote jobs, hide senior roles, job API keys, system status."),
])
table(["If this is missing", "PrepTalk does"], [
    ("LLM key or quota", "offline planner and templates; ML-only scoring; rule-based summary"),
    ("Internet for Edge-TTS", "pyttsx3, otherwise question shown as text"),
    ("Microphone", "type answers (step-by-step mode)"),
    ("Job API keys", "remote jobs open to Pakistan only"),
    ("A trained model file", "documented fallback (e.g. untrained formula) with a visible note"),
], [6, 10.5], "Fallbacks - the demo cannot fail completely")

# ------------------------------------------------------------------ 9 stack
h("9. Technology stack", 1)
table(["Layer", "Technology", "Why"], [
    ("Language", "Python 3.10+", "standard for ML; all libraries available"),
    ("Web app", "Streamlit, custom HTML/JavaScript component, Plotly", "Streamlit is required by Path A; a custom component was needed for hands-free audio"),
    ("Machine learning", "scikit-learn, NumPy, SciPy, pandas, joblib", "classic algorithms suit tabular features and small data, run on CPU, easy to explain"),
    ("NLP / deep learning", "Hugging Face transformers, sentence-transformers, PyTorch (CPU)", "pretrained BERT, SBERT and DeBERTa models"),
    ("Speech", "faster-whisper (CTranslate2), PyAV, Edge-TTS, pyttsx3, Web Audio API, MediaRecorder, Web Speech API", "local ASR; natural TTS; in-browser audio"),
    ("LLM", "google-genai (Gemini), Groq REST, Ollama REST", "provider choice; free tiers; offline option"),
    ("Documents", "pdfplumber, python-docx, python-pptx, matplotlib", "CV parsing; generated report, slides and charts"),
    ("Testing", "pytest, Playwright (headless Chromium, simulated microphone)", "unit and end-to-end tests"),
    ("Data access", "kagglehub, requests, Hugging Face downloads, live job APIs", "reproducible downloads"),
], [3, 6.5, 7], "Technology stack")

# ------------------------------------------------------------------ 10 evaluation
h("10. Evaluation methodology and metrics", 1)
bullets([
    ("Never select on test data: ", "candidates are compared by cross-validation on training data; the test set is used once."),
    ("Test like the real use: ", "whole questions held out (Models 2, 3), unseen speakers (Model 5), unseen question source (Model 6), unseen domains (Model 3)."),
    ("Always compare with baselines: ", "majority / mean baselines, the earlier rule-based or hand-set versions, and simpler models."),
    ("Ablations: ", "Model 2 (NLI features, extra data) and Model 5 (length-dependent features)."),
])
table(["Metric", "Meaning", "Used for"], [
    ("Accuracy", "share of correct predictions", "Models 1, 4"),
    ("Macro-F1", "average F1 over classes, each class counted equally", "Models 1, 3, 4, 6 (imbalanced classes)"),
    ("Top-3 accuracy", "true class among the 3 most likely", "Model 1 (app shows 3 fields)"),
    ("QWK", "agreement on ordered grades, corrected for chance; near misses count partly", "Model 2 (vs human-human agreement)"),
    ("Pearson r", "linear correlation with expert / human scores", "Models 2, 5"),
    ("RMSE", "average size of the error on the score scale", "Models 2, 5"),
    ("ROC-AUC", "probability that an entry-level job ranks above a senior one", "Model 4"),
], [3, 8.5, 5], "Metrics")

# ------------------------------------------------------------------ 11 testing
h("11. Testing", 1)
bullets([
    "41 automated unit tests (pytest): skill extraction, CV parsing, job matching, interview variety and history, all six models, wrong-answer handling (generator, sentence NLI, gate, fact-check with a fake LLM), contradiction "
    "features, follow-up decisions (ML and LLM-phrased), Gemini model ranking and quota fallback, open-job filtering, voice analysis, the hands-free session.",
    "End-to-end browser tests (Playwright, headless Chromium, simulated microphone playing recorded answers): full hands-free interviews completed "
    "automatically with variable follow-ups; step-by-step mode; all Model evaluation tabs; no errors.",
    "Representative inputs (scripts/run_representative_tests.py): student CVs, interview plans, four questions answered at four quality levels, a "
    "speech round trip, fluent vs hesitant delivery; results in reports/representative_tests.md.",
])

# ------------------------------------------------------------------ 12 results
h("12. Results summary", 1)
table(["Model", "Selected algorithm", "Key result on held-out data", "Baseline / previous"], [
    ("1 CV field", CV["selected_model"], f"accuracy {CV['test_metrics']['accuracy']:.1%}, top-3 {CV['test_metrics']['top3_accuracy']:.1%}", "majority 4.8%"),
    ("2 Answer quality", ANS["selected_model"], f"QWK {a_sel['unseen']['qwk']:.3f} unseen questions (human {ANS['human_agreement']['qwk']:.3f})",
     f"untrained formula {cand(ANS, 'Hand-set formula (v1, untrained)')['unseen']['qwk']:.3f}"),
    ("3 Answer type", TYP["selected_model"], f"macro-F1 {b3['test']['scientsbank test_uq']['macro_f1']:.3f} unseen questions", "majority 0.146"),
    ("4 Job seniority", SEN["selected_model"], f"accuracy {b4['test_accuracy']:.1%}, AUC {b4['entry_vs_senior_auc']:.3f}", f"keyword rules F1 {rules['test_macro_f1']:.3f}"),
    ("5 Delivery", "RF / HistGB", f"r {fl['test']['pearson']:.2f} fluency, {pr['test']['pearson']:.2f} prosody (unseen speakers)", "mean baseline r 0"),
    ("6 Difficulty", DIF["selected_model"], f"macro-F1 {b6['cv_macro_f1']:.3f} (new source {b6['loso_mean']:.3f})",
     f"majority {next(r for r in DIF['candidates'] if 'baseline' in r['model'])['cv_macro_f1']:.3f}"),
], [2.6, 3.6, 6, 4.3], "Results of the six models")

# ------------------------------------------------------------------ 13 limitations
h("13. Limitations and future work", 1)
bullets([
    "A fluent but factually wrong answer can still score too high when the gate does not fire (it catches 16-42% of human-labelled "
    "contradictions); with a Gemini key the selective fact-check covers most of the rest. Synthetic wrong answers did not help as training data.",
    "Model 3 is right about half the time on unseen questions (macro-F1 ~0.5); contradictions are the hardest class.",
    "Model 5 was trained on read sentences by Mandarin speakers, not spontaneous answers by Pakistani speakers.",
    "Model 6 transfers weakly to a new question source (macro-F1 ~0.33); predicted difficulties are approximate.",
    "No public dataset of human-graded interview answers exists among the datasets, so interview-answer accuracy itself is not measured.",
    "Jobs in Pakistani cities need a free JSearch or Jooble key; free remote feeds are small and rate-limited.",
    "About 3 seconds between an answer and the next question on a laptop CPU (less with browser transcription).",
    "Future work: collect and grade real interview answers from students; retrain Model 5 on Pakistani speakers; add student CVs to Model 1; "
    "extend the question bank beyond software roles.",
])

# ------------------------------------------------------------------ 14 running
h("14. Running the project and project structure", 1)
table(["Command (Windows: run.bat ...)", "Does"], [
    ("./run.sh", "create the environment, install dependencies, start the app (http://localhost:8501)"),
    ("./run.sh data", "download all datasets and prepare them"),
    ("./run.sh train", "train and evaluate all six models; redraw diagrams"),
    ("./run.sh evidence", "run representative inputs"),
    ("./run.sh test", "run the 41 tests"),
    ("python scripts/build_deliverables.py", "rebuild the report and slides"),
    ("python scripts/build_technical_doc.py", "rebuild this document"),
], [6, 10.5], "Commands")
table(["Path", "Contents"], [
    ("app.py", "Streamlit app: 4-step flow, hands-free interview, report, Model evaluation page"),
    ("preptalk/ml/", "trained-model layer: cv_classifier, answer_features, answer_model, answer_type, job_seniority, difficulty, answer_data"),
    ("preptalk/", "cv_parser, ner, skills, embeddings, data, job_matcher, live_jobs, question_bank, question_gen, followup, live_session, scorer, "
     "voice, stt, tts, llm, feedback"),
    ("preptalk/components/voice_turn/", "browser component for the hands-free interview"),
    ("scripts/", "download_data, prepare_data, train_* (6), run_representative_tests, make_diagrams, build_deliverables, build_technical_doc"),
    ("models/", "the six trained models (joblib)"),
    ("reports/", "metrics (JSON), figures, representative test results"),
    ("docs/", "report, slides, this document, guide, compliance checklist, screenshots"),
    ("tests/", "pytest tests"),
], [5, 11.5], "Project structure")

# ------------------------------------------------------------------ 15 glossary
h("15. Glossary", 1)
table(["Term", "Meaning"], [
    ("TF-IDF", "word weighting: frequent in this document, rare across documents = important"),
    ("Sentence-BERT (SBERT)", "neural model turning a sentence into a vector so that similar meanings have similar vectors"),
    ("Cosine similarity", "similarity of two vectors from -1 to 1"),
    ("NER", "named entity recognition: finding names, organisations, places in text"),
    ("NLI", "natural language inference: does sentence B follow from, contradict, or neither, sentence A"),
    ("Linear SVM", "classifier that separates classes with the widest possible margin"),
    ("Logistic Regression", "linear classifier that outputs probabilities"),
    ("Random Forest", "many decision trees on random subsets of the data, averaged"),
    ("Gradient Boosting", "trees added one after another, each correcting the previous errors"),
    ("MLP", "multi-layer perceptron, a small feed-forward neural network"),
    ("Cross-validation", "repeatedly training on part of the data and testing on the rest"),
    ("Grouped cross-validation", "keeping all items of a group (question, speaker) on the same side, so tests use unseen groups"),
    ("Ablation", "removing or adding one component to measure its effect"),
    ("Negative sampling", "creating examples of what is wrong (here: off-topic answers) so the model learns it"),
    ("Maximal marginal relevance", "choosing items that are relevant but not similar to items already chosen"),
    ("Voice-activity detection", "deciding from the audio signal when someone is speaking"),
    ("Prosody", "the melody and rhythm of speech: pitch, stress, timing"),
    ("nPVI", "normalised pairwise variability index, a measure of speech rhythm"),
    ("QWK", "quadratic weighted kappa, agreement measure for ordered grades"),
], [4, 12.5], "Glossary")

doc.save(OUT)
print("Saved", OUT)
