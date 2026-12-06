"""Generate the project report (Word) and presentation slides (PowerPoint) from the saved results.

Numbers are read from reports/*.json, so after (re)training the models run this again and both documents update:

    python scripts/build_deliverables.py   ->  docs/PrepTalk_Report.docx, docs/PrepTalk_Slides.pptx

Sections whose results do not exist yet (e.g. a model that has not been trained) are marked PENDING.
Group member names are placeholders: edit GROUP below before submitting.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PRGB
from pptx.util import Emu, Inches, Pt as PPt

ROOT = Path(__file__).resolve().parent.parent
REPORTS, FIG, SHOTS, DOCS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "docs" / "screenshots", ROOT / "docs"

# >>> Edit before submitting <<<
GROUP = ["[Member 1 name - roll number]", "[Member 2 name - roll number]", "[Member 3 name - roll number]"]
TITLE = "PrepTalk: CV and Job-Role Aware AI Voice Interview Assistant with Automated Scoring and Feedback"


def load(name: str) -> dict | None:
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


CV = load("cv_classifier_metrics.json")
ANS = load("answer_scorer_metrics.json")
REP = load("representative_tests.json")
TYPE = load("answer_type_metrics.json")
WRONG = load("wrong_answer_metrics.json")


def wrong_text() -> str:
    if not (WRONG and ANS and "hard_negatives" in ANS):
        return ""
    g, sb, bt, mg, hn = (WRONG["settings"], WRONG["scientsbank_test_uq"], WRONG["beetle_test_uq"],
                         WRONG["mohler_good_answers_heldout_questions"], ANS["hard_negatives"])
    return (f"Factually wrong answers. Four measures were tested on answers that human annotators labelled 'contradictory' (SciEntsBank and Beetle, "
            f"unseen questions). (B) Four sentence-level NLI features check each answer sentence against the reference, so one wrong sentence inside a "
            f"right answer is no longer hidden. (A) {hn['n_generated']:,} synthetic wrong answers (antonym swap, negation, key-term reversal) were "
            f"generated from correct Mohler answers; as training data they lowered agreement with human grades (QWK {hn['sweep'][0]['qwk']:.3f} -> "
            f"{hn['sweep'][1]['qwk']:.3f} with only {hn['sweep'][1]['n_hard']}) and made the answer-type model flag many more good answers, so they are "
            f"used only as a test set. (C) A contradiction gate caps the content score at {g['cap']:.0f}/10 when the answer-type model "
            f"(P(contradictory) >= {g['p_type']}) and the sentence-level check (>= {g['nli']}) agree: the average score of contradictory answers fell "
            f"from {sb['contradictory']['mean_score_before']} to {sb['contradictory']['mean_score_after']} (SciEntsBank) and from "
            f"{bt['contradictory']['mean_score_before']} to {bt['contradictory']['mean_score_after']} (Beetle), while only "
            f"{sb['correct']['capped_rate']:.1%} / {bt['correct']['capped_rate']:.1%} of correct answers and {mg['correct']['capped_rate']:.1%} of good "
            f"computer-science answers were capped. (E) With a Gemini key, a fact-check lists false statements, but only when the ML side sees a "
            f"possible contradiction or is unsure (about {sb['fact_check_trigger_rate']:.0%} of answers); it caps serious errors, shows the correction, "
            "and removes a false cap of the gate.")
SEN = load("job_seniority_metrics.json")
DEL = load("delivery_metrics.json")
DIF = load("difficulty_metrics.json")


def sel(m: dict) -> dict:
    return next(r for r in m["candidates"] if r["model"] == m["selected_model"])
PENDING = "PENDING - run ./run.sh train, then rerun scripts/build_deliverables.py."


# ------------------------------------------------------------------ shared content
def cv_summary() -> dict:
    t = CV["test_metrics"]
    base = next(r for r in CV["candidates"] if "baseline" in r["model"])
    return {"model": CV["selected_model"], "acc": t["accuracy"], "f1": t["macro_f1"], "wf1": t["weighted_f1"], "top3": t["top3_accuracy"],
            "base_acc": base["test_accuracy"], "n_train": CV["n_train"], "n_test": CV["n_test"], "n": CV["n_total"]}


def ans_summary() -> dict | None:
    if not ANS:
        return None
    rows = {r["model"]: r for r in ANS["candidates"]}
    s_, hand, cos = rows[ANS["selected_model"]], rows["Hand-set formula (v1, untrained)"], rows["Cosine-only linear regression"]
    abl = {a["setting"]: a["unseen"] for a in ANS.get("ablation", [])}
    vals = list(abl.values()) + [{}, {}, {}]
    first, nli, extra = vals[0], vals[1], (list(abl.values()) or [{}])[-1]
    return {"model": ANS["selected_model"], "qwk": s_["unseen"]["qwk"], "r": s_["unseen"]["pearson"], "acc": s_["unseen"]["accuracy"],
            "hand_qwk": hand["unseen"]["qwk"], "cos_qwk": cos["unseen"]["qwk"], "human": ANS["human_agreement"]["qwk"],
            "human_r": ANS["human_agreement"]["pearson"], "off_topic": s_["unseen"].get("off_topic_mean_grade", float("nan")),
            "abl_base": first.get("qwk"), "abl_nli": nli.get("qwk"), "abl_extra": extra.get("qwk"), "abl_extra_r": extra.get("pearson"),
            "abl_nli_r": nli.get("pearson"), "external": ANS.get("external_scientsbank_unseen_questions", {}),
            "five_share": ANS["label_distribution"].get("5", 0) / ANS["n_answers"]}


def ans_interpretation(a: dict) -> str:
    return (f"On Mohler questions it never saw in training, the selected {a['model']} reaches QWK {a['qwk']:.3f} and Pearson r {a['r']:.3f}, "
            f"against {a['hand_qwk']:.3f} for the untrained v1 formula and {a['cos_qwk']:.3f} for SBERT cosine alone. The two human graders agree "
            f"at QWK {a['human']:.3f}, so the model reaches about {a['qwk'] / a['human']:.0%} of human-human agreement. The ablation shows where the "
            f"gain comes from: similarity features alone give {a['abl_base']:.3f}; adding the four contradiction/entailment features from the "
            f"pretrained NLI model gives {a['abl_nli']:.3f}. Adding 8,910 SciEntsBank and Beetle answers raised correlation slightly (r "
            f"{a['abl_nli_r']:.3f} -> {a['abl_extra_r']:.3f}) but lowered QWK to {a['abl_extra']:.3f}, also with down-weighting, because those datasets grade "
            "on a much harsher 0 / 0.5 / 1 scale; more data from a different grading scheme shifted the predictions, so the final scorer does not use "
            f"it (the data trains the answer-type classifier instead). Off-topic answers get {a['off_topic']:.2f}/5 on average thanks to the "
            f"off-topic training pairs. On 15 unseen science questions (SciEntsBank) the scorer reaches r {a['external'].get('pearson', 0):.2f}, "
            f"showing it transfers beyond computer science. {a['five_share']:.0%} of Mohler answers have the top grade, so predictions are pulled "
            "towards 4 (see the confusion matrix).")


INPUTS_OUTPUTS = [
    ("CV (PDF, DOCX or text)", "Text extraction; BERT-NER; skill taxonomy; trained CV field classifier",
     "Candidate profile: skills, education, organisations, predicted field with confidence"),
    ("Target job: currently open posting from live job APIs, or a pasted description", "Open-job filter (posted within 30 days, not expired, "
     "open to Pakistan); Sentence-BERT ranking against the CV; skill overlap", "Recommended open jobs with source link; match score (%), matched and missing skills"),
    ("Profile + job", "SBERT retrieval from the question bank; LLM question writer (optional)",
     "Personalised interview plan: introduction, technical, CV, skill-gap and behavioural questions"),
    ("Spoken answer (microphone, hands-free)", "Browser voice-activity detection; Faster-Whisper (or browser speech recognition); "
     "follow-up decision", "Transcript; the next question - often a follow-up on what was said"),
    ("Recorded audio + word timings", "Voice analysis: pace, response delay, pauses, fillers, pitch variation, volume, clarity",
     "Confidence index (0-100) and delivery tips; accent is not scored"),
    ("Transcript + reference answer", "20 features; trained answer-quality model; contradiction gate; LLM rubric and selective fact-check (optional)",
     "Score out of 10, strengths, improvements, model answer"),
    ("All answers", "Aggregation; coach summary", "Report with per-question scores, criteria, 7-day plan; Markdown/JSON download"),
]

DATASETS = [
    ("Resume Dataset", "Kaggle: snehaanbhawal/resume-dataset",
     "2,484 CVs (2,481 after removing duplicates and near-empty texts) in 24 categories. Feature: Resume_str (CV text). Target: Category.",
     "Whitespace normalisation; tokens of 40+ characters (URLs, IDs) removed; duplicates and CVs under 50 words dropped; stratified 80/20 "
     "split; TF-IDF (1-2 grams) or chunked SBERT embeddings.",
     "Experienced professionals (median 757 words) whereas PrepTalk's users are students (107-227-word sample CVs); overlapping and imbalanced "
     "categories (BPO 22, IT 120); anonymised. Trains model 1 (CV field)."),
    ("LinkedIn Job Postings (2023-2024)", "Kaggle: arshkon/linkedin-job-postings",
     "123,849 postings. Features: title, description. Target (model 4): formatted_experience_level -> entry (Internship, Entry level), "
     "associate, senior (Mid-Senior, Director, Executive); 80,347 labelled postings after cleaning.",
     "Postings without a level or with descriptions under 200 characters dropped; duplicate descriptions removed; title repeated before the "
     "description; TF-IDF 1-2 grams; stratified 80/20 split. An 8,000-posting sample is also kept as optional practice roles.",
     "A 2023-24 snapshot, so all postings are closed: the app recommends live open jobs and uses this dataset to learn seniority. Mostly US "
     "postings; 24% have no level; classes imbalanced (associate 11%). Trains model 4 (job seniority)."),
    ("Software Engineering Interview Questions + Shlok307 + juasdexter (question bank)", "Kaggle: syedmharis/...; Hugging Face: "
     "Shlok307/Interview_questions (CC-BY-4.0), juasdexter/interview_questions (Apache-2.0)",
     "Questions with model answers: 200 + 5,002 + 602 rows -> 3,293 unique after de-duplication (172 Kaggle, 2,739 Shlok307, 382 juasdexter). "
     "Fields: question, answer (reference), category, difficulty (Kaggle and juasdexter only).",
     "Exact and near-duplicate questions removed (SBERT cosine >= 0.93, Kaggle kept first); numbering stripped; missing difficulties predicted "
     "by model 6; SBERT embeddings pre-computed.",
     "Shlok307 answers appear partly machine-written and are not expert-checked; topics are software/AI/web only; Kaggle answers are short "
     "(median 16 words)."),
    ("AskedBefore CS Interview Questions", "Hugging Face: adithegod/asked_before_cs_interview_questions (CC-BY-4.0)",
     "1,770 questions with subject and difficulty (easy/medium/hard), no answers.",
     "Aptitude, verbal and guesstimate subjects removed for the difficulty model (1,490 used); 150 behavioural questions added to the "
     "behavioural pool.", "Difficulty labels reflect one source's judgement; sources disagree on what 'hard' means. Trains model 6 (with juasdexter and Kaggle labels)."),
    ("Mohler ASAG (replaces ASAP-SAS)", "Hugging Face: nkazi/MohlerASAG (Mohler, Bunescu & Mihalcea, 2011), CC-BY-4.0",
     "2,273 answers to 81 data-structures questions, each with the instructor answer (reference) and two graders' 0-5 scores. Target: average / 5.",
     "<STOP> markers converted to full stops; 16 answer-vs-reference features; 568 off-topic pairs (label 0) added for training; whole "
     "questions held out in cross-validation; human ceiling on E01-E10 (same scale for both graders).",
     "Small; skewed (63% top grade); graders agree only moderately (QWK 0.50); written course answers, not spoken interview answers. ASAP-SAS "
     "was planned but needs accepted competition rules, which was not possible. Trains model 2 (answer quality)."),
    ("SciEntsBank and Beetle (SemEval-2013 Task 7)", "Hugging Face: nkazi/SciEntsBank and nkazi/Beetle, CC-BY-4.0",
     "10,804 + 5,199 student answers with reference answers and 5-way labels (correct, partially correct, contradictory, irrelevant, "
     "non-domain); official test sets for unseen answers, unseen questions and (SciEntsBank) unseen domains.",
     "Labels mapped to 4 types (irrelevant + non-domain -> off_topic); answers grouped by question text; same 20 features as model 2.",
     "School science and electronics tutoring, not interviews; contradictory answers are a minority in SciEntsBank (10%). Train model 3 "
     "(answer type); tested as extra data for model 2 (did not help, see 11.2)."),
    ("speechocean762", "Hugging Face: mispeech/speechocean762, Apache-2.0",
     "5,000 English utterances by 250 non-native speakers (official split 2,500 / 2,500, different speakers), each rated 0-10 by five experts "
     "for fluency, prosody, accuracy and completeness. Targets used: fluency and prosody only.",
     "16 acoustic features computed from the audio (no speech recognition); the 4 length-dependent ones excluded (see 7.6); cross-validation "
     "grouped by speaker.", "Short read sentences by Mandarin speakers (children and adults), not spontaneous answers by Pakistani "
     "speakers; the pronunciation-accuracy score is deliberately unused so accent is not judged. Trains model 5 (delivery)."),
]

LIMITATIONS = [
    "The delivery model was trained on short read sentences by Mandarin speakers; on interview answers it ranks fluent above hesitant "
    "speech in tests, but it has not been validated on spontaneous answers by Pakistani speakers.",
    "The answer-type classifier reaches macro-F1 of about 0.5 on unseen questions: follow-up decisions are sensible on average but not "
    "always right; contradictions are the hardest class.",
    "The difficulty classifier transfers weakly to a new question source (macro-F1 0.33), so predicted difficulties of the added bank "
    "questions are approximate.",
    "Adding more graded answers from other datasets did not improve the answer scorer, because they use different grading scales.",
    "Jobs in Pakistani cities need a free JSearch (RapidAPI) or Jooble key; without one only remote jobs open to Pakistan are shown, and "
    "the free remote feeds are small and rate-limited.",
    "Offline (without an LLM) follow-ups are built from the candidate's words but their phrasing comes from templates; fully generated "
    "follow-ups need Gemini or another LLM.",
    "On a laptop CPU there is a pause of about 3 seconds between an answer and the next question (speech recognition); it is shorter "
    "with browser transcription in Chrome or Edge, or with the tiny.en Whisper model.",
    "A fluent, factually wrong answer that uses the right vocabulary can still score too well when the contradiction gate does not fire "
    "(it caps 16-42% of human-labelled contradictory answers); with a Gemini key the selective fact-check covers most of the rest. "
    "Synthetic wrong answers did not help as training data, because the small NLI model cannot see many of the generated errors.",
    "Domain shift: the answer model is trained on written course answers (Mohler) and applied to spoken interview answers; the CV classifier is "
    "trained on long professional CVs and applied to short student CVs, where its confidence is visibly lower.",
    "There is no public dataset of human-graded interview answers among the chosen datasets, so interview-answer accuracy itself is not measured.",
    "The SE question bank has 174 questions with very short reference answers, and covers software roles only.",
    "Open-ended questions (introduction, CV, behavioural) have no reference answer; offline they are scored by a relevance/substance estimate.",
    "Speech recognition accuracy depends on microphone and accent; Whisper tends to remove hesitations, so filler counts are a lower bound.",
    "The LLM components depend on an external API (Gemini/Groq) or a local Ollama install; they are optional but improve feedback quality.",
]


# ------------------------------------------------------------------ Word report
def add_table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for para in c.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(8.5)
            if widths:
                c.width = Cm(widths[i])
    doc.add_paragraph()
    return t


def add_fig(doc, path: Path, caption: str, width_cm: float = 16):
    if path.exists():
        doc.add_picture(str(path), width=Cm(width_cm))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True
        c.runs[0].font.size = Pt(9)


def bullets(doc, items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def pending(doc):
    p = doc.add_paragraph(PENDING)
    p.runs[0].bold = True
    p.runs[0].font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)


def build_report() -> Path:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)

    # Title page
    for text, size, bold in [("National University of Computer and Emerging Sciences, Islamabad", 13, True),
                             ("AI2002: Artificial Intelligence - Semester Project, Fall 2026", 12, False), ("", 12, False),
                             (TITLE, 20, True), ("", 12, False), ("Project Report - Path A: Software-Based", 14, True), ("", 12, False)]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.size, r.bold = Pt(size), bold
    for g in GROUP:
        p = doc.add_paragraph(g)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(f"\n{date.today():%d %B %Y}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    doc.add_heading("1. Problem statement", 1)
    doc.add_paragraph(
        "Students and fresh graduates in Pakistan usually face technical interviews with little realistic practice. Generic question "
        "lists ignore what is on the candidate's CV and what the target job actually asks for, and practising alone gives no measurable "
        "feedback: a student cannot tell whether an answer would earn full, partial or no credit, which points were missing, or how the "
        "spoken delivery came across. Career-centre staff and mentors who could give that feedback cannot run one-to-one mock interviews "
        "for every student.")
    doc.add_paragraph(
        "PrepTalk addresses this specific, measurable problem: given a candidate's CV and a target job, conduct a spoken mock interview "
        "whose questions depend on both, and score every answer automatically in a way that agrees with how human graders score answers.")

    doc.add_heading("2. Real-world justification", 1)
    add_table(doc, ["Aspect", "Description"], [
        ("Primary users", "Final-year students and fresh graduates preparing for internship and entry-level interviews."),
        ("Stakeholders", "University career centres (can offer practice at scale), course instructors, recruiters (better-prepared candidates)."),
        ("Situation", "Candidate has a CV and a job they want to apply for, and some days before the interview."),
        ("Limitation addressed", "No personalised questions, no objective scoring, no feedback on delivery, no availability of human mock interviewers."),
        ("Decision supported", "Which topics to revise before the interview, which skill gaps to close for this role, and whether an answer is "
                               "interview-ready (score and model answer)."),
        ("Expected impact", "Unlimited, private, voice-based practice with consistent scoring; a concrete 7-day plan focused on the candidate's weakest areas."),
    ], [4, 12])

    doc.add_heading("3. Selected path", 1)
    doc.add_paragraph(
        "The project follows Path A: Software-Based. Its core functionality depends on machine-learning models trained and evaluated in "
        "this project, and it is deployed as a Streamlit application that covers the complete flow from data entry to model execution to "
        "an understandable presentation of the results.")
    add_table(doc, ["Path A requirement", "How PrepTalk meets it"], [
        ("Core functionality depends on ML", "Answers are scored by a trained regression model; the CV's field is predicted by a trained classifier; "
                                            "retrieval and matching use Sentence-BERT."),
        ("At least one ML algorithm implemented", "Six trained models (CV field, answer quality, answer type, job seniority, delivery, question "
                                                  "difficulty), each selected from several candidates against baselines; "
                                                  "each selected from several candidates against baselines."),
        ("Algorithm justified for the use case", "Section 7: why each algorithm, its input, its output, and the decision it supports."),
        ("Dataset documented", "Section 6: source, features, target, preprocessing, limitations for all four datasets."),
        ("Evaluated with appropriate metrics", "Accuracy, macro-F1, top-3 accuracy, confusion matrix; QWK, accuracy, macro-F1, RMSE, human ceiling."),
        ("Streamlit deployment", "app.py: CV upload -> role -> voice interview -> scored report, plus a Model evaluation page."),
    ], [5, 11])

    doc.add_heading("4. Objectives", 1)
    bullets(doc, [
        "Extract a structured profile (skills, education, organisations, field) from an uploaded CV.",
        "Classify the CV into a professional field with macro-F1 clearly above a majority-class baseline, measured on a held-out test set.",
        "Recommend relevant job postings and report CV-job match and missing skills.",
        "Generate an interview of 3-12 questions that mixes technical, CV-specific, skill-gap and behavioural questions.",
        "Conduct the interview by voice without pauses or clicks between questions, with a Pakistani interviewer voice and follow-up "
        "questions based on each answer.",
        "Recommend only currently open jobs, relevant to the CV and open to candidates in Pakistan.",
        "Assess delivery from the voice (pace, hesitation, pauses, fillers, pitch variation, clarity) and give specific tips.",
        "Score answers with a model whose agreement with human graders (QWK) on unseen questions is measured and compared with baselines "
        "and with human-human agreement.",
        "Present per-answer feedback and a session report in a Streamlit application.",
    ])

    doc.add_heading("5. Inputs, processing and outputs", 1)
    add_table(doc, ["Input", "Processing / algorithm", "Output"], INPUTS_OUTPUTS, [4, 6, 6])

    doc.add_heading("6. Datasets", 1)
    for name, src, feats, prep, lim in DATASETS:
        doc.add_heading(name, 2)
        add_table(doc, ["Item", "Description"], [("Source", src), ("Size, features, target", feats), ("Preprocessing", prep), ("Limitations", lim)], [3.5, 12.5])

    doc.add_heading("7. Methodology and algorithms", 1)
    doc.add_heading("7.1 Model 1 - CV field classifier", 2)
    doc.add_paragraph(
        "Use case: before an interview can be personalised, the system must know which professional field the candidate belongs to, because "
        "that decides which job postings are relevant and what an interviewer would expect. The predicted field is added to the candidate "
        "profile summary, which steers the Sentence-BERT job recommendations and the LLM's personalised questions.")
    add_table(doc, ["", ""], [
        ("Input", "CV text, cleaned (whitespace normalised, long tokens removed)."),
        ("Output", "One of 24 fields with a calibrated probability; the top 3 are shown to the user."),
        ("Candidates compared", "Majority-class baseline; TF-IDF + Logistic Regression; TF-IDF + Linear SVM (calibrated); SBERT document "
                                "embedding + Logistic Regression; SBERT + MLP neural network."),
        ("Selection", "5-fold stratified cross-validation on the training split only, criterion macro-F1 (each field counts equally despite imbalance)."),
        ("Why the selected algorithm fits", "CVs are long documents whose field is signalled by specific vocabulary (e.g. 'ledger', 'patient', "
                                            "'curriculum'). TF-IDF keeps those words as separate high-dimensional sparse features, and a linear SVM "
                                            "finds a maximum-margin separation that generalises well with only ~2,000 training documents. "
                                            "Dense SBERT embeddings compress a 750-word CV into 384 numbers and lose some of that vocabulary, and "
                                            "an MLP has more parameters than this data supports; the comparison table confirms this."),
    ], [4, 12])
    doc.add_heading("7.2 Model 2 - Answer-quality scorer", 2)
    doc.add_paragraph(
        "Use case: after each spoken answer, the candidate needs a score that reflects how a human interviewer would grade it against the "
        "expected answer, so they can decide whether to revise that topic. The score must work for questions the model has never seen.")
    add_table(doc, ["", ""], [
        ("Input", "A transcribed answer and the question's reference answer (bank model answer, or the key points of an LLM-written "
                  "question), turned into 20 features: SBERT cosine; sentence-level coverage (mean, minimum) and precision (mean, maximum); "
                  "content-word recall and precision; bigram recall; character n-gram cosine; answer length, length ratio, number of sentences; "
                  "contradiction / entailment probabilities in both directions from a pretrained NLI cross-encoder (DeBERTa-v3-xsmall), "
                  "and the same model applied sentence by sentence (strongest and average contradiction, support)."),
        ("Why the NLI features", "Similarity alone cannot tell a correct answer from one that uses the same words but says the opposite. "
                                 "The NLI probabilities give the model that signal; the ablation shows QWK rising from 0.44 to 0.48."),
        ("Output", "Predicted quality in [0, 1] (shown as a score out of 10); for evaluation, multiplied by 5 and rounded to the 0-5 grade scale."),
        ("Candidates compared", "Mean baseline; v1 hand-set formula (untrained); cosine-only linear regression; Ridge regression; Random Forest; "
                                "Histogram Gradient Boosting; MLP neural network."),
        ("Off-topic training pairs", "Graders gave 0-1 to only 37 of 2,273 answers, so without help the model never learns that an irrelevant "
                                     "answer deserves no credit (it gave off-topic answers about 5.5/10). Negative sampling fixes this: answers to "
                                     "other questions are paired with each question's reference and labelled 0 (568 pairs, training only). Metrics "
                                     "are still computed on real answers only."),
        ("Selection", "10-fold cross-validation grouped by question (each question's answers are all in the same fold, so every prediction is for a question the model never saw); criterion QWK. A seen-question 80/20 split is also reported."),
        ("Why this design fits", "All features are relative to the reference answer rather than tied to one question's words, so a model "
                                 "trained on the Mohler questions can score interview questions it has never seen. Tree ensembles and boosting can "
                                 "learn non-linear interactions (e.g. high similarity but very short answer = partial credit) from a small "
                                 "number of features, and grouped unseen-question evaluation measures exactly the unseen-question situation of "
                                 "a real interview."),
    ], [4, 12])
    doc.add_heading("7.3 Model 3 - Answer-type classifier (decides follow-up questions)", 2)
    add_table(doc, ["", ""], [
        ("Use case", "After each answer a real interviewer decides whether to probe, challenge or move on. PrepTalk makes that decision with a "
                     "trained model; the LLM only words the resulting question."),
        ("Input / output", "The same 20 answer-vs-reference features -> correct | incomplete | contradictory | off_topic, with probabilities."),
        ("Policy", "correct -> move on; incomplete -> probe the reference idea the answer did not cover; contradictory -> challenge once; "
                   "off_topic -> easier related bank question once; still weak -> move on. The number of follow-ups therefore varies (0-3)."),
        ("Data and selection", "SciEntsBank + Beetle training sets (8,910 answers, 171 questions); 5 candidates; 5-fold CV grouped by question "
                               "(macro-F1); tested on the official unseen-answer, unseen-question and unseen-domain sets."),
        ("Why this algorithm", "Logistic Regression won the grouped CV: with 16 well-scaled features and 4 classes a linear model with balanced "
                               "class weights generalises to new questions better than deeper models, and its probabilities are calibrated enough "
                               "to report."),
    ], [4, 12])
    doc.add_heading("7.4 Model 4 - Job seniority classifier", 2)
    add_table(doc, ["", ""], [
        ("Use case", "Live job APIs rarely state seniority, and title keywords miss most senior roles. Students need entry-level jobs first."),
        ("Input / output", "Job title (repeated) + description -> entry | associate | senior; suitability = P(entry) + 0.5 P(associate) ranks jobs, "
                           "and confident senior predictions are hidden (switchable)."),
        ("Data and selection", "80,347 labelled LinkedIn postings; TF-IDF 1-2 grams; candidates: majority, the v1 keyword rules, Logistic "
                               "Regression, Linear SVM, Complement Naive Bayes; 3-fold CV (macro-F1) on a 30k sample, held-out 20% test."),
        ("Why this algorithm", "Seniority is signalled by phrases such as 'fresh graduates', '5+ years' or 'lead a team' anywhere in the text; "
                               "TF-IDF bigrams capture them and Logistic Regression with balanced weights handles the small associate class."),
    ], [4, 12])
    doc.add_heading("7.5 Model 5 - Delivery model (fluency and prosody)", 2)
    add_table(doc, ["", ""], [
        ("Use case", "Interviewers judge how an answer is delivered. The earlier hand-weighted confidence index is replaced by models trained "
                     "on expert ratings."),
        ("Input / output", "12 acoustic features of the recorded answer (speech ratio, pause rate and length, syllable and articulation rate, "
                           "pitch range and variability, loudness variability, rhythm nPVI) -> fluency and prosody scores 0-10; delivery score = "
                           "their mean x 10."),
        ("Data and selection", "speechocean762 (2,500 train / 2,500 test clips, different speakers); 5 candidates per target; CV grouped by speaker."),
        ("Shortcut found and removed", "With all 16 features the model relied 64% on clip duration (the same sentence read more slowly scores "
                                       "lower) and ranked a hesitant interview answer above a fluent one. Duration, span, leading silence and pause "
                                       "count were removed: test r fell from 0.69 to 0.60 but the model now ranks fluent > hesitant correctly."),
        ("Accent", "The dataset's pronunciation-accuracy score is not used and no feature depends on what words were said, so accent is not judged."),
    ], [4, 12])
    doc.add_heading("7.6 Model 6 - Question difficulty classifier", 2)
    add_table(doc, ["", ""], [
        ("Use case", "The bank grew from 174 to 3,293 questions, most without difficulty labels; the chosen difficulty and easier/harder "
                     "follow-ups need them."),
        ("Input / output", "Question text -> Easy | Medium | Hard (used to label 2,739 bank questions)."),
        ("Data and selection", "2,104 labelled questions from AskedBefore, juasdexter and Kaggle; TF-IDF words + character n-grams; 5 candidates; "
                               "5-fold CV and leave-one-source-out."),
        ("Why this algorithm", "Difficulty shows in specific terms ('design', 'distributed', 'difference between'); word and character TF-IDF "
                               "with Logistic Regression was best on both CV and new-source tests."),
    ], [4, 12])
    doc.add_heading("7.7 Pretrained components (used, not trained)", 2)
    add_table(doc, ["Component", "Role", "Why chosen"], [
        ("Sentence-BERT all-MiniLM-L6-v2", "Embeddings for job search, CV-job match, question retrieval and answer features",
         "384-dimensional, ~90 MB, fast on CPU, strong sentence similarity."),
        ("BERT-NER (dslim/bert-base-NER)", "Names, organisations and locations in the CV", "Reliable entity tagging; skills use a taxonomy instead because BERT-NER has no SKILL label."),
        ("Faster-Whisper (base.en quick pass + small.en accurate pass, int8)", "Speech to text",
         "Runs locally on CPU, answers never leave the machine. A context prompt with the question and the CV/job skills cut the word error "
         "rate from 18.9% to 11.4% on technical answers (scripts/evaluate_speech.py)."),
        ("NLI cross-encoder (cross-encoder/nli-deberta-v3-xsmall)", "Contradiction / entailment features for models 2 and 3",
         "Small (about 70 MB) and fast on CPU; detects answers that say the opposite of the reference."),
        ("Gemini / Llama 3.1 8B (Groq or Ollama)", "Writes the interview questions, words follow-ups decided by model 3, rubric (30%) and written feedback",
         "Used only where natural language must be generated; every decision has a trained-model or rule fallback."),
        ("Edge-TTS, pyttsx3 fallback", "Interviewer voice", "Natural neural voices; offline fallback."),
    ], [4.5, 5.5, 6])
    doc.add_heading("7.8 Hybrid score (ML-first)", 2)
    doc.add_paragraph(
        "For every question with a reference (bank questions and LLM-written questions with key points) the final score is 0.7 x trained "
        "answer-quality score + 0.3 x LLM rubric (both out of 10); without an LLM the trained score is used alone. The rubric scores accuracy, "
        "completeness, clarity and relevance from 0-5 (weights 0.35/0.30/0.15/0.20) and supplies the written feedback and model answer. Only "
        "open questions about the candidate's own experience, which have no reference, rely mainly on the LLM (0.85). If the two differ by 3 or more points the answer is flagged as "
        "lower confidence. Without an LLM key the ML score is used alone. Delivery metrics (words per minute, filler words) are reported but not "
        "added to the score.")

    doc.add_heading("7.9 Hands-free interview, follow-up questions and voice analysis", 2)
    add_table(doc, ["Component", "How it works", "Why"], [
        ("Continuous interview", "A custom Streamlit component plays each question, starts recording when it ends, and detects the end of the "
         "answer by voice activity (2.5 s of silence after speech, adjustable). It immediately says a short acknowledgement while the server "
         "transcribes, then the next question plays. The microphone stays open for the whole interview.",
         "A real interview has no buttons between questions; dead air is masked as a human interviewer would."),
        ("Personalised, varied plan", "With Gemini (smart tier) the whole interview is written for this candidate and job: it is given the CV's "
         "project and internship lines, the job's duties and required/missing skills, a randomly chosen interview style and focus, and the "
         "questions this candidate was asked in earlier sessions (to avoid). Offline: questions quote the CV's own lines and the job's duties, "
         "technical questions are chosen across the shared, CV and missing skills with maximal marginal relevance, and openers and "
         "behavioural questions rotate (8 and 20 variants). A per-candidate history prevents repeats.", "Different candidates, jobs and "
         "sessions get different interviews (tests: 35 of 36 questions unique across 3 CVs x 2 jobs)."),
        ("Follow-up questions", "After every answer the trained answer-type classifier (model 3) decides: move on, probe the missing idea, "
         "challenge, or ask an easier question, so there can be none, one or several follow-ups (up to a cap). Gemini (fast tier) then words "
         "the question using the whole conversation; offline, templates are filled with the candidate's own words. Open questions about the "
         "candidate's experience use simple checks (very short -> ask for detail; no result -> ask for the outcome).",
         "Real interviewers react to the answers they hear; the decision is learned from data, the LLM only phrases it."),
        ("Gemini model choice", "Models available to the API key are discovered at start-up. Fast tier (follow-ups, per-answer rubric): newest "
         "Flash-Lite (highest free quota, lowest latency). Smart tier (interview plan, coaching summary): newest Flash. Pro models are skipped "
         "(no free quota). When a model's quota is exhausted the next model is used automatically and the user is told.",
         "An interview makes 20-30 LLM calls; free Flash models allow about 20 requests a day, Flash-Lite about 500."),
        ("Background scoring", "Full hybrid scoring and voice analysis run in a thread pool while the conversation continues; results are "
         "collected for the report.", "Keeps the gap between questions to about 3 seconds on a laptop CPU."),
        ("Voice analysis", "The delivery score comes from model 5 (fluency and prosody trained on expert ratings). Measured values - words "
         "per minute, delay before the first word, pauses over 1.5 s, filler words, pitch variation, volume, clarity (Whisper word probability) - "
         "explain the score and produce specific tips.", "Interviewers judge delivery as well as content; the score is learned from expert ratings."),
        ("Accent", "Not scored. Clarity measures whether words were understood, whatever the accent, and low-confidence words are listed for "
         "pronunciation practice.", "An accent is not a measure of interview competence; penalising it would be unfair to non-native speakers."),
        ("Pakistani interviewer voice", "Edge-TTS has no English (Pakistan) voice, so the Pakistani Urdu voices Asad and Uzma read the English "
         "questions; Whisper transcribed them back word for word in testing.", "A familiar accent for Pakistani candidates."),
        ("Currently open jobs", "Live APIs; a posting is shown only if published within 30 days, not past its expiry date, and (for remote "
         "jobs) open to Pakistan. Results are ranked by Sentence-BERT similarity to the CV, with senior roles ranked lower for students. "
         "Every job links to the original posting and credits its source, as the APIs' terms require.", "The 2023-24 LinkedIn snapshot "
         "contains only closed jobs."),
    ], [3.3, 8.2, 4.5])

    doc.add_heading("8. System architecture and pipeline", 1)
    add_fig(doc, FIG / "pipeline_system.png", "Figure 1. Runtime pipeline of the Streamlit application", 16.5)
    add_fig(doc, FIG / "pipeline_training.png", "Figure 2. Training and evaluation pipelines of the two ML models", 16.5)

    doc.add_heading("9. Implementation details", 1)
    add_table(doc, ["Module", "Responsibility"], [
        ("app.py", "Streamlit UI: CV -> target role -> voice interview -> report; Model evaluation page with interactive model tryouts."),
        ("preptalk/cv_parser.py, ner.py, skills.py", "CV text extraction, sections, BERT-NER entities, skill taxonomy matching."),
        ("preptalk/ml/cv_classifier.py", "Loads the trained CV classifier and predicts the field (top-k with probabilities)."),
        ("preptalk/ml/answer_features.py", "The 12 answer-vs-reference features, shared by training and the app (train/serve consistency)."),
        ("preptalk/ml/answer_model.py", "Loads the trained answer-quality model and predicts a score."),
        ("preptalk/embeddings.py, data.py", "Sentence-BERT wrapper; dataset loading; embedding cache."),
        ("preptalk/job_matcher.py, question_bank.py, question_gen.py", "Job search and match, question retrieval, interview plan."),
        ("preptalk/stt.py, tts.py, llm.py", "Faster-Whisper, Edge-TTS/pyttsx3, Gemini/Groq/Ollama behind one interface."),
        ("preptalk/scorer.py, feedback.py", "Hybrid scoring, delivery metrics, report and coaching summary."),
        ("scripts/train_cv_classifier.py, train_answer_scorer.py", "Training, model selection, evaluation, figures, saved models."),
        ("scripts/run_representative_tests.py", "Runs representative inputs through the pipeline and records the results."),
    ], [6, 10])
    doc.add_paragraph(
        "Every external dependency has a fallback so the live demonstration cannot fail completely: without an LLM, questions come from the "
        "bank and templates and scoring uses the ML model alone; without a microphone or Whisper, answers can be typed; without internet, "
        "pyttsx3 replaces Edge-TTS. The application is started with ./run.sh (Linux/macOS) or run.bat (Windows).")
    add_fig(doc, SHOTS / "1_cv_profile.png", "Figure 3. Step 1 - CV analysis with the predicted field", 15)
    add_fig(doc, SHOTS / "3_voice_interview.png", "Figure 4. Step 3 - spoken question, recorded answer and transcript", 15)
    add_fig(doc, SHOTS / "5_model_evaluation.png", "Figure 5. Model evaluation page inside the Streamlit app", 15)

    doc.add_heading("10. Testing", 1)
    bullets(doc, [
        "Unit tests (pytest, 31 tests), including plan variety across CVs, jobs and sessions, Gemini model ranking and quota fallback, and "
        "follow-up decisions (LLM and offline). Earlier tests: skill extraction, CV parsing, job matching, interview plan, scorer ordering, hybrid arithmetic, "
        "answer features, trained model and fallback, CV classifier, open-job filtering (old, expired and not-open-to-Pakistan postings "
        "rejected), job ranking, voice analysis, follow-up decisions, and the hands-free session from first question to closing.",
        "Hands-free end-to-end test: in a headless browser with a simulated microphone, a 3-question interview ran with 3 follow-ups and no "
        "clicks after Start, finishing automatically in 162 seconds; the gap between an answer and the next question was about 3 seconds.",
        "Representative inputs (scripts/run_representative_tests.py): three student CVs through classification and job recommendation; an "
        "interview plan; four bank questions each answered at four quality levels (full, partial, factually wrong, off-topic); a speech round trip "
        "from Edge-TTS audio through Whisper with word error rate.",
        "End-to-end tests: the Streamlit app was driven in a headless browser through every step, including a recording from a simulated "
        "microphone that was transcribed by Whisper, with no errors.",
        "Model evaluation: held-out test set (CV classifier) and unseen-question cross-validation grouped by question (answer scorer), Section 11.",
    ])
    if REP:
        doc.add_heading("Representative input results", 2)
        add_table(doc, ["CV", "Predicted top-3 fields", "Top recommended jobs"],
                  [(r["CV"], r["Predicted top-3"], r["Top recommended jobs"]) for r in REP["cv_and_jobs"]], [3.5, 6, 6.5])
        add_table(doc, ["Question", "Answer quality", "Score /10", "Scored by"],
                  [(r["Question"], r["Answer quality"], r["Score /10"], r["Scored by"]) for r in REP["answer_scoring"]], [7, 3, 2, 4])
        if REP.get("voice"):
            add_table(doc, ["Delivery", "Confidence /100", "Pace (wpm)", "Delay (s)", "Long pauses", "Fillers", "Clarity"],
                      [(r["Answer"], r["Confidence /100"], r["Pace (wpm)"], r["Delay (s)"], r["Long pauses"], r["Fillers"], r["Clarity"])
                       for r in REP["voice"]], [5, 2, 2, 1.8, 1.8, 1.6, 1.8])
        sp = REP["speech"]
        doc.add_paragraph(f"Speech round trip: engine {sp['TTS engine']}, transcript \"{sp['Transcript']}\", word error rate {sp['Word error rate']}.")

    doc.add_heading("11. Results", 1)
    doc.add_heading("11.1 CV field classifier", 2)
    c = cv_summary()
    add_table(doc, ["Model", "CV macro-F1 (mean ± std)", "Test accuracy", "Test macro-F1"],
              [(r["model"], f"{r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f}", f"{r['test_accuracy']:.3f}", f"{r['test_macro_f1']:.3f}")
               for r in CV["candidates"]], [6, 4, 3, 3])
    doc.add_paragraph(
        f"The selected {c['model']} reaches {c['acc']:.1%} accuracy, macro-F1 {c['f1']:.3f} and top-3 accuracy {c['top3']:.1%} on "
        f"{c['n_test']} held-out CVs, against {c['base_acc']:.1%} for always predicting the most common field. Top-3 accuracy matters most for "
        "the application because three fields are shown to the user. Most errors are between fields that genuinely overlap: " +
        "; ".join(f"{x['true'].title()} predicted as {x['predicted'].title()} ({x['count']})" for x in CV["top_confusions"][:4]) +
        ". On short student CVs, which differ from the training data, confidence drops (Section 10), which is reported as a limitation.")
    add_fig(doc, FIG / "cv_model_comparison.png", "Figure 6. CV classifier candidates, 5-fold cross-validation", 14)
    add_fig(doc, FIG / "cv_confusion_matrix.png", "Figure 7. Confusion matrix on the held-out test set", 15)

    doc.add_heading("11.2 Answer-quality scorer", 2)
    a = ans_summary()
    if not a:
        pending(doc)
    else:
        add_table(doc, ["Model", "QWK", "Pearson r", "Accuracy", "RMSE (0-5)", "Off-topic grade"],
                  [(r["model"], f"{r['unseen']['qwk']:.3f}", f"{r['unseen']['pearson']:.3f}", f"{r['unseen']['accuracy']:.3f}", f"{r['unseen']['rmse']:.3f}",
                    f"{r['unseen'].get('off_topic_mean_grade', float('nan')):.2f}") for r in ANS["candidates"]], [5, 2, 2, 2, 2, 2.5])
        add_table(doc, ["Training setup (Random Forest)", "QWK", "Pearson r"],
                  [(x["setting"], f"{x['unseen']['qwk']:.3f}", f"{x['unseen']['pearson']:.3f}") for x in ANS.get("ablation", [])], [10, 3, 3])
        doc.add_paragraph(ans_interpretation(a))
        add_fig(doc, FIG / "answer_model_comparison.png", "Figure 8. Answer scorer candidates on unseen questions", 14)
        add_fig(doc, FIG / "answer_ablation.png", "Figure 9. Effect of the contradiction features and of extra data", 12)
        if wrong_text():
            doc.add_paragraph(wrong_text())
            add_fig(doc, FIG / "wrong_answer_gate.png", "Figure 9b. Human-labelled answers before and after the contradiction gate (unseen questions)", 14)
        add_fig(doc, FIG / "answer_confusion_matrix.png", "Figure 10. Confusion matrix, unseen questions", 9)
        add_fig(doc, FIG / "answer_feature_importance.png", "Figure 11. Permutation feature importance", 12)

    if TYPE:
        doc.add_heading("11.3 Answer-type classifier", 2)
        add_table(doc, ["Model", "Grouped CV"] + [k.replace("scientsbank", "SciEntsBank").replace("beetle", "Beetle") for k in sel(TYPE)["test"]],
                  [[r["model"], f"{r['cv_grouped']['macro_f1']:.3f}"] + [f"{v['macro_f1']:.3f}" for v in r["test"].values()] for r in TYPE["candidates"]])
        b = sel(TYPE)
        pc = TYPE["per_class_unseen_questions"]
        doc.add_paragraph(
            f"Macro-F1 (each type weighted equally). The selected {TYPE['selected_model']} reaches {b['test']['scientsbank test_uq']['macro_f1']:.3f} "
            f"on unseen questions and {b['test']['scientsbank test_ud']['macro_f1']:.3f} on unseen science domains, against "
            f"{next(r for r in TYPE['candidates'] if 'baseline' in r['model'])['test']['scientsbank test_uq']['macro_f1']:.3f} for always predicting "
            f"'correct'. Per type on unseen questions (F1): correct {pc['correct']['f1']:.2f}, incomplete {pc['incomplete']['f1']:.2f}, contradictory "
            f"{pc['contradictory']['f1']:.2f}, off-topic {pc['off_topic']['f1']:.2f}. Contradictions are the hardest, which is why the LLM rubric is kept "
            "as a second opinion in the score.")
        add_fig(doc, FIG / "answer_type_tests.png", "Figure 12. Answer-type classifier on the official test sets", 14)
        add_fig(doc, FIG / "answer_type_confusion.png", "Figure 13. Confusion matrix, unseen questions", 9)
    if SEN:
        doc.add_heading("11.4 Job seniority classifier", 2)
        add_table(doc, ["Model", "CV macro-F1", "Test accuracy", "Test macro-F1", "Entry vs senior AUC"],
                  [(r["model"], f"{r['cv_macro_f1']:.3f}", f"{r['test_accuracy']:.3f}", f"{r['test_macro_f1']:.3f}", f"{r['entry_vs_senior_auc']:.3f}")
                   for r in SEN["candidates"]], [5.5, 2.5, 2.5, 2.5, 3])
        b, rules = sel(SEN), next(r for r in SEN["candidates"] if "rules" in r["model"])
        doc.add_paragraph(
            f"On {SEN['n_test']:,} held-out postings the selected {SEN['selected_model']} reaches {b['test_accuracy']:.1%} accuracy and macro-F1 "
            f"{b['test_macro_f1']:.3f}; the v1 keyword rules it replaces reach {rules['test_macro_f1']:.3f}. Its suitability score separates entry-level "
            f"from senior postings with AUC {b['entry_vs_senior_auc']:.3f}. The associate class is the hardest (F1 {SEN['per_class']['associate']['f1']:.2f}) "
            "because it sits between the other two and is rare.")
        add_fig(doc, FIG / "job_seniority_comparison.png", "Figure 14. Job seniority candidates (held-out postings)", 13)
    if DEL:
        doc.add_heading("11.5 Delivery model", 2)
        rows = []
        for t in ("fluency", "prosodic"):
            for r in DEL["targets"][t]["candidates"]:
                rows.append((t, r["model"], f"{r['cv']['pearson']:.3f}", f"{r['test']['pearson']:.3f}", f"{r['test']['rmse']:.3f}", f"{r['test']['within_1']:.0%}"))
        add_table(doc, ["Target", "Model", "CV r", "Test r", "Test RMSE", "Within 1 point"], rows, [2.5, 5, 2, 2, 2.2, 2.5])
        comp = DEL.get("feature_set_comparison", {})
        doc.add_paragraph(
            "Pearson correlation with the expert scores on 125 speakers not seen in training. " +
            " ".join(f"{k}: fluency r {v['test_pearson_fluency']:.3f} (top feature {v['top_features'][0][0]})." for k, v in comp.items()) +
            " The length-independent model is used because the duration shortcut does not transfer to interview answers; on synthetic "
            "interview-length answers it scores fluent speech about 75 and hesitant speech about 60 out of 100.")
        add_fig(doc, FIG / "delivery_scatter.png", "Figure 15. Predicted vs expert fluency and prosody (unseen speakers)", 13)
    if DIF:
        doc.add_heading("11.6 Question difficulty classifier", 2)
        add_table(doc, ["Model", "5-fold CV macro-F1", "New-source macro-F1"],
                  [(r["model"], f"{r['cv_macro_f1']:.3f}", f"{r['loso_mean']:.3f}") for r in DIF["candidates"]], [7, 4, 4])
        b = sel(DIF)
        doc.add_paragraph(
            f"The selected {DIF['selected_model']} reaches macro-F1 {b['cv_macro_f1']:.3f} in cross-validation (baseline "
            f"{next(r for r in DIF['candidates'] if 'baseline' in r['model'])['cv_macro_f1']:.3f}) but only {b['loso_mean']:.3f} when tested on a question "
            "source it was not trained on: each source has its own idea of 'hard'. Its labels for the added bank questions are therefore approximate.")

    doc.add_heading("12. Limitations", 1)
    bullets(doc, LIMITATIONS)

    doc.add_heading("13. Conclusion and future work", 1)
    doc.add_paragraph(
        "PrepTalk turns a CV and a target job into a personalised spoken mock interview and scores each answer automatically. Every decision "
        "that can be learned from data is made by one of six models trained and evaluated on public datasets: the candidate's field, the "
        "score of each answer, whether to ask a follow-up, which open jobs suit a student, how fluently the answer was delivered, and how hard "
        "each question is. Each beats its baselines on held-out data; the LLM is used only to write natural sentences. Combined with pretrained "
        "speech and embedding models in a Streamlit application, they give students private, unlimited interview practice with measurable feedback.")
    doc.add_paragraph(
        "Future work: collect human-graded interview answers to fine-tune and validate the scorer in-domain; augment the CV classifier with "
        "shorter student CVs; record and rate spontaneous answers by Pakistani speakers to retrain the delivery model; and extend the question "
        "bank beyond software roles.")

    doc.add_heading("References", 1)
    bullets(doc, [
        "Resume Dataset - kaggle.com/datasets/snehaanbhawal/resume-dataset",
        "LinkedIn Job Postings (2023-2024) - kaggle.com/datasets/arshkon/linkedin-job-postings",
        "Software Engineering Interview Questions - kaggle.com/datasets/syedmharis/software-engineering-interview-questions-dataset",
        "Mohler, Bunescu & Mihalcea (2011), Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments, ACL; dataset: huggingface.co/datasets/nkazi/MohlerASAG",
        "Reimers & Gurevych (2019), Sentence-BERT; sentence-transformers/all-MiniLM-L6-v2",
        "dslim/bert-base-NER (BERT fine-tuned on CoNLL-2003); Radford et al. (2022), Whisper; SYSTRAN faster-whisper",
        "scikit-learn (Pedregosa et al., 2011); Streamlit",
    ])
    out = DOCS / "PrepTalk_Report.docx"
    doc.save(out)
    return out


# ------------------------------------------------------------------ PowerPoint slides
BLUE, INK, GREY = PRGB(0x2A, 0x78, 0xD6), PRGB(0x0B, 0x0B, 0x0B), PRGB(0x52, 0x51, 0x4E)


def slide(prs, title, bullets_=None, image=None, note=None, img_left=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    W, H = prs.slide_width, prs.slide_height
    bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), W - Inches(1), Inches(0.8)).text_frame
    tb.text = title
    tb.paragraphs[0].runs[0].font.size = PPt(28)
    tb.paragraphs[0].runs[0].font.bold = True
    tb.paragraphs[0].runs[0].font.color.rgb = INK
    text_w = W - Inches(1) if not image else Inches(5.6)
    if bullets_:
        tf = s.shapes.add_textbox(Inches(0.5), Inches(1.25), text_w, H - Inches(1.8)).text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets_):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = b.startswith("  ")
            p.text = ("– " if sub else "• ") + b.strip()
            p.level = 1 if sub else 0
            p.space_after = PPt(6)
            for r in p.runs:
                r.font.size = PPt(14 if sub else 17)
                r.font.color.rgb = GREY if sub else INK
    if image and Path(image).exists():
        left = img_left if img_left is not None else (Inches(6.3) if bullets_ else Inches(0.5))
        max_w = W - left - Inches(0.4)
        max_h = H - Inches(1.6)
        pic = s.shapes.add_picture(str(image), left, Inches(1.25))
        scale = min(max_w / pic.width, max_h / pic.height)
        pic.width, pic.height = int(pic.width * scale), int(pic.height * scale)
    if note:
        nb = s.shapes.add_textbox(Inches(0.5), H - Inches(0.55), W - Inches(1), Inches(0.4)).text_frame
        nb.text = note
        nb.paragraphs[0].runs[0].font.size = PPt(11)
        nb.paragraphs[0].runs[0].font.italic = True
        nb.paragraphs[0].runs[0].font.color.rgb = GREY
    return s


def build_slides() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    c, a = cv_summary(), ans_summary()

    s = slide(prs, "PrepTalk", ["CV and job-role aware AI voice interview assistant", "with automated scoring and feedback", "",
                                "AI2002 Artificial Intelligence - Fall 2026 - Path A: Software-Based"] + GROUP)
    slide(prs, "Problem", [
        "Students and fresh graduates rarely get realistic interview practice",
        "Generic question lists ignore the candidate's CV and the target job",
        "Practising alone gives no measurable feedback",
        "  Would this answer earn full, partial or no credit? What was missing?",
        "Human mock interviewers do not scale to every student",
    ])
    slide(prs, "Motivation and users", [
        "Users: final-year students and fresh graduates",
        "Stakeholders: career centres, instructors, recruiters",
        "Decision supported: which topics to revise and which skill gaps to close before a specific interview",
        "Impact: unlimited private voice practice with consistent, explainable scores",
    ])
    slide(prs, "Proposed solution", [
        "Upload CV → profile + predicted field (ML)",
        "Pick a job → match score and missing skills",
        "Personalised interview: technical, CV, skill-gap, behavioural",
        "Hands-free: questions spoken in a Pakistani voice, answers detected automatically",
        "Follow-up questions based on each answer",
        "Each answer scored: trained ML model + LLM rubric",
        "Voice & confidence analysis; only currently open jobs",
        "Report with model answers and a 7-day plan",
    ], SHOTS / "3_voice_interview.png")
    slide(prs, "System architecture", image=FIG / "pipeline_system.png", note="Dark blue = trained in this project; light blue = pretrained models used.")
    slide(prs, "Datasets (9)", [
        "Resume Dataset (Kaggle): 2,481 CVs → model 1, CV field",
        "LinkedIn Job Postings (Kaggle): 80,347 labelled → model 4, job seniority",
        "Mohler ASAG: 2,273 graded answers → model 2, answer quality (replaces ASAP-SAS)",
        "SciEntsBank + Beetle: 16,000 labelled answers → model 3, answer type",
        "speechocean762: 5,000 expert-rated clips → model 5, delivery",
        "AskedBefore + juasdexter + Kaggle SE: 2,104 labelled questions → model 6, difficulty",
        "Question bank: Kaggle SE + Shlok307 + juasdexter → 3,293 questions",
    ])
    slide(prs, "Six trained models: ML decides, the LLM writes", image=FIG / "pipeline_training.png",
          note="The LLM writes questions, follow-up wording and feedback text; every decision is made by a trained model.")
    slide(prs, "ML technique 1: CV field classifier", [
        "Input: CV text  →  Output: field (24 classes) + probability",
        "5 candidates compared by 5-fold CV (macro-F1)",
        f"Selected: {c['model']}",
        "  Field is signalled by specific vocabulary → TF-IDF keeps it",
        "  ~2,000 documents → linear max-margin model generalises best",
        "Used to steer job recommendations and personalised questions",
    ], FIG / "cv_model_comparison.png")
    slide(prs, "ML technique 2: answer-quality scorer", [
        "Input: answer + reference → 12 similarity + 8 contradiction (NLI) features",
        "Output: quality 0-1 (shown /10)",
        "7 candidates: baselines, Ridge, Random Forest, Gradient Boosting, MLP",
        "Tested on unseen questions (10 folds grouped by question)",
        "Off-topic training pairs (negative sampling) teach that irrelevant = 0",
        "  Same situation as a real interview",
        "Final score: 0.7 × ML + 0.3 × LLM rubric",
    ], FIG / "pipeline_training.png")
    slide(prs, "Real-interview mode", [
        "No clicks between questions: speak, pause, the next question starts",
        "Plan written for this CV and job; earlier questions never repeated",
        "Follow-ups decided after every answer: none, one or several",
        "Gemini sees the whole conversation; offline quotes the candidate's words",
        "Voice: pace, hesitation, pauses, fillers, pitch, clarity → confidence index",
        "  Accent is not scored: clarity is measured instead",
        "Pakistani interviewer voices (Asad, Uzma)",
        "Jobs: only open postings (≤30 days, not expired, open to Pakistan)",
    ], SHOTS / "3_voice_interview.png")
    slide(prs, "Implementation", [
        "Python, scikit-learn, sentence-transformers, transformers",
        "Streamlit app: 4-step flow + Model evaluation page",
        "Trained models saved with joblib, loaded by the app",
        "Fallbacks: no LLM, no microphone or no internet still works",
        "One command: ./run.sh  (Windows: run.bat)",
    ], SHOTS / "1_cv_profile.png")
    slide(prs, "Testing", [
        "31 unit tests (pytest), incl. variety and follow-up decisions",
        "Hands-free run: 3 questions + 3 follow-ups, no clicks, ~3 s between turns",
        "Representative inputs: 3 student CVs; 4 questions × 4 answer qualities; speech round trip",
        "End-to-end browser test incl. simulated microphone → Whisper",
        "Held-out test set; unseen-question cross-validation",
    ], SHOTS / "3_answer_feedback.png")
    slide(prs, "Results: CV field classifier", [
        f"Accuracy {c['acc']:.1%} (baseline {c['base_acc']:.1%})",
        f"Macro-F1 {c['f1']:.3f}",
        f"Top-3 accuracy {c['top3']:.1%}",
        f"{c['n_test']} held-out CVs",
        "Errors mostly between overlapping fields (Finance ↔ Accountant, Sales ↔ Business Dev.)",
    ], FIG / "cv_confusion_matrix.png")
    if a:
        slide(prs, "Results: answer-quality scorer", [
            f"QWK on unseen questions: {a['qwk']:.3f}",
            f"  Hand-set formula: {a['hand_qwk']:.3f}",
            f"  Cosine only: {a['cos_qwk']:.3f}",
            f"  Human vs human: {a['human']:.3f}",
            f"Pearson r {a['r']:.3f}; exact accuracy {a['acc']:.1%}",
            f"≈{a['qwk'] / a['human']:.0%} of human-human agreement",
            f"Off-topic answers: {a['off_topic']:.2f} / 5 on average",
            f"Contradiction features: {a['abl_base']:.3f} → {a['abl_nli']:.3f}",
        ], FIG / "answer_ablation.png")
    if TYPE and SEN:
        bt, bs = sel(TYPE), sel(SEN)
        slide(prs, "Results: answer type and job seniority", [
            f"Answer type (follow-up decisions): macro-F1 {bt['test']['scientsbank test_uq']['macro_f1']:.2f} unseen questions",
            f"  baseline {next(r for r in TYPE['candidates'] if 'baseline' in r['model'])['test']['scientsbank test_uq']['macro_f1']:.2f}; contradictions hardest",
            f"Job seniority: accuracy {bs['test_accuracy']:.0%}, macro-F1 {bs['test_macro_f1']:.2f}",
            f"  keyword rules {next(r for r in SEN['candidates'] if 'rules' in r['model'])['test_macro_f1']:.2f}; entry vs senior AUC {bs['entry_vs_senior_auc']:.2f}",
        ], FIG / "answer_type_tests.png")
    if WRONG and "hard_negatives" in (ANS or {}):
        g, sb, bt = WRONG["settings"], WRONG["scientsbank_test_uq"], WRONG["beetle_test_uq"]
        slide(prs, "Factually wrong answers: what was tried", [
            "B. Sentence-level contradiction features (kept)",
            f"A. {ANS['hard_negatives']['n_generated']:,} synthetic wrong answers: hurt QWK → used only as a test set",
            f"C. Gate: cap at {g['cap']:.0f}/10 when model 3 AND sentence check agree (kept)",
            f"  contradictory answers {sb['contradictory']['mean_score_before']} → {sb['contradictory']['mean_score_after']} (SciEntsBank), "
            f"{bt['contradictory']['mean_score_before']} → {bt['contradictory']['mean_score_after']} (Beetle)",
            f"  correct answers capped: {sb['correct']['capped_rate']:.0%} / {bt['correct']['capped_rate']:.0%}",
            f"E. Gemini fact-check only when ML is unsure (~{sb['fact_check_trigger_rate']:.0%} of answers)",
        ], FIG / "wrong_answer_gate.png")
    if DEL and DIF:
        slide(prs, "Results: delivery and difficulty", [
            "Delivery: r " + " / ".join(f"{sel(DEL['targets'][t])['test']['pearson']:.2f}" for t in ("fluency", "prosodic")) + " (fluency / prosody), unseen speakers",
            "  Duration shortcut found and removed (r 0.69 → 0.60, but correct order)",
            "  Accent not judged: pronunciation score unused",
            f"Difficulty: macro-F1 {sel(DIF)['cv_macro_f1']:.2f} (baseline {next(r for r in DIF['candidates'] if 'baseline' in r['model'])['cv_macro_f1']:.2f})",
            f"  new question source {sel(DIF)['loso_mean']:.2f}: labels approximate",
        ], FIG / "delivery_scatter.png")
    else:
        slide(prs, "Results: answer-quality scorer", ["PENDING", "  run ./run.sh train,", "  then rerun scripts/build_deliverables.py"])
    rep = []
    if REP:
        for r in REP["answer_scoring"]:
            if r["Question"].startswith("Explain how a hash table"):
                rep.append(f"  {r['Answer quality']}: {r['Score /10']}/10")
    slide(prs, "Qualitative results", [
        "Off-topic answers score near 0; complete answers score highest",
        "Example - 'Explain how a hash table works':"] + rep + [
        "Wrong answers with the right words: contradiction gate (2 trained signals) caps them",
        "  hash table / load balancer wrong answers: 7.5 / 7.6 → 4.0; full answers unchanged",
        "  Missed cases go to the selective Gemini fact-check (all 4 wrong answers trigger it)",
        f"Speech: Whisper WER {REP['speech']['Word error rate'] if REP else 'n/a'} on a synthetic voice",
    ], SHOTS / "4_report.png")
    slide(prs, "Limitations", [
        "Factual errors: the gate catches 16-42% of real contradictions; the rest needs the LLM fact-check",
        "Domain shift: written course answers → spoken interview answers; professional CVs → student CVs",
        "No public human-graded interview-answer dataset to validate on; Mohler graders themselves agree only moderately",
        "Small SE question bank with short reference answers",
        "LLM features need an API key or local Ollama",
        "Delivery model trained on read speech; answer-type F1 ≈ 0.5; difficulty labels approximate",
    ])
    slide(prs, "Conclusion", [
        "Personalised, voice-based mock interviews from a CV and a target job",
        "Six trained, evaluated ML models make every decision",
        "LLM used only to write questions, follow-up wording and feedback",
        "Working Streamlit app for live demonstration",
        "Next: in-domain graded answers, student CVs, a stronger contradiction model",
    ])
    out = DOCS / "PrepTalk_Slides.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    if not CV:
        raise SystemExit("reports/cv_classifier_metrics.json missing: run scripts/train_cv_classifier.py first")
    print("Saved", build_report())
    print("Saved", build_slides())
    if not ANS:
        print("Note: answer scorer results are PENDING in both documents.")
