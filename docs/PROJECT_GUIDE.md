# PrepTalk - Project Guide

How to run it, how to demo it, what to review, and what every part does and why.
For the line-by-line mapping to the project statement see [COMPLIANCE_CHECKLIST.md](COMPLIANCE_CHECKLIST.md).

---

## 1. How to run

### One command

| System | Command |
|---|---|
| Linux / macOS / Git Bash | `./run.sh` |
| Windows Command Prompt | `run.bat` |

The first run creates a virtual environment, installs the dependencies (about 3 GB, mostly PyTorch), creates `.env`, and opens the app at <http://localhost:8501>. The first start also downloads three pretrained models (SBERT about 90 MB, BERT-NER about 430 MB, Whisper `base.en` and `small.en` about 150 + 500 MB), so it needs internet once.

The trained CV classifier (`models/cv_classifier.joblib`) and the prepared data (`data/processed/`) are already included, so the app works immediately.

### All commands

| Command | What it does | Time on a laptop CPU |
|---|---|---|
| `./run.sh` | start the app | seconds (first start: model downloads) |
| `./run.sh setup` | install only | 5-15 min, once |
| `./run.sh data` | download the Kaggle datasets into `data/raw/` and prepare `data/processed/` | 5-15 min |
| `./run.sh train` | train and evaluate **all six** ML models, write `models/` and `reports/` | 30-60 min |
| `./run.sh evidence` | run representative inputs through the pipeline → `reports/representative_tests.md` | 1-2 min |
| `./run.sh test` | 41 unit tests | under 2 min |
| `python scripts/build_deliverables.py` | regenerate `docs/PrepTalk_Report.docx` and `docs/PrepTalk_Slides.pptx` from `reports/` | seconds |
| `python scripts/make_diagrams.py` | redraw the pipeline diagrams | seconds |

`run.bat` takes the same words. `run.sh` was tested; `run.bat` was written but not run (no Windows machine was available).

### About the answer-scoring dataset (ASAP-SAS → Mohler)

The original plan used ASAP-SAS, but it is a Kaggle **competition** whose rules have to be accepted before download, and that
was not possible. It was replaced by the **Mohler ASAG dataset** (Mohler, Bunescu & Mihalcea, 2011; Hugging Face
`nkazi/MohlerASAG`, CC-BY-4.0): 2,273 student answers to 81 data-structures questions, each with the instructor's reference
answer and grades from two graders. It downloads without an account and is closer to software interviews.
`python scripts/train_answer_scorer.py --dataset asap` still works if you obtain ASAP-SAS later.

**Tell your instructor about the dataset change** - the dataset list was submitted at the 25 October milestone.

Optional, with an LLM key in `.env`: `python scripts/train_answer_scorer.py --llm gemini --llm-sample 15` adds the ML vs LLM vs hybrid comparison.

### Requirements

- Python 3.10 or newer, about 7 GB free disk, 8 GB RAM. No GPU needed.
- A microphone and a browser that allows microphone access on `localhost`.
- Optional: an LLM key, `espeak-ng` on Linux for the offline voice.

### Gemini models and free quotas

PrepTalk asks Google which models your key can use and picks automatically:

| Tier | Used for | Picks | Why |
|---|---|---|---|
| Fast | follow-up after every answer, rubric scoring of every answer | newest Flash-Lite (e.g. Gemini 3.5 Flash Lite: 15 per minute, 500 per day) | many calls, must be quick |
| Smart | interview plan, final coaching summary | newest Flash (e.g. Gemini 3.8 Flash: 5 per minute, 20 per day) | two important calls per interview |

One interview makes roughly 20-30 calls, so using a 20-a-day Flash model for everything would stop after one interview. If a model's
quota runs out, the next one is used and the sidebar says so. You can force models in the sidebar ("Choose Gemini models") or with
`GEMINI_FAST_MODEL` / `GEMINI_SMART_MODEL` in `.env`. Pro models are skipped because the free tier gives them no quota.

### Turning on the LLM (recommended for the demo)

| Provider | How | Notes |
|---|---|---|
| Gemini | key from Google AI Studio → `GEMINI_API_KEY` in `.env` or paste in sidebar | free tier |
| Groq (Llama 3.1 8B) | key from console.groq.com → `GROQ_API_KEY` | free, fast, no GPU |
| Ollama (Llama 3.1 8B) | install Ollama, `ollama pull llama3.1:8b` | fully offline, about 8 GB RAM |

Without a key the app runs in **offline mode**: bank and template questions, ML-only scoring, rule-based summary.

### Real-interview mode, voice analysis and open jobs

| Setting (sidebar) | Default | Meaning |
|---|---|---|
| Mode | Hands-free | No clicks between questions; feedback at the end. "Step by step" gives feedback after each answer. |
| Main questions / max follow-ups | 5 / 3 | After each answer the interviewer decides whether a follow-up is needed: none after a complete answer, up to 3 when there is more to probe. |
| Pause that ends an answer | 2.5 s | Silence after speaking that counts as "finished". Raise it if you are cut off. |
| Instant browser transcription | off | Chrome/Edge speech recognition (Pakistani English); only used to pick the next question faster. Scoring always uses Whisper. |
| Speech model | small.en | Accurate pass used for scoring and the report. `large-v3-turbo` is the most accurate (slower); `base.en` is fastest. |
| Interviewer voice | Asad (Pakistan) | Uzma is the female Pakistani voice. |
| Job search location / remote | Pakistan / on | Pakistani cities need `RAPIDAPI_KEY` (JSearch, free tier on rapidapi.com) or `JOOBLE_API_KEY` (free at jooble.org/api/about). |

Tips: use headphones so the interviewer's voice is not recorded; allow the microphone when the browser asks; use Chrome or Edge.

---

## 2. Live demo script (about 6 minutes)

1. **Model evaluation page first** (sidebar → Page → Model evaluation): CV classifier and answer scorer metrics, comparison tables, confusion matrices; try each model on typed input.
2. **Interview coach → Step 1:** upload a group member's real CV; show skills, organisations (BERT-NER) and the predicted field (trained classifier).
3. **Step 2:** show the **currently open** jobs, their source and "posted N days ago"; open the original posting link; select one; show match % and the skill gap.
4. **Step 3 (hands-free):** press Start once and do a short 3-question interview by voice. Point out: no clicks, the Pakistani voice, the follow-up that refers to what you said, and the automatic move to the next question.
5. **Step 4:** report: content score, voice and confidence section with tips, per-question feedback and model answers, download.
6. Finish on the architecture diagram and the limitations slide.

Before the demo: run once with internet so the models are cached; test the microphone in the browser you will use; keep an LLM key ready but rehearse offline too.

---

## 3. What to review before submitting

### A. Must do

1. **Inform your instructor that ASAP-SAS was replaced by the Mohler dataset** and why (section 1).
2. **Fill in group names** in `scripts/build_deliverables.py` (`GROUP`) and rebuild the documents.
3. **Read the generated report and slides end to end** and rewrite them in your own words where needed. Check every number against `reports/*.json`.
4. **Try it with your own CVs and voices.** Note anything that goes wrong; it belongs in the testing section.
5. **Understand every module** (section 4). Each member must be able to explain the implementation.

### B. Design decisions you may be asked to justify

| Decision | Where | Default |
|---|---|---|
| CV classifier selection | `scripts/train_cv_classifier.py` | best 5-fold CV macro-F1 among 4 trained candidates |
| Answer scorer selection | `scripts/train_answer_scorer.py` | best unseen-question QWK (10 folds grouped by question) among Ridge, RF, HistGB, MLP |
| Off-topic training pairs | same | 0.25 per real answer (568), label 0, training only |
| Hybrid weight | `PREPTALK_LLM_WEIGHT` | 0.6 LLM / 0.4 ML (0.85 LLM on open-ended questions) |
| Rubric weights | `preptalk/scorer.py` | accuracy 0.35, completeness 0.30, relevance 0.20, clarity 0.15 |
| Job match formula | `preptalk/job_matcher.py` | 0.55 semantic + 0.45 skill coverage |
| Jobs kept | `scripts/prepare_data.py --max-jobs` | 8,000, 70% technology titles |

### C. Known weaknesses (say them before the examiner does)

1. **Factually wrong answers are only partly caught by ML.** The contradiction gate (answer-type model AND sentence-level contradiction must agree) caps 16-42% of human-labelled contradictory answers, and 2-3% of correct ones by mistake (7% of good CS answers). In the representative tests the hash-table and load-balancer wrong answers drop from 7.5 / 7.6 to 4.0, but the stack/heap and SQL wrong answers are not caught (8.9, 7.1). With a Gemini key the selective fact-check runs for all four and catches them, so use a key in the demo. Synthetic wrong answers were tried as training data and rejected (they lowered agreement with human grades); see `reports/wrong_answer_metrics.json`.
2. **Domain shift.** The answer scorer is trained on written course answers, not spoken interview answers; the CV classifier is trained on long professional CVs (median 757 words) and is less confident on short student CVs (107-227 words): it ranks the CS-graduate sample as Engineering 22%, IT 17%.
3. **No in-domain ground truth.** No public dataset of human-graded interview answers exists among the four datasets.
4. **Small question bank** (174 questions after removing duplicates), short reference answers (median 16 words), software topics only.
5. **Open-ended questions** (intro, CV, behavioural) have no reference answer; offline they use a relevance/substance estimate.
6. **CV classifier categories overlap** (Finance/Accountant, Sales/Business Development).
7. **Voice confidence index** uses hand-set weights; it separates fluent from hesitant answers in tests (90 vs 47) but is not validated against human ratings. Accent is not scored by design.
8. **Open jobs:** without a JSearch or Jooble key only remote jobs open to Pakistan appear, and the free remote feeds are small and rate-limited.
9. **Turn gap:** about 3 seconds between an answer and the next question on a laptop CPU (less with browser transcription or `tiny.en`).
10. pyttsx3 fallback was not tested (eSpeak was unavailable in the build environment); scanned PDFs are not supported.

---

## 4. What was implemented, and why

### 4.1 The pipeline

The CV becomes text and then a **candidate profile**; the **trained CV classifier** adds the candidate's field. The user picks a **job role**; Sentence-BERT and skill overlap give a **match score and skill gap**. An **interview plan** mixes bank questions (retrieved by SBERT) with personalised CV and skill-gap questions. Each question is **spoken**, the answer **recorded and transcribed**, and **scored**: 20 features comparing the answer with the reference feed the **trained answer-quality model**, optionally blended with an LLM rubric. A **report** summarises the session. See `reports/figures/pipeline_system.png` and `pipeline_training.png`.

### 4.2 The six trained models (the Path A core)

| # | Model | Decides | Trained on | Result on held-out data |
|---|---|---|---|---|
| 1 | CV field classifier (TF-IDF + Linear SVM) | candidate's field -> job ranking, questions | Resume Dataset (2,481 CVs) | accuracy 69.0%, top-3 90.3% (baseline 4.8%) |
| 2 | Answer-quality scorer (Random Forest) | 70% of every answer's score | Mohler ASAG + 568 off-topic pairs | QWK 0.483 on unseen questions (human-human 0.501) |
| 3 | Answer-type classifier (Logistic Regression) | follow-up or move on | SciEntsBank + Beetle (8,910 answers) | macro-F1 0.516 unseen questions (baseline 0.146) |
| 4 | Job seniority classifier (TF-IDF + Logistic Regression) | which open jobs suit a student | LinkedIn Job Postings (80,347) | accuracy 78.5%, AUC 0.935 (keyword rules F1 0.32) |
| 5 | Delivery model (fluency / prosody) | delivery score of spoken answers | speechocean762 (5,000 clips) | r 0.60 / 0.58 on unseen speakers |
| 6 | Question difficulty classifier (TF-IDF + Logistic Regression) | difficulty of 2,739 bank questions | AskedBefore + juasdexter + Kaggle SE | macro-F1 0.609 (new source 0.328) |

The LLM (Gemini) is used only to write natural language: interview questions, the wording of follow-ups decided by model 3, a 30%
rubric with written feedback, and the coaching summary.

How each is used and why it was designed that way:
- **1 CV field:** TF-IDF + Linear SVM beat SBERT and an MLP; field vocabulary matters and ~2,000 CVs suit a linear model.
- **2 Answer quality:** 12 similarity features + 8 contradiction/entailment probabilities (whole answer and per sentence) from a pretrained NLI model
  (cross-encoder/nli-deberta-v3-xsmall). The ablation: similarity only 0.441 -> + NLI 0.483. Adding SciEntsBank/Beetle as extra training
  data raised correlation slightly but lowered QWK (harsher grading scale), so the final scorer does not use it. Off-topic training pairs
  teach that irrelevant answers get 0. Scores both bank questions (model answer) and Gemini-written questions (their key points).
  Four more sentence-level NLI features (each answer sentence vs the reference and its closest reference sentence) find a wrong
  sentence hidden in a right answer. **Wrong-answer handling** (`scorer.py`, tuned by `scripts/evaluate_wrong_answers.py`):
  contradiction gate (cap at 4/10 when model 3 and the sentence check agree) + Gemini fact-check only when the models see a
  possible contradiction or are unsure (about 40% of answers). 1,214 synthetic wrong answers (`ml/wrong_answers.py`) were tested
  as training data and rejected by the data; they remain a test set.
- **3 Answer type:** correct / incomplete / contradictory / off-topic -> move on / probe the missing idea / challenge / easier question.
  This decides follow-ups; Gemini only words them. Number of follow-ups varies (0-3).
- **4 Job seniority:** TF-IDF + Logistic Regression on LinkedIn experience levels; ranks live open jobs for students and hides senior roles.
- **5 Delivery:** 12 length-independent acoustic features -> expert fluency and prosody. A duration shortcut was found (64% importance)
  and removed: test r 0.69 -> 0.60, but fluent answers now correctly score above hesitant ones. Pronunciation score unused: accent not judged.
- **6 Difficulty:** labels the 2,739 bank questions without difficulty, so difficulty settings and easier/harder follow-ups work.

Retrain everything with `./run.sh train` (CV, difficulty, question bank, seniority, answer scorer, answer type, delivery, diagrams).

### 4.3 Other modules

| Module | What | Why |
|---|---|---|
| `config.py` | paths, model names, weights; `.env` reader | change settings without editing code |
| `cv_parser.py` | PDF/DOCX/TXT text, sections, name, contacts, education, experience years | structured facts for matching and prompts; `brief()` keeps prompts short and keeps contact details away from the LLM |
| `ner.py` | BERT-NER on 1,200-character chunks, confidence ≥ 0.80 | BERT's 512-token limit; technologies wrongly tagged as organisations are filtered |
| `skills.py` | 130-skill taxonomy + aliases, custom word boundaries | BERT-NER has no SKILL label; handles `C++`, `C#`, `.NET`; ambiguous words (`Go`, `R`) matched strictly |
| `embeddings.py` | SBERT wrapper, normalised vectors; hashing fallback | one model for search, matching, retrieval and features |
| `data.py` | loads processed data or bundled samples; embedding cache | app starts fast; works before datasets are downloaded |
| `job_matcher.py` | semantic job search, recommendations, match score, skill gap | number + explanation (matched/missing skills) |
| `question_bank.py` | SBERT retrieval, max 2 per category | questions with reference answers, topic variety |
| `question_gen.py` | interview plan written for this CV and job (LLM), or offline from CV lines, job duties and MMR-selected bank questions; per-candidate history | different candidates, jobs and sessions get different questions |
| `llm.py` | Gemini, Groq, Ollama behind one interface; tolerant JSON parsing | interchangeable providers, every call has a fallback |
| `stt.py` | Faster-Whisper, two passes (quick `base.en`, accurate `small.en` beam 5), context prompt + hot-words from the question, CV and job | local, private; word error rate 18.9% -> 11.4% (`scripts/evaluate_speech.py`, `reports/speech_metrics.json`) |
| `tts.py` | Edge-TTS with pyttsx3 fallback, disk cache | natural voice online, still works offline |
| `scorer.py` | hybrid score, delivery metrics, open-ended estimate, feedback | trained model + LLM cover each other's weaknesses; disagreement flagged |
| `feedback.py` | session summary, coach text, Markdown report | actionable plan, not just a number |
| `app.py` | 4-step interview flow + Model evaluation page | complete usable flow required by Path A, and visible evidence of evaluation |
| `live_session.py` | hands-free interview state machine; background scoring | no clicks or waiting between questions |
| `components/voice_turn/index.html` | browser component: plays the question, records, detects the pause (voice activity), plays an acknowledgement, returns audio | Streamlit has no built-in hands-free recorder |
| `followup.py` | decides after each answer whether to follow up (none / one / several); LLM uses the whole conversation, offline quotes the candidate's words | real interviewers react to answers |
| `voice.py` | pace, delay, pauses, fillers, pitch, volume, clarity → confidence index and tips | judges delivery, not accent |
| `live_jobs.py` | JSearch, Jooble, Himalayas, Jobicy, Remotive; open-only filter; SBERT ranking; source credit | the LinkedIn dataset contains only closed jobs |

### 4.4 Datasets → where used

| Dataset | Used for | Files |
|---|---|---|
| Resume Dataset | **trains Model 1**; sample CVs in the UI | `models/cv_classifier.joblib`, `reports/cv_classifier_metrics.json` |
| LinkedIn Job Postings | job search, recommendations, match, skill gap | `data/processed/jobs.csv` + embeddings |
| SE Interview Questions | question bank; reference answers for Model 2 at run time | `data/processed/questions.csv` |
| Mohler ASAG (replaces ASAP-SAS) | **trains and evaluates Model 2** | `models/answer_scorer.joblib`, `reports/answer_scorer_metrics.json` |

### 4.5 Requested models → how used

| You asked for | Implemented as |
|---|---|
| Faster Whisper or Web Speech API | Faster-Whisper (local) |
| BERT-NER | `dslim/bert-base-NER` for names, organisations, locations |
| Sentence-BERT all-MiniLM-L6-v2 | retrieval, matching, answer features, SBERT classifier candidates |
| Llama 3.1 8B / Gemini | Gemini, Groq Llama 3.1 8B, Ollama Llama 3.1 8B |
| Hybrid SBERT + LLM rubric scorer | trained answer model (SBERT-based features) + LLM rubric |
| Edge-TTS, pyttsx3 fallback | as requested |

### 4.6 Fallbacks (the demo cannot crash)

| Missing | Behaviour |
|---|---|
| LLM key | bank + template questions, ML-only scoring, rule-based summary |
| Trained answer model | v1 hand-set formula, with a visible note |
| Trained CV classifier | field shown as n/a |
| Kaggle data | bundled samples |
| Internet for Edge-TTS | pyttsx3, else question shown as text |
| Microphone / Whisper | type the answer |

---

## 5. Evidence files

| File | Content |
|---|---|
| `reports/cv_classifier_metrics.json` | all candidates, CV and test metrics, per-class F1, top confusions |
| `reports/figures/cv_*.png` | model comparison, confusion matrix |
| `reports/answer_scorer_metrics.json`, `figures/answer_*.png` | all candidates, unseen/seen metrics, human ceiling, confusion matrix, feature importance |
| `reports/representative_tests.md` | representative inputs and outputs |
| `docs/screenshots/` | app screens |
| `docs/PrepTalk_Report.docx`, `docs/PrepTalk_Slides.pptx` | generated deliverables |
