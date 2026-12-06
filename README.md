# PrepTalk

**CV and Job-Role Aware AI Voice Interview Assistant with Automated Scoring and Feedback**
AI2002 Artificial Intelligence, Fall 2026 - **Path A: Software-Based** (Streamlit)

A personalised mock-interview coach for students and fresh graduates. Upload a CV, pick a target job, answer spoken questions, and get every answer scored by a trained model, with feedback and a report.

## Quick start

```bash
./run.sh          # Windows: run.bat
```

This creates the virtual environment, installs dependencies and opens the app at http://localhost:8501. Both trained models and the prepared datasets are included. Other commands: `./run.sh data | train | evidence | test`.

Datasets (9): Resume Dataset, LinkedIn Job Postings, SE Interview Questions (Kaggle); Mohler ASAG (replaces ASAP-SAS), SciEntsBank, Beetle, speechocean762, Shlok307, juasdexter and AskedBefore interview questions (Hugging Face, open licences). See [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

## Features

- **Real-interview mode (hands-free):** questions are spoken in a Pakistani voice (Asad or Uzma); your answer is recorded automatically and
  ends when you pause; the next question - often a **follow-up on what you just said** - starts by itself. Feedback comes at the end.
- **Different interview for every candidate:** with Gemini the whole plan is written from your CV's projects and the job's duties;
  offline, questions quote your CV and the job description; questions you were asked before are not repeated.
- **Real follow-ups:** after each answer the interviewer decides whether to dig deeper - none, one or several follow-ups. With Gemini
  they are written from the whole conversation; offline they quote what you said.
- **Gemini model auto-selection:** the newest Flash-Lite for frequent calls and the newest Flash for planning, switching model
  automatically when a free quota runs out.
- **Voice and confidence analysis:** pace, hesitation before answering, long pauses, filler words, pitch variation, volume and clarity,
  combined into a confidence index with specific tips. Accent is deliberately not scored.
- **Only currently open jobs:** recommendations come from live job APIs and are shown only if posted in the last 30 days, not expired,
  and open to candidates in Pakistan. Add a free `RAPIDAPI_KEY` (JSearch) or `JOOBLE_API_KEY` to `.env` for jobs in Pakistani cities.
- **Step-by-step mode** with feedback after every answer is still available.

## Machine-learning core: six trained models

| # | Model | Decides | Trained on | Result on held-out data |
|---|---|---|---|---|
| 1 | CV field classifier (TF-IDF + Linear SVM) | candidate's field -> job ranking, questions | Resume Dataset (2,481 CVs) | accuracy 69.0%, top-3 90.3% (baseline 4.8%) |
| 2 | Answer-quality scorer (Random Forest) | 70% of every answer's score | Mohler ASAG + 568 off-topic pairs | QWK 0.483 on unseen questions (human-human 0.501) |
| 3 | Answer-type classifier (Logistic Regression) | follow-up or move on | SciEntsBank + Beetle (8,910 answers) | macro-F1 0.516 unseen questions (baseline 0.146) |
| 4 | Job seniority classifier (TF-IDF + Logistic Regression) | which open jobs suit a student | LinkedIn Job Postings (80,347) | accuracy 78.5%, AUC 0.935 (keyword rules F1 0.32) |
| 5 | Delivery model (fluency / prosody) | delivery score of spoken answers | speechocean762 (5,000 clips) | r 0.60 / 0.58 on unseen speakers |
| 6 | Question difficulty classifier (TF-IDF + Logistic Regression) | difficulty of 2,739 bank questions | AskedBefore + juasdexter + Kaggle SE | macro-F1 0.609 (new source 0.328) |

The LLM (Gemini) is used only to write natural language: interview questions, the wording of follow-ups decided by model 3, a 30%
rubric with written feedback, a selective fact-check, and the coaching summary.

Pretrained models used: Sentence-BERT all-MiniLM-L6-v2, BERT-NER, Faster-Whisper (or browser speech recognition), Gemini / Llama 3.1 8B, Edge-TTS with Pakistani voices (pyttsx3 fallback).
Final answer score = 0.7 × trained ML score + 0.3 × LLM rubric (ML only when no LLM key is set).

**Factually wrong answers:** sentence-level contradiction features find a wrong sentence inside a right answer; a contradiction gate caps
the score when the answer-type model and the sentence check agree (human-labelled wrong answers 6.8 -> 5.5/10 on unseen questions, 2-3% of
correct answers affected); with a Gemini key a fact-check runs only when the models see a possible contradiction or are unsure, and shows
the correction. Details: `reports/wrong_answer_metrics.json`, `scripts/evaluate_wrong_answers.py`.

![architecture](reports/figures/pipeline_system.png)

## Repository layout

```
app.py                         Streamlit app (interview flow + Model evaluation page)
preptalk/                      application package
  ml/                          trained-model layer: cv_classifier, answer_features (+NLI), answer_model, answer_type,
                               job_seniority, difficulty, answer_data
  cv_parser, ner, skills       CV understanding
  embeddings, data             SBERT wrapper, dataset loading
  job_matcher, question_bank, question_gen, llm
  stt, tts, scorer, feedback
  live_session, followup, voice   hands-free interview, follow-ups, voice analysis
  live_jobs                      currently open jobs from live APIs
  components/voice_turn/         browser component: plays questions, records answers, detects pauses
scripts/
  download_data.py, prepare_data.py           datasets
  train_cv_classifier.py, train_answer_scorer.py, train_answer_type.py,
  train_job_seniority.py, train_delivery.py, train_difficulty.py   training + evaluation
  run_representative_tests.py                 evidence on representative inputs
  make_diagrams.py, build_deliverables.py     figures, report and slides
models/                        saved trained models (joblib)
reports/                       metrics (JSON), figures, representative test results
docs/                          report (.docx), slides (.pptx), guide, compliance checklist, screenshots
data/sample/                   small hand-written demo data
data/processed/                prepared Kaggle data used by the app
tests/                         pytest unit tests
```

## Documents

- [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) - how to run, demo script, review list, what and why for every module
- [docs/COMPLIANCE_CHECKLIST.md](docs/COMPLIANCE_CHECKLIST.md) - each requirement of the project statement and its evidence
- `docs/PrepTalk_Report.docx`, `docs/PrepTalk_Slides.pptx` - generated from `reports/` by `scripts/build_deliverables.py`
- `docs/PrepTalk_Technical_Documentation.docx` - complete technical documentation: every feature, how it works and why each choice was made (`scripts/build_technical_doc.py`)

## Tests

```bash
./run.sh test
```
