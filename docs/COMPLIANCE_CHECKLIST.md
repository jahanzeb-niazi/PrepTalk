# PrepTalk - compliance with the AI2002 Project Statement (Path A: Software-Based)

Status key: **DONE** = implemented and evidenced in the submission · **YOU** = only the group can do it.

## Path A mandatory requirements

| # | Requirement in the statement | Status | Evidence |
|---|---|---|---|
| A1 | Software-based AI application whose core functionality depends on an ML algorithm / neural network | DONE | Six trained models make every learnable decision: CV field, answer score (70%), follow-up decision, job seniority, delivery, question difficulty. The LLM only writes text. |
| A2 | Not merely a conventional app, CRUD system, dashboard or rule-based program with an AI label | DONE | The v1 hand-set scoring formula is now only a fallback and a baseline; the trained model beats it (QWK 0.441 vs 0.131). |
| A3 | At least one ML algorithm implemented and used to produce a prediction / classification / regression / ... | DONE | Six: 4 classifiers (CV field, answer type, job seniority, question difficulty) and 2 regressors (answer quality, delivery), each compared with baselines; `models/`, `scripts/train_*.py`. |
| A4 | Algorithm justified against a specific use case: why appropriate, input, output, how the output supports the decision | DONE | Report §7.1, §7.2; slides 7-8; `docs/PROJECT_GUIDE.md` §3 |
| A5 | No generic statements as justification | DONE | Justification is tied to data properties (sparse vocabulary, 2,000 documents, unseen questions) and confirmed by model comparisons. |
| A6 | Dataset identified and documented: source, features, target, preprocessing, limitations | DONE | Report §6 (all nine datasets) |
| A7 | ML pipeline implemented and evaluated with appropriate metrics; results reported and interpreted | DONE | CV classifier: accuracy, macro-F1, top-3, confusion matrix, 5 candidates vs baseline. Answer scorer: QWK, Pearson r, RMSE, accuracy, macro-F1, off-topic grade, 7 candidates vs baselines and the human ceiling. Report §11 interprets both. |
| A8 | Streamlit deployment mandatory; working app for interacting with the ML solution | DONE | `app.py` (`./run.sh`) |
| A9 | Not notebook-only, CLI-only, or screenshots | DONE | Interactive Streamlit app; scripts only train the models |
| A10 | App shows the complete flow: input/data entry, model execution, understandable presentation | DONE | CV upload → open job → hands-free voice interview with follow-ups → scored report with voice analysis; plus **Model evaluation** page where both models can be run directly on typed input |

## Scope and project requirements

| # | Requirement | Status | Evidence |
|---|---|---|---|
| S1 | Problem specific, measurable, substantial | DONE | Report §1, §4 (measurable objectives) |
| S2 | Clearly identifiable AI/ML component | DONE | Report §3, §7; architecture diagram colours trained models |
| S3 | Problem, users/stakeholders, inputs, processing, outputs, expected impact defined | DONE | Report §2, §5 |
| S4 | Implemented by the group; no copying | **YOU** | See "Things only your group can do" below |
| S5 | External datasets/libraries/APIs/pretrained models understood, documented, justified | DONE | Report §7.3 table; `docs/PROJECT_GUIDE.md` |
| S6 | Tested with representative inputs, with evidence | DONE | 41 unit tests; wrong-answer evaluation on human-labelled answers (`reports/wrong_answer_metrics.json`); hands-free end-to-end run; `reports/representative_tests.md`; end-to-end browser run; Report §10 |
| S7 | Complete enough for a live demonstration | DONE | Works offline (no API key) and online; fallbacks for every external service |

## Mandatory deliverables

| # | Deliverable | Status | File |
|---|---|---|---|
| D1 | Source code: complete, organised, runnable, commented | DONE | whole `preptalk/` folder; `./run.sh` / `run.bat` |
| D2 | Report: problem, justification, path, objectives, methodology, algorithm, pipeline diagram, dataset, implementation, testing, results, limitations, conclusion | DONE | `docs/PrepTalk_Report.docx` |
| D3 | Live demonstration of the Streamlit app | **YOU** | Demo script in `docs/PROJECT_GUIDE.md` §2 |
| D4 | Slides: problem, motivation, solution, AI/ML technique, implementation, testing, qualitative + quantitative results, limitations, conclusion | DONE | `docs/PrepTalk_Slides.pptx` (15 slides) |
| D5 | Video | n/a | Path B only |
| D6 | Evidence of evaluation: ML results and metrics | DONE | `reports/` (JSON + figures); Model evaluation page in the app |

## Things that could not be done here (and why)

| Item | Why | What to do |
|---|---|---|
| Use ASAP-SAS as planned | Its Kaggle competition rules could not be accepted, so it could not be downloaded. Replaced by the Mohler ASAG dataset (open licence, CS questions with instructor answers). | **Tell your instructor** about the change, since datasets were finalised at the 25 Oct milestone. If ASAP-SAS becomes available: `python scripts/train_answer_scorer.py --dataset asap`. |
| LLM-based results (hybrid vs ML vs LLM comparison) | Needs your Gemini or Groq API key | Put the key in `.env`, then `./run.sh train --llm gemini --llm-sample 20` |
| Group of 2-3 members, idea registration on the sheet, deadlines | Administrative | Fill names in `scripts/build_deliverables.py` (`GROUP`), rebuild the documents |
| Group's own understanding / authorship | The statement requires the work to represent the group's own understanding and every member to explain it. This code was produced with an AI assistant. | Read `docs/PROJECT_GUIDE.md`, run and modify the code yourselves, and check your course policy on AI-assisted work; disclose it if required. |
| Live demonstration and presentation | Must be done by the group | Rehearse with the demo script |
| Single zip on GCR, submitted by one member | Administrative | Zip the project folder **without** `.venv/`, `data/raw/` and `data/cache/` |
