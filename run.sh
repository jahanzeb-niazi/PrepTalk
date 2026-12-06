#!/usr/bin/env bash
# PrepTalk launcher (Linux / macOS / Git Bash).
#
#   ./run.sh           set up if needed, then start the app at http://localhost:8501
#   ./run.sh setup     create the virtual environment and install dependencies only
#   ./run.sh data      download all datasets (Kaggle + Hugging Face) and prepare them
#   ./run.sh train     train + evaluate all six ML models (writes models/ and reports/)
#   ./run.sh evidence  run representative inputs through the whole pipeline (reports/representative_tests.md)
#   ./run.sh test      run the unit tests
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
command -v "$PY" >/dev/null || PY=python

setup() {
  if [ ! -d .venv ]; then
    echo "==> Creating virtual environment (.venv)"
    "$PY" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
  # Reinstall only when requirements.txt is newer than the last successful install.
  if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
    echo "==> Installing dependencies (first run downloads about 3 GB, mostly PyTorch)"
    python -m pip install --quiet --upgrade pip
    python -m pip install -r requirements.txt
    touch .venv/.installed
  fi
  if [ ! -f .env ]; then
    cp .env.example .env
    echo "==> Created .env - add GEMINI_API_KEY or GROQ_API_KEY there (or paste a key in the app sidebar)"
  fi
}

cmd=${1:-app}
[ $# -gt 0 ] && shift
setup
case "$cmd" in
  setup) echo "Setup complete." ;;
  app)   echo "==> Starting PrepTalk (first start downloads the SBERT, BERT-NER and Whisper models)"
         exec streamlit run app.py "$@" ;;
  data)  python scripts/download_data.py "$@" || echo "Some downloads failed; preparing whatever is present."
         python scripts/prepare_data.py ;;
  train) python scripts/train_cv_classifier.py      # 1 CV field (Resume Dataset)
         python scripts/train_difficulty.py         # 6 question difficulty (needed to build the question bank)
         python scripts/prepare_data.py             #   rebuild the question bank with predicted difficulty
         python scripts/train_job_seniority.py      # 4 job seniority (LinkedIn)
         python scripts/train_answer_scorer.py      # 2 answer quality (Mohler)
         python scripts/train_answer_type.py        # 3 answer type (SciEntsBank + Beetle)
         python scripts/evaluate_wrong_answers.py   #   tune the contradiction gate, measure wrong-answer handling
         python scripts/train_delivery.py           # 5 fluency / prosody (speechocean762)
         python scripts/make_diagrams.py ;;
  evidence) python scripts/run_representative_tests.py ;;
  test)  python -m pytest -q "$@" ;;
  *)     echo "Unknown command '$cmd'. Use: app | setup | data | train | evidence | test" >&2; exit 2 ;;
esac
