"""Central paths and tunables. Everything can be overridden through environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("PREPTALK_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SAMPLE = DATA / "sample"
CACHE = DATA / "cache"

SBERT_MODEL = os.getenv("PREPTALK_SBERT", "sentence-transformers/all-MiniLM-L6-v2")
NER_MODEL = os.getenv("PREPTALK_NER", "dslim/bert-base-NER")
# Accurate pass (scoring, report): small.en halved the word error rate of base.en on technical answers in Pakistani-accented
# English (19.7% -> 10.8%). The hands-free interview also runs a quick base.en pass to decide the next question immediately.
WHISPER_SIZE = os.getenv("PREPTALK_WHISPER", "small.en")
WHISPER_FAST_SIZE = os.getenv("PREPTALK_WHISPER_FAST", "base.en")

# Gemini models are discovered from the API key and chosen per tier (see llm.rank_gemini_models); override with
# GEMINI_FAST_MODEL / GEMINI_SMART_MODEL.
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

DEFAULT_VOICE = os.getenv("PREPTALK_VOICE", "ur-PK-AsadNeural")

# Hybrid scorer: final = LLM_WEIGHT * rubric + (1 - LLM_WEIGHT) * trained ML score. ML-first: the trained model carries
# most of the score; the LLM adds a judgement and the written feedback.
LLM_WEIGHT = float(os.getenv("PREPTALK_LLM_WEIGHT", "0.3"))
# Above this gap (on the 0-10 scale) the two scorers are reported as disagreeing.
DISAGREEMENT_GAP = 3.0


def load_dotenv() -> None:
    """Minimal .env reader so the app has no extra dependency for it."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
