"""Speech-to-text with Faster-Whisper (CPU, int8), with word timings for voice analysis."""
from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

from . import config

_lock = threading.Lock()
_models: dict[str, object] = {}


@dataclass
class Word:
    text: str
    start: float
    end: float
    probability: float


@dataclass
class Transcript:
    text: str
    duration_s: float
    language: str = "en"
    words: list[Word] = field(default_factory=list)
    avg_logprob: float = 0.0


def _model(size: str):
    with _lock:
        if size not in _models:
            from faster_whisper import WhisperModel

            _models[size] = WhisperModel(size, device="cpu", compute_type="int8")
        return _models[size]


FILLER_HINT = "Umm, let me think, uh, so basically, you know,"


def context_prompt(question: str = "", terms: list[str] | None = None) -> str:
    """Prompt that tells Whisper the topic and the technical words to expect.

    Whisper conditions on this text, so technical terms (Django, PostgreSQL, Kubernetes) are recognised instead of
    similar-sounding everyday words. Starting with fillers keeps 'um' and 'uh' in the transcript for delivery feedback.
    On a test set of technical answers this, plus beam search, lowered the word error rate (see the project documentation).
    """
    parts = [FILLER_HINT]
    if question:
        parts.append(f"Interview question: {question.strip()}")
    if terms:
        parts.append("The candidate may mention: " + ", ".join(dict.fromkeys(t for t in terms if t))[:600] + ".")
    return " ".join(parts)


def transcribe(audio: bytes, size: str | None = None, fast: bool = False, question: str = "", terms: list[str] | None = None) -> Transcript:
    """Transcribe recorded audio bytes (WAV/MP3/WebM/OGG...). Raises RuntimeError with a user-readable message.

    fast=True uses greedy decoding (beam 1) for the quick first pass of the hands-free interview; otherwise beam search
    (5 hypotheses compared) is used. ``question`` and ``terms`` (CV and job skills) give Whisper the context.
    """
    size = size or config.WHISPER_SIZE
    try:
        model = _model(size)
        segments, info = model.transcribe(
            io.BytesIO(audio),
            language="en" if size.endswith(".en") else None,
            vad_filter=True,
            beam_size=1 if fast else 5,
            word_timestamps=True,
            # gentler voice-activity filter: keep short pauses and pad speech so first/last words are not clipped
            vad_parameters={"min_silence_duration_ms": 700, "speech_pad_ms": 400},
            initial_prompt=context_prompt(question, terms),
            # Hotwords helped small.en (10.8% vs 11.9% WER) but hurt base.en (18.6% vs 16.7%), so the quick pass skips them.
            hotwords=", ".join(dict.fromkeys(terms))[:400] if terms and not fast else None,
            temperature=[0.0, 0.2],  # limit random re-decoding, which occasionally produced garbage transcripts
            condition_on_previous_text=False,
        )
        segments = list(segments)
    except Exception as exc:
        raise RuntimeError(f"Speech recognition failed: {exc}") from exc
    words = [Word(w.word.strip(), float(w.start), float(w.end), float(w.probability)) for s in segments for w in (s.words or [])]
    logprobs = [s.avg_logprob for s in segments]
    return Transcript(
        text=" ".join(s.text.strip() for s in segments).strip(),
        duration_s=float(info.duration),
        language=info.language or "en",
        words=words,
        avg_logprob=float(sum(logprobs) / len(logprobs)) if logprobs else 0.0,
    )
