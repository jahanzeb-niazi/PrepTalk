"""Voice and delivery analysis of a spoken answer.

Measured from the recorded audio and Whisper's word timings:
  pace            words per minute while speaking
  response delay  seconds of silence before the first word (hesitation)
  pauses          number of pauses over 1.5 s inside the answer, and the share of time spent silent
  fillers         um, uh, like, you know, ...
  pitch variation spread of the voice pitch in semitones (very low = monotone)
  volume          loudness steadiness, and whether the voice fades at the end of the answer
  clarity         how confidently speech recognition understood the words (Whisper word probability)

Delivery score: a model trained on expert ratings of spoken English (speechocean762, scripts/train_delivery.py) predicts
fluency and prosody (0-10 each) from 16 acoustic features; the delivery score is their mean on a 0-100 scale. The measured
values above explain the score and produce the tips (without the trained model a hand-weighted estimate is used). Accent is deliberately NOT
scored: an accent is not a measure of interview competence and penalising it would be unfair (especially for
non-native English speakers). Clarity measures whether words were understood, whatever the accent, and words
recognised with low confidence are listed as pronunciation practice.
"""
from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from .stt import Transcript

SR = 16000
FILLERS = ["um", "umm", "uh", "erm", "hmm", "like", "you know", "basically", "actually", "i mean", "sort of", "kind of"]


@dataclass
class VoiceReport:
    duration_s: float = 0.0
    speech_s: float = 0.0
    words: int = 0
    wpm: float = 0.0
    response_delay_s: float = 0.0
    long_pauses: int = 0
    silence_ratio: float = 0.0
    filler_count: int = 0
    pitch_median_hz: float = 0.0
    pitch_variation_st: float = 0.0
    volume_db: float = 0.0
    volume_steadiness: float = 0.0  # 0-1, 1 = very steady
    fades_at_end: bool = False
    clarity: float = 0.0  # 0-1 mean word probability
    unclear_words: list[str] = field(default_factory=list)
    confidence: float = 0.0  # 0-100 delivery score
    fluency: float = 0.0  # 0-10, trained delivery model
    prosody: float = 0.0  # 0-10, trained delivery model
    scored_by: str = ""
    components: dict[str, float] = field(default_factory=dict)
    tips: list[str] = field(default_factory=list)
    available: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


_delivery = None


def _delivery_model():
    global _delivery
    if _delivery is None:
        from . import config

        path = config.ROOT / "models" / "delivery_model.joblib"
        try:
            import joblib

            _delivery = joblib.load(path) if path.exists() else False
        except Exception:
            _delivery = False
    return _delivery or None


def decode(audio: bytes) -> np.ndarray:
    """Any browser/recorded audio format -> 16 kHz mono float32."""
    from faster_whisper.audio import decode_audio

    return decode_audio(io.BytesIO(audio), sampling_rate=SR)


def _frames(x: np.ndarray, size: int = 640, hop: int = 320) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _pitch(frames: np.ndarray) -> np.ndarray:
    """Autocorrelation pitch per voiced frame, 75-400 Hz (human speaking range). Returns Hz for frames with clear periodicity."""
    lo, hi = SR // 400, SR // 75
    out = []
    win = np.hanning(frames.shape[1])
    for f in frames:
        f = (f - f.mean()) * win
        ac = np.correlate(f, f, mode="full")[len(f) - 1 :]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        lag = int(np.argmax(seg)) + lo
        if ac[lag] / ac[0] > 0.45:  # periodic enough to be voiced speech
            out.append(SR / lag)
    return np.asarray(out)


# ------------------------------------------------------------------ acoustic features (shared by training and the app)
ACOUSTIC_FEATURES = [
    "duration_s", "speech_span_s", "speech_ratio", "leading_silence_s", "pause_count", "pause_rate", "pause_mean_s", "pause_max_s",
    "syllable_rate", "articulation_rate", "pitch_range_st", "pitch_std_st", "voiced_ratio", "intensity_std_db", "intensity_range_db",
    "rhythm_npvi",
]


# The delivery model uses only features that do not grow with the length of the recording. speechocean762 consists of
# short read sentences, where total duration alone predicts fluency (a slower read of the same sentence scores lower);
# that shortcut does not transfer to interview answers of any length, so duration, span, leading silence and pause
# count are excluded (see reports/delivery_metrics.json, "feature_set_comparison").
DELIVERY_FEATURES = ["speech_ratio", "pause_rate", "pause_mean_s", "pause_max_s", "syllable_rate", "articulation_rate", "pitch_range_st",
                     "pitch_std_st", "voiced_ratio", "intensity_std_db", "intensity_range_db", "rhythm_npvi"]


def delivery_features(x: np.ndarray) -> np.ndarray:
    full = acoustic_features(x)
    return full[[ACOUSTIC_FEATURES.index(f) for f in DELIVERY_FEATURES]]


def acoustic_features(x: np.ndarray) -> np.ndarray:
    """16 fluency / prosody features from 16 kHz mono audio, with no speech recognition (so accent plays no part).

    Speech is located by energy; pauses are silent runs of 0.25 s or more inside the speech; syllable nuclei are
    peaks of the smoothed loudness contour (De Jong & Wempe style); pitch comes from autocorrelation.
    """
    from scipy.signal import find_peaks

    dur = len(x) / SR
    frames = _frames(x, 400, 160)  # 25 ms windows, 10 ms hop
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1) + 1e-12) + 1e-9)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    voiced = db > max(floor + 10, peak - 30)
    if voiced.sum() < 10:
        return np.zeros(len(ACOUSTIC_FEATURES), dtype=np.float32)
    idx = np.flatnonzero(voiced)
    first, last = idx[0], idx[-1]
    span = voiced[first:last + 1]
    span_s, speech_s = len(span) * 0.01, span.sum() * 0.01
    # pauses: unvoiced runs >= 25 frames (0.25 s) inside the speech span
    runs, n = [], 0
    for v in span:
        if not v:
            n += 1
        else:
            if n >= 25:
                runs.append(n * 0.01)
            n = 0
    # syllable nuclei from the smoothed loudness contour
    smooth = np.convolve(db, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(smooth[first:last + 1], prominence=2.0, distance=8)
    peaks = [p for p in peaks if span[p]]
    intervals = np.diff(peaks) * 0.01 if len(peaks) > 2 else np.array([0.2, 0.2])
    npvi = float(100 * np.mean(np.abs(np.diff(intervals)) / ((intervals[1:] + intervals[:-1]) / 2))) if len(intervals) > 1 else 0.0
    f0 = _pitch(frames[first:last + 1][span][:: max(1, int(span.sum()) // 300)])
    if len(f0) >= 8:
        st = 12 * np.log2(f0 / np.median(f0))
        st = st[np.abs(st) < 8]
        p_range, p_std = float(np.percentile(st, 90) - np.percentile(st, 10)), float(np.std(st))
    else:
        p_range, p_std = 0.0, 0.0
    vdb = db[first:last + 1][span]
    return np.array([
        dur, span_s, speech_s / span_s, first * 0.01, len(runs), len(runs) / max(span_s, 0.1), float(np.mean(runs)) if runs else 0.0,
        max(runs) if runs else 0.0, len(peaks) / max(span_s, 0.1), len(peaks) / max(speech_s, 0.1), p_range, p_std,
        len(f0) / max(int(span.sum()) // max(1, int(span.sum()) // 300), 1), float(np.std(vdb)), float(np.percentile(vdb, 90) - np.percentile(vdb, 10)), npvi,
    ], dtype=np.float32)


def _score(value: float, good_lo: float, good_hi: float, bad_lo: float, bad_hi: float) -> float:
    """1 inside [good_lo, good_hi], falling linearly to 0 at bad_lo / bad_hi."""
    if good_lo <= value <= good_hi:
        return 1.0
    if value < good_lo:
        return float(np.clip((value - bad_lo) / max(good_lo - bad_lo, 1e-9), 0, 1))
    return float(np.clip((bad_hi - value) / max(bad_hi - good_hi, 1e-9), 0, 1))


def analyse(audio: bytes, transcript: Transcript) -> VoiceReport:
    rep = VoiceReport(duration_s=round(transcript.duration_s, 1))
    words = [w for w in transcript.words if w.text]
    rep.words = len(words)
    if not words:
        rep.tips = ["No speech was detected in this answer."]
        return rep
    decoded = False
    try:
        x = decode(audio)
        decoded = len(x) > SR and float(np.abs(x).max()) > 1e-4
    except Exception:
        x = np.zeros(int(SR * max(transcript.duration_s, 1)), dtype=np.float32)

    # Timing from word timestamps
    first, last = words[0].start, words[-1].end
    gaps = [b.start - a.end for a, b in zip(words, words[1:])]
    speech_s = max(last - first, 0.1)
    rep.speech_s = round(speech_s, 1)
    rep.response_delay_s = round(first, 1)
    rep.wpm = round(len(words) / speech_s * 60) if speech_s >= 2 else 0.0
    rep.long_pauses = int(sum(g > 1.5 for g in gaps))
    rep.silence_ratio = round(float(sum(g for g in gaps if g > 0.3) / speech_s), 2)
    text = " " + re.sub(r"[^a-z' ]", " ", transcript.text.lower()) + " "
    rep.filler_count = sum(text.count(f" {f} ") for f in FILLERS)

    # Pitch and loudness from the audio during the answer
    seg = x[int(first * SR) : int(last * SR) + 1]
    frames = _frames(seg) if len(seg) > SR // 2 else _frames(x)
    rms = np.sqrt((frames**2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    voiced = frames[db > db.max() - 30] if len(db) else frames
    vdb = db[db > db.max() - 30] if len(db) else db
    f0 = _pitch(voiced[:: max(1, len(voiced) // 400)])
    if len(f0) >= 10:
        st = 12 * np.log2(f0 / np.median(f0))
        st = st[np.abs(st) < 8]  # drop octave-jump errors of the autocorrelation tracker
        rep.pitch_median_hz = round(float(np.median(f0)))
        rep.pitch_variation_st = round(float(np.percentile(st, 90) - np.percentile(st, 10)), 1)
    if len(vdb):
        rep.volume_db = round(float(np.median(vdb)), 1)
        rep.volume_steadiness = round(float(np.clip(1 - (np.std(vdb) - 4) / 8, 0, 1)), 2)
        tail = vdb[int(len(vdb) * 0.8) :]
        rep.fades_at_end = bool(len(tail) > 5 and np.median(tail) < np.median(vdb) - 6)

    # Clarity: Whisper's confidence in each word, regardless of accent
    probs = np.array([w.probability for w in words])
    rep.clarity = round(float(probs.mean()), 2)
    rep.unclear_words = list(dict.fromkeys(w.text.strip(".,?!").lower() for w in words if w.probability < 0.45 and len(w.text) > 3))[:8]

    # Confidence index (hand-set weights; an estimate, not a trained model)
    filler_rate = rep.filler_count / max(rep.words, 1)
    comp = {
        "pace": _score(rep.wpm, 115, 165, 60, 230) if rep.wpm else 0.5,
        "quick start": _score(rep.response_delay_s, 0, 2.5, -1, 8),
        "few long pauses": float(np.clip(1 - rep.long_pauses / max(2, speech_s / 15), 0, 1)),
        "few fillers": float(np.clip(1 - filler_rate / 0.08, 0, 1)),
        "pitch variation": _score(rep.pitch_variation_st, 3, 9, 1, 14) if rep.pitch_variation_st else 0.5,
        "steady volume": rep.volume_steadiness * (0.6 if rep.fades_at_end else 1.0),
        "clarity": float(np.clip((rep.clarity - 0.5) / 0.4, 0, 1)),
    }
    weights = {"pace": 0.18, "quick start": 0.12, "few long pauses": 0.17, "few fillers": 0.15, "pitch variation": 0.13, "steady volume": 0.10, "clarity": 0.15}
    rep.components = {k: round(v * 100) for k, v in comp.items()}
    rep.confidence = round(100 * sum(weights[k] * comp[k] for k in weights))
    rep.scored_by = "hand-weighted estimate"
    model = _delivery_model()
    if model is not None and decoded:
        try:
            feats = delivery_features(x).reshape(1, -1)
            rep.fluency = round(float(np.clip(model["models"]["fluency"].predict(feats)[0], 0, 10)), 1)
            rep.prosody = round(float(np.clip(model["models"]["prosodic"].predict(feats)[0], 0, 10)), 1)
            rep.confidence = round(5 * (rep.fluency + rep.prosody))
            rep.components = {"fluency (ML)": round(rep.fluency * 10), "prosody (ML)": round(rep.prosody * 10), **rep.components}
            rep.scored_by = "trained delivery model"
        except Exception:
            pass
    rep.available = True

    tips = []
    if rep.wpm and rep.wpm > 170:
        tips.append(f"You spoke quickly ({rep.wpm:.0f} words/min). Slow down to about 130-150 so key points land.")
    elif rep.wpm and rep.wpm < 110:
        tips.append(f"Your pace was slow ({rep.wpm:.0f} words/min). Aim for 120-150; prepare your opening sentence for common questions.")
    if rep.response_delay_s > 3:
        tips.append(f"You took {rep.response_delay_s:.0f} s to start. It's fine to say 'Let me think about that for a moment' instead of silence.")
    if rep.long_pauses >= 2:
        tips.append(f"{rep.long_pauses} long pauses mid-answer. Structure answers as point, example, result to keep momentum.")
    if filler_rate > 0.05:
        tips.append(f"{rep.filler_count} filler words. Replace 'um' and 'like' with a short silent pause.")
    if rep.pitch_variation_st and rep.pitch_variation_st < 2.5:
        tips.append("Your voice was quite flat. Emphasise the key word in each sentence to sound more engaged and confident.")
    if rep.fades_at_end:
        tips.append("Your volume dropped at the end. Finish answers as strongly as you start them.")
    if rep.clarity < 0.7:
        tips.append("Some words were hard to recognise. Speak a little slower and fully pronounce word endings.")
    if rep.unclear_words:
        tips.append("Practise saying clearly: " + ", ".join(rep.unclear_words[:5]) + ".")
    rep.tips = tips[:4]
    return rep


def summarise(reports: list[VoiceReport]) -> dict:
    ok = [r for r in reports if r.available]
    if not ok:
        return {"available": False}
    mean = lambda attr: round(float(np.mean([getattr(r, attr) for r in ok])), 1)  # noqa: E731
    keys = [k for k in ok[0].components if all(k in r.components for r in ok)]
    comps = {k: round(float(np.mean([r.components[k] for r in ok]))) for k in keys}
    return {"available": True, "confidence": mean("confidence"), "wpm": mean("wpm"), "clarity": mean("clarity"),
            "response_delay_s": mean("response_delay_s"), "long_pauses": int(sum(r.long_pauses for r in ok)),
            "filler_count": int(sum(r.filler_count for r in ok)), "pitch_variation_st": mean("pitch_variation_st"),
            "components": comps, "n": len(ok), "fluency": mean("fluency"), "prosody": mean("prosody"),
            "scored_by": ok[0].scored_by}
