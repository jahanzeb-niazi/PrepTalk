"""Evaluate speech recognition settings on technical interview answers in Pakistani-accented English.

Test set: 6 technical answers spoken by the Pakistani Edge-TTS voices (Asad, Uzma) at +8% rate with background noise at
18 dB SNR (12 clips, ~2.5 minutes). Context given to Whisper is only what the app knows: the question and the CV / job skills.
Metric: word error rate (WER) after lower-casing and removing punctuation; speed = processing seconds per second of audio.

    python scripts/evaluate_speech.py   ->  reports/speech_metrics.json
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import config, cv_parser, data, job_matcher, voice  # noqa: E402
from preptalk.stt import FILLER_HINT, context_prompt  # noqa: E402

ITEMS = [
    ("What is the difference between TCP and UDP?", "TCP is connection oriented and reliable because it uses a three way handshake and retransmits lost packets, while UDP is connectionless and faster, so it is used for video calls and DNS."),
    ("Walk me through a project from your CV.", "In my final year project I built a Django REST API with JWT authentication, stored the data in PostgreSQL, cached responses in Redis and deployed it on Kubernetes using GitHub Actions."),
    ("How does a hash table work?", "A hash table uses a hash function to map each key to an index in an array, so lookups take constant time on average, and collisions are handled with chaining or open addressing."),
    ("What is overfitting and how do you prevent it?", "Overfitting means the model memorises noise in the training data, so I use cross validation, dropout, L2 regularisation and early stopping, and I monitor the validation loss."),
    ("Explain the virtual DOM in React.", "React keeps a virtual DOM in memory, compares the new tree with the previous one and only updates the changed nodes, which makes rendering much faster than touching the real DOM."),
    ("What is SQL injection?", "SQL injection is when user input is concatenated into a query, so I always use parameterised queries, an ORM like SQLAlchemy and least privilege database accounts."),
]
CONFIGS = [("base.en, greedy, no context (previous hands-free)", "base.en", 1, False, False),
           ("base.en, greedy + context prompt (new quick pass)", "base.en", 1, True, False),
           ("small.en, beam 5 + context + hotwords (new accurate pass, default)", "small.en", 5, True, True),
           ("large-v3-turbo, beam 5 + context + hotwords (most accurate option)", "large-v3-turbo", 5, True, True)]


def norm(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace("-", " ").replace("/", " "))


def word_errors(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def build_clips():
    import edge_tts

    async def synth(t, v):
        out = b""
        async for c in edge_tts.Communicate(t, v, rate="+8%", proxy=os.getenv("HTTPS_PROXY")).stream():
            if c["type"] == "audio":
                out += c["data"]
        return out

    rng, clips = np.random.default_rng(0), []
    for q, a in ITEMS:
        for v in ("ur-PK-AsadNeural", "ur-PK-UzmaNeural"):
            x = voice.decode(asyncio.run(synth(a, v)))
            noise = rng.normal(0, 1, len(x)).astype(np.float32)
            noise *= np.sqrt((x ** 2).mean() / 10 ** (18 / 10)) / noise.std()
            x = np.concatenate([np.zeros(8000, np.float32), x + noise, np.zeros(8000, np.float32)])
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
            clips.append((q, a, buf.getvalue()))
    return clips


def main():
    from faster_whisper import WhisperModel

    p = cv_parser.parse_cv(data.load_sample_resumes().query("id=='sample-cs-graduate'").iloc[0]["text"], use_ner=False)
    role = job_matcher.make_role("Junior Python Developer", "Python, Django, PostgreSQL, Docker, Kubernetes, REST API, Redis, React, CI/CD, SQL")
    terms = list(dict.fromkeys(role.skills + p.skills))[:40]
    clips = build_clips()
    rows = []
    for name, size, beam, use_ctx, use_hot in CONFIGS:
        m = WhisperModel(size, device="cpu", compute_type="int8")
        errs = n = 0
        secs = audio_s = 0.0
        for q, a, clip in clips:
            t = time.time()
            segs, info = m.transcribe(io.BytesIO(clip), language="en", beam_size=beam, word_timestamps=True, condition_on_previous_text=False,
                                      vad_filter=True, vad_parameters={"min_silence_duration_ms": 700, "speech_pad_ms": 400},
                                      initial_prompt=context_prompt(q, terms) if use_ctx else FILLER_HINT,
                                      hotwords=", ".join(terms) if use_hot else None, temperature=[0.0, 0.2])
            hyp = " ".join(s.text.strip() for s in segs)
            secs += time.time() - t
            audio_s += info.duration
            e, k = word_errors(a, hyp)
            errs, n = errs + e, n + k
        rows.append({"setting": name, "wer": round(errs / n, 4), "seconds_per_audio_second": round(secs / audio_s, 3)})
        print(f"{name:62s} WER {errs / n:6.1%}  speed {secs / audio_s:.2f} s/s")
    out = {"test_set": "6 technical answers x 2 Pakistani voices (Edge-TTS ur-PK Asad, Uzma), +8% rate, 18 dB SNR noise",
           "context": "question + CV and job skills (what the app knows)", "results": rows,
           "note": "Hardware: 4 CPU cores, int8. Synthetic voices are cleaner than real microphones; real-world error rates will be higher."}
    (config.ROOT / "reports" / "speech_metrics.json").write_text(json.dumps(out, indent=1))
    print("Saved reports/speech_metrics.json")


if __name__ == "__main__":
    main()
