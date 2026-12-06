"""Run PrepTalk on representative inputs and record the results as evidence that the system works.

Covers each stage of the pipeline: CV field classification, job recommendation, interview planning,
answer scoring across answer-quality levels, and the speech round trip (text-to-speech -> Whisper).
Writes reports/representative_tests.md and reports/representative_tests.json.

    python scripts/run_representative_tests.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preptalk import cv_parser, data, job_matcher, llm, scorer  # noqa: E402
from preptalk.ml import answer_model, cv_classifier  # noqa: E402
from preptalk.question_bank import QuestionBank  # noqa: E402
from preptalk.question_gen import Question, build_interview  # noqa: E402

# The three hand-written student CVs. The Kaggle Resume Dataset has no "student" category; the closest categories are listed.
STUDENT_CVS = {"sample-cs-graduate": "Information Technology or Engineering", "sample-web-developer": "Information Technology or Engineering",
               "sample-business-graduate": "Business Development, Sales, Digital Media or Public Relations"}

# Graded answers for bank questions: (question substring, {quality label: answer}).
ANSWER_CASES = [
    ("Explain how a hash table works", {
        "full": "A hash table stores key value pairs in an array. A hash function turns each key into an index, so lookups, inserts and "
                "deletes take constant time on average. When two keys land on the same index there is a collision, which is handled "
                "with chaining or open addressing, and the table is resized when it gets too full.",
        "partial": "It stores keys and values so you can find things quickly.",
        "wrong": "A hash table keeps the keys sorted in a tree so you can search them in order, which takes logarithmic time.",
        "off-topic": "I really enjoy watching cricket with my friends on the weekend and I also like cooking.",
    }),
    ("difference between stack and heap memory", {
        "full": "The stack holds local variables and function call frames. It works last in first out and is freed automatically when a "
                "function returns, so it is fast but small. The heap is for dynamic allocation of objects whose size or lifetime is not "
                "known in advance; it is larger and is managed manually or by a garbage collector.",
        "partial": "Stack is for local variables and heap is for objects.",
        "wrong": "The heap is where function calls are stored in last in first out order, and the stack is used for garbage collection.",
        "off-topic": "My final year project was a mobile app for ordering food on campus.",
    }),
    ("SQL injection", {
        "full": "SQL injection is when user input is pasted straight into a SQL query, so an attacker can change the query and read or "
                "delete data. You prevent it with parameterised queries or prepared statements, using an ORM, validating input and "
                "giving the database account only the permissions it needs.",
        "partial": "It is a security attack on databases, you should validate the input.",
        "wrong": "SQL injection is a way of speeding up queries by injecting indexes into the table.",
        "off-topic": "I would describe myself as a hard working and punctual person.",
    }),
    ("What is a load balancer", {
        "full": "A load balancer sits in front of several servers and spreads incoming requests across them, for example round robin or "
                "least connections. It stops one server being overloaded, removes unhealthy servers using health checks, and so improves "
                "availability and lets the application scale horizontally.",
        "partial": "It shares the traffic between servers.",
        "wrong": "A load balancer is a tool that compresses large files so the website loads faster.",
        "off-topic": "In my free time I volunteer at a local library and help children read.",
    }),
]


def md_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |" for r in rows]
    return "\n".join(out)


def wer(ref: str, hyp: str) -> float:
    r, h = re.findall(r"[a-z']+", ref.lower()), re.findall(r"[a-z']+", hyp.lower())
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


def main() -> None:
    results: dict = {"answer_scorer": answer_model.load()["name"] if answer_model.available() else "hand-set formula (model not trained)",
                     "cv_classifier": cv_classifier.load()["name"] if cv_classifier.available() else "not trained"}
    md = ["# Representative input tests", "",
          f"Answer scorer: **{results['answer_scorer']}**. CV classifier: **{results['cv_classifier']}**. "
          "LLM: none (offline mode), so scores are the ML component only.", ""]

    # 1. CV classification and job recommendation
    samples = data.load_sample_resumes()
    index = job_matcher.JobIndex(data.load_jobs())
    rows = []
    for _, r in samples[samples["id"].isin(STUDENT_CVS)].iterrows():
        profile = cv_parser.parse_cv(r["text"])
        top = cv_classifier.predict(r["text"], 3)
        profile.category = top[0][0] if top else ""
        rec = index.recommend(profile, 3)
        rows.append({"CV": r["id"], "Closest dataset categories": STUDENT_CVS[r["id"]],
                     "Predicted top-3": ", ".join(f"{n} ({p:.0%})" for n, p in top),
                     "Skills found": len(profile.skills), "Top recommended jobs": "; ".join(rec["title"].str[:45])})
    results["cv_and_jobs"] = rows
    md += ["## 1. CV field classification and job recommendation (hand-written student CVs)", "", md_table(rows), "",
           "These CVs are short student CVs, unlike the long professional CVs the classifier was trained on, so its confidence "
           "is low here. The held-out test metrics in reports/cv_classifier_metrics.json measure it on in-distribution CVs.", ""]

    # 2. Interview plan
    profile = cv_parser.parse_cv(samples.query("id == 'sample-cs-graduate'").iloc[0]["text"])
    role = job_matcher.make_role("Junior Python Developer", "Python, Django, PostgreSQL, REST API, Docker, Kubernetes, unit testing, Git")
    bank = QuestionBank(data.load_questions())
    plan, _ = build_interview(profile, role, job_matcher.match(profile, role), bank, llm.LLM(), n_questions=6, seed=7)
    rows = [{"#": i + 1, "Type": q.kind, "Topic": q.category, "Question": q.text[:100]} for i, q in enumerate(plan)]
    results["interview_plan"] = rows
    md += ["## 2. Interview plan for a CS graduate applying to Junior Python Developer (offline mode)", "", md_table(rows), ""]

    # 3. Answer scoring by quality level
    qdf = data.load_questions()
    rows, ordered, evaluated = [], 0, 0
    for needle, answers in ANSWER_CASES:
        hit = qdf[qdf["question"].str.contains(needle, case=False)]
        if hit.empty:
            continue
        qrow = hit.iloc[0]
        evaluated += 1
        q = Question(text=qrow["question"], kind="technical", reference=qrow["answer"], source="bank")
        scores = {}
        for label, ans in answers.items():
            res = scorer.score_answer(q, ans, llm.LLM())
            scores[label] = res.semantic
            rows.append({"Question": q.text[:60], "Answer quality": label, "Score /10": f"{res.semantic:.1f}", "Scored by": res.ml_model,
                         "SBERT cosine": f"{res.similarity:.2f}",
                         "Contradiction gate": "capped" if res.contradiction_gate else "-"})
        ordered += scores["full"] > scores["partial"] > scores["off-topic"] and scores["full"] > scores["wrong"]
    results["answer_scoring"] = rows
    md += ["## 3. Answer scoring across quality levels (ML component only, no LLM)", "", md_table(rows), "",
           f"Full > partial > off-topic and full > wrong held for **{ordered} of {evaluated}** questions. "
           "Factually *wrong* answers that use the right vocabulary are the hardest case for similarity-based scoring. Two trained signals "
           "(answer-type model and sentence-level contradiction) cap the score when both agree; when an LLM key is set, every wrong answer "
           "here also triggers the selective fact-check, which catches the ones the gate misses (see reports/wrong_answer_metrics.json).", ""]

    # 4. Speech round trip
    text = "A process has its own memory space, while threads inside the same process share memory."
    try:
        from preptalk import stt, tts

        audio, mime, engine = tts.synthesize(text)
        if not audio:
            raise RuntimeError("no TTS engine available (Edge-TTS needs internet; pyttsx3 needs eSpeak)")
        t = time.time()
        tr = stt.transcribe(audio, "base.en")
        row = {"TTS engine": engine, "Audio seconds": f"{tr.duration_s:.1f}", "Whisper seconds (CPU)": f"{time.time() - t:.1f}",
               "Transcript": tr.text, "Word error rate": f"{wer(text, tr.text):.0%}"}
    except Exception as exc:
        row = {"TTS engine": "-", "Audio seconds": "-", "Whisper seconds (CPU)": "-", "Transcript": f"skipped: {exc}", "Word error rate": "-"}
    results["speech"] = row
    md += ["## 4. Speech round trip (Edge-TTS voice -> Faster-Whisper base.en)", "", md_table([row]), ""]

    # 5. Voice analysis: the same content spoken fluently vs hesitantly
    try:
        import io
        import wave

        import numpy as np

        from preptalk import stt, tts, voice

        def pk_voice(text):
            clip, _, _ = tts.synthesize(text, "ur-PK-UzmaNeural", "edge")
            if not clip:
                raise RuntimeError("Edge-TTS unavailable")
            return voice.decode(clip)

        fluent_clip, _, _ = tts.synthesize("A process is an independent program with its own memory, while threads run inside a process and "
                                           "share its memory, so they are cheaper but need synchronisation.", "ur-PK-UzmaNeural", "edge")
        parts = [np.zeros(int(16000 * 4.5), np.float32)]
        for piece in ["Umm.", "So, a process is, uh, like a program.", "And a thread is, umm, you know, inside it.", "I think they, uh, share memory."]:
            parts += [pk_voice(piece), np.zeros(int(16000 * 2.2), np.float32)]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.concatenate(parts) * 32767).astype(np.int16).tobytes())
        rows = []
        for name, clip in [("fluent", fluent_clip), ("hesitant (4 s delay, pauses, fillers)", buf.getvalue())]:
            rep = voice.analyse(clip, stt.transcribe(clip, "base.en", fast=True))
            rows.append({"Answer": name, "Confidence /100": f"{rep.confidence:.0f}", "Pace (wpm)": f"{rep.wpm:.0f}",
                         "Delay (s)": rep.response_delay_s, "Long pauses": rep.long_pauses, "Fillers": rep.filler_count,
                         "Clarity": f"{rep.clarity:.0%}", "First tip": (rep.tips or ["-"])[0]})
    except Exception as exc:
        rows = [{"Answer": f"skipped: {exc}", "Confidence /100": "-", "Pace (wpm)": "-", "Delay (s)": "-", "Long pauses": "-",
                 "Fillers": "-", "Clarity": "-", "First tip": "-"}]
    results["voice"] = rows
    md += ["## 5. Voice analysis: fluent vs hesitant delivery of the same content (Pakistani voice Uzma)", "", md_table(rows), "",
           "The confidence index uses hand-set weights (not a trained model). Accent is not scored.", ""]

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "representative_tests.md").write_text("\n".join(md))
    (ROOT / "reports" / "representative_tests.json").write_text(json.dumps(results, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
