"""Tests for the hands-free interview, follow-ups, voice analysis and live open-job filtering."""
import random
from datetime import datetime, timedelta, timezone

import numpy as np

from preptalk import cv_parser, data, followup, job_matcher, live_jobs, llm, voice
from preptalk.live_session import LiveSession
from preptalk.question_bank import QuestionBank
from preptalk.question_gen import Question, build_interview
from preptalk.stt import Transcript, Word

CV = data.load_sample_resumes().query("id == 'sample-cs-graduate'").iloc[0]["text"]
PROFILE = cv_parser.parse_cv(CV, use_ner=False)
ROLE = job_matcher.make_role("Junior Python Developer", "Python, Django, PostgreSQL, Docker, Kubernetes, REST API")
BANK = QuestionBank(data.load_questions())


# ---------------------------------------------------------------- live jobs
def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()


def test_open_filter_rejects_old_and_expired_postings():
    now = datetime.now(timezone.utc)
    assert live_jobs._is_open(now - timedelta(days=3), now + timedelta(days=10), 30)
    assert not live_jobs._is_open(now - timedelta(days=45), None, 30)            # too old
    assert not live_jobs._is_open(now - timedelta(days=3), now - timedelta(days=1), 30)  # expired
    assert not live_jobs._is_open(None, None, 30)


def test_remote_sources_keep_only_jobs_open_to_pakistan(monkeypatch, tmp_path):
    monkeypatch.setattr(live_jobs, "CACHE_DIR", tmp_path)
    live_jobs._failed_at.clear()
    rows = [
        {"title": "Python Developer", "company_name": "A", "candidate_required_location": "Worldwide", "publication_date": _iso(2),
         "description": "<p>Python and Django</p>", "url": "https://x/1"},
        {"title": "Python Engineer", "company_name": "B", "candidate_required_location": "USA only", "publication_date": _iso(2),
         "description": "Python", "url": "https://x/2"},
        {"title": "Python Analyst", "company_name": "C", "candidate_required_location": "Worldwide", "publication_date": _iso(60),
         "description": "Python", "url": "https://x/3"},
    ]

    class R:
        def raise_for_status(self): pass
        def json(self): return {"jobs": rows}

    monkeypatch.setattr(live_jobs.requests, "get", lambda *a, **k: R())
    jobs = live_jobs.remotive("python", 30)
    assert [j.company for j in jobs] == ["A"]
    assert jobs[0].description == "Python and Django" and jobs[0].source == "Remotive"


def test_queries_prefer_role_defining_skills():
    assert live_jobs.queries_for_profile(["Git", "Linux", "Machine Learning", "Python", "Communication"], "") == ["Machine Learning", "Python"]
    assert live_jobs.queries_for_profile(["Communication", "Leadership"], "Business Development") == ["Business Development"]


def test_rank_drops_duplicates_and_prefers_junior_roles():
    jobs = [live_jobs.LiveJob("Senior Python Developer", "X", "Remote", "Python Django backend", "u1", "S", _iso(1)),
            live_jobs.LiveJob("Junior Python Developer", "Y", "Remote", "Python Django backend", "u2", "S", _iso(1)),
            live_jobs.LiveJob("Junior Python Developer", "Y", "Remote", "Python Django backend", "u3", "S", _iso(2))]
    ranked = live_jobs.rank(jobs, "Python Django backend developer", min_similarity=0.0)
    assert len(ranked) == 2 and ranked[0].title.startswith("Junior")


# ---------------------------------------------------------------- voice analysis
def test_voice_analysis_penalises_hesitation():
    sr = 16000
    t = np.arange(sr * 12) / sr
    audio_tone = (0.2 * np.sin(2 * np.pi * 140 * t * (1 + 0.05 * np.sin(2 * np.pi * 0.5 * t)))).astype(np.float32)
    fluent_words = [Word(f"word{i}", 0.3 + i * 0.4, 0.6 + i * 0.4, 0.95) for i in range(27)]
    hesitant_words = [Word("um", 4.5, 4.8, 0.6)] + [Word(f"word{i}", 5 + i * 1.6, 5.3 + i * 1.6, 0.6) for i in range(4)]
    fluent = voice.analyse(b"", Transcript(" ".join(w.text for w in fluent_words), 12, words=fluent_words))
    hesitant = voice.analyse(b"", Transcript("um word0 word1 word2 word3", 12, words=hesitant_words))
    assert fluent.available and hesitant.available
    assert fluent.confidence > hesitant.confidence + 20
    assert hesitant.response_delay_s >= 4 and hesitant.filler_count == 1
    assert any("start" in tip for tip in hesitant.tips)
    assert audio_tone.size  # (audio itself is optional; decode failure falls back to silence)


def test_no_speech_gives_unavailable_report():
    rep = voice.analyse(b"", Transcript("", 5, words=[]))
    assert not rep.available and rep.tips


# ---------------------------------------------------------------- follow-ups and session
def _bank_question(needle):
    row = BANK.df[BANK.df.question.str.contains(needle)].iloc[0]
    return Question(text=row.question, kind="technical", category=row.category, difficulty=row.difficulty, reference=row.answer, source="bank")


def test_followup_actions_follow_the_answer_type_model():
    """The trained answer-type model decides: correct -> move on, wrong -> challenge, off-topic -> easier, partial -> probe."""
    q = _bank_question("hash table works")
    args = (PROFILE, ROLE, BANK, llm.LLM(), set(), set())
    full = ("A hash table uses a hash function to map each key to an index in an array, so lookups, inserts and deletes take constant "
            "time on average, and collisions are handled with chaining or open addressing.")
    correct, _, why_c = followup.next_followup(q, full, *args, random.Random(0))
    wrong, _, why_w = followup.next_followup(q, "A hash table keeps the keys sorted in a tree so you search them in logarithmic time, "
                                                "and it never has collisions.", *args, random.Random(0))
    off, _, why_o = followup.next_followup(q, "I really enjoy playing cricket with my friends on the weekend and watching films.", *args,
                                           random.Random(0))
    assert correct is None and "correct" in why_c
    assert wrong is not None and ("contradict" in why_w or "incomplete" in why_w or "off-topic" in why_w)
    assert off is not None and "off-topic" in why_o and "related one" in off.text


def test_live_session_flows_through_followups_to_closing():
    plan, _ = build_interview(PROFILE, ROLE, job_matcher.match(PROFILE, ROLE), BANK, llm.LLM(), n_questions=3, seed=2)
    s = LiveSession(plan, PROFILE, ROLE, BANK, llm.LLM(), max_followups=2, tts_engine="none", seed=1)
    assert s.spoken_text().startswith("Hello Ayesha") and s.label() == "Question 1 of 3"
    answer = ("I am a final year computer science student and during my internship I built an API with Python and Docker, "
              "and I want this role because I enjoy backend development and solving problems.")
    assert not s.handle({"turn_id": 99, "event": "answer"})            # stale turn ignored
    steps = 0
    while not s.finished and steps < 10:
        assert s.handle({"turn_id": s.turn_id, "event": "answer", "reason": "silence", "audio_b64": "AAAA",
                         "browser_transcript": answer, "duration_ms": 12000})
        steps += 1
    assert s.finished and 3 <= steps <= 9
    assert any(t.parent is not None for t in s.turns)                   # at least one follow-up was asked
    questions, answers, results, voices, turns = s.results()
    assert len(questions) == steps and all(a == answer for a in answers)
    assert s.spoken_text().startswith("That brings us to the end")


def test_end_now_stops_interview():
    plan, _ = build_interview(PROFILE, ROLE, job_matcher.match(PROFILE, ROLE), BANK, llm.LLM(), n_questions=4, seed=3)
    s = LiveSession(plan, PROFILE, ROLE, BANK, llm.LLM(), max_followups=0, tts_engine="none")
    s.handle({"turn_id": s.turn_id, "event": "answer", "reason": "skip", "audio_b64": ""})
    s.end_now()
    assert s.finished and len(s.answered_turns()) == 1
