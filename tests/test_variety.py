"""Interview variety, question history, Gemini model selection and dynamic follow-ups."""
import json
import random

from preptalk import cv_parser, data, followup, job_matcher, llm
from preptalk.llm import GeminiLLM, LLMError, rank_gemini_models
from preptalk.question_bank import QuestionBank
from preptalk.question_gen import Question, build_interview, cv_highlights, job_duties

BANK = QuestionBank(data.load_questions())
CVS = {r.id: cv_parser.parse_cv(r.text, use_ner=False) for r in data.load_sample_resumes().itertuples() if r.id.startswith("sample-")}
PY = job_matcher.make_role("Junior Python Developer", "You will build REST APIs with Django, write unit tests, deploy services with Docker "
                           "and Kubernetes on AWS, and design PostgreSQL schemas with the data team.")
DA = job_matcher.make_role("Data Analyst", "Analyse sales data with SQL and Python, build Power BI dashboards, present insights to managers "
                           "and automate weekly Excel reports.")


def plan(cv, role, seed, history=None):
    p = CVS[cv]
    qs, _ = build_interview(p, role, job_matcher.match(p, role), BANK, llm.LLM(), n_questions=6, seed=seed, history=history)
    return [q.text for q in qs]


def test_plans_differ_by_cv_and_role():
    # different candidates / jobs (each session has its own random seed in the app)
    a, b, c = plan("sample-cs-graduate", PY, 1), plan("sample-web-developer", PY, 2), plan("sample-cs-graduate", DA, 3)
    assert len(set(a) & set(b)) <= 1 and len(set(a) & set(c)) <= 1


def test_cv_and_job_text_appear_in_questions():
    cv_lines = cv_highlights(CVS["sample-cs-graduate"])
    assert cv_lines and all("@" not in l for l in cv_lines)
    assert job_duties(PY)
    qs = plan("sample-cs-graduate", PY, 5)
    assert any(q.startswith(("Your CV", "I see on your CV", "Tell me more about this from your CV", "Let's talk about", "About \"")) for q in qs)


def test_history_prevents_repeats_across_sessions():
    history, seen = [], []
    for s in range(4):
        qs = plan("sample-cs-graduate", PY, s, history)
        seen += qs
        history += qs
    assert len(set(seen)) >= 0.85 * len(seen)


def test_gemini_ranking_prefers_lite_for_fast_and_flash_for_smart():
    names = ["models/gemini-2.5-flash", "models/gemini-3.5-flash-lite", "models/gemini-3.1-flash-lite", "models/gemini-3.8-flash",
             "models/gemini-3.8-flash-tts", "models/gemini-3.1-pro", "models/gemma-4-31b-it", "models/gemini-embedding-2"]
    r = rank_gemini_models(names)
    assert r["fast"][0] == "gemini-3.5-flash-lite" and r["smart"][0] == "gemini-3.8-flash"
    assert not any("pro" in m or "tts" in m or "embedding" in m for m in r["fast"] + r["smart"])


def test_gemini_falls_back_when_quota_is_exhausted():
    g = GeminiLLM.__new__(GeminiLLM)
    llm.LLM.__init__(g)
    g.chains = {"fast": ["m-lite", "m-flash"], "smart": ["m-flash"]}
    GeminiLLM._cooldown.clear()
    calls = []

    class Models:
        def generate_content(self, model, contents, config):
            calls.append(model)
            if model == "m-lite":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel")
            return type("R", (), {"text": '{"ok": true}'})()

    g._client = type("C", (), {"models": Models()})()
    g._config = lambda *a: None
    assert g.complete_json("hi") == {"ok": True}
    assert calls == ["m-lite", "m-flash"] and any("daily limit" in e for e in g.events)
    calls.clear()
    g.complete("again")
    assert calls == ["m-flash"]  # exhausted model is skipped afterwards


class PhrasingLLM(llm.LLM):
    """Fake Gemini that only phrases the follow-up it is told to ask; records the prompt."""
    available = True
    name = "fake"

    def __init__(self):
        super().__init__()
        self.prompts = []

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        self.prompts.append(prompt)
        return json.dumps({"question": "Earlier you said you used Redis - can you give a concrete example of how you set it up?",
                           "key_points": ["what was cached", "expiry", "result"]})


def test_ml_decides_and_llm_only_phrases():
    q = Question("How did you make your API faster?", "cv", "Your CV", "Medium", "A strong answer ...", "template")
    fake = PhrasingLLM()
    conv = [followup.Exchange("Introduce yourself.", "I built an API and used Redis for caching."), followup.Exchange(q.text, "I added Redis.")]
    fq, _, why = followup.next_followup(q, "I added Redis.", CVS["sample-cs-graduate"], PY, BANK, fake, set(), set(), conversation=conv)
    # the decision (very short answer -> ask for detail) is made without the LLM; the LLM only words it, using the conversation
    assert fq and "Redis" in fq.text and "very short" in why
    assert "used Redis for caching" in fake.prompts[0] and "decision" in fake.prompts[0].lower()
    # complete answer: no follow-up, and the LLM is not even asked
    n = len(fake.prompts)
    full = ("I added a Redis cache in front of the product endpoint with a five minute expiry and cleared it on writes, which cut the "
            "average response time from 800 to 120 milliseconds, and in the end we kept it in production.")
    none, _, why2 = followup.next_followup(q, full, CVS["sample-cs-graduate"], PY, BANK, fake, set(), set(), followups_so_far=1)
    assert none is None and len(fake.prompts) == n


def test_offline_followups_quote_the_answer_and_vary_in_number():
    p = CVS["sample-cs-graduate"]
    q = Question("Tell me about your Campus Ride Sharing project.", "cv", "Your CV", "Medium", "A strong answer explains context and result.", "template")
    ans = ("I built the Django REST API with JWT authentication for a team of four, and I deployed it on AWS EC2 with GitHub Actions, "
           "which reduced our release time from a day to ten minutes.")
    fq, _, why = followup.next_followup(q, ans, p, PY, BANK, llm.LLM(), set(), set(), random.Random(3))
    assert fq is not None and ("Django" in fq.text or "JWT" in fq.text or "AWS" in fq.text or "GitHub" in fq.text)
    # cap respected
    none, _, why_cap = followup.next_followup(q, ans, p, PY, BANK, llm.LLM(), set(), set(), followups_so_far=3, max_followups=3)
    assert none is None and "limit" in why_cap
    # complete technical answer after a follow-up: move on
    row = BANK.df[BANK.df.question.str.contains("hash table works")].iloc[0]
    tq = Question(row.question, "technical", row.category, row.difficulty, row.answer, "bank")
    full = ("A hash table uses a hash function to map each key to an index in an array, so lookup, insertion and deletion take constant "
            "time on average. Collisions are handled with chaining or open addressing, and the table is resized when it gets too full.")
    done, _, why_done = followup.next_followup(tq, full, p, PY, BANK, llm.LLM(), set(), set(), followups_so_far=1)
    assert done is None and "moving on" in why_done


def test_claim_span_and_missing_point_come_from_the_texts():
    span = followup.claim_span("Well, I built a FastAPI service and deployed it with Docker, which cut latency by 40 percent.")
    assert span and "FastAPI" in span
    point = followup.missing_point("Collisions are handled by chaining or open addressing.", "It maps keys to values quickly.")
    assert point and point in "collisions are handled by chaining or open addressing"
