"""Fast unit tests. They work with or without SBERT/NER models being downloadable."""
import pandas as pd

from preptalk import cv_parser, data, job_matcher, llm, scorer, skills
from preptalk.question_bank import QuestionBank
from preptalk.question_gen import Question, build_interview

# Use the hand-written sample CV (Kaggle CVs are anonymised and have no names).
CV = data.load_sample_resumes().query("id == 'sample-cs-graduate'").iloc[0]["text"]


def test_skill_extraction_handles_symbols_and_aliases():
    found = skills.extract_skills("Built apps in C++ and C#, used k8s, ReactJS and scikit learn. Go-to person for reviews.")
    assert {"C++", "C#", "Kubernetes", "React", "scikit-learn"} <= set(found)
    assert "C" not in found and "Go" not in found and "R" not in found


def test_cv_parsing_extracts_core_fields():
    p = cv_parser.parse_cv(CV, use_ner=False)
    assert p.name == "Ayesha Khan"
    assert p.email == "ayesha.khan@example.com"
    assert {"Python", "PyTorch", "Docker"} <= set(p.skills)
    assert any("Computer Science" in e for e in p.education)
    assert {"education", "experience", "projects", "skills"} <= set(p.sections)


def test_match_reports_matched_and_missing_skills():
    p = cv_parser.parse_cv(CV, use_ner=False)
    role = job_matcher.make_role("DevOps Engineer", "We need Linux, Docker, Kubernetes, Terraform and AWS experience.")
    m = job_matcher.match(p, role)
    assert "Docker" in m.matched and "Terraform" in m.missing
    assert 0 <= m.overall <= 100


def test_interview_plan_shape_offline():
    p = cv_parser.parse_cv(CV, use_ner=False)
    role = job_matcher.make_role("Junior Python Developer", "Python, Django, PostgreSQL, Kubernetes, REST API")
    bank = QuestionBank(data.load_questions())
    for n in (3, 6, 10):
        qs, notes = build_interview(p, role, job_matcher.match(p, role), bank, llm.LLM(), n_questions=n, seed=1)
        assert len(qs) == n and not notes
        assert qs[0].kind == "intro" and qs[-1].kind == "behavioural"
        assert len({q.text for q in qs}) == n
        assert all(q.reference for q in qs)


def test_scorer_ranks_good_above_bad_and_handles_empty():
    row = data.load_questions().iloc[0]
    q = Question(text=row["question"], kind="technical", reference=row["answer"])
    good = scorer.score_answer(q, row["answer"], llm.LLM())
    bad = scorer.score_answer(q, "I really enjoy playing football with my friends on the weekend and watching movies.", llm.LLM())
    empty = scorer.score_answer(q, "", llm.LLM())
    assert good.final > 8 and good.final > bad.final + 3
    assert empty.final == 0 and empty.improvements
    assert good.rubric is None and set(good.criteria) == set(scorer.CRITERIA)


class FakeLLM(llm.LLM):
    available = True
    name = "fake"

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        return '```json\n{"accuracy": 4, "completeness": 3, "clarity": 5, "relevance": 9, "strengths": ["s"], "improvements": ["i"], "feedback": "f", "model_answer": "m"}\n```'


def test_hybrid_combines_rubric_and_semantic():
    row = data.load_questions().iloc[0]
    q = Question(text=row["question"], kind="technical", reference=row["answer"])
    r = scorer.score_answer(q, row["answer"], FakeLLM())
    assert r.criteria["relevance"] == 5  # clipped to the 0-5 scale
    assert r.rubric == round(10 * (0.35 * 4 + 0.30 * 3 + 0.15 * 5 + 0.20 * 5) / 5, 2)
    from preptalk import config
    w = config.LLM_WEIGHT
    assert abs(r.final - (w * r.rubric + (1 - w) * r.semantic)) < 0.011
    assert r.model_answer == "m"


def test_delivery_metrics_counts_fillers_and_pace():
    d = scorer.delivery_metrics("Um, so basically I think, you know, it is um a queue.", duration_s=6)
    assert d.fillers["um"] == 2 and d.fillers["you know"] == 1 and d.wpm == 120


def test_parse_json_tolerates_prose():
    assert llm.parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
