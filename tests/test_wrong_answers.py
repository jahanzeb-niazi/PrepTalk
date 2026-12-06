"""Factually wrong answers: synthetic hard negatives (A), sentence-level NLI (B), contradiction gate (C), selective fact-check (E)."""
import random

import pytest

from preptalk import llm, scorer
from preptalk.ml import answer_features, answer_model, answer_type, wrong_answers
from preptalk.question_gen import Question

REF = ("The stack holds local variables and function call frames. It works last in first out and is freed automatically when a "
       "function returns. The heap is for dynamic allocation of objects and is managed by a garbage collector.")
RIGHT = ("The stack stores local variables and call frames, last in first out, and is freed automatically when a function returns. "
         "The heap is used for dynamically allocated objects and is cleaned up by the garbage collector.")
WRONG = ("The stack holds local variables and function call frames. The heap is where function calls are stored in last in first out "
         "order. The stack is used for garbage collection.")


def test_perturbations_change_the_meaning():
    rng = random.Random(0)
    assert wrong_answers.antonym("It works last in first out.", rng) in ("It works first in first out.", "It works last in last out.",
                                                                         "It works first in last out.")
    assert wrong_answers.negation("The stack is freed automatically.", rng) == "The stack is not freed automatically."
    assert wrong_answers.negation("Arrays cannot grow.", rng) == "Arrays can grow."
    swapped = wrong_answers.reversal("The stack holds local variables while the heap holds objects.", REF, random.Random(1))
    assert swapped and swapped != "The stack holds local variables while the heap holds objects."


def test_sentence_level_nli_sees_a_wrong_sentence_inside_a_right_answer():
    names = answer_features.FEATURE_NAMES
    x_right, x_wrong = answer_features.features(RIGHT, REF), answer_features.features(WRONG, REF)
    i = names.index("nli_match_contra_max")
    assert x_wrong[i] > 0.5 > x_right[i]


class FactCheckLLM(llm.LLM):
    available = True

    def __init__(self, verdict):
        self.verdict, self.calls = verdict, []

    def complete(self, prompt, system="", json_mode=False, temperature=0.4, tier="fast"):
        import json

        self.calls.append(prompt)
        if "FACTUAL ERRORS" in prompt:
            claims = [] if self.verdict == "no_errors" else [{"claim": "the stack is used for garbage collection",
                                                              "correction": "the garbage collector manages the heap"}]
            return json.dumps({"verdict": self.verdict, "false_claims": claims})
        return json.dumps({"accuracy": 4, "completeness": 4, "clarity": 4, "relevance": 5, "strengths": [], "improvements": [],
                           "feedback": "ok", "model_answer": REF})


needs_models = pytest.mark.skipif(not (answer_model.available() and answer_type.available()), reason="answer models not trained")


@needs_models
def test_gate_caps_a_contradicting_answer_but_not_a_correct_one():
    q = Question(text="What is the difference between stack and heap memory?", kind="technical", reference=REF, source="bank")
    right, wrong = scorer.score_answer(q, RIGHT, llm.LLM()), scorer.score_answer(q, WRONG, llm.LLM())
    assert not right.contradiction_gate
    assert right.final > wrong.final
    if wrong.contradiction_gate:
        assert wrong.semantic <= scorer.gate_settings()["cap"]


@needs_models
def test_fact_check_caps_major_errors_and_lists_the_correction():
    q = Question(text="What is the difference between stack and heap memory?", kind="technical", reference=REF, source="bank")
    fake = FactCheckLLM("major_errors")
    res = scorer.score_answer(q, WRONG, fake)
    assert res.fact_check.get("verdict") == "major_errors"  # the ML side saw a contradiction, so the check ran
    assert res.final <= scorer.gate_settings()["cap"]
    assert any("garbage collector manages the heap" in s for s in res.improvements)


@needs_models
def test_fact_check_is_skipped_when_the_ml_side_is_confident():
    q = Question(text="What is the difference between stack and heap memory?", kind="technical", reference=REF, source="bank")
    fake = FactCheckLLM("major_errors")
    scorer.score_answer(q, REF, fake)  # the reference itself: no contradiction, model confident
    assert not any("FACTUAL ERRORS" in p for p in fake.calls)


@needs_models
def test_fact_check_overrules_a_false_alarm_of_the_gate():
    q = Question(text="What is the difference between stack and heap memory?", kind="technical", reference=REF, source="bank")
    capped = scorer.score_answer(q, WRONG, llm.LLM())
    if not capped.contradiction_gate:
        pytest.skip("gate did not fire on this example")
    res = scorer.score_answer(q, WRONG, FactCheckLLM("no_errors"))
    assert not res.contradiction_gate and res.semantic >= capped.semantic
