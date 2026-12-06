"""Tests for the trained-model layer (preptalk/ml)."""
import numpy as np
import pytest

from preptalk import data, llm, scorer
from preptalk.ml import answer_features, answer_model, cv_classifier
from preptalk.question_gen import Question

REF = ("TCP is connection oriented and reliable: it uses a handshake, acknowledgements and retransmission. "
       "UDP is connectionless with no delivery guarantee, so it is faster and suits streaming and games.")


def test_feature_vector_shape_and_identity():
    x = answer_features.features(REF, REF)
    assert x.shape == (len(answer_features.FEATURE_NAMES),)
    named = dict(zip(answer_features.FEATURE_NAMES, x))
    assert named["sbert_cosine"] > 0.99 and named["word_recall"] == 1.0 and abs(named["length_ratio"]) < 1e-6


def test_features_separate_good_and_off_topic_answers():
    good = "TCP is reliable and connection based with a handshake and resending lost packets, UDP has no guarantee but is faster for games."
    bad = "I enjoy cooking pasta with my family every Sunday evening."
    X = answer_features.features_batch([good, bad], [REF, REF])
    cos, recall = answer_features.FEATURE_NAMES.index("sbert_cosine"), answer_features.FEATURE_NAMES.index("word_recall")
    assert X[0, cos] > X[1, cos] + 0.3
    assert X[0, recall] > X[1, recall]


def test_stemmer_matches_inflections():
    assert answer_features.content_words("learning learned learns") == ["learn", "learn", "learn"]


class _ConstantModel:
    def predict(self, X):
        return np.full(len(X), 0.73)


def test_scorer_uses_trained_model_when_present(monkeypatch):
    bundle = {"model": _ConstantModel(), "name": "Test model", "feature_names": answer_features.FEATURE_NAMES}
    monkeypatch.setattr(answer_model, "load", lambda: bundle)
    q = Question(text="What is the difference between TCP and UDP?", kind="technical", reference=REF, source="bank")
    r = scorer.score_answer(q, "TCP is reliable and UDP is not reliable but it is faster.", llm.LLM())
    assert r.semantic == 7.3 and r.ml_model == "Test model"
    assert not any("not trained" in n for n in r.notes)


def test_scorer_falls_back_and_says_so_without_model(monkeypatch):
    monkeypatch.setattr(answer_model, "load", lambda: None)
    q = Question(text="What is the difference between TCP and UDP?", kind="technical", reference=REF, source="bank")
    r = scorer.score_answer(q, "TCP is reliable and UDP is not reliable but it is faster.", llm.LLM())
    assert r.ml_model == "hand-set formula" and any("not trained" in n for n in r.notes)


@pytest.mark.skipif(not cv_classifier.available(), reason="CV classifier not trained (run scripts/train_cv_classifier.py)")
def test_cv_classifier_puts_it_field_in_top3_for_cs_graduate():
    cv = data.load_sample_resumes().query("id == 'sample-cs-graduate'").iloc[0]["text"]
    top = cv_classifier.predict(cv, top_k=3)
    assert len(top) == 3 and sum(p for _, p in top) <= 1.0001
    assert "Information Technology" in [name for name, _ in top]
