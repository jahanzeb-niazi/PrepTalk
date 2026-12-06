"""Tests for the trained models added for ML-first decisions (skipped if a model file has not been trained)."""
import numpy as np
import pytest

from preptalk import data, voice
from preptalk.ml import answer_features, answer_model, answer_type, difficulty, job_seniority

REF = ("A hash table uses a hash function to map keys to array indexes, so lookup is constant time on average; collisions are handled "
       "with chaining or open addressing.")


@pytest.mark.skipif(not job_seniority.available(), reason="job seniority model not trained")
def test_job_seniority_separates_graduate_and_senior_roles():
    p = job_seniority.predict(["Graduate Software Engineer", "Principal Engineer"],
                              ["We welcome fresh graduates; you will learn Python with mentoring and training.",
                               "10+ years of experience, lead the architecture of large distributed systems and manage a team of engineers."])
    assert p[0]["suitability"] > 0.7 and p[1]["senior"] > 0.7
    assert abs(sum(p[0][c] for c in job_seniority.CLASSES) - 1) < 1e-6


@pytest.mark.skipif(not difficulty.available(), reason="difficulty model not trained")
def test_difficulty_labels_are_valid_and_the_bank_is_labelled():
    labels = difficulty.predict(["What is a variable?", "Design a globally distributed, strongly consistent key-value store."])
    assert set(labels) <= {"Easy", "Medium", "Hard"}
    bank = data.load_questions()
    assert set(bank["difficulty"].unique()) <= {"Easy", "Medium", "Hard"}


@pytest.mark.skipif(not (answer_type.available() and answer_model.available()), reason="answer models not trained")
def test_contradiction_features_and_answer_type():
    assert "nli_contradiction" in answer_features.FEATURE_NAMES
    right = "Keys are mapped to slots by a hash function, giving constant-time lookups on average, and collisions use chaining."
    wrong = "A hash table stores keys in a sorted tree, so lookups are logarithmic and collisions can never happen."
    q_right, _ = answer_model.predict(right, REF)
    q_wrong, _ = answer_model.predict(wrong, REF)
    assert q_right > q_wrong
    t_right, _ = answer_type.predict(right, REF)
    t_off, probs = answer_type.predict("I enjoy playing cricket at the weekend with my friends.", REF)
    assert t_right in ("correct", "incomplete") and t_off == "off_topic" and abs(sum(probs.values()) - 1) < 1e-6


def test_delivery_features_are_length_independent_set():
    assert len(voice.DELIVERY_FEATURES) == 12
    assert not set(voice.DELIVERY_FEATURES) & {"duration_s", "speech_span_s", "leading_silence_s", "pause_count"}
    sr = voice.SR
    t = np.arange(sr * 6) / sr
    bursts = (np.sin(2 * np.pi * 150 * t) * (np.sin(2 * np.pi * 4 * t) > 0)).astype(np.float32) * 0.3
    f = voice.delivery_features(bursts)
    assert f.shape == (12,) and np.isfinite(f).all()
