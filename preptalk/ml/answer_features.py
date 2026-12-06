"""Features that describe how well an answer matches a reference answer.

The same function is used when training (Mohler ASAG) and when scoring a live interview answer, so the
model sees identical inputs in both places (train/serve consistency).

Every feature is *relative to the reference*, never tied to particular words of one question. That is
what lets a model trained on one set of questions score interview answers to questions it has
never seen: it learns "how much of the reference is covered and how closely",
not "which words earn marks for one particular question".
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from .. import embeddings

FEATURE_NAMES = [
    "sbert_cosine",        # whole-answer vs whole-reference semantic similarity
    "coverage_mean",       # how well each reference sentence is matched by some answer sentence (avg)
    "coverage_min",        # the worst-covered reference sentence (a missing key point)
    "precision_mean",      # how on-topic each answer sentence is (avg best match to the reference)
    "precision_max",       # best single answer sentence
    "word_recall",         # share of reference content words that appear in the answer
    "word_precision",      # share of answer content words that appear in the reference
    "bigram_recall",       # share of reference content bigrams that appear in the answer
    "char_cosine",         # character 3-5 gram cosine (robust to spelling errors in transcripts)
    "log_answer_words",    # answer length
    "length_ratio",        # log(answer words / reference words)
    "n_answer_sentences",  # answer structure
    "nli_contradiction",   # pretrained NLI model: P(answer contradicts the reference)
    "nli_entailment",      # P(the reference implies the answer)
    "nli_contradiction_rev",  # same, answer as premise
    "nli_entailment_rev",     # P(the answer implies the reference) - complete answers score high
    # Sentence-level NLI: one wrong sentence inside an otherwise correct answer is hidden in whole-answer NLI.
    "nli_sent_contra_max",    # max over answer sentences: P(sentence contradicts the whole reference)
    "nli_sent_contra_mean",   # average of the same over answer sentences (how much of the answer is wrong)
    "nli_sent_entail_mean",   # average P(the reference implies the sentence) (how much is supported)
    "nli_match_contra_max",   # max P(contradiction) between each answer sentence and its closest reference sentence
]
N_SIMILARITY = 12  # the first 12 features are similarity features; the rest come from the NLI model
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"  # labels: 0 contradiction, 1 entailment, 2 neutral
_nli = None

_STOP = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those "
    "i you he she we they them their our your my me us his her do does did done so than then there here what which who whom "
    "when where why how not no can could would should will shall may might must also very just about into over such only "
    "more most some any all each other both few own same too s t".split()
)
_char_vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**18, norm="l2", alternate_sign=False)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text.strip())
    out = [p.strip() for p in parts if len(p.split()) >= 3]
    return out or [text.strip() or " "]


def _stem(word: str) -> str:
    # Tiny suffix stripper: enough to match "memory/memories", "learns/learned/learning".
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "ly", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1]


def _overlap(a: list, b: list) -> float:
    """Share of distinct items of ``b`` present in ``a``."""
    sb = set(b)
    return len(sb & set(a)) / len(sb) if sb else 0.0


def _nli_model():
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder

        _nli = CrossEncoder(NLI_MODEL, device="cpu")
    return _nli


def nli_features(answers: list[str], references: list[str]) -> np.ndarray:
    """(n, 4): contradiction and entailment probabilities in both directions (reference->answer, answer->reference).

    These let the trained models notice answers that use the right words but say the opposite of the reference,
    which pure similarity features cannot detect.
    """
    try:
        model = _nli_model()
    except Exception:  # model not downloadable: neutral values keep the pipeline working
        return np.tile([0.0, 0.0, 0.0, 0.0], (len(answers), 1)).astype(np.float32)
    clip = lambda t: " ".join(str(t).split()[:180])  # noqa: E731  stay well inside the 512-token limit
    fwd = model.predict([(clip(r), clip(a)) for a, r in zip(answers, references)], apply_softmax=True, batch_size=32, show_progress_bar=False)
    rev = model.predict([(clip(a), clip(r)) for a, r in zip(answers, references)], apply_softmax=True, batch_size=32, show_progress_bar=False)
    return np.column_stack([fwd[:, 0], fwd[:, 1], rev[:, 0], rev[:, 1]]).astype(np.float32)


def sentence_nli_features(ans_sents: list[list[str]], references: list[str], matched: list[list[str]]) -> np.ndarray:
    """(n, 4) sentence-level contradiction / entailment features.

    ans_sents[i]  the sentences of answer i;  matched[i][j]  the reference sentence closest (SBERT) to ans_sents[i][j].
    All unique (premise, hypothesis) pairs of the batch go through the NLI model in one call.
    """
    n = len(ans_sents)
    try:
        model = _nli_model()
    except Exception:
        return np.zeros((n, 4), dtype=np.float32)
    clip = lambda t: " ".join(str(t).split()[:180])  # noqa: E731
    pairs = {}
    for i in range(n):
        for j, s in enumerate(ans_sents[i]):
            pairs.setdefault((clip(references[i]), s), None)
            pairs.setdefault((matched[i][j], s), None)
    keys = list(pairs)
    probs = model.predict(keys, apply_softmax=True, batch_size=64, show_progress_bar=False) if keys else np.zeros((0, 3))
    out = dict(zip(keys, probs))
    rows = []
    for i in range(n):
        full = np.array([out[(clip(references[i]), s)] for s in ans_sents[i]])
        match = np.array([out[(matched[i][j], s)] for j, s in enumerate(ans_sents[i])])
        rows.append([full[:, 0].max(), full[:, 0].mean(), full[:, 1].mean(), match[:, 0].max()])
    return np.asarray(rows, dtype=np.float32)


def features_batch(answers: list[str], references: list[str]) -> np.ndarray:
    """Return an (n, len(FEATURE_NAMES)) feature matrix for answer/reference pairs.

    Sentences of all pairs are embedded in one batch, which is much faster than pair by pair.
    """
    assert len(answers) == len(references)
    answers = [a if isinstance(a, str) else "" for a in answers]
    ans_sents = [split_sentences(a) for a in answers]
    ref_sents = [split_sentences(r) for r in references]

    # One embedding call for every unique text involved.
    texts = list(dict.fromkeys(answers + references + [s for ss in ans_sents + ref_sents for s in ss]))
    index = {t: i for i, t in enumerate(texts)}
    vecs = embeddings.embed(texts)
    char = _char_vec.transform(answers + references)
    n = len(answers)

    rows, matched = [], []
    for i, (a, r) in enumerate(zip(answers, references)):
        va, vr = vecs[index[a]], vecs[index[r]]
        A = vecs[[index[s] for s in ans_sents[i]]]
        R = vecs[[index[s] for s in ref_sents[i]]]
        sim = R @ A.T  # reference sentences x answer sentences
        best_for_ref, best_for_ans = sim.max(axis=1), sim.max(axis=0)
        matched.append([ref_sents[i][k] for k in sim.argmax(axis=0)])
        aw, rw = content_words(a), content_words(r)
        ab = list(zip(aw, aw[1:]))
        rb = list(zip(rw, rw[1:]))
        n_a, n_r = max(len(a.split()), 1), max(len(r.split()), 1)
        rows.append([
            float(va @ vr),
            float(best_for_ref.mean()),
            float(best_for_ref.min()),
            float(best_for_ans.mean()),
            float(best_for_ans.max()),
            _overlap(aw, rw),
            _overlap(rw, aw),
            _overlap(ab, rb),
            float(char[i].multiply(char[n + i]).sum()),
            float(np.log1p(n_a)),
            float(np.log(n_a / n_r)),
            float(len(ans_sents[i])),
        ])
    base = np.asarray(rows, dtype=np.float32)
    return np.hstack([base, nli_features(answers, references), sentence_nli_features(ans_sents, references, matched)])


@lru_cache(maxsize=256)
def _features_cached(answer: str, reference: str) -> tuple:
    return tuple(features_batch([answer], [reference])[0].tolist())


def features(answer: str, reference: str) -> np.ndarray:
    """Features for one answer (cached: the scorer, the answer-type model and the follow-up logic reuse them)."""
    return np.asarray(_features_cached(answer, reference), dtype=np.float32)
