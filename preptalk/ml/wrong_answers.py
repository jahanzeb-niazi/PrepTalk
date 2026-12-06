"""Synthetic "hard negative" answers: fluent, on-topic, using the right vocabulary - but factually wrong.

Why: the graded datasets contain few answers that use the reference's words while stating something false, so a
model trained on them learns "right words = high score". These generated answers teach the answer scorer the opposite.

Each correct text (a reference answer or a student answer graded >= 4/5) is turned into a wrong one by ONE of:
  antonym   swap a word for its opposite                 "last in first out" -> "first in first out", "faster" -> "slower"
  negation  add or remove a negation                     "is freed automatically" -> "is not freed automatically"
  reversal  swap two key terms of the answer            "the stack holds local variables ... the heap ..." -> roles swapped
A perturbation is kept only if the pretrained NLI model is not confident that the new text still means the same
(P(original implies new) < 0.6), which removes edits that did not change the meaning.
Label: quality 0.1 (about 0.5 / 5), like a graded answer that contradicts the reference.
"""
from __future__ import annotations

import random
import re

from .answer_features import _STOP, content_words

LABEL = 0.1
_PAIRS = [
    ("first", "last"), ("lifo", "fifo"), ("faster", "slower"), ("fast", "slow"), ("increase", "decrease"), ("increases", "decreases"),
    ("before", "after"), ("smaller", "larger"), ("small", "large"), ("beginning", "end"), ("top", "bottom"), ("minimum", "maximum"),
    ("push", "pop"), ("left", "right"), ("parent", "child"), ("parents", "children"), ("true", "false"), ("always", "never"),
    ("more", "less"), ("static", "dynamic"), ("sorted", "unsorted"), ("ascending", "descending"), ("constant", "linear"),
    ("input", "output"), ("private", "public"), ("local", "global"), ("synchronous", "asynchronous"), ("encrypt", "decrypt"),
    ("client", "server"), ("insert", "delete"), ("head", "tail"), ("front", "rear"), ("higher", "lower"), ("high", "low"),
    ("best", "worst"), ("allows", "prevents"), ("allow", "prevent"), ("same", "different"), ("inside", "outside"),
    ("valid", "invalid"), ("mutable", "immutable"), ("recursive", "iterative"), ("internal", "external"), ("explicit", "implicit"),
    ("stateless", "stateful"), ("horizontal", "vertical"), ("compile", "runtime"), ("increment", "decrement"), ("add", "remove"),
    ("only", "never"), ("all", "none"), ("many", "few"), ("easy", "hard"), ("cheap", "expensive"), ("efficient", "inefficient"),
    ("required", "optional"), ("automatically", "manually"), ("shorter", "longer"), ("short", "long"), ("start", "finish"),
    ("successor", "predecessor"), ("next", "previous"), ("leaf", "root"), ("open", "closed"), ("enqueue", "dequeue"),
]
ANTONYM = {}
for a, b in _PAIRS:
    ANTONYM.setdefault(a, b)
    ANTONYM.setdefault(b, a)
_NEG_REMOVE = [(r"\bcannot\b", "can"), (r"\bcan't\b", "can"), (r"\bdoes not\b", "does"), (r"\bdoesn't\b", "does"), (r"\bdo not\b", "do"),
               (r"\bdon't\b", "do"), (r"\bis not\b", "is"), (r"\bisn't\b", "is"), (r"\bare not\b", "are"), (r"\baren't\b", "are"),
               (r"\bwill not\b", "will"), (r"\bwon't\b", "will"), (r"\bnot\b ", "")]
_NEG_ADD = [(r"\bis\b", "is not"), (r"\bare\b", "are not"), (r"\bcan\b", "cannot"), (r"\bwill\b", "will not"), (r"\bmust\b", "must not"),
            (r"\bshould\b", "should not"), (r"\bhas\b", "does not have"), (r"\bhave\b", "do not have")]
_GENERIC = set("use used uses using make makes way thing things also data value values way type types example function"
               " called call one two time number set list item items inside outside within between into onto upon about above below under"
               " over through during without second third certain another other every each which while where there their these those"
               " because since until unless whether whose what when then than".split())


def _match_case(src: str, new: str) -> str:
    return new.capitalize() if src[:1].isupper() else new


def antonym(text: str, rng: random.Random) -> str | None:
    hits = [m for m in re.finditer(r"[A-Za-z]+", text) if m.group().lower() in ANTONYM]
    if not hits:
        return None
    chosen = rng.sample(hits, k=min(len(hits), rng.choice([1, 2])))
    out = text
    for m in sorted(chosen, key=lambda m: -m.start()):  # replace from the end so offsets stay valid
        out = out[: m.start()] + _match_case(m.group(), ANTONYM[m.group().lower()]) + out[m.end():]
    return out


def negation(text: str, rng: random.Random) -> str | None:
    for pat, rep in _NEG_REMOVE:
        if re.search(pat, text, flags=re.I):
            return re.sub(pat, rep, text, count=1, flags=re.I)
    options = [(m, rep) for pat, rep in _NEG_ADD for m in re.finditer(pat, text, flags=re.I)]
    if not options:
        return None
    m, rep = rng.choice(options)
    return text[: m.start()] + _match_case(m.group(), rep) + text[m.end():]


def reversal(text: str, reference: str, rng: random.Random) -> str | None:
    """Swap two key terms that the answer shares with the reference (e.g. stack <-> heap, key <-> value)."""
    ref_words = set(content_words(reference))
    tokens = re.findall(r"[A-Za-z]+", text)
    terms = [w.lower() for w in tokens if len(w) > 3 and w.lower() not in _STOP and w.lower() not in _GENERIC and w.lower() not in ANTONYM
             and content_words(w) and content_words(w)[0] in ref_words]
    terms = list(dict.fromkeys(terms))
    if len(terms) < 2:
        return None
    lower = [t.lower() for t in tokens]
    for _ in range(10):
        a, b = rng.sample(terms, 2)
        if content_words(a) == content_words(b):
            continue
        pa, pb = lower.index(a), lower.index(b)
        if abs(pa - pb) < 3:  # "key value" -> "value key" does not change the meaning
            continue
        tmp = "\x00"
        out = re.sub(rf"\b{a}\b", tmp, text, flags=re.I)
        out = re.sub(rf"\b{b}\b", a, out, flags=re.I)
        return out.replace(tmp, b)
    return None


def perturb(text: str, reference: str, rng: random.Random) -> tuple[str, str] | None:
    """Return (wrong text, kind) or None when no perturbation applies."""
    kinds = ["antonym", "negation", "reversal"]
    rng.shuffle(kinds)
    for kind in kinds:
        new = antonym(text, rng) if kind == "antonym" else negation(text, rng) if kind == "negation" else reversal(text, reference, rng)
        if new and new.strip().lower() != text.strip().lower():
            return new, kind
    return None


def generate(sources: list[str], references: list[str], seed: int = 0, nli_filter: bool = True) -> list[dict]:
    """Make one wrong answer per source text. Returns dicts {index, answer, kind} (index into sources)."""
    rng = random.Random(seed)
    made = []
    for i, (src, ref) in enumerate(zip(sources, references)):
        r = perturb(src, ref, rng)
        if r:
            made.append({"index": i, "answer": r[0], "kind": r[1], "source": src})
    if nli_filter and made:
        from .answer_features import _nli_model

        try:
            probs = _nli_model().predict([(m["source"], m["answer"]) for m in made], apply_softmax=True, batch_size=64, show_progress_bar=False)
            made = [m for m, p in zip(made, probs) if p[1] < 0.6]
        except Exception:
            pass
    return made
