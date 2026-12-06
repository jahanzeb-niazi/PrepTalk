"""Named-entity recognition on CV text with BERT-NER (dslim/bert-base-NER)."""
from __future__ import annotations

import logging
import re
import threading

from . import config

log = logging.getLogger(__name__)
_lock = threading.Lock()
_pipe = None
_failed = False


def _load():
    global _pipe, _failed
    with _lock:
        if _pipe is not None or _failed:
            return
        try:
            from transformers import pipeline

            _pipe = pipeline("token-classification", model=config.NER_MODEL, aggregation_strategy="simple", device=-1)
        except Exception as exc:
            log.warning("BERT-NER unavailable (%s); falling back to heuristics", exc)
            _failed = True


def available() -> bool:
    _load()
    return _pipe is not None


def _chunks(text: str, size: int = 1200) -> list[str]:
    """Split on line boundaries so each chunk stays under BERT's 512-token limit."""
    out, cur = [], ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        while len(line) > size:
            out.append(line[:size])
            line = line[size:]
        if len(cur) + len(line) + 1 > size:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def _clean(word: str) -> str:
    return re.sub(r"\s+", " ", word.replace(" ##", "").replace("##", "")).strip(" .,;:-|")


def extract_entities(text: str, min_score: float = 0.80, max_chars: int = 12000) -> dict[str, list[str]]:
    """Return {"PER": [...], "ORG": [...], "LOC": [...], "MISC": [...]} in order of appearance."""
    result: dict[str, list[str]] = {"PER": [], "ORG": [], "LOC": [], "MISC": []}
    _load()
    if _pipe is None:
        return result
    seen: set[tuple[str, str]] = set()
    chunks = _chunks(text[:max_chars])
    for ents in _pipe(chunks, batch_size=8) if chunks else []:
        for ent in ents:
            word = _clean(ent["word"])
            label = ent["entity_group"]
            if ent["score"] < min_score or len(word) < 3 or label not in result:
                continue
            key = (label, word.lower())
            if key not in seen:
                seen.add(key)
                result[label].append(word)
    return result
